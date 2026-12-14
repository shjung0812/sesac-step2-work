import json
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage
from pydantic import BaseModel, Field

from search_movies import TOP_K, search_movies


BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_PATH = BASE_DIR / "outputs" / "movie_documents.json"


class MovieSearchConditions(BaseModel):
    semantic_query: str | None = Field(
        default=None,
        description="장르, 평점, 개봉 월 같은 조건을 뺀 취향이나 상황. 없으면 null"
    )
    genre_names: list[str] = Field(
        default_factory=list,
        description="벡터 DB에 있는 장르 이름 목록. 장르 조건이 없으면 빈 목록",
    )
    genre_match: Literal["any", "all"] = Field(
        default="any",
        description="여러 장르 중 하나면 any, 모두 포함해야 하면 all",
    )
    min_vote_average: float | None = Field(
        default=None,
        ge=0,
        le=10,
        description="최소 평점. 이상 조건일 때 사용",
    )
    release_month_from: int | None = Field(
        default=None,
        ge=1,
        le=12,
        description="개봉 월 시작값. 범위에 포함",
    )
    release_month_to: int | None = Field(
        default=None,
        ge=1,
        le=12,
        description="개봉 월 끝값. 범위에 포함",
    )
    release_month_after: int | None = Field(
        default=None,
        ge=1,
        le=12,
        description="개봉 월의 exclusive 하한. 예: 10월 이후라면 10",
    )


class RankedReason(BaseModel):
    candidate_rank: int = Field(ge=1, le=TOP_K)
    reason: str = Field(description="후보 줄거리와 metadata에 근거한 추천 이유")


class RecommendationDraft(BaseModel):
    summary: str
    recommendations: list[RankedReason]


def load_catalog() -> tuple[list[str], list[int], float, float]:
    documents = json.loads(DOCUMENTS_PATH.read_text(encoding="utf-8"))
    genres = sorted(
        {genre for item in documents for genre in item["metadata"]["genre_names"]}
    )
    months = sorted({item["metadata"]["release_month"] for item in documents})
    ratings = [item["metadata"]["vote_average"] for item in documents]
    return genres, months, min(ratings), max(ratings)


def build_filter(conditions: MovieSearchConditions) -> dict | None:
    clauses = []

    genre_clauses = [
        {"genre_names": {"$contains": genre}}
        for genre in conditions.genre_names
    ]
    if conditions.genre_match == "any" and len(genre_clauses) > 1:
        clauses.append({"$or": genre_clauses})
    else:
        clauses.extend(genre_clauses)

    if conditions.min_vote_average is not None:
        clauses.append(
            {"vote_average": {"$gte": conditions.min_vote_average}}
        )
    if conditions.release_month_from is not None:
        clauses.append(
            {"release_month": {"$gte": conditions.release_month_from}}
        )
    if conditions.release_month_to is not None:
        clauses.append(
            {"release_month": {"$lte": conditions.release_month_to}}
        )
    if conditions.release_month_after is not None:
        clauses.append(
            {"release_month": {"$gt": conditions.release_month_after}}
        )

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def extract_conditions(
    question: str,
    chat_model: ChatUpstage | None = None,
) -> MovieSearchConditions:
    load_dotenv()
    if not os.getenv("UPSTAGE_API_KEY"):
        raise SystemExit("UPSTAGE_API_KEY가 설정되지 않았습니다. .env 설정을 확인해 주세요.")

    genres, months, min_rating, max_rating = load_catalog()
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "질문을 검색 조건으로 구조화하라. 장르 이름은 제공된 목록에서만 고른다. "
                "취향이나 상황 표현은 semantic_query에 남기고, 장르·최소 평점·개봉 월은 "
                "각 조건 필드로 분리한다. 월 범위의 from/to는 양 끝을 포함한다. "
                "‘X월 이후’는 X월을 제외하므로 release_month_after에 X를 넣는다. "
                "‘X월부터’는 X월을 포함하므로 release_month_from에 X를 넣는다. "
                "조건에 없는 필드는 null 또는 빈 목록으로 둔다.\n"
                "사용 가능한 장르: {genres}\n"
                "현재 데이터에 있는 개봉 월: {months}\n"
                "현재 평점 관측 범위: {min_rating}~{max_rating}",
            ),
            ("human", "질문: {question}"),
        ]
    )
    model = chat_model or ChatUpstage(model="solar-mini-4-5")
    extractor = prompt | model.with_structured_output(MovieSearchConditions)
    return extractor.invoke(
        {
            "question": question,
            "genres": ", ".join(genres),
            "months": ", ".join(map(str, months)),
            "min_rating": min_rating,
            "max_rating": max_rating,
        }
    )


def recommend_movies(
    question: str,
    chat_model: ChatUpstage | None = None,
) -> dict:
    if chat_model is None:
        load_dotenv()
    model = chat_model or ChatUpstage(model="solar-mini-4-5")
    conditions = extract_conditions(question, chat_model=model)
    available_genres, _, _, _ = load_catalog()
    unknown_genres = [
        genre for genre in conditions.genre_names if genre not in available_genres
    ]
    if unknown_genres:
        return {
            "question": question,
            "conditions": conditions.model_dump(),
            "answer": f"현재 영화 데이터에 없는 장르입니다: {', '.join(unknown_genres)}",
            "recommendations": [],
        }
    if (
        conditions.release_month_from is not None
        and conditions.release_month_to is not None
        and conditions.release_month_from > conditions.release_month_to
    ):
        return {
            "question": question,
            "conditions": conditions.model_dump(),
            "answer": "개봉 월 범위의 시작이 끝보다 늦습니다. 월 조건을 확인해 주세요.",
            "recommendations": [],
        }

    semantic_query = conditions.semantic_query or "영화 추천"
    candidates = search_movies(
        question=semantic_query,
        where=build_filter(conditions),
        k=TOP_K,
    )
    if not candidates:
        return {
            "question": question,
            "conditions": conditions.model_dump(),
            "answer": "조건에 맞는 영화를 찾지 못했습니다.",
            "recommendations": [],
        }

    context = [
        {
            "candidate_rank": rank,
            "page_content": candidate["page_content"],
            "metadata": candidate["metadata"],
        }
        for rank, candidate in enumerate(candidates, start=1)
    ]
    answer_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "주어진 영화 후보만 사용해 한국어 추천 답을 작성하라. "
                "후보의 줄거리와 metadata에 근거해 추천 이유를 쓴다. "
                "후보에 없는 제목이나 사실은 만들지 말고, 후보 순위를 그대로 반환한다.",
            ),
            (
                "human",
                "사용자 질문: {question}\n"
                "검색 조건: {conditions}\n"
                "검색된 영화 후보(JSON): {context}",
            ),
        ]
    )
    answerer = answer_prompt | model.with_structured_output(RecommendationDraft)
    draft = answerer.invoke(
        {
            "question": question,
            "conditions": json.dumps(
                conditions.model_dump(), ensure_ascii=False
            ),
            "context": json.dumps(context, ensure_ascii=False),
        }
    )

    recommendations = []
    used_ranks = set()
    for item in draft.recommendations:
        if item.candidate_rank > len(candidates) or item.candidate_rank in used_ranks:
            continue
        used_ranks.add(item.candidate_rank)
        metadata = candidates[item.candidate_rank - 1]["metadata"]
        recommendations.append(
            {
                "title": metadata["title"],
                "release_date": metadata["release_date"],
                "genre_names": metadata["genre_names"],
                "vote_average": metadata["vote_average"],
                "reason": item.reason,
            }
        )

    return {
        "question": question,
        "conditions": conditions.model_dump(),
        "answer": draft.summary,
        "recommendations": recommendations,
    }


def main() -> None:
    question = input("영화 추천 질문을 입력하세요: ").strip()
    if not question:
        raise SystemExit("질문을 입력해 주세요.")
    result = recommend_movies(question)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
