"""질문에서 영화 metadata 조건을 만들고, 조건 안에서 의미 검색합니다."""

import json
import runpy
import unicodedata
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from langchain_core.documents import Document
from langchain_upstage import ChatUpstage
from pydantic import BaseModel, Field


HERE = Path(__file__).resolve().parent
ENV_PATH = HERE.parent / ".env"
DOCUMENTS_SCRIPT = HERE / "01_make_documents.py"
VECTOR_SEARCH_SCRIPT = HERE / "02_vector_search.py"


class MetadataIntent(BaseModel):
    """질문에서 찾아낸 저장 가능한 영화 검색 조건."""

    directors: list[str] = Field(default_factory=list, description="질문에 나온 감독 이름")
    director_match: Literal["all", "any"] = "all"
    cast: list[str] = Field(default_factory=list, description="질문에 나온 출연자 이름")
    cast_match: Literal["all", "any"] = "all"
    genres: list[str] = Field(default_factory=list, description="허용된 장르 이름")
    genre_match: Literal["all", "any"] = "any"
    original_language: str | None = Field(
        default=None, description="데이터에 있는 원어 코드"
    )
    release_months: list[int] = Field(default_factory=list)
    release_date_start: date | None = None
    release_date_end: date | None = None
    vote_average_min: float | None = None
    vote_average_max: float | None = None


class NameResolution(BaseModel):
    """한글 이름을 저장된 이름 후보 하나로 정규화합니다."""

    canonical_name: str | None = Field(
        description="허용 후보 중 확실히 같은 사람인 이름. 확신할 수 없으면 null"
    )


@lru_cache(maxsize=1)
def _filter_model():
    """과제 폴더의 지정된 .env에서만 키를 읽어 질문 분석 모델을 만듭니다."""
    api_key = dotenv_values(ENV_PATH).get("UPSTAGE_API_KEY")
    if not api_key:
        raise ValueError(f"지정한 .env에 UPSTAGE_API_KEY가 없습니다: {ENV_PATH}")
    return ChatUpstage(
        model="solar-mini-4-5",
        api_key=api_key,
        base_url="https://api.upstage.ai/v1",
        temperature=0,
    )


@lru_cache(maxsize=1)
def _movie_documents() -> list[Document]:
    """원본 영화 Document를 읽어 이름 별칭과 필터 후보를 만듭니다."""
    namespace = runpy.run_path(str(DOCUMENTS_SCRIPT))
    return namespace["load_movie_documents"]()


@lru_cache(maxsize=1)
def _search_function():
    """PGVectorStore 검색 함수를 한 번 불러와 재사용합니다."""
    namespace = runpy.run_path(str(VECTOR_SEARCH_SCRIPT))
    return namespace["search_movies"]


def _normalize(value: str) -> str:
    """띄어쓰기와 영문 대소문자 차이를 줄여 저장 이름을 비교합니다."""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return "".join(normalized.split())


def _name_index(
    documents: list[Document], role: Literal["directors", "cast"]
) -> tuple[dict[str, set[int]], dict[str, str], list[str]]:
    """한글/원어 이름 별칭을 영화 ID와 연결합니다."""
    original_field = f"{role}_original"
    ids_by_alias: dict[str, set[int]] = {}
    canonical_by_alias: dict[str, str] = {}
    candidates: set[str] = set()
    for document in documents:
        movie_id = int(document.metadata["id"])
        names = document.metadata[role]
        originals = document.metadata[original_field]
        if len(names) != len(originals):
            raise ValueError(f"{document.metadata['title']}의 {role} 표기 수가 다릅니다.")
        for name, original in zip(names, originals, strict=True):
            for alias in {name, original}:
                normalized = _normalize(alias)
                ids_by_alias.setdefault(normalized, set()).add(movie_id)
                canonical_by_alias.setdefault(normalized, alias)
                candidates.add(alias)
    return ids_by_alias, canonical_by_alias, sorted(candidates)


def _resolve_name(
    mentioned_name: str,
    role: Literal["directors", "cast"],
    index: tuple[dict[str, set[int]], dict[str, str], list[str]],
) -> set[int] | None:
    """정확히 저장된 별칭을 찾고, 없으면 허용된 이름 후보에서만 정규화합니다."""
    ids_by_alias, canonical_by_alias, candidates = index
    normalized = _normalize(mentioned_name)
    if normalized in ids_by_alias:
        return set(ids_by_alias[normalized])

    if not candidates:
        return None
    role_label = "감독" if role == "directors" else "출연자"
    prompt = (
        f"영화 데이터의 {role_label} 이름 후보와 사용자가 질문에서 쓴 이름이 같은 사람인지 판단하세요. "
        "후보에서 한 명을 고를 수 있을 때만 후보 이름을 그대로 반환하고, "
        "확신할 수 없거나 후보에 없으면 canonical_name을 null로 반환하세요. "
        "후보에 없는 새 이름을 만들지 마세요.\n"
        f"질문의 이름: {mentioned_name}\n"
        f"저장된 이름 후보: {json.dumps(candidates, ensure_ascii=False)}"
    )
    resolved = _filter_model().with_structured_output(NameResolution).invoke(prompt)
    canonical = resolved.canonical_name
    if canonical is None:
        return None
    canonical_key = _normalize(canonical)
    if canonical_key not in canonical_by_alias:
        return None
    return set(ids_by_alias[canonical_key])


def _combine_id_groups(
    groups: list[list[set[int] | None]], modes: list[Literal["all", "any"]]
) -> set[int] | None:
    """각 조건의 후보 영화 ID를 결합합니다. 조건끼리는 AND, any 그룹 안은 OR입니다."""
    matched_groups: list[set[int]] = []
    for resolved_names, mode in zip(groups, modes, strict=True):
        if not resolved_names:
            continue
        if mode == "all":
            if any(not ids for ids in resolved_names):
                continue
            matches = set.intersection(*resolved_names)
        else:
            available = [ids for ids in resolved_names if ids]
            if not available:
                continue
            matches = set.union(*available)
        matched_groups.append(matches)
    if not matched_groups:
        return None
    return set.intersection(*matched_groups)


def _parse_intent(question: str, documents: list[Document]) -> MetadataIntent:
    genres = sorted({genre for document in documents for genre in document.metadata["genres"]})
    languages = sorted(
        {document.metadata["original_language"] for document in documents}
    )
    prompt = (
        "영화 질문에서 검색 필터 조건만 추출하세요. 질문에 없는 조건은 채우지 마세요. "
        "감독과 출연자는 각 필드에 이름 부분만 넣고, 장르는 허용 목록의 표기를 그대로 사용하세요. "
        "원어는 허용된 코드만 사용하세요. 개봉 월은 1~12 사이 월 번호로 반환하세요. "
        "계절은 이 2026년 데이터 기준으로 봄=3~5월, 여름=6~8월, 가을=9~11월, 겨울=1·2·12월로 해석하세요. "
        "정확한 날짜 범위가 질문에 있으면 ISO 날짜로 반환하세요. "
        "평점은 사용자가 숫자 기준을 명시했을 때만 최소/최대값을 반환하세요. "
        "같은 역할의 여러 이름/장르가 모두 필요하면 match를 all, 하나라도 맞으면 되면 any로 두세요. "
        "유사한 실제 영화 정보를 추측해 필터로 만들지 마세요.\n"
        f"허용 장르: {json.dumps(genres, ensure_ascii=False)}\n"
        f"허용 원어 코드: {json.dumps(languages, ensure_ascii=False)}\n"
        f"질문: {question}"
    )
    return _filter_model().with_structured_output(MetadataIntent).invoke(prompt)


def build_movie_filter(question: str) -> dict | None:
    """질문을 영화 metadata 필터로 바꿉니다. 조건이 없거나 결과가 없으면 None입니다."""
    documents = _movie_documents()
    intent = _parse_intent(question, documents)
    directors = _name_index(documents, "directors")
    cast = _name_index(documents, "cast")

    director_ids = [
        _resolve_name(name, "directors", directors) for name in intent.directors
    ]
    cast_ids = [_resolve_name(name, "cast", cast) for name in intent.cast]

    genres_by_id = {
        int(document.metadata["id"]): set(document.metadata["genres"])
        for document in documents
    }
    genre_names = sorted(
        {genre for document in documents for genre in document.metadata["genres"]}
    )
    genre_lookup = {_normalize(genre): genre for genre in genre_names}
    genre_ids = []
    for genre in intent.genres:
        canonical_genre = genre_lookup.get(_normalize(genre))
        genre_ids.append(
            {
                movie_id
                for movie_id, movie_genres in genres_by_id.items()
                if canonical_genre in movie_genres
            }
            if canonical_genre is not None
            else None
        )

    id_groups = [director_ids, cast_ids, genre_ids]
    id_modes = [intent.director_match, intent.cast_match, intent.genre_match]
    array_ids = _combine_id_groups(id_groups, id_modes)

    allowed_languages = {
        document.metadata["original_language"] for document in documents
    }
    language = (
        intent.original_language
        if intent.original_language in allowed_languages
        else None
    )
    if intent.vote_average_min is not None and not 0 <= intent.vote_average_min <= 10:
        return None
    if intent.vote_average_max is not None and not 0 <= intent.vote_average_max <= 10:
        return None
    if (
        intent.vote_average_min is not None
        and intent.vote_average_max is not None
        and intent.vote_average_min > intent.vote_average_max
    ):
        return None
    if (
        intent.release_date_start is not None
        and intent.release_date_end is not None
        and intent.release_date_start > intent.release_date_end
    ):
        return None

    valid_scalar_conditions = any(
        [
            language is not None,
            any(1 <= month <= 12 for month in intent.release_months),
            intent.release_date_start is not None,
            intent.release_date_end is not None,
            intent.vote_average_min is not None,
            intent.vote_average_max is not None,
        ]
    )
    if array_ids is None and not valid_scalar_conditions:
        return None

    movie_by_id = {int(document.metadata["id"]): document for document in documents}
    possible_ids = set(movie_by_id)
    if array_ids is not None:
        possible_ids &= array_ids
    if language is not None:
        possible_ids = {
            movie_id
            for movie_id in possible_ids
            if movie_by_id[movie_id].metadata["original_language"] == language
        }
    release_months = {
        month for month in intent.release_months if 1 <= month <= 12
    }
    for movie_id in tuple(possible_ids):
        metadata = movie_by_id[movie_id].metadata
        release_date = date.fromisoformat(metadata["release_date"])
        rating = float(metadata["vote_average"])
        if release_months and release_date.month not in release_months:
            possible_ids.discard(movie_id)
        elif intent.release_date_start and release_date < intent.release_date_start:
            possible_ids.discard(movie_id)
        elif intent.release_date_end and release_date > intent.release_date_end:
            possible_ids.discard(movie_id)
        elif intent.vote_average_min is not None and rating < intent.vote_average_min:
            possible_ids.discard(movie_id)
        elif intent.vote_average_max is not None and rating > intent.vote_average_max:
            possible_ids.discard(movie_id)

    # 프로젝트 요구에 따라 조건과 일치하는 영화가 없으면 필터를 걸지 않습니다.
    if not possible_ids:
        return None

    conditions = []
    if array_ids is not None:
        conditions.append({"movie_id": {"$in": sorted(array_ids)}})
    if language is not None:
        conditions.append({"original_language": language})
    month_filters = [
        {
            "release_date": {
                "$between": [
                    date(2026, month, 1),
                    date(
                        2026,
                        month,
                        28 if month == 2 else 30 if month in {4, 6, 9, 11} else 31,
                    ),
                ]
            }
        }
        for month in sorted(release_months)
    ]
    if len(month_filters) == 1:
        conditions.append(month_filters[0])
    elif month_filters:
        conditions.append({"$or": month_filters})
    if intent.release_date_start and intent.release_date_end:
        conditions.append(
            {
                "release_date": {
                    "$between": [intent.release_date_start, intent.release_date_end]
                }
            }
        )
    elif intent.release_date_start:
        conditions.append({"release_date": {"$gte": intent.release_date_start}})
    elif intent.release_date_end:
        conditions.append({"release_date": {"$lte": intent.release_date_end}})
    if intent.vote_average_min is not None:
        conditions.append({"vote_average": {"$gte": intent.vote_average_min}})
    if intent.vote_average_max is not None:
        conditions.append({"vote_average": {"$lte": intent.vote_average_max}})

    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def search_movies_with_metadata(
    question: str, k: int = 3
) -> tuple[dict | None, list[tuple[Document, float]]]:
    """질문에서 metadata 필터를 만들고 그 범위 안에서 의미 검색합니다."""
    movie_filter = build_movie_filter(question)
    results = _search_function()(question, k=k, filter=movie_filter)
    return movie_filter, results


def main() -> None:
    question = input("영화 질문을 입력하세요: ").strip()
    if not question:
        return
    movie_filter, results = search_movies_with_metadata(question, k=3)
    print("적용 필터:")
    print(json.dumps(movie_filter, ensure_ascii=False, indent=2, default=str))
    for rank, (document, score) in enumerate(results, start=1):
        print(f"{rank}. {document.metadata.get('title', '')} (relevance: {score:.3f})")
        print(document.page_content)


if __name__ == "__main__":
    main()
