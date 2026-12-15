"""영화 Document를 근거로 골든셋 후보를 생성합니다."""

import json
import argparse
import random
import re
import runpy
from collections import defaultdict
from pathlib import Path
from typing import Any

from deepeval.models import DeepEvalBaseLLM
from deepeval.synthesizer import Evolution, Synthesizer
from deepeval.synthesizer.config import EvolutionConfig, StylingConfig
from dotenv import dotenv_values
from langchain_upstage import ChatUpstage
from pydantic import BaseModel


HERE = Path(__file__).resolve().parent
ENV_PATH = HERE.parent / ".env"
DOCUMENT_SCRIPT = HERE / "01_make_documents.py"
OUTPUT_PATH = HERE / "outputs" / "movie_goldens_candidates.jsonl"
PILOT_OUTPUT_PATH = HERE / "outputs" / "movie_goldens_pilot.jsonl"

QUESTION_TYPES = ["줄거리", "장르", "감독", "출연진", "영화 정보"]
CANDIDATES_PER_TYPE = 8
REFUSAL_ANSWER = "제공된 영화 문서만으로는 답변할 수 없습니다."
LATIN_NAME_PATTERN = re.compile(r"[A-Za-z]")


class UpstageDeepEvalModel(DeepEvalBaseLLM):
    """DeepEval Synthesizer에서 사용할 Solar Mini 모델 어댑터."""

    def __init__(self) -> None:
        api_key = dotenv_values(ENV_PATH).get("UPSTAGE_API_KEY")
        if not api_key:
            raise ValueError(f"{ENV_PATH}에 UPSTAGE_API_KEY가 없습니다.")
        self.model = ChatUpstage(
            model="solar-mini-4-5",
            api_key=api_key,
            base_url="https://api.upstage.ai/v1",
        )

    def load_model(self) -> ChatUpstage:
        return self.model

    def generate(
        self, prompt: str, schema: type[BaseModel] | None = None
    ) -> str | BaseModel:
        model = self.load_model()
        if schema is None:
            return model.invoke(prompt).content
        return model.with_structured_output(schema).invoke(prompt)

    async def a_generate(
        self, prompt: str, schema: type[BaseModel] | None = None
    ) -> str | BaseModel:
        model = self.load_model()
        if schema is None:
            response = await model.ainvoke(prompt)
            return response.content
        return await model.with_structured_output(schema).ainvoke(prompt)

    def get_model_name(self) -> str:
        return "Upstage solar-mini-4-5"


def load_movies() -> list[dict[str, Any]]:
    document_module = runpy.run_path(str(DOCUMENT_SCRIPT))
    data_path: Path = document_module["DATA_PATH"]
    with data_path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def build_context(movie: dict[str, Any], question_type: str) -> str:
    title = movie["title"]
    if question_type == "줄거리":
        return f"제목: {title}\n줄거리: {movie['overview']}"
    if question_type == "장르":
        return f"제목: {title}\n장르: {', '.join(movie['genres'])}"
    if question_type == "감독":
        names = ", ".join(
            f"{korean} ({original})" if korean != original else korean
            for korean, original in zip(
                movie["directors"], movie["directors_original"], strict=True
            )
        )
        return f"제목: {title}\n감독: {names}"
    if question_type == "출연진":
        names = ", ".join(
            f"{korean} ({original})" if korean != original else korean
            for korean, original in zip(
                movie["cast"], movie["cast_original"], strict=True
            )
        )
        return f"제목: {title}\n출연: {names}"
    if question_type == "영화 정보":
        return "\n".join(
            [
                f"제목: {title}",
                f"개봉일: {movie['release_date']}",
                f"상영 시간: {movie['runtime']}분",
                f"평점: {movie['vote_average']}",
                f"투표 수: {movie['vote_count']}",
                f"원어 코드: {movie['original_language']}",
            ]
        )
    raise ValueError(f"알 수 없는 질문 유형: {question_type}")


def styling_for(question_type: str) -> StylingConfig:
    return StylingConfig(
        input_format=(
            "질문은 반드시 자연스러운 한국어로만 쓴다. 문맥에 한글 제목이 있으면 그 제목을 쓴다. "
            f"문맥에 근거해 답할 수 있는 '{question_type}' 유형의 질문 하나만 만든다. "
            "짧은 직접 질문으로 쓰고, 질문 안에 정답을 나열하거나 알려 주지 않는다. "
            "가정, 추측, 의견, 영어 문장, 예/아니요로 답하는 질문을 만들지 않는다."
        ),
        expected_output_format=(
            "반드시 한국어로 답한다. 문맥에서 직접 확인되는 사실만 담은 간결한 정답을 쓴다. "
            "질문에 필요한 답을 분명히 말하고, 문맥에 없는 정보를 추측하거나 덧붙이지 않는다."
        ),
        task="영화 정보 질문에 영화 문서만 근거로 답하는 RAG 시스템 평가",
        scenario="한국어 사용자가 2026년 개봉 영화에 관해 묻는 상황",
    )


def movie_identity(movie: dict[str, Any]) -> str:
    return f"{movie['id']}::{movie['title']}"


def has_english_only_name(movie: dict[str, Any], field: str) -> bool:
    original_field = f"{field}_original"
    return any(
        korean == original and LATIN_NAME_PATTERN.search(original)
        for korean, original in zip(
            movie[field], movie[original_field], strict=True
        )
    )


def select_movies_by_type(
    movies: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """다섯 유형에 영화 8편씩, 중복 없이 배정합니다."""
    if len(movies) < CANDIDATES_PER_TYPE * len(QUESTION_TYPES):
        raise ValueError("유형별 영화 8편을 고르려면 영화가 40편 이상 필요합니다.")

    remaining = movies.copy()
    random.Random(42).shuffle(remaining)
    assigned = {question_type: [] for question_type in QUESTION_TYPES}

    for question_type, field in (("감독", "directors"), ("출연진", "cast")):
        selected = next(
            (
                movie
                for movie in remaining
                if has_english_only_name(movie, field)
            ),
            None,
        )
        if selected is None:
            raise ValueError(f"영어로만 저장된 {question_type} 이름이 있는 영화가 없습니다.")
        assigned[question_type].append(selected)
        remaining.remove(selected)

    for question_type in QUESTION_TYPES:
        while len(assigned[question_type]) < CANDIDATES_PER_TYPE:
            assigned[question_type].append(remaining.pop())

    return assigned


def generate_answerable_candidates(
    assigned_movies: dict[str, list[dict[str, Any]]],
    corpus_movies: list[dict[str, Any]],
    model: UpstageDeepEvalModel,
    output_path: Path,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for question_type in QUESTION_TYPES:
        selected_movies = assigned_movies[question_type]
        contexts = [[build_context(movie, question_type)] for movie in selected_movies]
        sources = [movie_identity(movie) for movie in selected_movies]
        source_by_label = {
            movie_identity(movie): movie for movie in selected_movies
        }
        source_by_context = {
            tuple(context): movie for context, movie in zip(contexts, selected_movies, strict=True)
        }

        synthesizer = Synthesizer(
            model=model,
            styling_config=styling_for(question_type),
            evolution_config=EvolutionConfig(
                evolutions={
                    Evolution.CONCRETIZING: 0.5,
                    Evolution.CONSTRAINED: 0.5,
                },
                num_evolutions=1,
            ),
            max_concurrent=1,
        )
        goldens = synthesizer.generate_goldens_from_contexts(
            contexts=contexts,
            include_expected_output=True,
            max_goldens_per_context=1,
            source_files=sources,
        )

        for golden in goldens:
            source_label = getattr(golden, "source_file", None)
            movie = source_by_label.get(source_label)
            if movie is None:
                movie = source_by_context.get(tuple(golden.context or []))
            if movie is None:
                raise ValueError(
                    "생성된 골든의 출처 영화를 찾지 못했습니다. "
                    "source_files와 context 연결을 확인하세요."
                )
            candidates.append(
                {
                    "input": golden.input,
                    "expected_output": golden.expected_output,
                    "context": golden.context,
                    "additional_metadata": {
                        "question_type": question_type,
                        "answerable": True,
                        "movie_id": movie["id"],
                        "movie_title": movie["title"],
                    },
                }
            )
        save_candidates(candidates + make_unanswerable_candidates(corpus_movies), output_path)
    return candidates


def make_unanswerable_candidates(
    movies: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not movies:
        return []
    return [
        {
            "input": "인셉션의 감독은 누구인가요?",
            "expected_output": REFUSAL_ANSWER,
            "context": [],
            "additional_metadata": {
                "question_type": "문서 밖",
                "answerable": False,
                "case_kind": "데이터에 없는 영화",
            },
        },
        {
            "input": f"{movies[0]['title']}의 제작비는 얼마인가요?",
            "expected_output": REFUSAL_ANSWER,
            "context": [],
            "additional_metadata": {
                "question_type": "문서 밖",
                "answerable": False,
                "case_kind": "영화는 있지만 데이터에 없는 정보",
                "movie_title_in_question": movies[0]["title"],
            },
        },
    ]


def save_candidates(candidates: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for candidate in candidates:
            file.write(json.dumps(candidate, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="유형별 영화 1편씩만 먼저 생성해 형식과 시간을 확인합니다.",
    )
    args = parser.parse_args()

    movies = load_movies()
    if len(movies) != 87:
        raise ValueError(f"영화 87편을 예상했지만 {len(movies)}편을 읽었습니다.")
    output_path = PILOT_OUTPUT_PATH if args.pilot else OUTPUT_PATH
    if args.pilot:
        assigned_movies = {
            question_type: [movies[index]]
            for index, question_type in enumerate(QUESTION_TYPES)
        }
        selected_movies = movies[:5]
    else:
        assigned_movies = select_movies_by_type(movies)
        selected_movies = [
            movie
            for question_type in QUESTION_TYPES
            for movie in assigned_movies[question_type]
        ]

    model = UpstageDeepEvalModel()
    unanswerable_candidates = make_unanswerable_candidates(movies)
    save_candidates(unanswerable_candidates, output_path)
    answerable_candidates = generate_answerable_candidates(
        assigned_movies, movies, model, output_path
    )
    candidates = answerable_candidates + unanswerable_candidates
    save_candidates(candidates, output_path)

    answerable_counts: dict[str, int] = defaultdict(int)
    covered_movie_ids = set()
    for candidate in answerable_candidates:
        metadata = candidate["additional_metadata"]
        answerable_counts[metadata["question_type"]] += 1
        covered_movie_ids.add(metadata["movie_id"])

    if not args.pilot:
        missing_types = {
            question_type: CANDIDATES_PER_TYPE - answerable_counts[question_type]
            for question_type in QUESTION_TYPES
            if answerable_counts[question_type] != CANDIDATES_PER_TYPE
        }
        if missing_types or len(covered_movie_ids) != 40:
            raise ValueError(
                f"유형별 후보가 부족하거나 근거 영화가 중복됩니다: {missing_types}; "
                f"서로 다른 근거 영화 {len(covered_movie_ids)}/40. "
                f"현재 후보는 {output_path}에 저장했습니다."
            )

    print(f"골든 후보 생성에 쓴 영화 수: {len(selected_movies)}")
    print(f"답할 수 있는 질문 후보: {len(answerable_candidates)}")
    print(f"유형별 답할 수 있는 질문 후보: {dict(answerable_counts)}")
    print(f"후보가 하나 이상 생성된 근거 영화 수: {len(covered_movie_ids)}")
    print(f"문서 밖 질문 후보: {len(unanswerable_candidates)}")
    print(f"전체 후보: {len(candidates)}")
    print(f"파일: {output_path}")


if __name__ == "__main__":
    main()
