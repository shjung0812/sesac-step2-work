"""Search the saved youth welfare chunks with optional section filtering."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document

from create_embeddings import create_embeddings


BASE_DIR = Path(__file__).resolve().parent
CHROMA_PATH = BASE_DIR / "chroma_db"
OUTPUT_PATH = BASE_DIR / "outputs" / "search_results.json"
COLLECTION_NAME = "youth_welfare_2026"
TOP_K = 3


@lru_cache(maxsize=1)
def load_vector_store() -> Chroma:
    """Open the existing persistent Chroma collection once per run."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=create_embeddings(),
        persist_directory=str(CHROMA_PATH),
    )


def search_chunks(
    query: str,
    section: str | None = None,
    k: int = TOP_K,
) -> list[tuple[Document, float]]:
    """Return the k closest chunks, optionally matching a section label."""
    search_options: dict[str, Any] = {}
    if section is not None:
        search_options["filter"] = {"section": {"$contains": section}}
    return load_vector_store().similarity_search_with_score(
        query,
        k=k,
        **search_options,
    )


EVALUATION_QUESTIONS = [
    {
        "number": 1,
        "question": "국민취업지원제도 Ⅰ유형에서 부양가족이 없는 참여자가 받는 구직촉진수당은 한 달에 얼마입니까?",
        "section_filter": "고용지원",
    },
    {
        "number": 2,
        "question": "국민내일배움카드로 훈련을 받을 때 근로장려금 수급자는 훈련비를 최대 몇 퍼센트까지 지원받습니까?",
        "section_filter": "고용지원",
    },
    {
        "number": 3,
        "question": "창업기숙사 서울센터의 정원은 몇 명입니까?",
        "section_filter": "주거지원",
    },
    {
        "number": 4,
        "question": "해외일경험지원사업(WELL)으로 호주에 가면 국가별 지원금은 얼마입니까?",
        "section_filter": "고용지원",
    },
    {
        "number": 5,
        "question": "청년월세 지원으로 받을 수 있는 임대료 지원 한도는 모두 얼마입니까?",
        "section_filter": "주거지원",
    },
]


def serialize_results(
    question: str,
    section_filter: str | None,
    results: list[tuple[Document, float]],
) -> dict[str, Any]:
    """Convert search hits into JSON-safe data while keeping their metadata."""
    return {
        "question": question,
        "section_filter": section_filter,
        "k": TOP_K,
        "results": [
            {
                "rank": rank,
                "distance": distance,
                "page_content": doc.page_content,
                "metadata": doc.metadata,
            }
            for rank, (doc, distance) in enumerate(results, start=1)
        ],
    }


def run_evaluation() -> list[dict[str, Any]]:
    """Search all evaluation questions once unfiltered and once filtered."""
    records = []
    for item in EVALUATION_QUESTIONS:
        question = item["question"]
        section = item["section_filter"]

        for selected_section in (None, section):
            results = search_chunks(
                question,
                section=selected_section,
                k=TOP_K,
            )
            if selected_section is not None:
                for doc, _ in results:
                    if selected_section not in doc.metadata["section"]:
                        raise ValueError(
                            f"필터 결과에 선택한 section이 없습니다: {selected_section}"
                        )
            record = serialize_results(question, selected_section, results)
            record["question_number"] = item["number"]
            records.append(record)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return records


def main() -> None:
    records = run_evaluation()
    filtered_count = sum(record["section_filter"] is not None for record in records)
    filtered_results = [
        result
        for record in records
        if record["section_filter"] is not None
        for result in record["results"]
    ]
    print(f"검색 묶음 수: {len(records)} (무필터 5, 절 필터 {filtered_count})")
    print(f"검색 결과 수: {sum(len(record['results']) for record in records)}")
    print(f"절 필터 결과 검증: {len(filtered_results)}개 모두 선택한 절 포함")
    print(f"저장 위치: {OUTPUT_PATH.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
