import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_upstage import UpstageEmbeddings


BASE_DIR = Path(__file__).resolve().parent
CHROMA_PATH = BASE_DIR / "outputs" / "chroma_db"
OUTPUT_PATH = BASE_DIR / "outputs" / "search_mission_results.json"
COLLECTION_NAME = "movies_2026"
TOP_K = 5

_VECTOR_STORE: Chroma | None = None


def get_vector_store() -> Chroma:
    global _VECTOR_STORE
    if _VECTOR_STORE is None:
        load_dotenv()
        if not os.getenv("UPSTAGE_API_KEY"):
            raise SystemExit("UPSTAGE_API_KEY가 설정되지 않았습니다. .env 설정을 확인해 주세요.")

        _VECTOR_STORE = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=UpstageEmbeddings(model="solar-embedding-2"),
            persist_directory=str(CHROMA_PATH),
        )
    return _VECTOR_STORE


def search_movies(
    question: str,
    where: dict | None = None,
    k: int = TOP_K,
) -> list[dict]:
    matches = get_vector_store().similarity_search_with_score(
        query=question,
        k=k,
        filter=where,
    )
    return [
        {
            "page_content": document.page_content,
            "metadata": document.metadata,
            "cosine_distance": float(distance),
        }
        for document, distance in matches
    ]


def run_missions() -> dict:
    missions = [
        {
            "name": "A",
            "description": "뜻으로만 찾기",
            "question": "혼자 스릴을 느낄 수 있는 영화",
            "filter": None,
        },
        {
            "name": "B",
            "description": "조건 하나 적용하기",
            "question": "혼자 스릴을 느낄 수 있는 영화",
            "filter": {"genre_names": {"$contains": "스릴러"}},
        },
        {
            "name": "C",
            "description": "$and와 $or로 여러 조건 묶기",
            "question": "가볍게 볼 영화 추천해줘",
            "filter": {
                "$and": [
                    {"release_month": {"$in": [10, 11, 12]}},
                    {"vote_average": {"$gte": 7.0}},
                    {
                        "$or": [
                            {"genre_names": {"$contains": "코미디"}},
                            {"genre_names": {"$contains": "로맨스"}},
                        ]
                    },
                ]
            },
        },
    ]

    for mission in missions:
        mission["results"] = search_movies(
            question=mission["question"],
            where=mission["filter"],
            k=TOP_K,
        )

    return {"top_k": TOP_K, "distance_metric": "cosine", "missions": missions}


def main() -> None:
    results = run_missions()
    OUTPUT_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    for mission in results["missions"]:
        titles = [result["metadata"]["title"] for result in mission["results"]]
        print(
            f"미션 {mission['name']}: {len(titles)}편 / "
            f"{', '.join(titles) if titles else '조건에 맞는 결과 없음'}"
        )
    print(f"저장 위치: {OUTPUT_PATH.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
