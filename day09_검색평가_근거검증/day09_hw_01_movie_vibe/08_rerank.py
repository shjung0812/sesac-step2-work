"""의미 검색 후보 영화를 CrossEncoder 점수로 다시 정렬합니다."""

import runpy
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


HERE = Path(__file__).resolve().parent
VECTOR_SEARCH_SCRIPT = HERE / "02_vector_search.py"
RERANK_MODEL = "dragonkue/bge-reranker-v2-m3-ko"
CANDIDATE_K = 10


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    """한국어 리랭커 모델을 처음 호출할 때 한 번 불러와 재사용합니다."""
    return CrossEncoder(RERANK_MODEL, max_length=512)


@lru_cache(maxsize=1)
def _search_movies():
    """2단계의 의미 검색 함수와 PGVectorStore를 재사용합니다."""
    namespace = runpy.run_path(str(VECTOR_SEARCH_SCRIPT))
    return namespace["search_movies"]


def rerank_documents(
    question: str, documents: list[Document], top_k: int = 3
) -> list[tuple[Document, float]]:
    """질문과 후보 문서 쌍의 관련도 점수를 매겨 상위 문서와 점수를 돌려줍니다."""
    if not documents:
        return []

    pairs = [(question, document.page_content) for document in documents]
    scores = get_reranker().predict(pairs)
    ranked = sorted(
        zip(documents, scores, strict=True),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    return [(document, float(score)) for document, score in ranked[:top_k]]


def search_and_rerank_movies(
    question: str, top_k: int = 3, candidate_k: int = CANDIDATE_K
) -> tuple[list[tuple[Document, float]], list[tuple[Document, float]]]:
    """의미 검색 후보와 리랭킹 뒤 상위 결과를 함께 돌려줍니다."""
    candidates = _search_movies()(question, k=candidate_k)
    candidate_documents = [document for document, _ in candidates]
    reranked = rerank_documents(question, candidate_documents, top_k=top_k)
    return candidates, reranked


def main() -> None:
    question = input("영화 질문을 입력하세요: ").strip()
    if not question:
        return

    candidates, reranked = search_and_rerank_movies(question)
    print(f"의미 검색 후보 {len(candidates)}편:")
    for rank, (document, _) in enumerate(candidates, start=1):
        print(f"{rank}. {document.metadata.get('title', '')}")

    print("리랭킹 상위 결과:")
    for rank, (document, score) in enumerate(reranked, start=1):
        print(f"{rank}. {document.metadata.get('title', '')} (score: {score:.4f})")


if __name__ == "__main__":
    main()
