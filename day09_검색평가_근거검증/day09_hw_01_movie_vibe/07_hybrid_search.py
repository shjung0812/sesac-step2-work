"""Kiwi 키워드 검색과 Bekko 의미 검색을 Supabase에서 결합합니다."""

import json
import runpy
from functools import lru_cache
from pathlib import Path

from kiwipiepy import Kiwi
from langchain_core.documents import Document
from langchain_postgres.v2.hybrid_search_config import (
    HybridSearchConfig,
    reciprocal_rank_fusion,
)


HERE = Path(__file__).resolve().parent
DOCUMENTS_SCRIPT = HERE / "01_make_documents.py"
VECTOR_SEARCH_SCRIPT = HERE / "02_vector_search.py"
FILTER_SCRIPT = HERE / "06_metadata_search.py"

_kiwi = None


@lru_cache(maxsize=1)
def _movie_documents() -> list[Document]:
    """키워드 문서 빈도를 계산할 영화 Document를 불러옵니다."""
    namespace = runpy.run_path(str(DOCUMENTS_SCRIPT))
    return namespace["load_movie_documents"]()


@lru_cache(maxsize=1)
def _vector_store():
    """2단계에서 만든 Supabase PGVectorStore를 재사용합니다."""
    namespace = runpy.run_path(str(VECTOR_SEARCH_SCRIPT))
    return namespace["get_store"]()


def _keyword_for(question: str) -> str:
    """질문에서 문서에 나오는 Kiwi 명사 중 가장 드문 하나를 고릅니다."""
    global _kiwi
    if _kiwi is None:
        _kiwi = Kiwi()

    nouns = [
        token.form
        for token in _kiwi.tokenize(question)
        if token.tag in ("NNG", "NNP")
    ]
    documents = _movie_documents()
    document_frequencies = {
        noun: sum(noun in document.page_content for document in documents)
        for noun in nouns
    }
    found_nouns = [
        noun for noun in nouns if document_frequencies.get(noun, 0) > 0
    ]
    if not found_nouns:
        return ""
    return min(found_nouns, key=lambda noun: document_frequencies[noun])


def search_movies_hybrid(
    question: str, k: int = 3, filter: dict | None = None
) -> list[Document]:
    """필터 안에서 Kiwi 키워드와 벡터 검색 순위를 RRF로 합쳐 상위 영화를 찾습니다."""
    store = _vector_store()
    keyword = _keyword_for(question)
    if not keyword:
        return store.similarity_search(question, k=k, filter=filter)

    hybrid_config = HybridSearchConfig(
        tsv_lang="pg_catalog.simple",
        fts_query=keyword,
        fusion_function=reciprocal_rank_fusion,
        primary_top_k=10,
        secondary_top_k=10,
    )
    return store.similarity_search(
        question,
        k=k,
        filter=filter,
        hybrid_search_config=hybrid_config,
    )


def main() -> None:
    question = input("영화 질문을 입력하세요: ").strip()
    if not question:
        return

    filter_function = runpy.run_path(str(FILTER_SCRIPT))["build_movie_filter"]
    movie_filter = filter_function(question)
    documents = search_movies_hybrid(question, k=3, filter=movie_filter)

    print("적용 필터:")
    print(json.dumps(movie_filter, ensure_ascii=False, indent=2, default=str))
    for rank, document in enumerate(documents, start=1):
        print(f"{rank}. {document.metadata.get('title', '')}")
        print(document.page_content)


if __name__ == "__main__":
    main()
