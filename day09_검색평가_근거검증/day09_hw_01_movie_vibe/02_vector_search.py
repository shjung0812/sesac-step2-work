"""Bekko 임베딩과 Supabase PGVectorStore를 사용하는 영화 검색."""

import asyncio
import runpy
from datetime import date
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import asyncpg
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import Column, PGEngine, PGVectorStore
from dotenv import dotenv_values


HERE = Path(__file__).resolve().parent
ENV_PATH = HERE.parent / ".env"
TABLE_NAME = "movie_docs_2026"
VECTOR_SIZE = 384
DOCUMENTS_SCRIPT = HERE / "01_make_documents.py"

METADATA_COLUMN_TYPES = {
    "title": "TEXT",
    "release_date": "DATE",
    "genres": "TEXT[]",
    "original_language": "TEXT",
    "vote_average": "DOUBLE PRECISION",
    "vote_count": "INTEGER",
    "directors": "TEXT[]",
    "directors_original": "TEXT[]",
    "cast": "TEXT[]",
    "cast_original": "TEXT[]",
    "poster_path": "TEXT",
}
METADATA_COLUMNS = list(METADATA_COLUMN_TYPES)

_store = None


def _plain_database_url() -> str:
    """지정된 .env에서만 Supabase 연결 주소를 읽습니다."""
    url = dotenv_values(ENV_PATH).get("SUPABASE_DB_URL")
    if not url:
        raise ValueError(f"{ENV_PATH}에 SUPABASE_DB_URL이 없습니다.")
    url = url.split("?", maxsplit=1)[0]
    for prefix in ("postgresql+asyncpg://", "postgres://"):
        if url.startswith(prefix):
            url = "postgresql://" + url[len(prefix):]
    return url


def _database_engine() -> PGEngine:
    """지정된 .env의 주소로 Supabase PGEngine을 만듭니다."""
    url = _plain_database_url()
    async_url = "postgresql+asyncpg://" + url.removeprefix("postgresql://")
    return PGEngine.from_connection_string(async_url)


def _ask_database(sql: str, *values):
    """Supabase에서 단일 값 하나를 조회합니다."""
    async def query():
        connection = await asyncpg.connect(_plain_database_url())
        try:
            return await connection.fetchval(sql, *values)
        finally:
            await connection.close()

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, query()).result()


def make_embeddings() -> HuggingFaceEmbeddings:
    """로컬 캐시의 Bekko 모델로 문서와 질문 임베딩을 만듭니다."""
    return HuggingFaceEmbeddings(
        model="hotchpotch/bekko-embedding-v1-a25m",
        encode_kwargs={"normalize_embeddings": True},
    )


def load_movie_documents() -> list[Document]:
    """1단계 변환 함수를 호출해 영화 Document 목록을 읽습니다."""
    namespace = runpy.run_path(str(DOCUMENTS_SCRIPT))
    return namespace["load_movie_documents"]()


def movie_table_exists() -> bool:
    """Supabase에 영화 벡터 테이블이 있는지 확인합니다."""
    return _ask_database("SELECT to_regclass($1)", f"public.{TABLE_NAME}") is not None


def count_movie_rows() -> int:
    """영화 벡터 테이블의 행 수를 돌려줍니다."""
    if not movie_table_exists():
        return 0
    return _ask_database(f'SELECT count(*) FROM public."{TABLE_NAME}"')


def get_store() -> PGVectorStore:
    """영화 전용 테이블을 준비하고 PGVectorStore를 돌려줍니다."""
    global _store
    if _store is not None:
        return _store

    engine = _database_engine()
    if not movie_table_exists():
        engine.init_vectorstore_table(
            table_name=TABLE_NAME,
            vector_size=VECTOR_SIZE,
            id_column=Column("movie_id", "INTEGER", nullable=False),
            metadata_columns=[
                Column(name, data_type)
                for name, data_type in METADATA_COLUMN_TYPES.items()
            ],
            store_metadata=False,
        )

    _store = PGVectorStore.create_sync(
        engine=engine,
        embedding_service=make_embeddings(),
        table_name=TABLE_NAME,
        id_column="movie_id",
        metadata_columns=METADATA_COLUMNS,
        metadata_json_column=None,
    )
    return _store


def _document_for_store(document: Document) -> Document:
    """저장하기로 한 metadata 열만 Document에 남깁니다."""
    metadata = {
        name: document.metadata[name]
        for name in METADATA_COLUMNS
    }
    metadata["release_date"] = date.fromisoformat(metadata["release_date"])
    return Document(page_content=document.page_content, metadata=metadata)


def ingest_movie_documents() -> int:
    """영화 Document 87편을 고정 영화 ID로 적재하거나 갱신합니다."""
    documents = load_movie_documents()
    store = get_store()
    stored_documents = [_document_for_store(document) for document in documents]
    movie_ids = [document.metadata["id"] for document in documents]
    store.add_documents(stored_documents, ids=movie_ids)
    return len(stored_documents)


def search_movies(
    query: str, k: int = 3, filter: dict | None = None
) -> list[tuple[Document, float]]:
    """선택한 metadata 필터 안에서 질문과 가까운 영화 k편과 점수를 돌려줍니다."""
    return get_store().similarity_search_with_relevance_scores(
        query, k=k, filter=filter
    )


def main() -> None:
    loaded_count = ingest_movie_documents()
    print(f"이번에 적재한 영화 Document: {loaded_count}")
    print(f"Supabase 영화 행 수: {count_movie_rows()}")

    query = input("영화 질문을 입력하세요: ").strip()
    if not query:
        return

    for rank, (document, score) in enumerate(search_movies(query, k=3), start=1):
        print(f"{rank}. {document.metadata['title']} (relevance: {score:.3f})")
        print(document.page_content)


if __name__ == "__main__":
    main()
