"""Embed the saved chunks and load them into a persistent Chroma collection."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from langchain_chroma import Chroma
from langchain_core.documents import Document

from create_embeddings import create_embeddings


BASE_DIR = Path(__file__).resolve().parent
CHUNKS_PATH = BASE_DIR / "outputs" / "embedding_chunks.json"
CHROMA_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "youth_welfare_2026"


def load_chunks() -> int:
    """Embed the saved chunks, upsert them, and return the collection size."""
    rows = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    documents = [
        Document(page_content=row["page_content"], metadata=row["metadata"])
        for row in rows
    ]
    ids = [
        str(
            uuid5(
                NAMESPACE_URL,
                json.dumps(
                    {
                        "source": "youth_welfare_2026.pdf",
                        "pdf_page": doc.metadata["pdf_page"],
                        "source_element_ids": doc.metadata["source_element_ids"],
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            )
        )
        for doc in documents
    ]

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=create_embeddings(),
        persist_directory=str(CHROMA_PATH),
        collection_metadata={"hnsw:space": "cosine"},
    )
    vector_store.add_documents(documents=documents, ids=ids)
    return len(vector_store.get()["ids"])


def main() -> None:
    stored_count = load_chunks()
    print(f"만든 청크 수: {len(json.loads(CHUNKS_PATH.read_text(encoding='utf-8')))}")
    print(f"Chroma 저장 개수: {stored_count}")
    print(f"저장 위치: {CHROMA_PATH.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
