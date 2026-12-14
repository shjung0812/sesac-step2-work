import hashlib
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_upstage import UpstageEmbeddings


BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_PATH = BASE_DIR / "outputs" / "movie_documents.json"
CHROMA_PATH = BASE_DIR / "outputs" / "chroma_db"
COLLECTION_NAME = "movies_2026"
COLLECTION_METADATA = {"hnsw:space": "cosine"}


def load_documents() -> list[Document]:
    serialized_documents = json.loads(DOCUMENTS_PATH.read_text(encoding="utf-8"))
    return [
        Document(page_content=item["page_content"], metadata=item["metadata"])
        for item in serialized_documents
    ]


def create_document_ids(documents: list[Document]) -> list[str]:
    ids = []
    for document in documents:
        identity = f"{document.metadata['title']}\0{document.metadata['release_date']}"
        ids.append(hashlib.sha256(identity.encode("utf-8")).hexdigest())

    if len(ids) != len(set(ids)):
        raise ValueError("제목과 개봉일이 같은 Document가 있어 ID를 만들 수 없습니다.")
    return ids


def main() -> None:
    load_dotenv()
    if not os.getenv("UPSTAGE_API_KEY"):
        raise SystemExit("UPSTAGE_API_KEY가 설정되지 않았습니다. .env 설정을 확인해 주세요.")

    documents = load_documents()
    ids = create_document_ids(documents)
    embeddings = UpstageEmbeddings(model="solar-embedding-2")
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_PATH),
        collection_metadata=COLLECTION_METADATA,
    )

    vector_store.add_documents(documents=documents, ids=ids)
    stored = vector_store.get()

    print(f"임베딩 모델: solar-embedding-2")
    print(f"거리 기준: cosine")
    print(f"적재 요청 문서 수: {len(documents)}")
    print(f"컬렉션 문서 수: {len(stored['ids'])}")
    print(f"저장 위치: {CHROMA_PATH.relative_to(BASE_DIR)}")
    print(f"ID 중복 검사: 통과 ({len(ids)}개 고유 ID)")
    print(f"metadata 값 종류: { {key: type(value).__name__ for key, value in documents[0].metadata.items()} }")
    print("첫 Document metadata:")
    print(json.dumps(documents[0].metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
