import json
from pathlib import Path

from langchain_core.documents import Document


BASE_DIR = Path(__file__).resolve().parent
MOVIES_PATH = BASE_DIR / "outputs" / "movies_2026.json"
GENRES_PATH = BASE_DIR / "outputs" / "tmdb_genres_ko.json"
OUTPUT_PATH = BASE_DIR / "outputs" / "movie_documents.json"


def create_documents() -> list[Document]:
    movies = json.loads(MOVIES_PATH.read_text(encoding="utf-8"))
    genres = json.loads(GENRES_PATH.read_text(encoding="utf-8"))
    genre_names_by_id = {genre["id"]: genre["name"] for genre in genres}

    documents = []
    for movie in movies:
        genre_names = [genre_names_by_id[genre_id] for genre_id in movie["genre_ids"]]
        page_content = (
            f"제목: {movie['title']}\n"
            f"장르: {', '.join(genre_names)}\n"
            f"줄거리: {movie['overview'].strip()}"
        )
        release_date = movie["release_date"]
        metadata = {
            "title": movie["title"],
            "genre_names": genre_names,
            "release_date": release_date,
            "release_month": int(release_date[5:7]),
            "vote_average": float(movie["vote_average"]),
        }
        documents.append(Document(page_content=page_content, metadata=metadata))

    return documents


def main() -> None:
    documents = create_documents()
    serialized_documents = [
        {"page_content": document.page_content, "metadata": document.metadata}
        for document in documents
    ]
    OUTPUT_PATH.write_text(
        json.dumps(serialized_documents, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    first_document = documents[0]
    print(f"Document 수: {len(documents)}")
    print("첫 Document page_content:")
    print(first_document.page_content)
    print("첫 Document metadata:")
    print(json.dumps(first_document.metadata, ensure_ascii=False, indent=2))
    print(f"저장 위치: {OUTPUT_PATH.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
