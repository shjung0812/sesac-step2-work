import json
import re
from pathlib import Path

from langchain_core.documents import Document


DATA_PATH = Path(__file__).resolve().parent / "data" / "movies_2026.jsonl"
ENGLISH_NAME_PATTERN = re.compile(r"[A-Za-z][A-Za-z .,'’-]*")


def _paired_names(korean_names: list[str], original_names: list[str]) -> str:
    return ", ".join(
        f"{korean} ({original})" if korean != original else korean
        for korean, original in zip(korean_names, original_names, strict=True)
    )


def movie_to_document(movie: dict) -> Document:
    directors = _paired_names(movie["directors"], movie["directors_original"])
    cast = _paired_names(movie["cast"], movie["cast_original"])
    genres = ", ".join(movie["genres"])

    page_content = "\n".join(
        [
            f"제목: {movie['title']}",
            f"원제: {movie['original_title']}",
            f"장르: {genres}",
            f"감독: {directors}",
            f"출연: {cast}",
            f"줄거리: {movie['overview']}",
        ]
    )

    metadata = {
        "id": movie["id"],
        "title": movie["title"],
        "original_title": movie["original_title"],
        "release_date": movie["release_date"],
        "genres": movie["genres"],
        "runtime": movie["runtime"],
        "vote_average": movie["vote_average"],
        "vote_count": movie["vote_count"],
        "original_language": movie["original_language"],
        "directors": movie["directors"],
        "directors_original": movie["directors_original"],
        "cast": movie["cast"],
        "cast_original": movie["cast_original"],
        "poster_path": movie["poster_path"],
    }
    return Document(page_content=page_content, metadata=metadata)


def load_movie_documents() -> list[Document]:
    with DATA_PATH.open(encoding="utf-8") as file:
        return [movie_to_document(json.loads(line)) for line in file if line.strip()]


def main() -> None:
    documents = load_movie_documents()
    print(f"Document 수: {len(documents)}")

    english_name_document = next(
        document
        for document in documents
        if any(
            ENGLISH_NAME_PATTERN.fullmatch(name)
            for name in document.metadata["directors"] + document.metadata["cast"]
        )
    )
    print("영어 이름이 포함된 영화의 Document:")
    print(english_name_document)


if __name__ == "__main__":
    main()
