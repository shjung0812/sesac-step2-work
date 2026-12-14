import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv


API_URL = "https://api.themoviedb.org/3/genre/movie/list"
OUTPUT_PATH = Path(__file__).resolve().parent / "outputs" / "tmdb_genres_ko.json"


def main() -> None:
    load_dotenv()
    token = os.getenv("TMDB_ACCESS_TOKEN")
    print(f"TMDB_ACCESS_TOKEN 설정됨: {bool(token)}")
    if not token:
        raise SystemExit("8일차 폴더의 .env에 TMDB_ACCESS_TOKEN을 설정해 주세요.")

    response = requests.get(
        API_URL,
        headers={
            "Authorization": f"Bearer {token}",
            "accept": "application/json",
        },
        params={"language": "ko-KR"},
        timeout=30,
    )
    print(f"TMDB 응답 상태 코드: {response.status_code}")
    response.raise_for_status()

    genres = response.json().get("genres")
    if not isinstance(genres, list):
        raise RuntimeError("TMDB 응답에 장르 목록이 없습니다.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(genres, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("한국어 장르 이름:")
    for genre in genres:
        print(f"- {genre['name']}")
    print(f"저장 위치: {OUTPUT_PATH.relative_to(Path(__file__).resolve().parent)}")


if __name__ == "__main__":
    main()
