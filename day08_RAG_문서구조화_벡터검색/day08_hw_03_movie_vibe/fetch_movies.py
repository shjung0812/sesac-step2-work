import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv


API_URL = "https://api.themoviedb.org/3/discover/movie"
OUTPUT_PATH = Path(__file__).resolve().parent / "outputs" / "movies_2026.json"
MIN_MOVIES = 30


def main() -> None:
    load_dotenv()
    token = os.getenv("TMDB_ACCESS_TOKEN")
    print(f"TMDB_ACCESS_TOKEN 설정됨: {bool(token)}")
    if not token:
        raise SystemExit("8일차 폴더의 .env에 TMDB_ACCESS_TOKEN을 설정해 주세요.")

    movies = []
    empty_overview_count = 0
    page = 1
    total_pages = 1

    while len(movies) < MIN_MOVIES and page <= total_pages:
        response = requests.get(
            API_URL,
            headers={
                "Authorization": f"Bearer {token}",
                "accept": "application/json",
            },
            params={
                "language": "ko-KR",
                "primary_release_date.gte": "2026-01-01",
                "primary_release_date.lte": "2026-12-31",
                "sort_by": "popularity.desc",
                "page": page,
            },
            timeout=30,
        )
        print(f"page {page} 응답 상태 코드: {response.status_code}")
        response.raise_for_status()

        payload = response.json()
        total_pages = payload.get("total_pages", 0)
        for movie in payload.get("results", []):
            release_date = movie.get("release_date", "")
            if not release_date.startswith("2026-"):
                continue

            if not movie.get("overview", "").strip():
                empty_overview_count += 1
                continue

            if not movie.get("title", "").strip():
                continue

            movies.append(movie)

        print(f"현재 줄거리가 있는 영화 수: {len(movies)}")
        page += 1

    if len(movies) < MIN_MOVIES:
        raise RuntimeError(f"줄거리가 있는 2026년 영화가 {MIN_MOVIES}편보다 적습니다.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(movies, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"저장한 영화 수: {len(movies)}")
    print(f"빈 줄거리로 제외한 영화 수: {empty_overview_count}")
    print(f"첫 영화: {movies[0]['title']} ({movies[0]['release_date']})")
    print(f"모든 개봉일이 2026년: {all(movie['release_date'].startswith('2026-') for movie in movies)}")
    print(f"저장 위치: {OUTPUT_PATH.relative_to(Path(__file__).resolve().parent)}")


if __name__ == "__main__":
    main()
