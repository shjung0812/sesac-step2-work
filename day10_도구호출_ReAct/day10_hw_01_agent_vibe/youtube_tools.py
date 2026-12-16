"""YouTube에서 영상을 검색하고 영상 상세 정보를 조회하는 도구."""

import json
import os
from pathlib import Path

import requests
from dotenv import dotenv_values
from langchain_core.tools import tool
from pydantic import BaseModel, Field


HERE = Path(__file__).resolve().parent
YOUTUBE_API_URL = "https://youtube.googleapis.com/youtube/v3"


class SearchVideosInput(BaseModel):
    """YouTube 영상 검색에 필요한 검색어와 결과 수."""

    query: str = Field(description="검색할 영상 주제나 검색어")
    max_results: int = Field(
        default=5,
        ge=1,
        le=50,
        description="가져올 검색 결과 수. 1부터 50 사이, 기본값 5",
    )


class VideoDetailsInput(BaseModel):
    """YouTube 영상 상세 조회에 필요한 영상 ID."""

    video_id: str = Field(description="YouTube 영상 ID")


def _load_youtube_api_key() -> str | None:
    """과제 파일 위치를 기준으로 YOUTUBE_API_KEY를 읽습니다."""
    key = os.environ.get("YOUTUBE_API_KEY")
    for folder in (HERE.parents[2], HERE.parents[1], HERE.parent, HERE):
        env_path = folder / ".env"
        if env_path.exists():
            value = dotenv_values(env_path).get("YOUTUBE_API_KEY")
            if value:
                key = value
    return key


def _api_error_message(payload: object, status_code: int) -> str:
    """YouTube API 오류를 키나 요청 URL을 노출하지 않고 안내합니다."""
    error = payload.get("error", {}) if isinstance(payload, dict) else {}
    if not isinstance(error, dict):
        return f"YouTube API 요청에 실패했습니다 (HTTP {status_code})."
    error_items = error.get("errors", [])
    reasons = (
        {
            item.get("reason")
            for item in error_items
            if isinstance(item, dict)
        }
        if isinstance(error_items, list)
        else set()
    )
    if reasons.intersection(
        {"quotaExceeded", "dailyLimitExceeded", "rateLimitExceeded"}
    ):
        return "YouTube API 할당량을 초과했습니다. 할당량이 갱신된 뒤 다시 시도해 주세요."

    message = error.get("message")
    if message:
        return f"YouTube API 오류 ({status_code}): {message}"
    return f"YouTube API 요청에 실패했습니다 (HTTP {status_code})."


def _get_youtube_json(
    endpoint: str, params: dict[str, str | int]
) -> tuple[dict | None, str | None]:
    """YouTube Data API를 호출하고 JSON 데이터 또는 안내 문장을 반환합니다."""
    api_key = _load_youtube_api_key()
    if not api_key:
        return None, "YOUTUBE_API_KEY를 찾을 수 없습니다. 상위 폴더의 .env를 확인해 주세요."

    try:
        response = requests.get(
            f"{YOUTUBE_API_URL}/{endpoint}",
            params={**params, "key": api_key},
            timeout=15,
        )
    except requests.RequestException:
        return None, "YouTube API에 연결하지 못했습니다. 잠시 후 다시 시도해 주세요."

    try:
        response.raise_for_status()
    except requests.HTTPError:
        try:
            payload = response.json()
        except ValueError:
            return None, f"YouTube API 요청에 실패했습니다 (HTTP {response.status_code})."
        return None, _api_error_message(payload, response.status_code)

    try:
        payload = response.json()
    except ValueError:
        return None, "YouTube API 응답을 읽을 수 없습니다."
    if not isinstance(payload, dict):
        return None, "YouTube API 응답 형식이 올바르지 않습니다."
    return payload, None


@tool(args_schema=SearchVideosInput)
def search_videos(query: str, max_results: int = 5) -> str:
    """검색어에 맞는 YouTube 영상을 찾아 제목, 채널, ID, URL을 반환합니다."""
    query = query.strip()
    if not query:
        return "검색어를 입력해 주세요."

    payload, error = _get_youtube_json(
        "search",
        {
            "part": "snippet",
            "q": query,
            "type": "video",
            "maxResults": max_results,
        },
    )
    if error:
        return error

    results = []
    for item in payload.get("items", []):
        video_id = item.get("id", {}).get("videoId")
        snippet = item.get("snippet", {})
        if not video_id:
            continue
        results.append(
            {
                "title": snippet.get("title", ""),
                "channel": snippet.get("channelTitle", ""),
                "video_id": video_id,
                "url": f"https://www.youtube.com/watch?v={video_id}",
                "published_at": snippet.get("publishedAt", ""),
            }
        )

    if not results:
        return f"'{query}' 검색 결과가 없습니다. 다른 검색어로 시도해 주세요."
    return json.dumps({"results": results}, ensure_ascii=False)


@tool(args_schema=VideoDetailsInput)
def get_video_details(video_id: str) -> str:
    """YouTube 영상 ID로 제목, 채널, 조회수, 길이를 조회합니다."""
    video_id = video_id.strip()
    if not video_id:
        return "영상 ID를 입력해 주세요."

    payload, error = _get_youtube_json(
        "videos",
        {
            "part": "snippet,contentDetails,statistics",
            "id": video_id,
        },
    )
    if error:
        return error

    items = payload.get("items", [])
    if not items:
        return "영상 정보를 찾지 못했습니다. 영상 ID를 확인해 주세요."

    video = items[0]
    snippet = video.get("snippet", {})
    details = video.get("contentDetails", {})
    statistics = video.get("statistics", {})
    result = {
        "video_id": video.get("id", video_id),
        "title": snippet.get("title", ""),
        "channel": snippet.get("channelTitle", ""),
        "view_count": statistics.get("viewCount"),
        "like_count": statistics.get("likeCount"),
        "duration": details.get("duration"),
    }
    return json.dumps(result, ensure_ascii=False)
