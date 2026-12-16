"""특일 정보와 목표일까지 남은 날을 조회하는 LangChain 도구."""

import json
import os
from datetime import date, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import unquote
from zoneinfo import ZoneInfo

import requests
from dotenv import dotenv_values
from langchain_core.tools import tool
from pydantic import BaseModel, Field


HERE = Path(__file__).resolve().parent
DATA_API_URL = (
    "https://apis.data.go.kr/B090041/openapi/service/SpcdeInfoService"
)
SEOUL = ZoneInfo("Asia/Seoul")


class SpecialDaysInput(BaseModel):
    """특일 정보 조회에 필요한 연월과 조회 종류."""

    year: int = Field(description="조회할 연도. 예: 2026")
    month: int = Field(description="조회할 월. 1부터 12 사이의 숫자")
    kind: Literal["holiday", "anniversary"] = Field(
        description="공휴일은 holiday, 기념일은 anniversary"
    )


class DaysUntilInput(BaseModel):
    """남은 날 계산에 필요한 날짜."""

    target_date: str = Field(
        description="목표 날짜. YYYY-MM-DD 형식, 예: 2026-12-25"
    )


def _load_data_api_key() -> str | None:
    """과제 파일 위치를 기준으로 DATA_GO_KR_KEY를 읽습니다."""
    key = os.environ.get("DATA_GO_KR_KEY")
    for folder in (HERE.parents[2], HERE.parents[1], HERE.parent, HERE):
        env_path = folder / ".env"
        if env_path.exists():
            value = dotenv_values(env_path).get("DATA_GO_KR_KEY")
            if value:
                key = value
    return unquote(key) if key else None


def _normalize_items(raw_items: object) -> list[dict]:
    """API의 단일 객체, 배열, 빈 값 응답을 항목 목록으로 바꿉니다."""
    if isinstance(raw_items, dict):
        return [raw_items]
    if isinstance(raw_items, list):
        return [item for item in raw_items if isinstance(item, dict)]
    return []


def _fetch_special_days(
    year: int, month: int, kind: Literal["holiday", "anniversary"]
) -> tuple[list[dict], str | None]:
    """특일 API를 호출해 모든 페이지의 항목을 가져옵니다."""
    service = "getRestDeInfo" if kind == "holiday" else "getAnniversaryInfo"
    api_key = _load_data_api_key()
    if not api_key:
        return [], "DATA_GO_KR_KEY를 찾을 수 없습니다. 상위 폴더의 .env를 확인해 주세요."

    items: list[dict] = []
    page_no = 1
    total_count = 0
    while True:
        params = {
            "solYear": str(year),
            "solMonth": f"{month:02d}",
            "ServiceKey": api_key,
            "_type": "json",
            "numOfRows": 100,
            "pageNo": page_no,
        }
        try:
            response = requests.get(
                f"{DATA_API_URL}/{service}", params=params, timeout=15
            )
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException:
            return [], "특일 정보 API에 연결하지 못했습니다. 잠시 후 다시 시도해 주세요."
        except ValueError:
            return [], "특일 정보 API 응답을 읽을 수 없습니다."

        api_response = payload.get("response", {}) if isinstance(payload, dict) else {}
        header = api_response.get("header", {})
        if str(header.get("resultCode", "")) != "00":
            result_msg = header.get("resultMsg", "알 수 없는 API 오류")
            return [], f"특일 정보 API 오류: {result_msg}"

        body = api_response.get("body", {})
        items_container = body.get("items", {})
        raw_items = (
            items_container.get("item", [])
            if isinstance(items_container, dict)
            else []
        )
        page_items = _normalize_items(raw_items)
        items.extend(page_items)

        try:
            total_count = int(body.get("totalCount", len(items)))
        except (TypeError, ValueError):
            total_count = len(items)

        if not page_items or len(items) >= total_count:
            break
        page_no += 1

    return items, None


@tool(args_schema=SpecialDaysInput)
def find_special_days(
    year: int, month: int, kind: Literal["holiday", "anniversary"]
) -> str:
    """지정한 연월의 한국 공휴일 또는 기념일을 특일 정보 API에서 조회합니다.

    공휴일은 kind를 holiday로, 기념일은 anniversary로 지정합니다.
    결과에는 API가 반환한 항목과 전체 항목 수가 포함됩니다.
    """
    if not 1 <= month <= 12:
        return "월은 1부터 12 사이로 입력해 주세요."

    items, error = _fetch_special_days(year, month, kind)
    if error:
        return error
    if not items:
        name = "공휴일" if kind == "holiday" else "기념일"
        return f"{year}년 {month}월에는 조회된 {name}이 없습니다."

    return json.dumps(
        {"totalCount": len(items), "items": items}, ensure_ascii=False
    )


@tool(args_schema=DaysUntilInput)
def days_until_date(target_date: str) -> str:
    """한국 시간 기준 오늘부터 YYYY-MM-DD 목표일까지 남은 날을 계산합니다."""
    try:
        target = date.fromisoformat(target_date)
    except ValueError:
        return "날짜를 YYYY-MM-DD 형식으로 입력해 주세요."
    if target.isoformat() != target_date:
        return "날짜를 YYYY-MM-DD 형식으로 입력해 주세요."

    today = datetime.now(SEOUL).date()
    if target < today:
        return "지난 날짜입니다. 오늘 이후의 날짜를 입력해 주세요."

    days_remaining = (target - today).days
    return f"{target.isoformat()}까지 {days_remaining}일 남았습니다."
