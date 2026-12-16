"""1~3단계 도구와 Solar를 묶는 일정·공부 도우미 에이전트."""

import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import dotenv_values
from langchain.agents import create_agent
from langchain_upstage import ChatUpstage

from holiday_tools import days_until_date, find_special_days
from todo_tools import add_todo, list_todos
from youtube_tools import get_video_details, search_videos


HERE = Path(__file__).resolve().parent
SEOUL = ZoneInfo("Asia/Seoul")

for folder in (HERE.parents[2], HERE.parents[1], HERE.parent, HERE):
    env_path = folder / ".env"
    if env_path.exists():
        for key, value in dotenv_values(env_path).items():
            if value:
                os.environ[key] = value


SYSTEM_PROMPT_TEMPLATE = """[역할]
너는 한국 취업 준비생의 일정과 공부를 돕는 도우미다. 한국어로 답한다.

[규칙]
오늘 날짜는 {today}이며 시간대는 Asia/Seoul이다. '이번 달', '내일', '다음 주' 같은 표현은 이 날짜를 기준으로 해석한다.

공휴일이나 기념일은 find_special_days를 사용한다. 공휴일은 kind='holiday', 기념일은 kind='anniversary'로 조회한다. 기념일을 공휴일이라고 부르지 않는다. 날짜까지 남은 날은 days_until_date로 계산하고 직접 세지 않는다.

할 일을 등록할 때는 add_todo, 조회할 때는 list_todos를 사용한다. 등록할 내용이나 날짜가 불분명하면 추측하지 말고 사용자에게 묻는다. 날짜는 YYYY-MM-DD 형식으로 전달한다.

search_videos는 YouTube 전용 검색 도구다. YouTube 영상을 찾을 때 사용한다. 사용자가 Instagram, TikTok 등 YouTube가 아닌 플랫폼을 지정하면 search_videos를 호출하지 않는다. 해당 플랫폼은 검색할 수 없다고 알리고, YouTube에서 대신 찾기를 원하는지 묻는다. 사용자가 동의하기 전에는 다른 플랫폼으로 바꿔 검색하지 않는다.

조회수나 길이가 필요할 때만 검색 결과에 포함된 video_id로 get_video_details를 호출한다. 영상 ID, 조회수, 길이를 지어내지 않는다.

도구가 반환한 결과를 근거로 답한다. 결과가 없거나 도구가 오류 안내를 반환하면 그 사실을 알린다. API 응답의 totalResults는 근삿값이므로 정확한 검색 건수처럼 말하지 않는다. 도구 결과에 없는 날짜, 수치, 할 일, 영상을 만들지 않는다.

[출력 형식]
질문에 직접 답하고 핵심 날짜, 할 일, 영상 제목과 주소를 알아보기 쉽게 표시한다. 여러 항목은 목록으로 정리하고, 짧고 자연스러운 한국어로 답한다."""


@lru_cache(maxsize=1)
def _load_llm() -> ChatUpstage:
    """에이전트가 사용할 Solar 모델을 만듭니다."""
    return ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1")


def build_system_prompt() -> str:
    """호출 시점의 서울 날짜를 넣은 시스템 프롬프트를 만듭니다."""
    today = datetime.now(SEOUL).date().isoformat()
    return SYSTEM_PROMPT_TEMPLATE.format(today=today)


def create_schedule_agent():
    """현재 날짜와 1~3단계 도구를 포함한 에이전트를 만듭니다.

    날짜가 매번 갱신되도록 새 대화 요청마다 이 함수를 호출합니다.
    """
    return create_agent(
        model=_load_llm(),
        tools=[
            find_special_days,
            days_until_date,
            add_todo,
            list_todos,
            search_videos,
            get_video_details,
        ],
        system_prompt=build_system_prompt(),
    )
