"""면접 유형 선택, 상태 생성, 첫 질문 생성 함수를 하나씩 실행합니다."""

import argparse
import json
import os
from pathlib import Path

from dotenv import dotenv_values
from langchain_upstage import ChatUpstage

from interview_setup import (
    INTERVIEW_TYPES,
    generate_question,
    select_interview_type,
    start_interview,
)


HERE = Path(__file__).resolve().parent


def load_env() -> None:
    """과제 폴더에서 저장소 루트까지 올라가 .env를 읽습니다."""
    for folder in (HERE, *HERE.parents):
        env_path = folder / ".env"
        if env_path.is_file() and (folder / "pyproject.toml").is_file():
            for key, value in dotenv_values(env_path).items():
                if value:
                    os.environ[key] = value
            return


def prompt_interview_type() -> str:
    """번호로 유형을 고르고 선택 함수에 전달합니다."""
    print("면접 유형을 선택하세요:")
    for number, interview_type in enumerate(INTERVIEW_TYPES, start=1):
        print(f"{number}. {interview_type}")
    choice = input("번호: ").strip()
    if choice not in {"1", "2", "3"}:
        raise ValueError("1, 2, 3 중 하나를 입력해 주세요.")
    return select_interview_type(INTERVIEW_TYPES[int(choice) - 1])


def prompt_company_and_role() -> tuple[str, str]:
    company = input("회사 설명: ").strip()
    role = input("지원 직무와 주요 업무: ").strip()
    return company, role


def main() -> None:
    parser = argparse.ArgumentParser(description="면접 시작 함수를 개별 실행합니다.")
    parser.add_argument(
        "--step",
        required=True,
        choices=("options", "start", "question"),
        help="options=유형 선택, start=면접 상태 생성, question=첫 질문 생성",
    )
    step = parser.parse_args().step

    try:
        if step == "options":
            print(f"선택 결과: {prompt_interview_type()}")
            return

        company, role = prompt_company_and_role()
        if step == "start":
            interview_type = input("면접 유형 (기술/인성/압박): ").strip()
            state = start_interview(company, role, interview_type)
            print(json.dumps(state, ensure_ascii=False, indent=2))
            return

        interview_type = prompt_interview_type()
        state = start_interview(company, role, interview_type)
        load_env()
        if not os.getenv("UPSTAGE_API_KEY"):
            raise ValueError("저장소 맨 위 .env에 UPSTAGE_API_KEY를 설정해 주세요.")
        llm = ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1")
        print(generate_question(state, llm))
    except ValueError as error:
        print(f"입력 오류: {error}")


if __name__ == "__main__":
    main()
