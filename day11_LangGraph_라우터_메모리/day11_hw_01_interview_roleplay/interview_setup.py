"""검증을 통과한 회사·직무 정보로 면접을 시작하는 공통 함수."""

INTERVIEW_TYPES = ("기술", "인성", "압박")


def select_interview_type(interview_type: str) -> str:
    """기술, 인성, 압박 가운데 선택된 유형을 확인해 돌려줍니다."""
    if interview_type not in INTERVIEW_TYPES:
        raise ValueError(f"면접 유형은 {', '.join(INTERVIEW_TYPES)} 중 하나여야 합니다.")
    return interview_type


def start_interview(
    company_description: str,
    role_description: str,
    interview_type: str,
) -> dict:
    """검증된 회사·직무 설명과 면접 유형으로 첫 라운드 상태를 만듭니다."""
    company_description = company_description.strip()
    role_description = role_description.strip()
    if not company_description or not role_description:
        raise ValueError("회사 설명과 직무 설명이 모두 필요합니다.")

    return {
        "company_description": company_description,
        "role_description": role_description,
        "interview_type": select_interview_type(interview_type),
        "round": 1,
        "question": "",
        "answers": [],
    }


def generate_question(state: dict, llm) -> str:
    """선택한 유형에 맞춰 첫 면접 질문 하나를 생성합니다."""
    style = {
        "기술": "기술 역량과 문제 해결 과정을 확인하는 구체적인 질문",
        "인성": "협업, 책임감, 갈등 대처 경험을 확인하는 질문",
        "압박": "단호하고 날카롭게 근거와 판단을 되묻는 질문. 모욕적 표현은 쓰지 않음",
    }[state["interview_type"]]
    prompt = (
        f"회사 설명: {state['company_description']}\n"
        f"지원 직무와 주요 업무: {state['role_description']}\n"
        f"면접 유형: {state['interview_type']}\n"
        f"질문 관점: {style}\n\n"
        f"이전 질문: {state.get('previous_questions', [])}\n"
        "이전 질문과 겹치지 않게 이번 라운드의 새 관점을 질문해 주세요. "
        "회사와 직무 설명에 근거해 맞춤 면접 질문을 하나만 한국어로 해 주세요. "
        "설명이나 인사말은 덧붙이지 마세요."
    )
    response = llm.invoke(
        [
            ("system", "너는 지원 회사와 직무에 맞춰 면접하는 면접관이다."),
            ("user", prompt),
        ]
    )
    return response.content
