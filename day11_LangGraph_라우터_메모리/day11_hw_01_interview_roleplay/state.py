"""회사·직무 검증 그래프가 공유하는 State 스키마."""

from typing import Annotated, NotRequired, TypedDict

from langgraph.graph.message import add_messages


class CompanyRoleState(TypedDict):
    """검증부터 5회 면접과 최종 평가까지 그래프가 공유하는 State입니다."""

    company_role_input: str
    messages: Annotated[list, add_messages]
    company_description: NotRequired[str | None]
    role_description: NotRequired[str | None]
    is_sufficient: NotRequired[bool]
    issues: NotRequired[list[str]]
    followup_question: NotRequired[str | None]
    status: NotRequired[str]
    interview_type: NotRequired[str]
    round: NotRequired[int]
    question: NotRequired[str]
    answer: NotRequired[str]
    answers: NotRequired[list[dict[str, str | int]]]
    evaluations: NotRequired[list[dict[str, str | int]]]
    total_score: NotRequired[int]
    report: NotRequired[dict[str, list[str]]]
