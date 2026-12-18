"""회사·직무 검증 StateGraph의 노드와 연결을 정의합니다."""

import os
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_upstage import ChatUpstage
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from interview_setup import (
    INTERVIEW_TYPES,
    generate_question as create_question,
    select_interview_type,
)
from state import CompanyRoleState


class CompanyRoleCheck(BaseModel):
    """Solar가 한 문단에서 추출할 회사·직무와 검증 결과."""

    company_description: str | None = Field(
        description="사용자 입력에서 추출한 회사가 하는 일. 없으면 null"
    )
    role_description: str | None = Field(
        description="사용자 입력에서 추출한 지원 직무와 주요 업무. 없으면 null"
    )

    is_sufficient: bool = Field(
        description="맞춤 면접 질문을 만들기에 회사 설명과 직무 설명이 충분한가"
    )
    issues: list[str] = Field(
        description="부족하거나 서로 뒤섞인 점. 충분하면 빈 목록"
    )
    followup_question: str | None = Field(
        description="부족한 내용을 보완하기 위한 한 문장 질문. 충분하면 null"
    )


class RoundEvaluation(BaseModel):
    """한 라운드 답변의 점수와 피드백."""

    round: int = Field(ge=1, le=5, description="평가 대상 라운드 번호")
    score: int = Field(ge=1, le=5, description="답변 점수. 1점에서 5점")
    good_points: str = Field(description="답변에서 잘한 점을 구체적으로 설명")
    improvement_points: str = Field(description="답변에서 보완할 점을 구체적으로 설명")


class InterviewReview(BaseModel):
    """다섯 답변의 라운드별 평가와 최종 요약."""

    evaluations: list[RoundEvaluation] = Field(
        min_length=5,
        max_length=5,
        description="1~5라운드 순서의 개별 답변 평가 다섯 개",
    )
    strengths: list[str] = Field(
        min_length=1,
        max_length=3,
        description="다섯 답변에서 확인한 강점",
    )
    weaknesses: list[str] = Field(
        min_length=1,
        max_length=3,
        description="다섯 답변에서 보완할 점",
    )
    next_practice: list[str] = Field(
        min_length=1,
        max_length=3,
        description="다음 연습에서 실행할 구체적인 항목",
    )


def validate_company_role(state: CompanyRoleState) -> dict:
    """Solar로 검증하고 결과 필드만 State에 돌려주는 그래프 노드."""
    if not os.getenv("UPSTAGE_API_KEY"):
        raise RuntimeError("저장소 맨 위 .env에 UPSTAGE_API_KEY를 설정해 주세요.")

    llm = ChatUpstage(
        model="solar-mini-4-5",
        base_url="https://api.upstage.ai/v1",
    )
    structured_llm = llm.with_structured_output(CompanyRoleCheck)

    system_prompt = """너는 면접 준비를 돕는 입력 검토자야.
한 문단의 사용자 입력에서 회사 설명과 지원 직무 설명을 분리해.
회사의 실제 사실 여부는 조사하거나 추측하지 말고, 사용자가 적은 내용만 다뤄.

판정 기준:
- 회사 설명에는 회사가 하는 일이나 제공하는 제품·서비스가 있어야 해.
- 직무 설명에는 지원 직무와 그 직무에서 맡을 주요 업무가 있어야 해.
- 회사 설명과 직무 설명이 모두 구분되고 맞춤 면접 질문을 만들 수 있을 때만 충분해.
- 둘 중 하나라도 없거나 모호하면 is_sufficient=false야.
- 직무명만 있고 주요 업무가 없으면 불충분해. 예를 들어 "개발자"만으로는 부족해.
- 지금 단계에서는 부족한 항목만 묻지 말고, 회사 설명과 직무 내용을 모두 작성해 달라고 요청해.
- 충분하면 issues는 빈 목록, followup_question은 null로 반환해.
- issues가 있거나 followup_question이 있으면 is_sufficient는 반드시 false로 반환해.
- 입력에 없는 회사 정보나 직무 업무를 추측해 넣지 마.
- 추출할 수 없는 항목은 null로 반환해.

판정 예시:
- "쿠팡은 온라인 쇼핑과 로켓배송을 운영합니다. 지원 직무는 백엔드 개발자이고 주문 API를 개발합니다."는 회사와 직무 설명이 모두 있어 충분해.
- "쿠팡에서 개발자로 일하고 싶어요. 쇼핑 앱이 유명합니다."는 직무 주요 업무가 없어 불충분해.
"""
    user_prompt = f"""다음 한 문단을 회사 설명과 직무 설명으로 분리하고, 충분성을 판정해.

사용자 입력:
{state['company_role_input']}
"""

    result = structured_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )

    # 모델 출력이 서로 모순되면 보완이 필요한 쪽으로 일관되게 정리합니다.
    company_description = (result.company_description or "").strip() or None
    role_description = (result.role_description or "").strip() or None
    issues = [issue.strip() for issue in result.issues if issue.strip()]
    followup_question = (result.followup_question or "").strip() or None
    is_sufficient = (
        result.is_sufficient
        and company_description is not None
        and role_description is not None
        and not issues
        and followup_question is None
    )

    if not is_sufficient and not issues:
        issues = ["회사 설명과 직무 내용을 모두 확인할 만큼 구체적인 정보가 부족합니다."]
    if not is_sufficient:
        followup_question = (
            "회사 소개와 지원 직무 및 주요 업무를 한 문단에 모두 작성해 주세요. "
            + (followup_question or "")
        ).strip()

    return {
        "company_description": company_description,
        "role_description": role_description,
        "is_sufficient": is_sufficient,
        "issues": issues,
        "followup_question": followup_question,
    }


def route_after_validation(
    state: CompanyRoleState,
) -> Literal["ready", "needs_more"]:
    """충분 여부에 따라 통과 또는 보완 경로를 고릅니다."""
    if state["is_sufficient"]:
        return "ready"
    return "needs_more"


def accept_company_role(state: CompanyRoleState) -> dict:
    """입력 통과 경로에서 확인 메시지를 만듭니다."""
    return {
        "status": "ready",
        "messages": [AIMessage(content="회사 설명과 직무 내용을 확인했습니다.")],
    }


def request_company_role_update(state: CompanyRoleState) -> dict:
    """보완 경로에서 이유와 질문을 사용자에게 보여 줍니다."""
    issues = "\n".join(f"- {issue}" for issue in state["issues"])
    question = state["followup_question"] or "회사 설명과 직무 내용을 조금 더 구체적으로 적어 주세요."
    message = f"보완이 필요합니다.\n{issues}\n\n{question}"
    return {
        "status": "needs_more",
        "messages": [AIMessage(content=message)],
    }


def wait_for_company_role_update(state: CompanyRoleState) -> dict:
    """보완된 회사·직무 입력을 기다립니다."""
    updated_input = interrupt(
        {
            "kind": "company_role",
            "prompt": state["followup_question"],
        }
    )
    return {
        "company_role_input": updated_input,
        "messages": [HumanMessage(content=updated_input)],
    }


def wait_for_interview_type(state: CompanyRoleState) -> dict:
    """면접 유형 버튼 선택을 기다리고 첫 라운드를 초기화합니다."""
    interview_type = interrupt(
        {
            "kind": "interview_type",
            "prompt": "연습할 면접 유형을 선택해 주세요.",
            "options": list(INTERVIEW_TYPES),
        }
    )
    interview_type = select_interview_type(interview_type)
    return {
        "interview_type": interview_type,
        "round": 1,
        "answers": [],
        "messages": [HumanMessage(content=f"{interview_type} 면접")],
    }


def generate_interview_question(state: CompanyRoleState) -> dict:
    """선택한 면접 유형과 회사·직무 설명에 맞는 질문 하나를 만듭니다."""
    llm = ChatUpstage(model="solar-mini-4-5", base_url="https://api.upstage.ai/v1")
    question = create_question(
        {
            "company_description": state["company_description"],
            "role_description": state["role_description"],
            "interview_type": state["interview_type"],
            "round": state["round"],
            "previous_questions": [item["question"] for item in state.get("answers", [])],
        },
        llm,
    )
    return {
        "question": question,
        "messages": [AIMessage(content=question)],
    }


def wait_for_answer(state: CompanyRoleState) -> dict:
    """현재 질문에 대한 답변을 기다립니다."""
    answer = interrupt(
        {
            "kind": "answer",
            "round": state["round"],
            "question": state["question"],
        }
    )
    answer = answer.strip()
    return {
        "answer": answer,
        "messages": [HumanMessage(content=answer)],
    }


def record_answer(state: CompanyRoleState) -> dict:
    """질문과 답변을 라운드 기록에 추가합니다. 답변을 평가하지 않습니다."""
    answers = [
        *state.get("answers", []),
        {
            "round": state["round"],
            "question": state["question"],
            "answer": state["answer"],
        },
    ]
    return {"answers": answers}


def route_after_answer(state: CompanyRoleState) -> Literal["next_question", "finish"]:
    """답변 다섯 개를 받았는지 확인합니다."""
    if len(state.get("answers", [])) >= 5:
        return "finish"
    return "next_question"


def advance_round(state: CompanyRoleState) -> dict:
    """다음 질문을 위해 라운드 번호를 하나 늘립니다."""
    return {"round": state["round"] + 1}


def evaluate_interview(state: CompanyRoleState) -> dict:
    """다섯 답변을 한꺼번에 평가하고 총점과 리포트 내용을 만듭니다."""
    answers = state.get("answers", [])
    if len(answers) != 5:
        raise ValueError("최종 평가는 질문과 답변이 5회 모인 뒤에만 할 수 있습니다.")

    if not os.getenv("UPSTAGE_API_KEY"):
        raise RuntimeError("저장소 맨 위 .env에 UPSTAGE_API_KEY를 설정해 주세요.")

    llm = ChatUpstage(
        model="solar-mini-4-5",
        base_url="https://api.upstage.ai/v1",
    )
    structured_llm = llm.with_structured_output(InterviewReview)

    answers_text = "\n\n".join(
        f"{item['round']}라운드\n질문: {item['question']}\n답변: {item['answer']}"
        for item in answers
    )
    system_prompt = """너는 면접 연습 답변을 평가하는 코치야.
주어진 회사, 직무, 면접 유형과 다섯 개의 질문·답변만 근거로 평가해.
입력에 없는 경력이나 사실을 추측하지 마.

점수 기준:
- 1점: 질문에 답하지 않았거나 내용이 거의 없고, 핵심이 틀림
- 2점: 일부 관련 내용은 있지만 핵심 설명이나 근거가 많이 부족함
- 3점: 질문의 핵심에는 답했지만 구체성이나 논리가 부족함
- 4점: 관련성이 높고 구체적이며 논리적이나 작은 보완점이 있음
- 5점: 정확하고 구체적인 근거와 명확한 설명으로 질문에 충분히 답함

면접 유형에 맞춰 답변을 평가해:
- 기술 면접은 기술적 정확성, 문제 해결 과정, 근거를 살펴봐.
- 인성 면접은 상황, 본인의 행동, 결과와 배운 점을 살펴봐.
- 압박 면접은 질문에 직접 답하는지, 판단 근거와 대응이 일관적인지 살펴봐.

각 라운드별 평가를 빠짐없이 한 번씩, 라운드 번호와 함께 반환해.
잘한 점과 보완할 점은 답변의 실제 내용을 짚어서 짧고 구체적으로 써.
강점과 보완점은 다섯 답변에서 반복되거나 중요한 내용을 요약해.
다음 연습 항목은 사용자가 바로 해볼 수 있는 행동으로 써.
"모르겠습니다"처럼 짧은 답변도 비난하지 말고, 점수 기준에 따라 평가한 뒤
모르는 상황에서 답변을 이어갈 수 있는 구체적인 방법을 제안해.
총점은 만들지 마. 총점은 코드에서 계산해.
"""
    user_prompt = f"""회사 설명: {state['company_description']}
지원 직무와 주요 업무: {state['role_description']}
면접 유형: {state['interview_type']}

다섯 라운드의 질문과 답변:
{answers_text}
"""
    review = structured_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )

    expected_rounds = {item["round"] for item in answers}
    evaluation_by_round = {item.round: item for item in review.evaluations}
    if (
        len(review.evaluations) != 5
        or len(evaluation_by_round) != 5
        or set(evaluation_by_round) != expected_rounds
    ):
        raise ValueError("Solar가 1~5라운드 평가를 각각 하나씩 반환하지 않았습니다.")

    evaluations = [
        {
            "round": item["round"],
            "question": item["question"],
            "answer": item["answer"],
            "score": evaluation_by_round[item["round"]].score,
            "good_points": evaluation_by_round[item["round"]].good_points,
            "improvement_points": evaluation_by_round[item["round"]].improvement_points,
        }
        for item in answers
    ]
    total_score = sum(item["score"] for item in evaluations)
    report = {
        "strengths": review.strengths,
        "weaknesses": review.weaknesses,
        "next_practice": review.next_practice,
    }
    return {
        "evaluations": evaluations,
        "total_score": total_score,
        "report": report,
    }


def finish_interview(state: CompanyRoleState) -> dict:
    """다섯 라운드 평가와 최종 리포트를 대화에 표시합니다."""
    evaluation_lines = []
    for item in state["evaluations"]:
        evaluation_lines.extend(
            [
                f"### {item['round']}라운드 · {item['score']}/5점",
                f"- 잘한 점: {item['good_points']}",
                f"- 보완할 점: {item['improvement_points']}",
            ]
        )

    report = state["report"]
    summary_lines = [
        "## 강점",
        *[f"- {item}" for item in report["strengths"]],
        "## 보완할 점",
        *[f"- {item}" for item in report["weaknesses"]],
        "## 다음 연습 방향",
        *[f"- {item}" for item in report["next_practice"]],
    ]
    message = "\n\n".join(
        [
            f"5회 면접이 끝났습니다.\n총점: {state['total_score']}/25점",
            "## 라운드별 평가\n\n" + "\n\n".join(evaluation_lines),
            "\n".join(summary_lines),
        ]
    )
    return {
        "status": "completed",
        "messages": [AIMessage(content=message)],
    }


def build_validation_graph():
    """CLI의 기존 검증 확인에 사용하는 회사·직무 검증 전용 그래프입니다."""
    builder = StateGraph(CompanyRoleState)
    builder.add_node("validate_company_role", validate_company_role)
    builder.add_node("accept_company_role", accept_company_role)
    builder.add_node("request_company_role_update", request_company_role_update)

    builder.add_edge(START, "validate_company_role")
    builder.add_conditional_edges(
        "validate_company_role",
        route_after_validation,
        {
            "ready": "accept_company_role",
            "needs_more": "request_company_role_update",
        },
    )
    builder.add_edge("accept_company_role", END)
    builder.add_edge("request_company_role_update", END)
    return builder.compile()


def build_graph(checkpointer=None):
    """검증, 유형 선택, 5회 질문·답변과 최종 평가를 잇는 그래프를 만듭니다."""
    builder = StateGraph(CompanyRoleState)
    builder.add_node("validate_company_role", validate_company_role)
    builder.add_node("accept_company_role", accept_company_role)
    builder.add_node("request_company_role_update", request_company_role_update)
    builder.add_node("wait_for_company_role_update", wait_for_company_role_update)
    builder.add_node("wait_for_interview_type", wait_for_interview_type)
    builder.add_node("generate_interview_question", generate_interview_question)
    builder.add_node("wait_for_answer", wait_for_answer)
    builder.add_node("record_answer", record_answer)
    builder.add_node("evaluate_interview", evaluate_interview)
    builder.add_node("advance_round", advance_round)
    builder.add_node("finish_interview", finish_interview)

    builder.add_edge(START, "validate_company_role")
    builder.add_conditional_edges(
        "validate_company_role",
        route_after_validation,
        {
            "ready": "accept_company_role",
            "needs_more": "request_company_role_update",
        },
    )
    builder.add_edge("accept_company_role", "wait_for_interview_type")
    builder.add_edge("request_company_role_update", "wait_for_company_role_update")
    builder.add_edge("wait_for_company_role_update", "validate_company_role")
    builder.add_edge("wait_for_interview_type", "generate_interview_question")
    builder.add_edge("generate_interview_question", "wait_for_answer")
    builder.add_edge("wait_for_answer", "record_answer")
    builder.add_conditional_edges(
        "record_answer",
        route_after_answer,
        {
            "next_question": "advance_round",
            "finish": "evaluate_interview",
        },
    )
    builder.add_edge("advance_round", "generate_interview_question")
    builder.add_edge("evaluate_interview", "finish_interview")
    builder.add_edge("finish_interview", END)
    return builder.compile(checkpointer=checkpointer)
