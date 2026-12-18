"""회사·직무 검증부터 5회 질문·답변까지 진행하는 면접 앱."""

import os
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from interview_graph import build_graph
from interview_setup import INTERVIEW_TYPES


HERE = Path(__file__).resolve().parent


def load_env() -> None:
    """이 파일에서 저장소 루트까지 올라가 .env를 읽습니다."""
    folders = [HERE, *HERE.parents]
    tops = [
        folder
        for folder in folders
        if (folder / ".env").is_file() and (folder / "pyproject.toml").is_file()
    ]
    nearest = [folder for folder in folders if (folder / ".env").is_file()]
    for folder in (tops or nearest)[:1]:
        for key, value in dotenv_values(folder / ".env").items():
            if value:
                os.environ[key] = value


@st.cache_resource
def load_graph():
    """SQLite 체크포인터를 붙인 면접 그래프를 앱 실행 중 재사용합니다."""
    connection = sqlite3.connect(
        str(HERE / "checkpoint.db"),
        check_same_thread=False,
    )
    return build_graph(SqliteSaver(connection))


def create_session_record(thread_id: str, values: dict | None = None) -> None:
    """면접 목록 테이블에 새 대화를 등록합니다."""
    values = values or {}
    with closing(sqlite3.connect(str(HERE / "checkpoint.db"))) as connection:
        connection.execute(
            """INSERT OR IGNORE INTO interview_sessions (
                thread_id, company_role_input, company_description,
                role_description, interview_type, round, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                thread_id,
                values.get("company_role_input"),
                values.get("company_description"),
                values.get("role_description"),
                values.get("interview_type"),
                values.get("round"),
                values.get("status"),
            ),
        )
        connection.commit()


def initialize_session_store(graph) -> None:
    """세션 목록 테이블을 만들고 기존 체크포인트를 목록에 등록합니다."""
    with closing(sqlite3.connect(str(HERE / "checkpoint.db"))) as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS interview_sessions (
                thread_id TEXT PRIMARY KEY,
                company_role_input TEXT,
                company_description TEXT,
                role_description TEXT,
                interview_type TEXT,
                round INTEGER,
                status TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        checkpoint_table_exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='checkpoints'"
        ).fetchone()
        if checkpoint_table_exists:
            checkpoint_ids = {
                row[0]
                for row in connection.execute(
                    "SELECT DISTINCT thread_id FROM checkpoints"
                )
            }
            registered_ids = {
                row[0]
                for row in connection.execute(
                    "SELECT thread_id FROM interview_sessions"
                )
            }
        else:
            checkpoint_ids = set()
            registered_ids = set()
        connection.commit()

    for thread_id in checkpoint_ids - registered_ids:
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
        create_session_record(thread_id, snapshot.values or {})


def save_session_state(thread_id: str, values: dict) -> None:
    """현재 그래프 상태의 표시용 정보를 세션 목록에 반영합니다."""
    updated_values = (
        values.get("company_role_input"),
        values.get("company_description"),
        values.get("role_description"),
        values.get("interview_type"),
        values.get("round"),
        values.get("status"),
        thread_id,
    )
    with closing(sqlite3.connect(str(HERE / "checkpoint.db"))) as connection:
        connection.execute(
            """UPDATE interview_sessions
            SET company_role_input = ?, company_description = ?,
                role_description = ?, interview_type = ?, round = ?,
                status = ?, updated_at = CURRENT_TIMESTAMP
            WHERE thread_id = ? AND (
                company_role_input IS NOT ? OR company_description IS NOT ? OR
                role_description IS NOT ? OR interview_type IS NOT ? OR
                round IS NOT ? OR status IS NOT ?
            )""",
            updated_values[:6] + (thread_id,) + updated_values[:6],
        )
        connection.commit()


def list_sessions() -> list[dict]:
    """최근 변경 순으로 대화 목록을 읽습니다."""
    with closing(sqlite3.connect(str(HERE / "checkpoint.db"))) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """SELECT thread_id, company_role_input, company_description,
                      role_description, interview_type, round, status, created_at
               FROM interview_sessions
               ORDER BY updated_at DESC, created_at DESC"""
        ).fetchall()
    return [dict(row) for row in rows]


def session_label(session: dict) -> str:
    """세션 목록에 표시할 회사·직무·진행 상태를 만듭니다."""
    company = session.get("company_description") or ""
    role = session.get("role_description") or ""
    if company and role:
        title = f"{company[:20]} · {role[:20]}"
    elif company or role:
        title = (company or role)[:36]
    elif session.get("company_role_input"):
        title = session["company_role_input"][:36]
    else:
        title = "새 면접"

    interview_type = session.get("interview_type") or "유형 선택 전"
    if session.get("status") == "completed":
        progress = "완료"
    elif session.get("round"):
        progress = f"{session['round']}/5 라운드"
    else:
        progress = "시작 전"
    created = session.get("created_at", "")
    date_label = created[5:16] if created else ""
    short_id = session["thread_id"][:6]
    return f"{title} · {interview_type} · {progress} · {date_label} · {short_id}"


def message_role(message) -> str:
    """LangChain 메시지를 Streamlit의 user/assistant 역할로 바꿉니다."""
    return "user" if message.type in {"human", "user"} else "assistant"


load_env()
st.set_page_config(page_title="면접 롤플레잉", page_icon=":material/record_voice_over:")
st.title("면접 롤플레잉")
st.caption("회사와 직무를 확인한 뒤, 선택한 면접으로 5회 진행하고 마지막에 평가 리포트를 보여드립니다.")

if not os.getenv("UPSTAGE_API_KEY"):
    st.warning("저장소 맨 위 .env에 UPSTAGE_API_KEY를 설정하고 앱을 다시 실행해 주세요.")
    st.stop()

graph = load_graph()
initialize_session_store(graph)

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    create_session_record(st.session_state.thread_id)

st.sidebar.title("대화 목록")
if st.sidebar.button("＋ 새 대화", use_container_width=True):
    st.session_state.thread_id = str(uuid.uuid4())
    create_session_record(st.session_state.thread_id)
    st.rerun()

for session in list_sessions():
    is_current = session["thread_id"] == st.session_state.thread_id
    label = session_label(session)
    if is_current:
        label = f"▶ {label}"
    if st.sidebar.button(
        label,
        key=f"session_{session['thread_id']}",
        use_container_width=True,
    ) and not is_current:
        st.session_state.thread_id = session["thread_id"]
        st.rerun()

config = {"configurable": {"thread_id": st.session_state.thread_id}}
snapshot = graph.get_state(config)
values = snapshot.values or {}
save_session_state(st.session_state.thread_id, values)
messages = values.get("messages", [])
pending = snapshot.interrupts[0].value if snapshot.interrupts else None

if values.get("round") and values.get("status") != "completed":
    st.caption(f"{values.get('interview_type', '')} 면접 · 라운드 {values['round']}/5")

if not messages:
    with st.chat_message("assistant"):
        st.markdown(
            "회사 소개와 지원 직무 및 주요 업무를 함께 입력해 주세요. "
            "정보를 확인한 뒤 면접 유형을 선택할 수 있습니다."
        )

for message in messages:
    with st.chat_message(message_role(message)):
        st.markdown(message.content)

if pending and pending.get("kind") == "interview_type":
    with st.chat_message("assistant"):
        st.markdown(pending["prompt"])
        columns = st.columns(len(INTERVIEW_TYPES))
        for column, interview_type in zip(columns, INTERVIEW_TYPES):
            if column.button(
                f"{interview_type} 면접",
                key=f"{st.session_state.thread_id}_{interview_type}",
                use_container_width=True,
            ):
                graph.invoke(Command(resume=interview_type), config)
                st.rerun()

elif pending and pending.get("kind") in {"company_role", "answer"}:
    placeholder = (
        pending["prompt"]
        if pending["kind"] == "company_role"
        else "답변을 입력해 주세요"
    )
    user_input = st.chat_input(placeholder)
    if user_input:
        with st.spinner("면접 그래프를 이어서 실행하고 있습니다..."):
            graph.invoke(Command(resume=user_input), config)
        st.rerun()

elif not pending and values.get("status") != "completed":
    user_input = st.chat_input("회사 소개와 지원 직무를 함께 입력해 주세요")
    if user_input:
        with st.spinner("Solar가 회사와 직무 설명을 확인하고 있습니다..."):
            graph.invoke(
                {
                    "company_role_input": user_input,
                    "messages": [
                        AIMessage(
                            content=(
                                "회사 소개와 지원 직무 및 주요 업무를 함께 입력해 주세요. "
                                "정보를 확인한 뒤 면접 유형을 선택할 수 있습니다."
                            )
                        ),
                        HumanMessage(content=user_input),
                    ],
                },
                config,
            )
        st.rerun()
