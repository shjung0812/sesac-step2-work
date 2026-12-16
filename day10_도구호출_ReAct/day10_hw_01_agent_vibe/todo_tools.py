"""SQLite에 할 일을 저장하고 조회하는 LangChain 도구."""

import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

from langchain_core.tools import tool
from pydantic import BaseModel, Field


HERE = Path(__file__).resolve().parent
DB_PATH = HERE / "todos.db"
CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS todos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content TEXT NOT NULL,
    due_date TEXT NOT NULL
)
"""


class AddTodoInput(BaseModel):
    """할 일 등록에 필요한 내용과 날짜."""

    content: str = Field(description="등록할 할 일 내용")
    due_date: str = Field(description="할 일 날짜. YYYY-MM-DD 형식")


class ListTodosInput(BaseModel):
    """전체 또는 날짜별 할 일 조회 조건."""

    due_date: str | None = Field(
        default=None,
        description="조회할 날짜. YYYY-MM-DD 형식. 생략하면 전체 할 일 조회",
    )


def _open_db() -> sqlite3.Connection:
    """DB 연결을 열고 필요한 테이블을 준비합니다."""
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute(CREATE_TABLE_SQL)
        connection.commit()
    except sqlite3.Error:
        connection.close()
        raise
    return connection


def _valid_date(value: str) -> bool:
    """날짜가 실제 존재하는 YYYY-MM-DD 형식인지 확인합니다."""
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return False
    return parsed.isoformat() == value


@tool(args_schema=AddTodoInput)
def add_todo(content: str, due_date: str) -> str:
    """할 일 내용과 날짜를 SQLite todos.db에 등록합니다."""
    content = content.strip()
    if not content:
        return "할 일 내용을 입력해 주세요."
    if not _valid_date(due_date):
        return "날짜를 YYYY-MM-DD 형식으로 입력해 주세요."

    try:
        with closing(_open_db()) as connection:
            with connection:
                cursor = connection.execute(
                    "INSERT INTO todos (content, due_date) VALUES (?, ?)",
                    (content, due_date),
                )
                todo_id = cursor.lastrowid
    except sqlite3.Error:
        return "할 일을 저장하지 못했습니다. 다시 시도해 주세요."

    return f"할 일을 등록했습니다. (ID: {todo_id}) {due_date} - {content}"


@tool(args_schema=ListTodosInput)
def list_todos(due_date: str | None = None) -> str:
    """할 일을 조회합니다. 날짜를 주면 해당 날짜만, 생략하면 전체를 조회합니다."""
    if due_date is not None and not _valid_date(due_date):
        return "조회 날짜를 YYYY-MM-DD 형식으로 입력해 주세요."

    try:
        with closing(_open_db()) as connection:
            if due_date is None:
                rows = connection.execute(
                    "SELECT id, content, due_date FROM todos ORDER BY due_date, id"
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT id, content, due_date FROM todos "
                    "WHERE due_date = ? ORDER BY id",
                    (due_date,),
                ).fetchall()
    except sqlite3.Error:
        return "할 일을 조회하지 못했습니다. 다시 시도해 주세요."

    if not rows:
        if due_date is None:
            return "등록된 할 일이 없습니다."
        return f"{due_date}에 등록된 할 일이 없습니다."

    return "\n".join(
        f"{row['id']}. {row['due_date']} - {row['content']}" for row in rows
    )
