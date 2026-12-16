"""에이전트와 대화하는 Streamlit 화면."""

import json
import re

import streamlit as st

from agent import create_schedule_agent


def _content_text(content: object) -> str:
    """LangChain 메시지 내용을 화면용 문자열로 바꿉니다."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        if text_parts:
            return "".join(text_parts)
    return str(content)


def _collect_tool_trace(agent_messages: list) -> list[dict]:
    """도구 요청과 대응하는 관찰 결과를 순서대로 묶습니다."""
    trace = []
    calls_by_id = {}

    for message in agent_messages:
        for call in getattr(message, "tool_calls", []):
            entry = {
                "name": call.get("name", "unknown"),
                "args": call.get("args", {}),
                "result": "",
            }
            trace.append(entry)
            if call.get("id"):
                calls_by_id[call["id"]] = entry

        tool_name = getattr(message, "name", None)
        if not tool_name:
            continue

        tool_call_id = getattr(message, "tool_call_id", None)
        entry = calls_by_id.get(tool_call_id)
        if entry is None:
            entry = {"name": tool_name, "args": {}, "result": ""}
            trace.append(entry)
        entry["result"] = _content_text(message.content)

    return trace


def _selected_videos(tool_trace: list[dict], answer: str) -> list[dict]:
    """최종 답변이 가리킨 검색 결과와 조회 정보를 추립니다."""
    search_results = []
    details_by_id = {}

    for item in tool_trace:
        if item["name"] == "search_videos":
            try:
                result = json.loads(item["result"])
            except (TypeError, ValueError):
                continue
            search_results.extend(result.get("results", []))
        elif item["name"] == "get_video_details":
            try:
                details = json.loads(item["result"])
            except (TypeError, ValueError):
                continue
            video_id = details.get("video_id")
            if video_id:
                details_by_id[video_id] = details

    answer_urls = set(
        re.findall(r"https?://(?:www\.)?youtube\.com/watch\?v=[\w-]+", answer)
    )
    selected = []
    selected_ids = set()
    for video in search_results:
        title = video.get("title", "")
        video_id = video.get("video_id")
        if video_id in selected_ids:
            continue
        if video.get("url") in answer_urls or (title and title in answer):
            selected_video = dict(video)
            selected_video["details"] = details_by_id.get(video_id, {})
            selected.append(selected_video)
            selected_ids.add(video_id)

    for video_id, details in details_by_id.items():
        title = details.get("title", "")
        video_url = f"https://www.youtube.com/watch?v={video_id}"
        if video_id in selected_ids or not (
            video_url in answer_urls
            or video_url in answer
            or video_id in answer
            or (title and title in answer)
        ):
            continue
        selected.append(
            {
                "video_id": video_id,
                "title": title,
                "channel": details.get("channel", ""),
                "url": f"https://www.youtube.com/watch?v={video_id}",
                "details": details,
            }
        )
    return selected


def make_reply(question: str, agent_messages: list) -> dict:
    """질문과 전체 에이전트 기록을 보내 답변과 표시 정보를 만듭니다."""
    result = create_schedule_agent().invoke(
        {
            "messages": agent_messages
            + [{"role": "user", "content": question}]
        }
    )
    updated_agent_messages = result["messages"]
    answer = _content_text(updated_agent_messages[-1].content)
    current_turn_messages = updated_agent_messages[len(agent_messages) :]
    tools = _collect_tool_trace(current_turn_messages)
    full_history_tools = _collect_tool_trace(updated_agent_messages)
    videos = _selected_videos(full_history_tools, answer)
    return {
        "answer": answer,
        "agent_messages": updated_agent_messages,
        "tools": tools,
        "videos": videos,
    }


def _render_assistant_content(message: dict) -> None:
    """답변, 영상, 도구 내역을 assistant 말풍선에 표시합니다."""
    st.markdown(message["content"])

    for video in message.get("videos", []):
        st.write(video.get("title", "YouTube 영상"))
        if video.get("channel"):
            st.caption(video["channel"])
        st.video(video["url"])

        details = video.get("details", {})
        if details:
            view_count = details.get("view_count")
            duration = details.get("duration")
            if view_count or duration:
                st.caption(f"조회수: {view_count or '정보 없음'} · 길이: {duration or '정보 없음'}")

    tools = message.get("tools", [])
    if tools:
        with st.expander("사용한 도구"):
            for item in tools:
                st.markdown(f"**{item['name']}**")
                st.write("인자:", item["args"])
                st.code(item["result"] or "응답 없음")


st.set_page_config(page_title="내 일정과 공부 도우미", page_icon=":material/event:")
st.title("내 일정과 공부 도우미")
st.caption("공휴일, 할 일, 공부 영상을 도구로 찾아 답합니다.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent_messages" not in st.session_state:
    st.session_state.agent_messages = []

with st.chat_message("assistant"):
    st.markdown("공휴일, 할 일, 공부할 영상을 물으면 답합니다.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            _render_assistant_content(message)
        else:
            st.markdown(message["content"])

question = st.chat_input("예: 이번 달 공휴일에 볼 면접 준비 영상 하나 찾아 줘")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("답을 만들고 있습니다"):
            reply = make_reply(question, st.session_state.agent_messages)
        assistant_message = {
            "role": "assistant",
            "content": reply["answer"],
            "videos": reply["videos"],
            "tools": reply["tools"],
        }
        _render_assistant_content(assistant_message)

    st.session_state.agent_messages = reply["agent_messages"]
    st.session_state.messages.append(assistant_message)
