"""Streamlit chat UI for the youth welfare RAG answer function.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import re

import streamlit as st

from answer_question import answer_question


CITATION_PATTERN = re.compile(r"\s*\[근거:\s*([^\]]+)\]")


def make_reply(messages):
    """Pass the latest question to the RAG answer function and format its citation."""
    reply = answer_question(messages[-1]["content"])
    return CITATION_PATTERN.sub(r"\n\n**근거: 안내서 \1**", reply)


st.set_page_config(page_title="청년 복지 안내",   # 브라우저 탭에 보이는 제목
                   page_icon=":material/chat:")  # 브라우저 탭에 보이는 아이콘
st.title("청년 복지서비스 안내")
st.caption("답변은 안내서 검색 결과를 근거로 하며, 근거의 원본 쪽 번호를 표시합니다.")

if "messages" not in st.session_state:
    st.session_state.messages = []  # 대화 기록. role 은 user 또는 assistant 입니다

with st.chat_message("assistant"):  # 말풍선을 쓰는 쪽. assistant 는 답, user 는 질문입니다
    st.markdown("청년 고용, 주거 지원에 관해 궁금한 것을 입력합니다.")

for message in st.session_state.messages:  # 화면이 다시 그려질 때 지난 대화를 다시 보입니다
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("예: 청년월세 지원은 얼마까지 받을 수 있어?")  # 입력 칸에 흐리게 보이는 안내 글
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("답을 만들고 있습니다"):
            reply = make_reply(st.session_state.messages)
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
