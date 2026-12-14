"""2026년 개봉 영화를 질문으로 찾는 대화 화면.

이 폴더에서 실행합니다: uv run python -m streamlit run streamlit_app.py
"""

import json

import streamlit as st
from dotenv import load_dotenv
from langchain_upstage import ChatUpstage

from recommend_movies import recommend_movies


load_dotenv()

NOTICE = "This product uses the TMDB API but is not endorsed or certified by TMDB."


@st.cache_resource
def load_llm() -> ChatUpstage:
    """조건 추출과 추천 답 생성에 함께 쓸 Solar 모델."""
    return ChatUpstage(
        model="solar-mini-4-5",
        base_url="https://api.upstage.ai/v1",
    )


def make_reply(question: str) -> dict:
    """질문 하나를 받아 추천 답, 조건, 영화 목록을 돌려줍니다."""
    return recommend_movies(question, chat_model=load_llm())


def describe_conditions(conditions: dict) -> str:
    parts = []

    if conditions.get("semantic_query"):
        parts.append(f"취향: {conditions['semantic_query']}")

    genres = conditions.get("genre_names", [])
    if genres:
        joiner = " 또는 " if conditions.get("genre_match") == "any" else " 그리고 "
        parts.append(f"장르: {joiner.join(genres)}")

    rating = conditions.get("min_vote_average")
    if rating is not None:
        parts.append(f"평점 {rating:g} 이상")

    month_from = conditions.get("release_month_from")
    month_to = conditions.get("release_month_to")
    month_after = conditions.get("release_month_after")
    if month_from is not None and month_to is not None:
        parts.append(f"{month_from}~{month_to}월 개봉")
    elif month_after is not None:
        parts.append(f"{month_after}월 이후 개봉")
    elif month_from is not None:
        parts.append(f"{month_from}월부터 개봉")
    elif month_to is not None:
        parts.append(f"{month_to}월까지 개봉")

    return " · ".join(parts) if parts else "별도 metadata 조건 없음"


def render_assistant_result(result: dict) -> None:
    st.markdown(result.get("answer", "추천 결과를 만들지 못했습니다."))

    conditions = result.get("conditions", {})
    with st.expander("뽑은 검색 조건"):
        st.write(describe_conditions(conditions))
        if conditions.get("semantic_query") is None:
            st.caption("의미 검색 문장은 없어 기본 검색어 ‘영화 추천’을 사용했습니다.")

    for movie in result.get("recommendations", []):
        with st.container(border=True):
            st.markdown(f"#### {movie['title']}")
            genres = " · ".join(movie["genre_names"])
            st.caption(
                f"{movie['release_date']}  |  {genres}  |  평점 {movie['vote_average']:g}"
            )
            st.write(movie["reason"])


def render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            render_assistant_result(message["result"])
        else:
            st.markdown(message["content"])


st.set_page_config(page_title="2026 영화 찾기", page_icon=":material/movie:")
st.title("2026 개봉 영화 찾기")
st.caption("질문에 맞는 영화를 찾고 추천 이유와 조건을 함께 보여 줍니다.")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.chat_message("assistant"):
    st.markdown("보고 싶은 영화의 이야기와 조건을 입력합니다.")

for message in st.session_state.messages:
    render_message(message)

question = st.chat_input("예: 봄에 개봉한 로맨스 영화 추천해 줘")
if question:
    user_message = {"role": "user", "content": question}
    st.session_state.messages.append(user_message)
    render_message(user_message)

    with st.chat_message("assistant"):
        with st.spinner("조건을 확인하고 영화를 찾고 있습니다"):
            result = make_reply(question)
        render_assistant_result(result)

    st.session_state.messages.append({"role": "assistant", "result": result})

st.divider()
st.caption(f"데이터 출처: TMDB. {NOTICE}")
