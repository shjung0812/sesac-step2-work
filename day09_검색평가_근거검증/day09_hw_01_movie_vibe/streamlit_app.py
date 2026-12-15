"""9단계에서 고른 검색 설정을 사용하는 근거 기반 영화 대화 화면."""

import runpy
from pathlib import Path

import streamlit as st


HERE = Path(__file__).resolve().parent
NOTICE = "This product uses the TMDB API but is not endorsed or certified by TMDB."
REFUSAL_PHRASES = (
    "제공된 영화 문서만으로는 답변할 수 없습니다",
    "영화 문서만으로는 답변할 수 없습니다",
    "영화 문서만으로는 확인할 수 없습니다",
    "제공된 영화 문서에서 답변할 수 없습니다",
)
STANDARD_REFUSAL = "제공된 영화 문서만으로는 답변할 수 없습니다."


@st.cache_resource
def load_answer_function():
    """평가에서 선택한 9단계 답 함수를 한 번 불러 재사용합니다."""
    namespace = runpy.run_path(str(HERE / "09_search_settings.py"))
    return namespace["answer_with_selected_setting"]


def make_reply(messages: list[dict]) -> tuple[str, list]:
    """마지막 질문으로 선택 검색 설정을 실행해 답과 근거 Document를 돌려줍니다."""
    question = messages[-1]["content"]
    answer, documents = load_answer_function()(question)
    if is_unanswerable(answer):
        return STANDARD_REFUSAL, []
    return answer, documents


def is_unanswerable(answer: str) -> bool:
    """근거가 없다는 답이면 문서 카드를 숨깁니다."""
    if any(phrase in answer for phrase in REFUSAL_PHRASES):
        return True
    no_evidence = any(
        phrase in answer
        for phrase in ("제공된 영화 문서만으로는", "제공된 영화 문서에서")
    )
    refusal = any(phrase in answer for phrase in ("답할 수 없습니다", "답변할 수 없습니다", "확인할 수 없습니다"))
    return no_evidence and refusal


def _poster_url(poster_path: str | None) -> str | None:
    if not poster_path:
        return None
    return f"https://image.tmdb.org/t/p/w342{poster_path}"


def _release_date(value) -> str:
    return value.isoformat() if hasattr(value, "isoformat") else str(value or "정보 없음")


def movie_card_data(document, rank: int) -> dict:
    """Document를 대화 기록에 보관할 간단한 영화 카드 자료로 바꿉니다."""
    metadata = document.metadata
    return {
        "rank": rank,
        "title": metadata.get("title", "제목 없음"),
        "original_title": metadata.get("original_title", ""),
        "release_date": _release_date(metadata.get("release_date")),
        "genres": metadata.get("genres", []),
        "original_language": metadata.get("original_language", ""),
        "vote_average": metadata.get("vote_average"),
        "vote_count": metadata.get("vote_count"),
        "poster_url": _poster_url(metadata.get("poster_path")),
        "page_content": document.page_content,
    }


def render_movie_cards(cards: list[dict]) -> None:
    """검색 순위와 근거 번호를 보이는 영화 카드들을 그립니다."""
    for card in cards:
        with st.container(border=True):
            poster, details = st.columns([1, 3])
            with poster:
                if card["poster_url"]:
                    st.image(card["poster_url"], width=112)
            with details:
                st.markdown(f"**근거 {card['rank']} · {card['title']}**")
                if card["original_title"]:
                    st.caption(card["original_title"])
                genres = ", ".join(card["genres"])
                release_date = card["release_date"]
                if release_date == "정보 없음":
                    st.caption(f"장르: {genres or '정보 없음'}")
                else:
                    st.caption(f"개봉일: {release_date} · 장르: {genres or '정보 없음'}")
                rating = card["vote_average"]
                if rating is not None:
                    count = card["vote_count"]
                    count_text = f" · 투표 수 {count:,}" if count is not None else ""
                    st.caption(f"평점 {float(rating):.1f}/10{count_text}")
            with st.expander(f"근거 문서 {card['rank']} 보기"):
                st.text(card["page_content"])


st.set_page_config(page_title="2026 영화 안내", page_icon=":material/chat:")
st.title("2026 개봉 영화 안내")
st.caption("영화 문서만 근거로 답하고, 확인할 수 없는 내용은 분명히 알립니다.")

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown("줄거리, 장르, 감독, 출연진이나 영화 정보에 관해 물어보세요.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            unanswerable = message.get("unanswerable") or is_unanswerable(message["content"])
            st.markdown(STANDARD_REFUSAL if unanswerable else message["content"])
            if unanswerable:
                st.info("검색된 영화 문서에서 질문의 답을 확인하지 못해 근거 카드를 표시하지 않습니다.")
            elif message.get("movies"):
                render_movie_cards(message["movies"])
        else:
            st.markdown(message["content"])

question = st.chat_input("예: 브리더에는 누가 출연하나요?")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("영화 문서를 찾고 근거를 확인합니다"):
            answer, documents = make_reply(st.session_state.messages)
        unanswerable = is_unanswerable(answer)
        cards = (
            []
            if unanswerable
            else [movie_card_data(document, rank) for rank, document in enumerate(documents, start=1)]
        )
        st.markdown(answer)
        if unanswerable:
            st.info("검색된 영화 문서에서 질문의 답을 확인하지 못해 근거 카드를 표시하지 않습니다.")
        else:
            render_movie_cards(cards)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "unanswerable": unanswerable,
            "movies": cards,
        }
    )

st.caption(NOTICE)
