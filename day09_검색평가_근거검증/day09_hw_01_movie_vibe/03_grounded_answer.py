"""검색된 영화 Document만 근거로 답변하는 영화 RAG 함수."""

import runpy
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage


HERE = Path(__file__).resolve().parent
ENV_PATH = HERE.parent / ".env"
VECTOR_SEARCH_SCRIPT = HERE / "02_vector_search.py"

SYSTEM_PROMPT = """너는 제공된 영화 문서만 근거로 사용자의 질문에 답하는 도우미다.

규칙:
- 답변은 질문과 함께 제공된 영화 문서의 내용만 근거로 작성한다.
- 학습한 지식, 이전 대화, 외부 정보로 빈 내용을 보충하거나 추측하지 않는다.
- 문서에 명시되지 않은 사실은 영화 제목, 장르, 감독, 출연진만으로 추론하지 않는다.
- 사실을 말하는 문장마다 문장 끝에 근거 문서 번호를 붙인다.
- 근거 번호는 제공된 문서의 번호와 정확히 일치시킨다.
- 여러 문서가 한 문장을 뒷받침하면 [근거: 1, 2]처럼 모두 적는다.
- 질문에 답할 근거가 전혀 없으면 아래 문장만 그대로 출력한다.
  제공된 영화 문서만으로는 답변할 수 없습니다.
- 질문의 일부만 문서로 답할 수 있으면 근거가 있는 내용만 답하고, 확인할 수 없는 부분은 알 수 없다고 밝힌다. 각 답변 문장에는 근거 번호를 붙인다.
- 한국어로 간결하게 답한다."""

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "질문:\n{question}\n\n검색된 영화 문서:\n{context}"),
    ]
)


def format_context(documents: list[Document]) -> str:
    """검색 순서대로 영화 문서에 인용 번호를 붙입니다."""
    return "\n\n".join(
        f"[영화 문서 {number}]\n{document.page_content}"
        for number, document in enumerate(documents, start=1)
    )


@lru_cache(maxsize=1)
def make_answer_model() -> ChatUpstage:
    """지정된 .env의 키로 Solar Mini를 한 번 만들어 재사용합니다."""
    api_key = dotenv_values(ENV_PATH).get("UPSTAGE_API_KEY")
    if not api_key:
        raise ValueError(f"{ENV_PATH}에 UPSTAGE_API_KEY가 없습니다.")
    return ChatUpstage(
        model="solar-mini-4-5",
        api_key=api_key,
        base_url="https://api.upstage.ai/v1",
    )


def answer_with_evidence(question: str, documents: list[Document]) -> str:
    """주어진 영화 Document만 근거로 답하고 문장마다 인용 번호를 붙입니다."""
    if not documents:
        return "제공된 영화 문서만으로는 답변할 수 없습니다."

    chain = ANSWER_PROMPT | make_answer_model()
    response = chain.invoke(
        {
            "question": question,
            "context": format_context(documents),
        }
    )
    return response.content


@lru_cache(maxsize=1)
def _load_search_function():
    """2단계 검색 함수를 불러와 반복 호출에서 저장소를 재사용합니다."""
    namespace = runpy.run_path(str(VECTOR_SEARCH_SCRIPT))
    return namespace["search_movies"]


def rag_answer_with_context(
    question: str, k: int = 3
) -> tuple[str, list[tuple[Document, float]]]:
    """답변과 그 답변에 사용한 순위별 검색 문서 및 relevance 점수를 돌려줍니다."""
    search_movies = _load_search_function()
    scored_documents = search_movies(question, k=k)
    documents = [document for document, _score in scored_documents]
    return answer_with_evidence(question, documents), scored_documents


def rag_answer(question: str, k: int = 3) -> str:
    """의미 검색 상위 k편을 근거 답변 함수에 전달합니다."""
    answer, _scored_documents = rag_answer_with_context(question, k=k)
    return answer


def main() -> None:
    question = input("영화 질문을 입력하세요: ").strip()
    if question:
        print(rag_answer(question))


if __name__ == "__main__":
    main()
