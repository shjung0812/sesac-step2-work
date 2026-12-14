"""Answer a question using only retrieved youth welfare chunks."""

from __future__ import annotations

from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_upstage import ChatUpstage

from search_chunks import search_chunks


SYSTEM_PROMPT = """너는 청년 복지서비스 안내서에 근거해 답하는 도우미다.
검색 문서의 내용만 근거로 한국어 두세 문장으로 답한다.
문서에서 답을 확인할 수 없으면 안내서 검색 결과만으로는 확인하기 어렵다고 말한다.
답변 끝에는 실제로 사용한 문서의 원본 쪽 번호만 [근거: 20쪽] 형식으로 붙인다.
검색 문서에 없는 쪽 번호나 내용을 만들지 않는다."""

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            "질문: {question}\n\n검색 문서:\n{context}",
        ),
    ]
)


@lru_cache(maxsize=1)
def load_llm() -> ChatUpstage:
    """Create the Solar chat model once for repeated questions."""
    return ChatUpstage(
        model="solar-mini-4-5",
        base_url="https://api.upstage.ai/v1",
    )


def format_context(documents: list[Document]) -> str:
    """Add source page and service labels to each retrieved chunk."""
    blocks = []
    for number, doc in enumerate(documents, start=1):
        blocks.append(
            f"[검색 문서 {number}]\n"
            f"원본 쪽: {doc.metadata['page']}쪽\n"
            f"지원사업: {doc.metadata['service_title']}\n"
            f"본문:\n{doc.page_content}"
        )
    return "\n\n".join(blocks)


def answer_question(question: str) -> str:
    """Search for relevant chunks and answer with original page citations."""
    load_dotenv()
    results = search_chunks(question, k=3)
    if not results:
        return "안내서 검색 결과에서 관련 정보를 찾지 못했습니다."

    documents = [doc for doc, _ in results]
    response = (ANSWER_PROMPT | load_llm()).invoke(
        {
            "question": question,
            "context": format_context(documents),
        }
    )
    return response.content


def main() -> None:
    question = "국민취업지원제도 Ⅰ유형에서 부양가족이 없는 참여자가 받는 구직촉진수당은 한 달에 얼마입니까?"
    print(answer_question(question))


if __name__ == "__main__":
    main()
