"""Parse the youth welfare PDF into element-level LangChain Documents."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_upstage import UpstageDocumentParseLoader


BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "data" / "youth_welfare_2026.pdf"
OUTPUT_PATH = BASE_DIR / "outputs" / "parsed_elements.json"


class _TextExtractor(HTMLParser):
    """Convert parser HTML into text for finding printed page and section labels."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        if data.strip():
            self.parts.append(data.strip())

    def text(self) -> str:
        return " ".join(self.parts)


def html_to_text(value: str) -> str:
    extractor = _TextExtractor()
    extractor.feed(value)
    return unescape(extractor.text())


def find_printed_page(elements: list[Document]) -> int | None:
    """Find the original booklet page number from the footer or folio text."""
    footer_texts = [
        html_to_text(doc.page_content)
        for doc in elements
        if doc.metadata.get("category") == "footer"
    ]
    page_patterns = (
        re.compile(r"(\d{1,3})\s*2026\s*나에게\s*힘이\s*되는\s*복지서비스"),
        re.compile(r"청년층\s*(\d{1,3})"),
    )
    for text in footer_texts:
        for pattern in page_patterns:
            match = pattern.search(text)
            if match:
                return int(match.group(1))

    # The page number is sometimes a separate paragraph from the footer label.
    page_text = " ".join(html_to_text(doc.page_content) for doc in elements)
    for pattern in page_patterns:
        match = pattern.search(page_text)
        if match:
            return int(match.group(1))
    return None


def find_section(elements: list[Document]) -> str | None:
    """Read a section label such as 고용지원 from the page header."""
    pattern = re.compile(r"\b\d{1,2}\s*(고용지원|주거지원|주거대출)\b")
    ordered = sorted(
        elements,
        key=lambda doc: 0 if doc.metadata.get("category") == "header" else 1,
    )
    page_text = " ".join(html_to_text(doc.page_content) for doc in ordered)
    match = pattern.search(page_text)
    return match.group(1) if match else None


def attach_page_and_section(elements: list[Document]) -> list[Document]:
    """Attach original page and section metadata to each parsed element."""
    by_upstage_page: dict[int, list[Document]] = defaultdict(list)
    for doc in elements:
        if "page" not in doc.metadata:
            raise ValueError("파서 결과 요소에 PDF 쪽 metadata['page']가 없습니다.")
        by_upstage_page[int(doc.metadata["page"])].append(doc)

    page_info: dict[int, tuple[int, int, str | None]] = {}
    current_section: str | None = None
    for pdf_page, upstage_page in enumerate(sorted(by_upstage_page), start=1):
        page_elements = by_upstage_page[upstage_page]
        found_section = find_section(page_elements)
        if found_section:
            current_section = found_section

        printed_page = find_printed_page(page_elements)
        if printed_page is None:
            raise ValueError(
                f"PDF {pdf_page}쪽에서 책자 원본 쪽 번호를 찾지 못했습니다. "
                "파싱된 footer/페이지 텍스트를 확인해 주세요."
            )
        page_info[upstage_page] = (printed_page, pdf_page, current_section)

    for doc in elements:
        upstage_page = int(doc.metadata["page"])
        printed_page, pdf_page, section = page_info[upstage_page]
        doc.metadata["upstage_page"] = upstage_page
        doc.metadata["pdf_page"] = pdf_page
        doc.metadata["page"] = printed_page
        doc.metadata["section"] = section
        doc.metadata["element_type"] = doc.metadata.get("category", "unknown")
    return elements


def parse_pdf() -> list[Document]:
    # Reads UPSTAGE_API_KEY from the day08 folder's .env without printing it.
    load_dotenv()
    loader = UpstageDocumentParseLoader(
        str(PDF_PATH),
        split="element",
        output_format="html",
        ocr="auto",
        coordinates=True,
    )
    return attach_page_and_section(loader.load())


def save_elements(elements: list[Document]) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload: list[dict[str, Any]] = [
        {"page_content": doc.page_content, "metadata": doc.metadata}
        for doc in elements
    ]
    OUTPUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    elements = parse_pdf()
    save_elements(elements)
    categories: dict[str, int] = defaultdict(int)
    for doc in elements:
        categories[str(doc.metadata["element_type"])] += 1

    print(f"요소 수: {len(elements)}")
    print(
        f"원본 쪽 범위: {min(doc.metadata['page'] for doc in elements)}~"
        f"{max(doc.metadata['page'] for doc in elements)}"
    )
    sections = sorted({str(doc.metadata["section"]) for doc in elements})
    print(f"절 이름: {', '.join(sections)}")
    print(f"요소 종류별 개수: {dict(sorted(categories.items()))}")
    print(f"저장 위치: {OUTPUT_PATH.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
