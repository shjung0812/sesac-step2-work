"""영화 RAG 골든셋을 실행하고 DeepEval RAGAS 6지표 결과를 저장합니다."""

import json
import os
import runpy
import sys
from pathlib import Path

import pandas as pd
from dotenv import dotenv_values


HERE = Path(__file__).resolve().parent
WORK_DIR = HERE
SHARED_DIR = WORK_DIR.parent
GOLDEN_PATH = WORK_DIR / "outputs" / "movie_goldens.jsonl"
RESULT_PATH = WORK_DIR / "outputs" / "movie_rag_baseline.json"
ENV_PATH = SHARED_DIR / ".env"

sys.path.insert(0, str(SHARED_DIR))

from eval_tools import METRIC_NAMES, SolarJudge, run_goldens, six_metrics  # noqa: E402


def load_goldens() -> list[dict]:
    """영화 골든 JSONL을 읽고 평가 도구가 요구하는 id/in_doc를 덧붙입니다."""
    rows = [
        json.loads(line)
        for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    normalized = []
    for number, row in enumerate(rows, start=1):
        metadata = row.get("additional_metadata", {})
        if "answerable" not in metadata:
            raise ValueError(f"골든 {number}에 additional_metadata.answerable이 없습니다.")
        normalized.append(
            {
                **row,
                "id": number,
                "in_doc": metadata["answerable"],
            }
        )
    return normalized


def load_rag_function():
    """영화 근거 답변 모듈에서 답과 실제 검색 문서를 돌려주는 함수를 읽습니다."""
    namespace = runpy.run_path(str(HERE / "03_grounded_answer.py"))
    return namespace["rag_answer_with_context"]


def load_movie_ids_by_title() -> dict[str, int]:
    """검색 Document에 없는 별도 벡터 행 ID를 원본 Document에서 제목으로 찾습니다."""
    namespace = runpy.run_path(str(HERE / "01_make_documents.py"))
    documents = namespace["load_movie_documents"]()
    return {document.metadata["title"]: document.metadata["id"] for document in documents}


def _json_safe(value):
    """NaN/NA를 표준 JSON에서 허용되는 null로 바꿉니다."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    missing = pd.isna(value)
    try:
        if bool(missing):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        return _json_safe(value.item())
    return value


def _means(scores: pd.DataFrame, goldens: list[dict]) -> dict:
    answerable_ids = {
        row["id"] for row in goldens if row["additional_metadata"]["answerable"]
    }
    outside_ids = {
        row["id"] for row in goldens if not row["additional_metadata"]["answerable"]
    }
    answerable = scores[scores["문항"].isin(answerable_ids)]
    outside = scores[scores["문항"].isin(outside_ids)]
    return {
        "문서 안 질문 40개": {
            metric: _json_safe(answerable.loc[answerable["지표"] == metric, "점수"].mean())
            for metric in METRIC_NAMES
        },
        "문서 밖 질문 2개": {
            "Answer Correctness": _json_safe(
                outside.loc[outside["지표"] == "Answer Correctness", "점수"].mean()
            )
        },
    }


def evaluate_movie_goldens() -> dict:
    """골든 질문을 RAG에 넣고 지표별 점수/이유와 평균을 저장합니다."""
    if not GOLDEN_PATH.exists():
        raise FileNotFoundError(f"골든셋 파일이 없습니다: {GOLDEN_PATH}")

    api_key = dotenv_values(ENV_PATH).get("UPSTAGE_API_KEY")
    if not api_key:
        raise ValueError(f"지정한 .env에 UPSTAGE_API_KEY가 없습니다: {ENV_PATH}")
    os.environ["UPSTAGE_API_KEY"] = api_key

    goldens = load_goldens()
    rag = load_rag_function()
    movie_ids_by_title = load_movie_ids_by_title()
    answers = []
    docs_list = []
    ranked_sources = []

    for golden in goldens:
        answer, scored_documents = rag(golden["input"], k=3)
        answers.append(answer)
        docs = [document for document, _score in scored_documents]
        docs_list.append(docs)
        ranked_sources.append(
            [
                {
                    "movie_id": document.metadata.get("id")
                    or movie_ids_by_title.get(document.metadata.get("title")),
                    "title": document.metadata.get("title"),
                    "relevance": float(score),
                }
                for document, score in scored_documents
            ]
        )

    judge = SolarJudge()
    scores = run_goldens(goldens, answers, docs_list, six_metrics(judge), max_concurrent=3)

    question_by_id = {row["id"]: row for row in goldens}
    rows = []
    for score_row in scores.to_dict(orient="records"):
        question_id = int(score_row["문항"])
        golden = question_by_id[question_id]
        metadata = golden.get("additional_metadata", {})
        row = {
            **score_row,
            "질문": golden["input"],
            "질문 유형": metadata.get("question_type"),
            "답변 가능": metadata.get("answerable"),
            "RAG 답변": answers[question_id - 1],
            "검색된 영화": ranked_sources[question_id - 1],
        }
        rows.append({key: _json_safe(value) for key, value in row.items()})

    refusal_results = [
        {
            "문항": row["id"],
            "질문": row["input"],
            "기대 답변": row["expected_output"],
            "실제 답변": answers[row["id"] - 1],
            "확인 불가 답변 일치": answers[row["id"] - 1].strip()
            == row["expected_output"].strip(),
        }
        for row in goldens
        if not row["in_doc"]
    ]

    result = {
        "평가 설정": {
            "검색": "의미 검색 상위 3편",
            "판정 모델": "solar-pro-4 (JSON 형식 오류 시 solar-mini-4-5 재시도)",
            "문서 안 질문 지표": METRIC_NAMES,
            "문서 밖 질문 지표": ["Answer Correctness"],
        },
        "문항 수": len(goldens),
        "점수 기록 수": len(rows),
        "평균": _means(scores, goldens),
        "문서 밖 거절 확인": refusal_results,
        "문항별": rows,
    }

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    result = evaluate_movie_goldens()
    print(f"골든 문항 수: {result['문항 수']}")
    print(f"저장한 점수 기록 수: {result['점수 기록 수']}")
    print("평균:")
    print(json.dumps(result["평균"], ensure_ascii=False, indent=2))
    print("문서 밖 거절:")
    for row in result["문서 밖 거절 확인"]:
        print(f"{row['문항']}. 일치={row['확인 불가 답변 일치']} | {row['실제 답변']}")
    print(f"결과 저장: {RESULT_PATH}")


if __name__ == "__main__":
    main()
