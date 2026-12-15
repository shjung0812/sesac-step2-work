"""저장된 영화 RAG 실행 결과를 같은 문맥으로 Jev 평가하고 결과를 저장합니다."""

import json
import os
import runpy
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from dotenv import dotenv_values


HERE = Path(__file__).resolve().parent
WORK_DIR = HERE
SHARED_DIR = WORK_DIR.parent
GOLDEN_PATH = WORK_DIR / "outputs" / "movie_goldens.jsonl"
LLM_RESULT_PATH = WORK_DIR / "outputs" / "movie_rag_baseline.json"
RESULT_PATH = WORK_DIR / "outputs" / "movie_rag_baseline_jev.json"
ENV_PATH = SHARED_DIR / ".env"

sys.path.insert(0, str(SHARED_DIR))

from eval_tools import METRIC_NAMES  # noqa: E402
from jev_tools import jev_check, make_jev  # noqa: E402


def load_goldens() -> list[dict]:
    """영화 골든 JSONL에 평가 도구용 문항 번호와 답변 가능 여부를 덧붙입니다."""
    rows = [
        json.loads(line)
        for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [
        {
            **row,
            "id": number,
            "in_doc": row["additional_metadata"]["answerable"],
        }
        for number, row in enumerate(rows, start=1)
    ]


def load_documents_by_id() -> dict[int, object]:
    """원본 영화 Document에서 검색 결과를 같은 순서로 복원합니다."""
    namespace = runpy.run_path(str(HERE / "01_make_documents.py"))
    documents = namespace["load_movie_documents"]()
    return {int(document.metadata["id"]): document for document in documents}


def _mean(scores: pd.DataFrame, question_ids: set[int], metric: str):
    values = scores.loc[
        scores["문항"].isin(question_ids) & (scores["지표"] == metric), "점수"
    ]
    value = values.mean()
    return None if pd.isna(value) else float(value)


def evaluate_movie_goldens_with_jev() -> dict:
    """기존 baseline 답변과 검색 문맥에 Jev 6지표를 적용하고 결과를 저장합니다."""
    if not GOLDEN_PATH.exists():
        raise FileNotFoundError(f"골든셋 파일이 없습니다: {GOLDEN_PATH}")
    if not LLM_RESULT_PATH.exists():
        raise FileNotFoundError(f"먼저 판사 모델 baseline을 실행해야 합니다: {LLM_RESULT_PATH}")

    timely_key = dotenv_values(ENV_PATH).get("TIMELY_API_KEY")
    if not timely_key:
        raise ValueError(f"지정한 .env에 TIMELY_API_KEY가 없습니다: {ENV_PATH}")
    os.environ["TIMELY_API_KEY"] = timely_key

    goldens = load_goldens()
    baseline = json.loads(LLM_RESULT_PATH.read_text(encoding="utf-8"))
    baseline_rows = {}
    for row in baseline["문항별"]:
        baseline_rows.setdefault(row["문항"], row)

    documents_by_id = load_documents_by_id()
    answers = []
    docs_list = []
    ranked_sources = []
    for golden in goldens:
        question_id = golden["id"]
        baseline_row = baseline_rows[question_id]
        answers.append(baseline_row["RAG 답변"])
        sources = baseline_row["검색된 영화"]
        docs = []
        for source in sources:
            movie_id = int(source["movie_id"])
            document = documents_by_id[movie_id]
            if document.metadata["title"] != source["title"]:
                raise ValueError(f"문항 {question_id}의 검색 영화 ID와 제목이 맞지 않습니다.")
            docs.append(document)
        docs_list.append(docs)
        ranked_sources.append(sources)

    scores = jev_check(goldens, answers, docs_list, jev=make_jev(), tries=3, wait=30)
    question_by_id = {row["id"]: row for row in goldens}
    rows = []
    for score_row in scores.to_dict(orient="records"):
        question_id = int(score_row["문항"])
        golden = question_by_id[question_id]
        metadata = golden["additional_metadata"]
        row = {
            **score_row,
            "질문": golden["input"],
            "질문 유형": metadata["question_type"],
            "답변 가능": metadata["answerable"],
            "RAG 답변": answers[question_id - 1],
            "검색된 영화": ranked_sources[question_id - 1],
        }
        rows.append(row)

    answerable_ids = {
        row["id"] for row in goldens if row["additional_metadata"]["answerable"]
    }
    outside_ids = {
        row["id"] for row in goldens if not row["additional_metadata"]["answerable"]
    }
    type_ids = defaultdict(set)
    for golden in goldens:
        if golden["in_doc"]:
            type_ids[golden["additional_metadata"]["question_type"]].add(golden["id"])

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
            "RAG 실행": "판사 모델 baseline에 저장된 답변과 검색 결과를 재사용",
            "판정 모델": "Jev (Timely Router)",
            "문서 안 질문 지표": METRIC_NAMES,
            "문서 밖 질문 지표": ["Answer Correctness"],
        },
        "문항 수": len(goldens),
        "점수 기록 수": len(rows),
        "평균": {
            "문서 안 질문 40개": {
                metric: _mean(scores, answerable_ids, metric) for metric in METRIC_NAMES
            },
            "문서 밖 질문 2개": {
                "Answer Correctness": _mean(scores, outside_ids, "Answer Correctness")
            },
        },
        "질문 유형별 평균": {
            question_type: {
                metric: _mean(scores, ids, metric) for metric in METRIC_NAMES
            }
            for question_type, ids in type_ids.items()
        },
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
    result = evaluate_movie_goldens_with_jev()
    print(f"골든 문항 수: {result['문항 수']}")
    print(f"저장한 점수 기록 수: {result['점수 기록 수']}")
    print("평균:")
    print(json.dumps(result["평균"], ensure_ascii=False, indent=2))
    print(f"결과 저장: {RESULT_PATH}")


if __name__ == "__main__":
    main()
