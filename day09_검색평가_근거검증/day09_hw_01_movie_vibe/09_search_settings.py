"""4가지 검색 설정을 평가하고 선택 설정 답변 함수를 제공합니다."""

import json
import os
import runpy
import sys
import time
from functools import lru_cache
from pathlib import Path

import pandas as pd
from dotenv import dotenv_values


HERE = Path(__file__).resolve().parent
SHARED_DIR = HERE.parent
ENV_PATH = SHARED_DIR / ".env"
GOLDEN_PATH = HERE / "outputs" / "movie_goldens.jsonl"
BASELINE_JEV_PATH = HERE / "outputs" / "movie_rag_baseline_jev.json"
BASELINE_JUDGE_PATH = HERE / "outputs" / "movie_rag_baseline.json"
RESULT_PATH = HERE / "outputs" / "movie_search_settings_jev.json"
FINAL_JUDGE_PATH = HERE / "outputs" / "movie_search_settings_final_judge.json"

SETTINGS = ["기법 없음", "하이브리드만", "리랭킹만", "둘 다"]
METRIC_NAMES = [
    "Faithfulness",
    "Answer Relevancy",
    "Answer Correctness",
    "Context Precision",
    "Context Recall",
    "Context Relevancy",
]
REFUSAL = "제공된 영화 문서만으로는 답변할 수 없습니다."

sys.path.insert(0, str(SHARED_DIR))
from eval_tools import SolarJudge, run_goldens, six_metrics  # noqa: E402
from jev_tools import jev_check, make_jev  # noqa: E402


@lru_cache(maxsize=None)
def _namespace(filename: str) -> dict:
    """단계별 함수 모듈을 한 번 불러 캐시합니다."""
    return runpy.run_path(str(HERE / filename))


def _load_exact_env() -> None:
    """지정된 9일차 .env 값만 평가 모델 환경 변수에 설정합니다."""
    values = dotenv_values(ENV_PATH)
    for name in ("UPSTAGE_API_KEY", "TIMELY_API_KEY"):
        value = values.get(name)
        if value:
            os.environ[name] = value


def load_goldens() -> list[dict]:
    """골든셋에 평가 도구가 쓰는 문항 ID와 답변 가능 여부를 붙입니다."""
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


def _json_safe(value):
    """날짜와 결측 점수를 표준 JSON 값으로 바꿉니다."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if hasattr(value, "isoformat") and not isinstance(value, str):
        return value.isoformat()
    if hasattr(value, "item"):
        return _json_safe(value.item())
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _save_result(result: dict) -> None:
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(
        json.dumps(_json_safe(result), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def _mean(scores: pd.DataFrame, metric: str, question_ids: set[int] | None = None):
    selected = scores[scores["지표"] == metric]
    if question_ids is not None:
        selected = selected[selected["문항"].isin(question_ids)]
    mean = selected["점수"].mean()
    return None if pd.isna(mean) else float(mean)


def _mean_by_type(scores: pd.DataFrame, goldens: list[dict]) -> dict:
    ids_by_type: dict[str, set[int]] = {}
    for golden in goldens:
        if golden["in_doc"]:
            question_type = golden["additional_metadata"]["question_type"]
            ids_by_type.setdefault(question_type, set()).add(golden["id"])
    return {
        question_type: {
            metric: _mean(scores, metric, question_ids)
            for metric in METRIC_NAMES
        }
        for question_type, question_ids in ids_by_type.items()
    }


def _movie_ids_by_title() -> dict[str, int]:
    documents = _namespace("01_make_documents.py")["load_movie_documents"]()
    return {
        document.metadata["title"]: int(document.metadata["id"])
        for document in documents
    }


def _score_documents(question: str, setting: str, movie_filter: dict | None):
    """해당 설정에서 필터를 적용해 검색하고 상위 3개 Document를 돌려줍니다."""
    semantic_search = _namespace("02_vector_search.py")["search_movies"]
    hybrid_search = _namespace("07_hybrid_search.py")["search_movies_hybrid"]
    rerank = _namespace("08_rerank.py")["rerank_documents"]

    if setting == "기법 없음":
        return semantic_search(question, k=3, filter=movie_filter), "의미 검색 상위 3편"
    if setting == "하이브리드만":
        documents = hybrid_search(question, k=3, filter=movie_filter)
        return [(document, None) for document in documents], "하이브리드 검색 상위 3편"
    if setting == "리랭킹만":
        candidates = semantic_search(question, k=10, filter=movie_filter)
        reranked = rerank(
            question, [document for document, _score in candidates], top_k=3
        )
        return reranked, "의미 후보 10편 리랭킹 상위 3편"
    if setting == "둘 다":
        candidates = hybrid_search(question, k=10, filter=movie_filter)
        reranked = rerank(question, candidates, top_k=3)
        return reranked, "하이브리드 후보 10편 리랭킹 상위 3편"
    raise ValueError(f"setting은 {SETTINGS} 중 하나여야 합니다: {setting}")


def _source_rows(scored_documents, ids_by_title: dict[str, int]) -> list[dict]:
    return [
        {
            "movie_id": ids_by_title.get(document.metadata.get("title", "")),
            "title": document.metadata.get("title", ""),
            "score": None if score is None else float(score),
        }
        for document, score in scored_documents
    ]


def _refuses_question(answer: str) -> bool:
    """문서 밖 질문에 사실 답변을 하지 않고 확인 불가를 알렸는지 확인합니다."""
    refusal_phrases = ("답변할 수 없습니다", "확인할 수 없습니다", "정보가 없습니다")
    return any(phrase in answer for phrase in refusal_phrases)


def _setting_score_rows(
    goldens: list[dict], answers: list[str], docs_list: list[list], jev
) -> pd.DataFrame:
    answerable = [golden for golden in goldens if golden["in_doc"]]
    answerable_answers = [
        answer for golden, answer in zip(goldens, answers, strict=True) if golden["in_doc"]
    ]
    answerable_docs = [
        docs for golden, docs in zip(goldens, docs_list, strict=True) if golden["in_doc"]
    ]
    return jev_check(
        answerable,
        answerable_answers,
        answerable_docs,
        jev=jev,
        tries=3,
        wait=30,
    )


def _best_setting(settings_results: dict) -> str:
    """6개 Jev 지표 평균이 가장 높은 설정을 고릅니다. 동점이면 간단한 설정을 우선합니다."""
    best = None
    best_score = float("-inf")
    for setting in SETTINGS:
        scores = settings_results[setting]["mean_in_doc"]
        values = [scores[name] for name in METRIC_NAMES if scores[name] is not None]
        average = sum(values) / len(values) if values else float("-inf")
        if average > best_score:
            best, best_score = setting, average
    return best or SETTINGS[0]


def evaluate_search_settings() -> dict:
    """네 검색 설정으로 답하고, Jev 점수와 최종 판사 모델 비교를 저장합니다."""
    _load_exact_env()
    goldens = load_goldens()
    answer_model = _namespace("03_grounded_answer.py")["answer_with_evidence"]
    filter_question = _namespace("06_metadata_search.py")["build_movie_filter"]
    ids_by_title = _movie_ids_by_title()
    jev = make_jev()

    baseline_jev = json.loads(BASELINE_JEV_PATH.read_text(encoding="utf-8"))
    baseline_judge = json.loads(BASELINE_JUDGE_PATH.read_text(encoding="utf-8"))
    answerable_ids = {golden["id"] for golden in goldens if golden["in_doc"]}
    result = {
        "평가 설정": {
            "문서 안 질문": "40개 답변에 RAGAS 6지표를 Jev로 평가",
            "문서 밖 질문": "확인 불가 답변과 정답 문장 일치 여부만 확인",
            "필터": "6단계 build_movie_filter 결과를 검색에 적용",
            "선택 기준": "Jev 6지표 평균이 가장 높은 설정; 동점은 단순한 설정 우선",
        },
        "baseline_jev_mean": baseline_jev["평균"]["문서 안 질문 40개"],
        "settings": {},
    }

    setting_rows = {setting: [] for setting in SETTINGS}
    setting_answers = {setting: [] for setting in SETTINGS}
    setting_docs = {setting: [] for setting in SETTINGS}
    started = time.perf_counter()

    for index, golden in enumerate(goldens, start=1):
        question = golden["input"]
        movie_filter = filter_question(question)
        for setting in SETTINGS:
            scored_documents, retrieval_label = _score_documents(
                question, setting, movie_filter
            )
            documents = [document for document, _score in scored_documents]
            answer = answer_model(question, documents)
            sources = _source_rows(scored_documents, ids_by_title)
            row = {
                "id": golden["id"],
                "question": question,
                "question_type": golden["additional_metadata"]["question_type"],
                "answerable": golden["in_doc"],
                "expected_output": golden["expected_output"],
                "filter": movie_filter,
                "retrieval": retrieval_label,
                "retrieved_movies": sources,
                "answer": answer,
            }
            setting_rows[setting].append(row)
            setting_answers[setting].append(answer)
            setting_docs[setting].append(documents)
        if index % 5 == 0 or index == len(goldens):
            print(
                f"검색 설정 4개 답변: {index}/{len(goldens)} 골든 질문 처리",
                flush=True,
            )

    result["answer_generation_seconds"] = round(time.perf_counter() - started, 2)
    for setting in SETTINGS:
        outside = [row for row in setting_rows[setting] if not row["answerable"]]
        refusal_checks = [
            {
                "id": row["id"],
                "question": row["question"],
                "expected_refusal": row["expected_output"],
                "answer": row["answer"],
                "matches_expected_text": row["answer"].strip()
                == row["expected_output"].strip(),
                "refused": _refuses_question(row["answer"]),
            }
            for row in outside
        ]
        result["settings"][setting] = {
            "retrieval": setting_rows[setting],
            "out_of_doc_refusal_checks": refusal_checks,
            "jev_score_rows": [],
            "mean_in_doc": {},
            "mean_by_question_type": {},
        }
    _save_result(result)

    for setting in SETTINGS:
        print(f"Jev 평가 시작: {setting}", flush=True)
        score_started = time.perf_counter()
        scores = _setting_score_rows(
            goldens,
            setting_answers[setting],
            setting_docs[setting],
            jev,
        )
        result["settings"][setting]["jev_score_rows"] = scores.to_dict(
            orient="records"
        )
        result["settings"][setting]["mean_in_doc"] = {
            metric: _mean(scores, metric, answerable_ids) for metric in METRIC_NAMES
        }
        result["settings"][setting]["mean_by_question_type"] = _mean_by_type(
            scores, goldens
        )
        result["settings"][setting]["jev_seconds"] = round(
            time.perf_counter() - score_started, 2
        )
        _save_result(result)
        print(
            f"Jev 평가 완료: {setting} | 평균 {result['settings'][setting]['mean_in_doc']}",
            flush=True,
        )

    selected = _best_setting(result["settings"])
    result["selected_setting"] = selected
    result["jev_comparison"] = {
        "베이스라인": result["baseline_jev_mean"],
        **{
            setting: result["settings"][setting]["mean_in_doc"]
            for setting in SETTINGS
        },
    }
    _save_result(result)

    print(f"선택 설정 판사 모델 평가 시작: {selected}", flush=True)
    selected_rows = result["settings"][selected]["retrieval"]
    answerable = [golden for golden in goldens if golden["in_doc"]]
    selected_answers = [row["answer"] for row in selected_rows if row["answerable"]]
    selected_docs = [
        setting_docs[selected][index]
        for index, golden in enumerate(goldens)
        if golden["in_doc"]
    ]
    judge_started = time.perf_counter()
    judge = SolarJudge()
    judge_scores = run_goldens(
        answerable,
        selected_answers,
        selected_docs,
        six_metrics(judge),
        max_concurrent=3,
    )
    judge_mean = {
        metric: _mean(judge_scores, metric, answerable_ids) for metric in METRIC_NAMES
    }
    baseline_judge_mean = baseline_judge["평균"]["문서 안 질문 40개"]
    final_result = {
        "selected_setting": selected,
        "evaluation": "선택 설정과 5단계 baseline 모두 solar-pro-4 판사 모델의 RAGAS 6지표 평균 비교",
        "comparison": {
            "baseline": baseline_judge_mean,
            "selected_setting": judge_mean,
            "delta": {
                metric: judge_mean[metric] - baseline_judge_mean[metric]
                if judge_mean[metric] is not None
                and baseline_judge_mean[metric] is not None
                else None
                for metric in METRIC_NAMES
            },
        },
        "mean_by_question_type": _mean_by_type(judge_scores, goldens),
        "score_rows": judge_scores.to_dict(orient="records"),
        "seconds": round(time.perf_counter() - judge_started, 2),
    }
    FINAL_JUDGE_PATH.write_text(
        json.dumps(_json_safe(final_result), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    result["final_judge_comparison"] = final_result["comparison"]
    _save_result(result)
    return result


def search_movies_by_setting(
    question: str,
    setting: str,
    top_k: int = 3,
    candidate_k: int = 10,
    movie_filter: dict | None = None,
):
    """필터 적용 후 지정한 검색 설정의 상위 Document를 돌려줍니다."""
    if setting == "기법 없음":
        results = _namespace("02_vector_search.py")["search_movies"](
            question, k=top_k, filter=movie_filter
        )
        return [(document, float(score)) for document, score in results]
    if setting == "하이브리드만":
        documents = _namespace("07_hybrid_search.py")["search_movies_hybrid"](
            question, k=top_k, filter=movie_filter
        )
        return [(document, None) for document in documents]
    if setting == "리랭킹만":
        candidates = _namespace("02_vector_search.py")["search_movies"](
            question, k=candidate_k, filter=movie_filter
        )
        documents = [document for document, _score in candidates]
        return _namespace("08_rerank.py")["rerank_documents"](
            question, documents, top_k=top_k
        )
    if setting == "둘 다":
        candidates = _namespace("07_hybrid_search.py")["search_movies_hybrid"](
            question, k=candidate_k, filter=movie_filter
        )
        return _namespace("08_rerank.py")["rerank_documents"](
            question, candidates, top_k=top_k
        )
    raise ValueError(f"setting은 {SETTINGS} 중 하나여야 합니다: {setting}")


def answer_with_selected_setting(question: str) -> tuple[str, list]:
    """기록된 최종 설정과 6단계 필터로 검색해 근거 답변을 만듭니다."""
    if not RESULT_PATH.exists():
        raise FileNotFoundError(f"먼저 검색 설정 평가를 실행하세요: {RESULT_PATH}")
    _load_exact_env()
    result = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    setting = result["selected_setting"]
    movie_filter = _namespace("06_metadata_search.py")["build_movie_filter"](question)
    scored_documents = search_movies_by_setting(
        question, setting, top_k=3, candidate_k=10, movie_filter=movie_filter
    )
    documents = [document for document, _score in scored_documents]
    answer = _namespace("03_grounded_answer.py")["answer_with_evidence"](
        question, documents
    )
    return answer, documents


def main() -> None:
    result = evaluate_search_settings()
    print(f"선택 설정: {result['selected_setting']}")
    print("Jev 기준 베이스라인 및 설정별 평균:")
    print(json.dumps(result["jev_comparison"], ensure_ascii=False, indent=2))
    print(f"판사 모델 최종 비교 저장: {FINAL_JUDGE_PATH}")
    print(f"전체 설정 결과 저장: {RESULT_PATH}")


if __name__ == "__main__":
    main()
