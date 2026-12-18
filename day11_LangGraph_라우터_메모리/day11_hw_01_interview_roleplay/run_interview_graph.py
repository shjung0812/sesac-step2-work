"""회사·직무 검증 그래프를 예시 입력으로 실행합니다.

실행 방법: uv run python run_interview_graph.py
"""

import json
import os
from datetime import datetime
from pathlib import Path

from dotenv import dotenv_values

from interview_graph import build_graph, build_validation_graph


HERE = Path(__file__).resolve().parent
OUTPUTS = HERE / "outputs"


def load_env() -> None:
    """과제 폴더에서 저장소 루트까지 올라가 .env를 읽습니다."""
    for folder in (HERE, *HERE.parents):
        env_path = folder / ".env"
        if env_path.is_file() and (folder / "pyproject.toml").is_file():
            for key, value in dotenv_values(env_path).items():
                if value:
                    os.environ[key] = value
            return


def make_run_output_dir() -> Path:
    """이번 실행 산출물을 모을 타임스탬프 폴더를 만듭니다."""
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = OUTPUTS / timestamp
    suffix = 1
    while output_dir.exists():
        output_dir = OUTPUTS / f"{timestamp}_{suffix:02d}"
        suffix += 1
    output_dir.mkdir()
    return output_dir


def save_graph_diagram(graph, output_dir: Path) -> None:
    """컴파일된 그래프를 Mermaid 원본과 PNG 그림으로 저장합니다."""
    graph_view = graph.get_graph()

    mermaid_path = output_dir / "interview_graph.mmd"
    mermaid_path.write_text(graph_view.draw_mermaid(), encoding="utf-8")

    png_path = output_dir / "interview_graph.png"
    graph_view.draw_mermaid_png(output_file_path=str(png_path))
    print(f"그래프 그림 저장: {png_path}")
    print(f"Mermaid 원본 저장: {mermaid_path}")


def main() -> None:
    """충분한 입력과 보완이 필요한 입력의 그래프 경로를 보여 줍니다."""
    load_env()
    graph = build_graph()
    validation_graph = build_validation_graph()
    output_dir = make_run_output_dir()
    save_graph_diagram(graph, output_dir)

    examples = [
        (
            "충분한 예시",
            "쿠팡은 온라인 쇼핑과 로켓배송을 운영하는 이커머스 플랫폼입니다. "
            "지원 직무는 백엔드 개발자이고, 주문 API와 배송 상태 관리 시스템을 개발하고 운영합니다.",
        ),
        (
            "보완이 필요한 예시",
            "쿠팡에서 개발자로 일하고 싶어요. 쇼핑 앱이 유명합니다.",
        ),
    ]

    results = []
    for title, company_role_input in examples:
        result = validation_graph.invoke(
            {
                "company_role_input": company_role_input,
                "messages": [],
            }
        )
        print(f"\n--- {title} ---")
        print(f"선택된 경로: {result['status']}")
        validation_result = {
            "example": title,
            "company_role_input": company_role_input,
            "status": result["status"],
            "company_description": result["company_description"],
            "role_description": result["role_description"],
            "is_sufficient": result["is_sufficient"],
            "issues": result["issues"],
            "followup_question": result["followup_question"],
            "response_message": result["messages"][-1].content,
        }
        print(json.dumps(validation_result, ensure_ascii=False, indent=2))
        results.append(validation_result)

    results_path = output_dir / "validation_results.json"
    results_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"실행 결과 저장: {results_path}")


if __name__ == "__main__":
    main()
