import json
from pathlib import Path
from types import SimpleNamespace

from typer.testing import CliRunner

from course_rag.cli import app
from course_rag.evaluation.answer_runner import run_answer_evaluation
from course_rag.evaluation.reporting import write_answer_evaluation_report
from course_rag.models import Citation, EvaluationItem, QARequest, QAResponse, RelevantSource


class StaticAnswerer:
    def answer(self, request: QARequest) -> QAResponse:
        if request.question == "可回答且有来源":
            return QAResponse(
                question=request.question,
                answer="课程资料中的答案。[1]",
                answerable=True,
                citations=[
                    Citation(
                        number=1,
                        file_name="课程.txt",
                        locator="第 1 段",
                        chunk_id="c1",
                        excerpt="课程资料中的答案。",
                    )
                ],
                retrieval_latency_ms=10,
                generation_latency_ms=20,
                total_latency_ms=30,
                model_name="mock",
            )
        if request.question == "可回答但被拒答":
            return QAResponse(
                question=request.question,
                answer="根据现有课程资料无法确定。",
                answerable=False,
                total_latency_ms=10,
            )
        if request.question == "资料外且正确拒答":
            return QAResponse(
                question=request.question,
                answer="根据现有课程资料无法确定。",
                answerable=False,
                total_latency_ms=20,
            )
        return QAResponse(
            question=request.question,
            answer="错误地回答了资料外问题。[1]",
            answerable=True,
            citations=[
                Citation(
                    number=1,
                    file_name="课程.txt",
                    locator="第 2 段",
                    chunk_id="c2",
                    excerpt="无关片段。",
                )
            ],
            total_latency_ms=40,
            model_name="mock",
        )


def make_items() -> list[EvaluationItem]:
    source = [RelevantSource(file_name="课程.txt", keywords=["答案"])]
    return [
        EvaluationItem(
            id="q1",
            question="可回答且有来源",
            reference_answer="课程资料中的答案。",
            relevant_sources=source,
        ),
        EvaluationItem(
            id="q2",
            question="可回答但被拒答",
            reference_answer="另一个答案。",
            relevant_sources=source,
        ),
        EvaluationItem(id="q3", question="资料外且正确拒答", is_answerable=False),
        EvaluationItem(id="q4", question="资料外但错误回答", is_answerable=False),
    ]


def test_answer_runner_aggregates_sources_refusals_and_latency() -> None:
    result = run_answer_evaluation(
        StaticAnswerer(),
        make_items(),
        strategy="hybrid",
        top_k=3,
    )

    assert result.summary.question_count == 4
    assert result.summary.answerable_count == 2
    assert result.summary.unanswerable_count == 2
    assert result.summary.answerable_response_rate == 0.5
    assert result.summary.source_coverage_rate == 0.5
    assert result.summary.refusal_rate == 0.5
    assert result.summary.average_total_latency_ms == 25.0
    assert result.records[0].cited_sources == ["课程.txt:第 1 段"]
    assert result.records[0].model_name == "mock"


def test_answer_report_writer_exports_summary_details_and_config(tmp_path: Path) -> None:
    result = run_answer_evaluation(
        StaticAnswerer(),
        make_items(),
        strategy="hybrid",
        top_k=3,
    )

    paths = write_answer_evaluation_report(
        result,
        output_root=tmp_path,
        corpus_id="corpus123",
        run_config={"dataset": "questions.jsonl", "model": "mock"},
    )

    assert paths["summary_json"].name == "answer_summary.json"
    assert paths["summary_csv"].is_file()
    assert paths["item_csv"].name == "answer_results.csv"
    assert paths["config_json"].is_file()
    assert '"source_coverage_rate": 0.5' in paths["summary_json"].read_text(
        encoding="utf-8"
    )
    assert "课程.txt:第 1 段" in paths["item_csv"].read_text(encoding="utf-8-sig")


def test_evaluate_answers_command_uses_mocked_generator(
    tmp_path: Path,
    monkeypatch,
) -> None:
    dataset = tmp_path / "questions.jsonl"
    rows = [
        {
            "id": "q1",
            "question": "可回答且有来源",
            "reference_answer": "课程资料中的答案。",
            "relevant_sources": [{"file_name": "课程.txt", "keywords": ["答案"]}],
            "is_answerable": True,
        },
        {
            "id": "q2",
            "question": "资料外且正确拒答",
            "reference_answer": "",
            "relevant_sources": [],
            "is_answerable": False,
        },
    ]
    dataset.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
        encoding="utf-8",
    )

    settings = SimpleNamespace(
        paths=SimpleNamespace(output_dir=tmp_path / "outputs"),
        runtime=SimpleNamespace(deepseek_model="mock"),
        chunking=SimpleNamespace(chunk_size=400, chunk_overlap=80),
        embedding=SimpleNamespace(model_name="mock-embedding"),
    )
    runtime = SimpleNamespace(
        select=lambda strategy: object(),
        built_index=SimpleNamespace(manifest=SimpleNamespace(corpus_id="corpus123")),
    )
    monkeypatch.setattr("course_rag.cli.load_config", lambda config: settings)
    monkeypatch.setattr("course_rag.runtime.build_runtime", lambda config: runtime)
    monkeypatch.setattr(
        "course_rag.generation.deepseek.DeepSeekGenerator",
        lambda config: object(),
    )
    monkeypatch.setattr(
        "course_rag.generation.service.QAService",
        lambda retriever, generator: StaticAnswerer(),
    )

    result = CliRunner().invoke(
        app,
        [
            "evaluate-answers",
            "--dataset",
            str(dataset),
            "--strategy",
            "hybrid",
            "--top-k",
            "3",
            "--json",
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["summary"]["source_coverage_rate"] == 1.0
    assert payload["summary"]["refusal_rate"] == 1.0
    assert Path(payload["output_dir"]).is_dir()
