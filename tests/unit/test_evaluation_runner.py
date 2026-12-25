from pathlib import Path

from course_rag.evaluation.reporting import write_comparison_report, write_evaluation_report
from course_rag.evaluation.runner import run_retrieval_evaluation
from course_rag.models import Chunk, EvaluationItem, RelevantSource, RetrievalResult


class StaticRetriever:
    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]:
        return [
            RetrievalResult(
                chunk=Chunk(
                    chunk_id="c1",
                    text="TCP 使用三次握手。",
                    file_name="网络.txt",
                    file_hash="hash",
                    source_type="txt",
                    paragraph=1,
                    chunk_index=0,
                ),
                score=1.0,
                rank=1,
                strategy="bm25",
            )
        ][:top_k]


def test_runner_skips_unanswerable_items_and_aggregates() -> None:
    items = [
        EvaluationItem(
            id="q1",
            question="TCP 如何建立连接？",
            relevant_sources=[RelevantSource(file_name="网络.txt", keywords=["三次握手"])],
        ),
        EvaluationItem(id="q2", question="资料外问题", is_answerable=False),
    ]

    result = run_retrieval_evaluation(StaticRetriever(), items, "bm25", top_k=3)

    assert result.summary.question_count == 1
    assert result.summary.hit_rate == 1.0
    assert result.summary.mrr == 1.0


def test_report_writer_creates_reproducible_artifacts(tmp_path: Path) -> None:
    item = EvaluationItem(
        id="q1",
        question="TCP 如何建立连接？",
        relevant_sources=[RelevantSource(file_name="网络.txt", keywords=["三次握手"])],
    )
    result = run_retrieval_evaluation(StaticRetriever(), [item], "bm25", top_k=3)

    paths = write_evaluation_report(
        result,
        output_root=tmp_path,
        corpus_id="corpus123",
        run_config={"chunk_size": 400},
    )

    assert paths["summary_json"].is_file()
    assert paths["summary_csv"].is_file()
    assert paths["item_csv"].is_file()
    assert paths["chart_html"].is_file()
    assert "corpus123" in paths["config_json"].read_text(encoding="utf-8")


def test_comparison_report_combines_strategies(tmp_path: Path) -> None:
    item = EvaluationItem(
        id="q1",
        question="TCP 如何建立连接？",
        relevant_sources=[RelevantSource(file_name="网络.txt", keywords=["三次握手"])],
    )
    results = [
        run_retrieval_evaluation(StaticRetriever(), [item], strategy, top_k=3)
        for strategy in ("vector", "bm25", "hybrid")
    ]

    paths = write_comparison_report(
        results,
        output_root=tmp_path,
        corpus_id="corpus123",
        run_config={"dataset": "questions.jsonl"},
    )

    assert paths["summary_json"].is_file()
    assert paths["summary_csv"].is_file()
    assert paths["item_csv"].is_file()
    assert paths["chart_html"].is_file()
    assert "hybrid" in paths["summary_json"].read_text(encoding="utf-8")
    assert "strategies" in paths["config_json"].read_text(encoding="utf-8")


def test_sample_dataset_contains_twenty_answerable_questions() -> None:
    from course_rag.config import PROJECT_ROOT
    from course_rag.evaluation.dataset import load_evaluation_dataset

    items = load_evaluation_dataset(PROJECT_ROOT / "data/evaluation/sample_questions.jsonl")

    assert sum(item.is_answerable for item in items) == 20
    assert sum(not item.is_answerable for item in items) == 2
