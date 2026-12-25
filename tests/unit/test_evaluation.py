import json
from pathlib import Path

import pytest

from course_rag.evaluation.dataset import load_evaluation_dataset
from course_rag.evaluation.metrics import aggregate_query_metrics, calculate_query_metrics
from course_rag.exceptions import EvaluationDatasetError
from course_rag.models import Chunk, RelevantSource, RetrievalResult


def make_result(chunk_id: str, file_name: str, page: int, text: str, rank: int) -> RetrievalResult:
    return RetrievalResult(
        chunk=Chunk(
            chunk_id=chunk_id,
            text=text,
            file_name=file_name,
            file_hash="hash",
            source_type="pdf",
            page=page,
            chunk_index=rank - 1,
        ),
        score=1.0 / rank,
        rank=rank,
        strategy="vector",
    )


def test_metrics_use_first_relevant_rank_and_unique_labels() -> None:
    labels = [
        RelevantSource(file_name="课程.pdf", page=2),
        RelevantSource(file_name="课程.pdf", page=5),
    ]
    results = [
        make_result("c1", "课程.pdf", 1, "无关", 1),
        make_result("c2", "课程.pdf", 2, "相关", 2),
        make_result("c3", "课程.pdf", 2, "同页另一片段", 3),
    ]

    metrics = calculate_query_metrics(results, labels, top_k=3)

    assert metrics.hit == 1.0
    assert metrics.reciprocal_rank == 0.5
    assert metrics.recall == 0.5
    assert metrics.matched_label_count == 1


def test_aggregate_metrics() -> None:
    labels = [RelevantSource(file_name="课程.pdf", page=2)]
    hit = calculate_query_metrics([make_result("c1", "课程.pdf", 2, "相关", 1)], labels, 3)
    miss = calculate_query_metrics([], labels, 3)

    aggregate = aggregate_query_metrics([hit, miss])

    assert aggregate == {"hit_rate": 0.5, "recall": 0.5, "mrr": 0.5}


def test_dataset_loader_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "questions.jsonl"
    row = {
        "id": "q1",
        "question": "问题",
        "relevant_sources": [{"file_name": "课程.txt", "keywords": ["答案"]}],
        "is_answerable": True,
    }
    path.write_text(
        json.dumps(row, ensure_ascii=False) + "\n" + json.dumps(row, ensure_ascii=False),
        encoding="utf-8",
    )

    with pytest.raises(EvaluationDatasetError, match="重复"):
        load_evaluation_dataset(path)
