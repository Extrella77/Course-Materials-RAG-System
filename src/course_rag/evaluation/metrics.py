"""Deterministic retrieval metrics."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import fmean

from course_rag.evaluation.relevance import match_relevant_source
from course_rag.models import RelevantSource, RetrievalResult


@dataclass(frozen=True)
class QueryMetrics:
    hit: float
    recall: float
    reciprocal_rank: float
    first_relevant_rank: int | None
    matched_label_count: int


def calculate_query_metrics(
    results: list[RetrievalResult],
    labels: list[RelevantSource],
    top_k: int,
) -> QueryMetrics:
    matched_labels: set[int] = set()
    first_relevant_rank: int | None = None

    for rank, result in enumerate(results[:top_k], start=1):
        label_index = match_relevant_source(result, labels)
        if label_index is None:
            continue
        matched_labels.add(label_index)
        if first_relevant_rank is None:
            first_relevant_rank = rank

    hit = 1.0 if first_relevant_rank is not None else 0.0
    recall = len(matched_labels) / len(labels) if labels else 0.0
    reciprocal_rank = 1.0 / first_relevant_rank if first_relevant_rank else 0.0
    return QueryMetrics(hit, recall, reciprocal_rank, first_relevant_rank, len(matched_labels))


def aggregate_query_metrics(items: list[QueryMetrics]) -> dict[str, float]:
    if not items:
        return {"hit_rate": 0.0, "recall": 0.0, "mrr": 0.0}
    return {
        "hit_rate": fmean(item.hit for item in items),
        "recall": fmean(item.recall for item in items),
        "mrr": fmean(item.reciprocal_rank for item in items),
    }
