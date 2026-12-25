"""Batch retrieval evaluation runner."""

from __future__ import annotations

import math
from time import perf_counter

from pydantic import BaseModel, Field

from course_rag.evaluation.metrics import (
    QueryMetrics,
    aggregate_query_metrics,
    calculate_query_metrics,
)
from course_rag.models import EvaluationItem
from course_rag.retrieval.base import Retriever


class EvaluationRecord(BaseModel):
    item_id: str
    question: str
    hit: float
    recall: float
    reciprocal_rank: float
    first_relevant_rank: int | None
    latency_ms: float
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)


class EvaluationSummary(BaseModel):
    strategy: str
    top_k: int
    question_count: int
    hit_rate: float
    recall: float
    mrr: float
    average_latency_ms: float
    p95_latency_ms: float


class EvaluationRunResult(BaseModel):
    summary: EvaluationSummary
    records: list[EvaluationRecord]


def run_retrieval_evaluation(
    retriever: Retriever,
    items: list[EvaluationItem],
    strategy: str,
    top_k: int,
) -> EvaluationRunResult:
    records: list[EvaluationRecord] = []
    query_metrics: list[QueryMetrics] = []

    for item in items:
        if not item.is_answerable:
            continue
        start = perf_counter()
        results = retriever.retrieve(item.question, top_k)
        latency_ms = (perf_counter() - start) * 1000
        metrics = calculate_query_metrics(results, item.relevant_sources, top_k)
        query_metrics.append(metrics)
        records.append(
            EvaluationRecord(
                item_id=item.id,
                question=item.question,
                hit=metrics.hit,
                recall=metrics.recall,
                reciprocal_rank=metrics.reciprocal_rank,
                first_relevant_rank=metrics.first_relevant_rank,
                latency_ms=latency_ms,
                retrieved_chunk_ids=[result.chunk.chunk_id for result in results],
                retrieved_sources=[
                    f"{result.chunk.file_name}:{result.chunk.locator}" for result in results
                ],
            )
        )

    aggregate = aggregate_query_metrics(query_metrics)
    latencies = sorted(record.latency_ms for record in records)
    average_latency_ms = sum(latencies) / len(latencies) if latencies else 0.0
    p95_index = max(math.ceil(len(latencies) * 0.95) - 1, 0) if latencies else 0
    p95_latency_ms = latencies[p95_index] if latencies else 0.0
    summary = EvaluationSummary(
        strategy=strategy,
        top_k=top_k,
        question_count=len(records),
        hit_rate=aggregate["hit_rate"],
        recall=aggregate["recall"],
        mrr=aggregate["mrr"],
        average_latency_ms=average_latency_ms,
        p95_latency_ms=p95_latency_ms,
    )
    return EvaluationRunResult(summary=summary, records=records)
