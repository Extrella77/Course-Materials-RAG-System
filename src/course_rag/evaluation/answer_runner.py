"""Evaluate answer sourcing and out-of-scope refusal behavior."""

from __future__ import annotations

from statistics import fmean
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from course_rag.models import EvaluationItem, QARequest, QAResponse


class Answerer(Protocol):
    def answer(self, request: QARequest) -> QAResponse: ...


class AnswerEvaluationRecord(BaseModel):
    item_id: str
    question: str
    reference_answer: str
    expected_answerable: bool
    predicted_answerable: bool
    has_source: bool
    correct_refusal: bool
    answer: str
    cited_sources: list[str] = Field(default_factory=list)
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    model_name: str | None = None


class AnswerEvaluationSummary(BaseModel):
    strategy: Literal["vector", "bm25", "hybrid"]
    top_k: int
    question_count: int
    answerable_count: int
    unanswerable_count: int
    answerable_response_rate: float
    source_coverage_rate: float
    refusal_rate: float
    average_total_latency_ms: float


class AnswerEvaluationResult(BaseModel):
    summary: AnswerEvaluationSummary
    records: list[AnswerEvaluationRecord]


def run_answer_evaluation(
    answerer: Answerer,
    items: list[EvaluationItem],
    strategy: Literal["vector", "bm25", "hybrid"],
    top_k: int,
) -> AnswerEvaluationResult:
    records: list[AnswerEvaluationRecord] = []

    for item in items:
        response = answerer.answer(
            QARequest(question=item.question, strategy=strategy, top_k=top_k)
        )
        has_source = bool(response.citations)
        correct_refusal = not item.is_answerable and not response.answerable
        records.append(
            AnswerEvaluationRecord(
                item_id=item.id,
                question=item.question,
                reference_answer=item.reference_answer,
                expected_answerable=item.is_answerable,
                predicted_answerable=response.answerable,
                has_source=has_source,
                correct_refusal=correct_refusal,
                answer=response.answer,
                cited_sources=[
                    f"{citation.file_name}:{citation.locator}"
                    for citation in response.citations
                ],
                retrieval_latency_ms=response.retrieval_latency_ms,
                generation_latency_ms=response.generation_latency_ms,
                total_latency_ms=response.total_latency_ms,
                model_name=response.model_name,
            )
        )

    answerable_records = [record for record in records if record.expected_answerable]
    unanswerable_records = [record for record in records if not record.expected_answerable]
    answerable_count = len(answerable_records)
    unanswerable_count = len(unanswerable_records)

    answerable_response_rate = (
        sum(record.predicted_answerable for record in answerable_records) / answerable_count
        if answerable_count
        else 0.0
    )
    source_coverage_rate = (
        sum(record.predicted_answerable and record.has_source for record in answerable_records)
        / answerable_count
        if answerable_count
        else 0.0
    )
    refusal_rate = (
        sum(record.correct_refusal for record in unanswerable_records) / unanswerable_count
        if unanswerable_count
        else 0.0
    )
    average_latency = fmean(record.total_latency_ms for record in records) if records else 0.0

    return AnswerEvaluationResult(
        summary=AnswerEvaluationSummary(
            strategy=strategy,
            top_k=top_k,
            question_count=len(records),
            answerable_count=answerable_count,
            unanswerable_count=unanswerable_count,
            answerable_response_rate=answerable_response_rate,
            source_coverage_rate=source_coverage_rate,
            refusal_rate=refusal_rate,
            average_total_latency_ms=average_latency,
        ),
        records=records,
    )
