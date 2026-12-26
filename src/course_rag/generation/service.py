"""RAG question answering service."""

from __future__ import annotations

from time import perf_counter
from typing import Protocol

from course_rag.generation.prompts import build_context
from course_rag.models import GenerationResult, QARequest, QAResponse, RetrievalResult
from course_rag.retrieval.base import Retriever

REFUSAL_TEXT = "根据现有课程资料无法确定。"
REFUSAL_MARKER = "根据现有课程资料无法确定"


class Generator(Protocol):
    def generate(self, question: str, results: list[RetrievalResult]) -> GenerationResult: ...


class QAService:
    def __init__(self, retriever: Retriever, generator: Generator) -> None:
        self.retriever = retriever
        self.generator = generator

    def answer(self, request: QARequest) -> QAResponse:
        total_start = perf_counter()
        retrieval_start = perf_counter()
        results = self.retriever.retrieve(request.question.strip(), request.top_k)
        retrieval_latency_ms = (perf_counter() - retrieval_start) * 1000

        _, citations = build_context(results)
        if not results:
            return QAResponse(
                question=request.question,
                answer=REFUSAL_TEXT,
                answerable=False,
                retrieval_results=[],
                retrieval_latency_ms=retrieval_latency_ms,
                total_latency_ms=(perf_counter() - total_start) * 1000,
            )

        generation_start = perf_counter()
        generation = self.generator.generate(request.question, results)
        generation_latency_ms = (perf_counter() - generation_start) * 1000
        answerable = REFUSAL_MARKER not in generation.answer
        return QAResponse(
            question=request.question,
            answer=generation.answer,
            answerable=answerable,
            citations=citations,
            retrieval_results=results,
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=generation_latency_ms,
            total_latency_ms=(perf_counter() - total_start) * 1000,
            model_name=generation.model_name,
        )
