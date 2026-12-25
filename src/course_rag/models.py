"""Shared data models at module boundaries."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class SourceUnit(BaseModel):
    text: str
    file_name: str
    file_hash: str
    source_type: Literal["pdf", "docx", "txt"]
    page: int | None = None
    paragraph: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    chunk_id: str
    text: str
    file_name: str
    file_hash: str
    source_type: Literal["pdf", "docx", "txt"]
    page: int | None = None
    paragraph: int | None = None
    chunk_index: int
    char_start: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def locator(self) -> str:
        if self.page is not None:
            return f"第 {self.page} 页"
        paragraph_start = self.metadata.get("paragraph_start")
        paragraph_end = self.metadata.get("paragraph_end")
        if isinstance(paragraph_start, int) and isinstance(paragraph_end, int):
            if paragraph_start != paragraph_end:
                return f"第 {paragraph_start}–{paragraph_end} 段"
            return f"第 {paragraph_start} 段"
        if self.paragraph is not None:
            return f"第 {self.paragraph} 段"
        return "位置未知"


class RetrievalResult(BaseModel):
    chunk: Chunk
    score: float
    rank: int = Field(ge=1)
    strategy: Literal["vector", "bm25", "hybrid"]
    vector_rank: int | None = None
    bm25_rank: int | None = None
    raw_scores: dict[str, float] = Field(default_factory=dict)


class Citation(BaseModel):
    number: int = Field(ge=1)
    file_name: str
    locator: str
    chunk_id: str
    excerpt: str


class QARequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    strategy: Literal["vector", "bm25", "hybrid"] = "hybrid"
    top_k: int = Field(default=3, ge=1, le=20)


class QAResponse(BaseModel):
    question: str
    answer: str
    answerable: bool
    citations: list[Citation] = Field(default_factory=list)
    retrieval_results: list[RetrievalResult] = Field(default_factory=list)
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    model_name: str | None = None
    error: str | None = None


class GenerationResult(BaseModel):
    answer: str
    model_name: str
    usage: dict[str, int] = Field(default_factory=dict)


class RelevantSource(BaseModel):
    file_name: str
    page: int | None = Field(default=None, ge=1)
    chunk_id: str | None = None
    keywords: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_locator(self) -> RelevantSource:
        if self.page is None and self.chunk_id is None and not self.keywords:
            raise ValueError("相关来源必须包含 page、chunk_id 或 keywords")
        return self


class EvaluationItem(BaseModel):
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    reference_answer: str = ""
    relevant_sources: list[RelevantSource] = Field(default_factory=list)
    is_answerable: bool = True
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_sources_for_answerable_item(self) -> EvaluationItem:
        if self.is_answerable and not self.relevant_sources:
            raise ValueError("可回答问题必须至少标注一个相关来源")
        return self
