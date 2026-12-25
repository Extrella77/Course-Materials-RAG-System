"""Construct reusable indexing and retrieval components."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from course_rag.config import AppConfig
from course_rag.indexing.builder import BuiltIndex, CorpusIndexBuilder
from course_rag.retrieval.base import Retriever
from course_rag.retrieval.bm25 import BM25Retriever
from course_rag.retrieval.hybrid import HybridRetriever
from course_rag.retrieval.vector import VectorRetriever


@dataclass(frozen=True)
class RuntimeComponents:
    built_index: BuiltIndex
    vector: VectorRetriever
    bm25: BM25Retriever
    hybrid: HybridRetriever

    def select(self, strategy: Literal["vector", "bm25", "hybrid"]) -> Retriever:
        return getattr(self, strategy)


def build_runtime(config: AppConfig) -> RuntimeComponents:
    built = CorpusIndexBuilder(config).build()
    vector = VectorRetriever(built.vector_store, config.retrieval.min_vector_score)
    bm25 = BM25Retriever(built.chunks)
    hybrid = HybridRetriever(
        vector,
        bm25,
        candidate_k=config.retrieval.candidate_k,
        rrf_k=config.retrieval.rrf_k,
    )
    return RuntimeComponents(built, vector, bm25, hybrid)
