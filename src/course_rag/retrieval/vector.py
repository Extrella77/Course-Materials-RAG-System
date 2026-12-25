"""Chroma-backed semantic retriever."""

from __future__ import annotations

from langchain_chroma import Chroma

from course_rag.indexing.manifest import chunk_from_document
from course_rag.models import RetrievalResult


class VectorRetriever:
    def __init__(self, vector_store: Chroma, min_score: float | None = None) -> None:
        self.vector_store = vector_store
        self.min_score = min_score

    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]:
        if not query.strip() or top_k <= 0:
            return []
        distance_pairs = self.vector_store.similarity_search_with_score(query, k=top_k)
        pairs = [
            (document, 1.0 / (1.0 + max(float(distance), 0.0)))
            for document, distance in distance_pairs
        ]
        if self.min_score is not None:
            pairs = [(document, score) for document, score in pairs if score >= self.min_score]
        return [
            RetrievalResult(
                chunk=chunk_from_document(document.page_content, document.metadata),
                score=float(score),
                rank=rank,
                strategy="vector",
                vector_rank=rank,
                raw_scores={"vector": float(score)},
            )
            for rank, (document, score) in enumerate(pairs, start=1)
        ]
