"""Reciprocal-rank fusion for vector and BM25 results."""

from __future__ import annotations

from dataclasses import dataclass

from course_rag.models import RetrievalResult
from course_rag.retrieval.base import Retriever


@dataclass
class _Candidate:
    source: RetrievalResult
    vector_rank: int | None = None
    bm25_rank: int | None = None
    vector_score: float | None = None
    bm25_score: float | None = None


class HybridRetriever:
    def __init__(
        self,
        vector_retriever: Retriever,
        bm25_retriever: Retriever,
        candidate_k: int = 10,
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> None:
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight

    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]:
        vector_results = self.vector_retriever.retrieve(query, self.candidate_k)
        bm25_results = self.bm25_retriever.retrieve(query, self.candidate_k)
        candidates: dict[str, _Candidate] = {}

        for result in vector_results:
            candidate = candidates.setdefault(result.chunk.chunk_id, _Candidate(source=result))
            candidate.vector_rank = result.rank
            candidate.vector_score = result.score

        for result in bm25_results:
            candidate = candidates.setdefault(result.chunk.chunk_id, _Candidate(source=result))
            candidate.bm25_rank = result.rank
            candidate.bm25_score = result.score

        fused: list[tuple[float, int, str, _Candidate]] = []
        for chunk_id, candidate in candidates.items():
            score = 0.0
            ranks: list[int] = []
            if candidate.vector_rank is not None:
                score += self.vector_weight / (self.rrf_k + candidate.vector_rank)
                ranks.append(candidate.vector_rank)
            if candidate.bm25_rank is not None:
                score += self.bm25_weight / (self.rrf_k + candidate.bm25_rank)
                ranks.append(candidate.bm25_rank)
            fused.append((score, min(ranks), chunk_id, candidate))

        fused.sort(key=lambda item: (-item[0], item[1], item[2]))
        output: list[RetrievalResult] = []
        for rank, (score, _, _, candidate) in enumerate(fused[:top_k], start=1):
            raw_scores = {}
            if candidate.vector_score is not None:
                raw_scores["vector"] = candidate.vector_score
            if candidate.bm25_score is not None:
                raw_scores["bm25"] = candidate.bm25_score
            output.append(
                RetrievalResult(
                    chunk=candidate.source.chunk,
                    score=score,
                    rank=rank,
                    strategy="hybrid",
                    vector_rank=candidate.vector_rank,
                    bm25_rank=candidate.bm25_rank,
                    raw_scores=raw_scores,
                )
            )
        return output
