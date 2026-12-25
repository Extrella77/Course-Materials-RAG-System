"""In-memory BM25 retriever rebuilt from persisted chunks."""

from __future__ import annotations

from rank_bm25 import BM25Plus

from course_rag.models import Chunk, RetrievalResult
from course_rag.retrieval.tokenization import tokenize_chinese


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.tokenized_corpus = [tokenize_chinese(chunk.text) for chunk in chunks]
        self.index = BM25Plus(self.tokenized_corpus) if chunks else None

    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]:
        if self.index is None or top_k <= 0:
            return []
        query_tokens = tokenize_chinese(query)
        if not query_tokens:
            return []

        scores = self.index.get_scores(query_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
        query_token_set = set(query_tokens)
        matched_indices = [
            index
            for index in ranked_indices
            if query_token_set.intersection(self.tokenized_corpus[index])
        ]

        return [
            RetrievalResult(
                chunk=self.chunks[index],
                score=float(scores[index]),
                rank=rank,
                strategy="bm25",
                bm25_rank=rank,
                raw_scores={"bm25": float(scores[index])},
            )
            for rank, index in enumerate(matched_indices[:top_k], start=1)
        ]
