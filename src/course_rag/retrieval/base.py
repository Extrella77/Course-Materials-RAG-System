"""Retriever protocol."""

from __future__ import annotations

from typing import Protocol

from course_rag.models import RetrievalResult


class Retriever(Protocol):
    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]: ...
