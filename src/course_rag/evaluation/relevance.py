"""Match retrieved chunks against human relevance labels."""

from __future__ import annotations

from pathlib import Path

from course_rag.models import RelevantSource, RetrievalResult


def normalize_file_name(value: str) -> str:
    return Path(value.strip()).name.casefold()


def match_relevant_source(
    result: RetrievalResult,
    labels: list[RelevantSource],
    minimum_keyword_matches: int = 1,
) -> int | None:
    chunk = result.chunk
    for index, label in enumerate(labels):
        if label.chunk_id and label.chunk_id == chunk.chunk_id:
            return index

    result_name = normalize_file_name(chunk.file_name)
    for index, label in enumerate(labels):
        if normalize_file_name(label.file_name) != result_name:
            continue
        if label.page is not None and label.page == chunk.page:
            return index
        if label.keywords:
            matches = sum(1 for keyword in label.keywords if keyword in chunk.text)
            if matches >= minimum_keyword_matches:
                return index
    return None
