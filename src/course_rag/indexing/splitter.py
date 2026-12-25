"""Chinese-aware deterministic chunking."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from course_rag.indexing.cleaning import clean_text
from course_rag.models import Chunk, SourceUnit

DEFAULT_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", ""]


@dataclass(frozen=True)
class _ParagraphSpan:
    number: int
    start: int
    end: int


@dataclass(frozen=True)
class _PreparedUnit:
    unit: SourceUnit
    text: str
    paragraph_spans: tuple[_ParagraphSpan, ...] = ()


def build_chunk_id(
    unit: SourceUnit,
    text: str,
    chunk_index: int,
    chunk_size: int,
    chunk_overlap: int,
) -> str:
    locator = f"page:{unit.page}" if unit.page is not None else f"paragraph:{unit.paragraph}"
    raw = "\x1f".join(
        [unit.file_hash, locator, str(chunk_index), str(chunk_size), str(chunk_overlap), text]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _prepare_source_units(units: list[SourceUnit]) -> list[_PreparedUnit]:
    """Join paragraph-based files before chunking while keeping paragraph locations."""
    prepared: list[_PreparedUnit] = []
    index = 0

    while index < len(units):
        unit = units[index]
        is_paragraph_file = (
            unit.source_type in {"docx", "txt"}
            and unit.page is None
            and unit.paragraph is not None
        )
        if not is_paragraph_file:
            cleaned = clean_text(unit.text)
            if cleaned:
                prepared.append(_PreparedUnit(unit=unit, text=cleaned))
            index += 1
            continue

        file_units: list[SourceUnit] = []
        while index < len(units):
            candidate = units[index]
            if not (
                candidate.source_type == unit.source_type
                and candidate.file_hash == unit.file_hash
                and candidate.file_name == unit.file_name
                and candidate.page is None
                and candidate.paragraph is not None
            ):
                break
            file_units.append(candidate)
            index += 1

        text_parts: list[str] = []
        spans: list[_ParagraphSpan] = []
        cursor = 0
        for paragraph_unit in file_units:
            cleaned = clean_text(paragraph_unit.text)
            if not cleaned:
                continue
            if text_parts:
                cursor += 2
            start = cursor
            text_parts.append(cleaned)
            cursor += len(cleaned)
            spans.append(
                _ParagraphSpan(
                    number=paragraph_unit.paragraph,
                    start=start,
                    end=cursor,
                )
            )

        if text_parts and spans:
            combined = unit.model_copy(
                update={
                    "text": "\n\n".join(text_parts),
                    "paragraph": spans[0].number,
                }
            )
            prepared.append(
                _PreparedUnit(
                    unit=combined,
                    text=combined.text,
                    paragraph_spans=tuple(spans),
                )
            )

    return prepared


def _paragraph_range(
    spans: tuple[_ParagraphSpan, ...],
    char_start: int | None,
    text_length: int,
) -> tuple[int | None, int | None]:
    if not spans or char_start is None:
        return None, None
    char_end = char_start + text_length
    matches = [span.number for span in spans if span.end > char_start and span.start < char_end]
    if not matches:
        return None, None
    return matches[0], matches[-1]


def split_source_units(
    units: list[SourceUnit],
    chunk_size: int = 400,
    chunk_overlap: int = 80,
    separators: list[str] | None = None,
) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators or DEFAULT_SEPARATORS,
        length_function=len,
    )
    chunks: list[Chunk] = []

    for prepared in _prepare_source_units(units):
        unit = prepared.unit
        cleaned = prepared.text
        cursor = 0
        for local_index, part in enumerate(splitter.split_text(cleaned)):
            search_start = max(0, cursor - chunk_overlap)
            char_start = cleaned.find(part, search_start)
            if char_start < 0:
                char_start = None
            else:
                cursor = char_start + len(part)

            paragraph_start, paragraph_end = _paragraph_range(
                prepared.paragraph_spans,
                char_start,
                len(part),
            )
            paragraph = paragraph_start if paragraph_start is not None else unit.paragraph
            metadata = {**unit.metadata, "source_chunk_index": local_index}
            if paragraph_start is not None and paragraph_end is not None:
                metadata.update(
                    {
                        "paragraph_start": paragraph_start,
                        "paragraph_end": paragraph_end,
                    }
                )

            chunk_index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=build_chunk_id(
                        unit,
                        part,
                        local_index,
                        chunk_size,
                        chunk_overlap,
                    ),
                    text=part,
                    file_name=unit.file_name,
                    file_hash=unit.file_hash,
                    source_type=unit.source_type,
                    page=unit.page,
                    paragraph=paragraph,
                    chunk_index=chunk_index,
                    char_start=char_start,
                    metadata=metadata,
                )
            )
    return chunks
