"""Chinese-aware deterministic chunking."""

from __future__ import annotations

import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter

from course_rag.indexing.cleaning import clean_text
from course_rag.models import Chunk, SourceUnit

DEFAULT_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", ""]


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

    for unit in units:
        cleaned = clean_text(unit.text)
        if not cleaned:
            continue
        cursor = 0
        for local_index, part in enumerate(splitter.split_text(cleaned)):
            search_start = max(0, cursor - chunk_overlap)
            char_start = cleaned.find(part, search_start)
            if char_start < 0:
                char_start = None
            else:
                cursor = char_start + len(part)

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
                    paragraph=unit.paragraph,
                    chunk_index=chunk_index,
                    char_start=char_start,
                    metadata={**unit.metadata, "source_chunk_index": local_index},
                )
            )
    return chunks
