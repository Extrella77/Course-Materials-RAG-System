"""Persistent corpus manifest and chunk storage."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from course_rag import __version__
from course_rag.models import Chunk


class IndexedFile(BaseModel):
    file_name: str
    file_hash: str
    size_bytes: int = Field(ge=0)


class IndexManifest(BaseModel):
    schema_version: int = 1
    index_format_version: int = 1
    corpus_id: str
    created_at: datetime
    files: list[IndexedFile]
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    hnsw_sync_threshold: int = 1000
    chunk_count: int = Field(ge=0)
    application_version: str = __version__


def compute_corpus_id(
    files: list[IndexedFile],
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
    index_format_version: int = 1,
    hnsw_sync_threshold: int = 1000,
) -> str:
    payload = {
        "files": [item.model_dump() for item in sorted(files, key=lambda item: item.file_name)],
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embedding_model": embedding_model,
        "index_format_version": index_format_version,
        "hnsw_sync_threshold": hnsw_sync_threshold,
    }
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def create_manifest(
    corpus_id: str,
    files: list[IndexedFile],
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
    chunk_count: int,
    index_format_version: int = 1,
    hnsw_sync_threshold: int = 1000,
) -> IndexManifest:
    return IndexManifest(
        index_format_version=index_format_version,
        corpus_id=corpus_id,
        created_at=datetime.now(UTC),
        files=files,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embedding_model=embedding_model,
        hnsw_sync_threshold=hnsw_sync_threshold,
        chunk_count=chunk_count,
    )


def write_manifest(path: Path, manifest: IndexManifest) -> None:
    path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")


def read_manifest(path: Path) -> IndexManifest:
    return IndexManifest.model_validate_json(path.read_text(encoding="utf-8"))


def write_chunks(path: Path, chunks: list[Chunk]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for chunk in chunks:
            stream.write(chunk.model_dump_json())
            stream.write("\n")


def read_chunks(path: Path) -> list[Chunk]:
    return [
        Chunk.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def chunk_metadata(chunk: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "file_name": chunk.file_name,
        "file_hash": chunk.file_hash,
        "source_type": chunk.source_type,
        "page": chunk.page if chunk.page is not None else -1,
        "paragraph": chunk.paragraph if chunk.paragraph is not None else -1,
        "chunk_index": chunk.chunk_index,
        "char_start": chunk.char_start if chunk.char_start is not None else -1,
        "metadata_json": json.dumps(chunk.metadata, ensure_ascii=False, sort_keys=True),
    }


def chunk_from_document(text: str, metadata: dict[str, Any]) -> Chunk:
    page = int(metadata.get("page", -1))
    paragraph = int(metadata.get("paragraph", -1))
    char_start = int(metadata.get("char_start", -1))
    return Chunk(
        chunk_id=str(metadata["chunk_id"]),
        text=text,
        file_name=str(metadata["file_name"]),
        file_hash=str(metadata["file_hash"]),
        source_type=str(metadata["source_type"]),
        page=None if page < 0 else page,
        paragraph=None if paragraph < 0 else paragraph,
        chunk_index=int(metadata["chunk_index"]),
        char_start=None if char_start < 0 else char_start,
        metadata=json.loads(str(metadata.get("metadata_json", "{}"))),
    )
