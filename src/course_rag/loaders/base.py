"""Shared loader protocol and file helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

from course_rag.models import SourceUnit


class DocumentLoader(Protocol):
    extensions: tuple[str, ...]

    def load(self, path: Path) -> list[SourceUnit]: ...


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()
