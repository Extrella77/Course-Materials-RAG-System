"""Plain-text loader with common Chinese encodings."""

from __future__ import annotations

import re
from pathlib import Path

from course_rag.exceptions import DocumentDecodeError
from course_rag.loaders.base import sha256_file
from course_rag.models import SourceUnit


class TextDocumentLoader:
    extensions = (".txt",)
    encodings = ("utf-8", "utf-8-sig", "gb18030")

    def load(self, path: Path) -> list[SourceUnit]:
        data = path.read_bytes()
        text = self._decode(data, path.name)
        file_hash = sha256_file(path)
        paragraphs = re.split(r"(?:\r?\n){2,}", text)
        units: list[SourceUnit] = []

        for paragraph_number, paragraph in enumerate(paragraphs, start=1):
            value = paragraph.strip()
            if not value:
                continue
            units.append(
                SourceUnit(
                    text=value,
                    file_name=path.name,
                    file_hash=file_hash,
                    source_type="txt",
                    paragraph=paragraph_number,
                )
            )
        return units

    def _decode(self, data: bytes, file_name: str) -> str:
        for encoding in self.encodings:
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise DocumentDecodeError(
            f"无法解码文本文件 {file_name}；请转换为 UTF-8 或 GB18030。"
        )
