"""DOCX paragraph loader."""

from __future__ import annotations

from pathlib import Path

from docx import Document

from course_rag.loaders.base import sha256_file
from course_rag.models import SourceUnit


class DocxDocumentLoader:
    extensions = (".docx",)

    def load(self, path: Path) -> list[SourceUnit]:
        file_hash = sha256_file(path)
        document = Document(str(path))
        units: list[SourceUnit] = []

        for paragraph_number, paragraph in enumerate(document.paragraphs, start=1):
            text = paragraph.text.strip()
            if not text:
                continue
            units.append(
                SourceUnit(
                    text=text,
                    file_name=path.name,
                    file_hash=file_hash,
                    source_type="docx",
                    paragraph=paragraph_number,
                )
            )
        return units
