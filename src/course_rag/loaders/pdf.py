"""Text PDF loader."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from course_rag.exceptions import ScannedPdfError
from course_rag.loaders.base import sha256_file
from course_rag.models import SourceUnit


class PdfDocumentLoader:
    extensions = (".pdf",)

    def load(self, path: Path) -> list[SourceUnit]:
        file_hash = sha256_file(path)
        reader = PdfReader(str(path))
        units: list[SourceUnit] = []
        empty_pages: list[int] = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                empty_pages.append(page_number)
                continue
            units.append(
                SourceUnit(
                    text=text,
                    file_name=path.name,
                    file_hash=file_hash,
                    source_type="pdf",
                    page=page_number,
                    metadata={"empty_pages": empty_pages.copy()},
                )
            )

        if not units:
            raise ScannedPdfError(
                f"PDF 未检测到可提取文字，可能是扫描件：{path.name}；本期不支持 OCR。"
            )
        return units
