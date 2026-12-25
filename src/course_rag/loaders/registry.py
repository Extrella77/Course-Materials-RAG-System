"""Loader selection, validation, and source discovery."""

from __future__ import annotations

from pathlib import Path

from course_rag.exceptions import UnsupportedDocumentError
from course_rag.loaders.base import DocumentLoader
from course_rag.loaders.docx import DocxDocumentLoader
from course_rag.loaders.pdf import PdfDocumentLoader
from course_rag.loaders.text import TextDocumentLoader
from course_rag.models import SourceUnit


class DocumentLoaderRegistry:
    def __init__(
        self,
        loaders: list[DocumentLoader] | None = None,
        max_file_size_mb: int = 50,
    ) -> None:
        self.loaders = loaders or [PdfDocumentLoader(), DocxDocumentLoader(), TextDocumentLoader()]
        self.max_file_size_bytes = max_file_size_mb * 1024 * 1024
        self._by_extension = {
            extension: loader
            for loader in self.loaders
            for extension in loader.extensions
        }

    @property
    def allowed_extensions(self) -> tuple[str, ...]:
        return tuple(sorted(self._by_extension))

    def discover(self, source_dir: Path) -> list[Path]:
        if not source_dir.exists():
            return []
        return sorted(
            path
            for path in source_dir.iterdir()
            if path.is_file() and path.suffix.lower() in self._by_extension
        )

    def load(self, path: Path | str) -> list[SourceUnit]:
        target = Path(path)
        if not target.is_file():
            raise UnsupportedDocumentError(f"文件不存在：{target}")
        extension = target.suffix.lower()
        loader = self._by_extension.get(extension)
        if loader is None:
            supported = "、".join(self.allowed_extensions)
            raise UnsupportedDocumentError(
                f"不支持 {extension or '无扩展名'}；仅支持 {supported}。"
            )
        if target.stat().st_size > self.max_file_size_bytes:
            limit_mb = self.max_file_size_bytes // (1024 * 1024)
            raise UnsupportedDocumentError(f"文件超过 {limit_mb} MB 限制：{target.name}")
        return loader.load(target)
