from pathlib import Path

import pytest
from docx import Document
from pypdf import PdfWriter

from course_rag.exceptions import ScannedPdfError, UnsupportedDocumentError
from course_rag.loaders.registry import DocumentLoaderRegistry


def test_text_loader_supports_utf8_and_paragraphs(tmp_path: Path) -> None:
    source = tmp_path / "课程.txt"
    source.write_text("第一段。\n\n第二段。", encoding="utf-8")

    units = DocumentLoaderRegistry().load(source)

    assert [unit.text for unit in units] == ["第一段。", "第二段。"]
    assert [unit.paragraph for unit in units] == [1, 2]
    assert all(unit.source_type == "txt" for unit in units)


def test_text_loader_supports_gb18030(tmp_path: Path) -> None:
    source = tmp_path / "旧编码.txt"
    source.write_bytes("中文课程资料".encode("gb18030"))

    units = DocumentLoaderRegistry().load(source)

    assert units[0].text == "中文课程资料"


def test_docx_loader_preserves_original_paragraph_number(tmp_path: Path) -> None:
    source = tmp_path / "课程.docx"
    document = Document()
    document.add_paragraph("第一段")
    document.add_paragraph("")
    document.add_paragraph("第三段")
    document.save(source)

    units = DocumentLoaderRegistry().load(source)

    assert [unit.paragraph for unit in units] == [1, 3]
    assert [unit.text for unit in units] == ["第一段", "第三段"]


def test_blank_pdf_is_reported_as_scanned(tmp_path: Path) -> None:
    source = tmp_path / "扫描件.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    with source.open("wb") as stream:
        writer.write(stream)

    with pytest.raises(ScannedPdfError, match="不支持 OCR"):
        DocumentLoaderRegistry().load(source)


def test_unsupported_extension_has_clear_message(tmp_path: Path) -> None:
    source = tmp_path / "课程.doc"
    source.write_bytes(b"old word")

    with pytest.raises(UnsupportedDocumentError, match="仅支持"):
        DocumentLoaderRegistry().load(source)


def test_registry_discovers_supported_files_only(tmp_path: Path) -> None:
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "ignored.md").write_text("x", encoding="utf-8")

    discovered = DocumentLoaderRegistry().discover(tmp_path)

    assert [path.name for path in discovered] == ["a.txt", "b.txt"]
