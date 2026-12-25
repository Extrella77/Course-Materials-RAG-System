from course_rag.indexing.cleaning import clean_text
from course_rag.indexing.splitter import split_source_units
from course_rag.models import SourceUnit


def make_unit(text: str) -> SourceUnit:
    return SourceUnit(
        text=text,
        file_name="课程.txt",
        file_hash="abc123",
        source_type="txt",
        paragraph=1,
    )


def test_clean_text_preserves_paragraphs_and_normalizes_spaces() -> None:
    assert clean_text("  第一段\t内容。\r\n\r\n\r\n第二段。  ") == (
        "第一段 内容。\n\n第二段。"
    )


def test_splitter_creates_stable_ids() -> None:
    unit = make_unit("第一句。第二句。第三句。第四句。")

    first = split_source_units([unit], chunk_size=8, chunk_overlap=2)
    second = split_source_units([unit], chunk_size=8, chunk_overlap=2)

    assert len(first) > 1
    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert all(chunk.file_name == "课程.txt" for chunk in first)


def test_splitter_id_changes_with_parameters() -> None:
    unit = make_unit("课程资料中的一段测试文本。")

    small = split_source_units([unit], chunk_size=8, chunk_overlap=2)
    large = split_source_units([unit], chunk_size=12, chunk_overlap=2)

    assert small[0].chunk_id != large[0].chunk_id


def test_splitter_joins_consecutive_docx_paragraphs_with_range() -> None:
    units = [
        SourceUnit(
            text=text,
            file_name="网络答案.docx",
            file_hash="docx123",
            source_type="docx",
            paragraph=number,
        )
        for number, text in [
            (10, "为什么 TCP 建立连接时需要三次握手？"),
            (11, "答："),
            (12, "三次握手用于确认双方收发能力并协商初始序列号。"),
        ]
    ]

    chunks = split_source_units(units, chunk_size=100, chunk_overlap=20)
    repeated = split_source_units(units, chunk_size=100, chunk_overlap=20)

    assert len(chunks) == 1
    assert "为什么 TCP" in chunks[0].text
    assert "确认双方收发能力" in chunks[0].text
    assert chunks[0].paragraph == 10
    assert chunks[0].metadata["paragraph_start"] == 10
    assert chunks[0].metadata["paragraph_end"] == 12
    assert chunks[0].locator == "第 10–12 段"
    assert chunks[0].chunk_id == repeated[0].chunk_id


def test_splitter_does_not_join_different_files_or_pdf_pages() -> None:
    units = [
        SourceUnit(
            text="甲文件内容",
            file_name="甲.txt",
            file_hash="file-a",
            source_type="txt",
            paragraph=1,
        ),
        SourceUnit(
            text="乙文件内容",
            file_name="乙.txt",
            file_hash="file-b",
            source_type="txt",
            paragraph=1,
        ),
        SourceUnit(
            text="PDF 第一页",
            file_name="讲义.pdf",
            file_hash="pdf-1",
            source_type="pdf",
            page=1,
        ),
        SourceUnit(
            text="PDF 第二页",
            file_name="讲义.pdf",
            file_hash="pdf-1",
            source_type="pdf",
            page=2,
        ),
    ]

    chunks = split_source_units(units, chunk_size=100, chunk_overlap=20)

    assert [chunk.file_name for chunk in chunks] == ["甲.txt", "乙.txt", "讲义.pdf", "讲义.pdf"]
    assert chunks[0].text == "甲文件内容"
    assert chunks[1].text == "乙文件内容"
    assert chunks[2].page == 1
    assert chunks[3].page == 2
