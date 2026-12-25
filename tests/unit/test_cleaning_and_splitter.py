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
