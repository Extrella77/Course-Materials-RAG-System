import pytest
from pydantic import ValidationError

from course_rag.models import Chunk, EvaluationItem, RelevantSource


def test_chunk_locator_prefers_page() -> None:
    chunk = Chunk(
        chunk_id="c1",
        text="课程内容",
        file_name="sample.pdf",
        file_hash="hash",
        source_type="pdf",
        page=3,
        paragraph=8,
        chunk_index=0,
    )

    assert chunk.locator == "第 3 页"


def test_chunk_locator_displays_paragraph_range() -> None:
    chunk = Chunk(
        chunk_id="range",
        text="题目和答案",
        file_name="答案.docx",
        file_hash="hash",
        source_type="docx",
        paragraph=10,
        chunk_index=0,
        metadata={"paragraph_start": 10, "paragraph_end": 12},
    )

    assert chunk.locator == "第 10–12 段"


def test_relevant_source_requires_a_locator() -> None:
    with pytest.raises(ValidationError):
        RelevantSource(file_name="sample.txt")


def test_answerable_item_requires_sources() -> None:
    with pytest.raises(ValidationError):
        EvaluationItem(id="q1", question="问题", is_answerable=True)


def test_unanswerable_item_can_have_no_sources() -> None:
    item = EvaluationItem(id="q2", question="资料外问题", is_answerable=False)

    assert item.relevant_sources == []
