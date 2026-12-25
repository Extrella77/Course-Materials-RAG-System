from pathlib import Path

from langchain_core.embeddings import Embeddings

from course_rag.config import load_config
from course_rag.exceptions import IndexCorruptedError
from course_rag.indexing.builder import CorpusIndexBuilder
from course_rag.retrieval.vector import VectorRetriever


class DeterministicEmbeddings(Embeddings):
    def _embed(self, text: str) -> list[float]:
        return [
            float(text.count("网络")),
            float(text.count("数据库")),
            0.0,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_build_reuse_and_retrieve_index(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "课程.txt").write_text(
        "计算机网络介绍 TCP 连接。\n\n数据库介绍事务。",
        encoding="utf-8",
    )
    config = load_config()
    config.paths.source_dir = source_dir
    config.paths.index_dir = tmp_path / "indexes"
    config.paths.output_dir = tmp_path / "outputs"
    config.ensure_directories()
    config.chunking.chunk_size = 100
    config.chunking.chunk_overlap = 10
    config.embedding.model_name = "test-embedding"

    builder = CorpusIndexBuilder(config, embeddings=DeterministicEmbeddings())
    first = builder.build()
    second = builder.build()

    assert first.reused is False
    assert second.reused is True
    assert first.manifest.chunk_count == 1
    results = VectorRetriever(second.vector_store).retrieve("计算机网络", top_k=1)
    assert results[0].chunk.file_name == "课程.txt"
    assert "网络" in results[0].chunk.text
    assert results[0].chunk.locator == "第 1–2 段"


def test_reuse_rejects_incomplete_chunk_store(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "课程.txt").write_text("计算机网络介绍 TCP 连接。", encoding="utf-8")
    config = load_config()
    config.paths.source_dir = source_dir
    config.paths.index_dir = tmp_path / "indexes"
    config.paths.output_dir = tmp_path / "outputs"
    config.ensure_directories()
    config.embedding.model_name = "test-embedding"

    builder = CorpusIndexBuilder(config, embeddings=DeterministicEmbeddings())
    built = builder.build()
    (built.index_path / "chunks.jsonl").write_text("", encoding="utf-8")

    try:
        builder.build()
    except IndexCorruptedError as exc:
        assert "索引不完整" in str(exc)
    else:
        raise AssertionError("损坏索引应被拒绝复用")
