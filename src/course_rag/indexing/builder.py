"""End-to-end local corpus index construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from course_rag.config import AppConfig
from course_rag.exceptions import CourseRAGError, IndexCorruptedError
from course_rag.indexing.embeddings import create_huggingface_embeddings
from course_rag.indexing.manifest import (
    IndexedFile,
    IndexManifest,
    chunk_metadata,
    compute_corpus_id,
    create_manifest,
    read_chunks,
    read_manifest,
    write_chunks,
    write_manifest,
)
from course_rag.indexing.splitter import split_source_units
from course_rag.loaders.base import sha256_file
from course_rag.loaders.registry import DocumentLoaderRegistry
from course_rag.models import Chunk

INDEX_FORMAT_VERSION = 3
HNSW_SYNC_THRESHOLD = 100_000


@dataclass(frozen=True)
class BuiltIndex:
    manifest: IndexManifest
    index_path: Path
    chunks: list[Chunk]
    vector_store: Chroma
    reused: bool


class CorpusIndexBuilder:
    def __init__(self, config: AppConfig, embeddings: Embeddings | None = None) -> None:
        self.config = config
        self.registry = DocumentLoaderRegistry(
            max_file_size_mb=config.documents.max_file_size_mb
        )
        self.embeddings = embeddings

    def build(self, source_dir: Path | None = None) -> BuiltIndex:
        source = source_dir or self.config.paths.source_dir
        paths = self.registry.discover(source)
        if not paths:
            raise CourseRAGError(f"未在 {source} 找到 PDF、DOCX 或 TXT 资料。")

        indexed_files = [
            IndexedFile(
                file_name=path.name,
                file_hash=sha256_file(path),
                size_bytes=path.stat().st_size,
            )
            for path in paths
        ]
        corpus_id = compute_corpus_id(
            indexed_files,
            self.config.chunking.chunk_size,
            self.config.chunking.chunk_overlap,
            self.config.embedding.model_name,
            index_format_version=INDEX_FORMAT_VERSION,
            hnsw_sync_threshold=HNSW_SYNC_THRESHOLD,
        )
        index_path = self.config.paths.index_dir / corpus_id
        manifest_path = index_path / "manifest.json"
        chunks_path = index_path / "chunks.jsonl"
        chroma_path = index_path / "chroma"

        embeddings = self.embeddings or create_huggingface_embeddings(
            self.config.embedding.model_name,
            self.config.embedding.device,
            self.config.embedding.normalize_embeddings,
        )

        if manifest_path.exists() and chunks_path.exists() and chroma_path.exists():
            manifest = read_manifest(manifest_path)
            chunks = read_chunks(chunks_path)
            if manifest.chunk_count != len(chunks):
                raise IndexCorruptedError(
                    f"本地索引不完整：{index_path}。请删除该目录后重新执行 index。"
                )
            vector_store = self._open_vector_store(chroma_path, corpus_id, embeddings)
            self._validate_vector_store(vector_store, chunks, index_path)
            return BuiltIndex(
                manifest=manifest,
                index_path=index_path,
                chunks=chunks,
                vector_store=vector_store,
                reused=True,
            )

        index_path.mkdir(parents=True, exist_ok=True)
        units = []
        for path in paths:
            units.extend(self.registry.load(path))
        chunks = split_source_units(
            units,
            chunk_size=self.config.chunking.chunk_size,
            chunk_overlap=self.config.chunking.chunk_overlap,
            separators=self.config.chunking.separators,
        )
        if not chunks:
            raise CourseRAGError("资料解析成功，但清洗和切分后没有可索引文本。")

        vector_store = self._open_vector_store(chroma_path, corpus_id, embeddings)
        vector_store.add_texts(
            texts=[chunk.text for chunk in chunks],
            metadatas=[chunk_metadata(chunk) for chunk in chunks],
            ids=[chunk.chunk_id for chunk in chunks],
        )
        self._validate_vector_store(vector_store, chunks, index_path)
        manifest = create_manifest(
            corpus_id,
            indexed_files,
            self.config.chunking.chunk_size,
            self.config.chunking.chunk_overlap,
            self.config.embedding.model_name,
            len(chunks),
            index_format_version=INDEX_FORMAT_VERSION,
            hnsw_sync_threshold=HNSW_SYNC_THRESHOLD,
        )
        write_chunks(chunks_path, chunks)
        write_manifest(manifest_path, manifest)
        return BuiltIndex(manifest, index_path, chunks, vector_store, reused=False)

    @staticmethod
    def _open_vector_store(
        chroma_path: Path,
        corpus_id: str,
        embeddings: Embeddings,
    ) -> Chroma:
        return Chroma(
            collection_name=f"course_{corpus_id}",
            persist_directory=str(chroma_path),
            embedding_function=embeddings,
            collection_metadata={"hnsw:sync_threshold": HNSW_SYNC_THRESHOLD},
        )

    @staticmethod
    def _validate_vector_store(
        vector_store: Chroma,
        chunks: list[Chunk],
        index_path: Path,
    ) -> None:
        try:
            stored_count = vector_store._collection.count()
            if stored_count != len(chunks):
                raise ValueError(
                    f"向量数量不一致：期望 {len(chunks)}，实际 {stored_count}"
                )
            if chunks and not vector_store.similarity_search_with_score(chunks[0].text, k=1):
                raise ValueError("向量查询没有返回结果")
        except Exception as exc:
            raise IndexCorruptedError(
                f"本地 Chroma 索引无法读取：{index_path}。"
                "请删除该目录后重新执行 index；课程原始资料不会受影响。"
            ) from exc
