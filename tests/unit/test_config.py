from pathlib import Path

import pytest

from course_rag.config import ChunkingSettings, load_config


def test_default_config_loads_and_resolves_paths() -> None:
    config = load_config()

    assert config.chunking.chunk_size == 400
    assert config.retrieval.strategy == "hybrid"
    assert config.paths.source_dir.is_absolute()
    assert config.paths.source_dir.name == "source"


def test_chunk_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValueError, match="chunk_overlap"):
        ChunkingSettings(chunk_size=100, chunk_overlap=100)


def test_custom_config_path(tmp_path: Path) -> None:
    config_file = tmp_path / "settings.yaml"
    config_file.write_text(
        "chunking:\n  chunk_size: 256\n  chunk_overlap: 32\n",
        encoding="utf-8",
    )

    config = load_config(config_file)

    assert config.chunking.chunk_size == 256
    assert config.chunking.chunk_overlap == 32
