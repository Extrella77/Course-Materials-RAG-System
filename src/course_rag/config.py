"""Application configuration loaded from YAML and environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from course_rag.exceptions import ConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"


class PathSettings(BaseModel):
    source_dir: Path = Path("data/source")
    index_dir: Path = Path("data/indexes")
    output_dir: Path = Path("data/outputs")


class DocumentSettings(BaseModel):
    allowed_extensions: list[str] = Field(default_factory=lambda: [".pdf", ".docx", ".txt"])
    max_file_size_mb: int = Field(default=50, gt=0)

    @model_validator(mode="after")
    def normalize_extensions(self) -> DocumentSettings:
        normalized = []
        for extension in self.allowed_extensions:
            value = extension.lower().strip()
            normalized.append(value if value.startswith(".") else f".{value}")
        self.allowed_extensions = sorted(set(normalized))
        return self


class ChunkingSettings(BaseModel):
    chunk_size: int = Field(default=400, gt=0)
    chunk_overlap: int = Field(default=80, ge=0)
    separators: list[str] = Field(
        default_factory=lambda: ["\n\n", "\n", "。", "！", "？", "；", "，", ""]
    )

    @model_validator(mode="after")
    def validate_overlap(self) -> ChunkingSettings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap 必须小于 chunk_size")
        return self


class EmbeddingSettings(BaseModel):
    model_name: str = "BAAI/bge-small-zh-v1.5"
    normalize_embeddings: bool = True
    device: str = "cpu"


class RetrievalSettings(BaseModel):
    strategy: Literal["vector", "bm25", "hybrid"] = "hybrid"
    top_k: int = Field(default=3, ge=1, le=20)
    candidate_k: int = Field(default=10, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1)
    min_vector_score: float | None = None

    @model_validator(mode="after")
    def validate_candidate_count(self) -> RetrievalSettings:
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k 不能小于 top_k")
        return self


class GenerationSettings(BaseModel):
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=800, ge=1)
    request_timeout_seconds: int = Field(default=60, ge=1)


class RuntimeSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    dashscope_api_key: str | None = None
    qwen_model: str = "qwen4-max"
    qwen_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    course_rag_log_level: str = "INFO"

    @property
    def qwen_configured(self) -> bool:
        return bool(self.dashscope_api_key and self.dashscope_api_key.strip())


class AppConfig(BaseModel):
    paths: PathSettings = Field(default_factory=PathSettings)
    documents: DocumentSettings = Field(default_factory=DocumentSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    runtime: RuntimeSettings = Field(default_factory=RuntimeSettings)

    def resolve_paths(self, root: Path = PROJECT_ROOT) -> AppConfig:
        for field_name in ("source_dir", "index_dir", "output_dir"):
            path = getattr(self.paths, field_name)
            if not path.is_absolute():
                setattr(self.paths, field_name, (root / path).resolve())
        return self

    def ensure_directories(self) -> None:
        self.paths.source_dir.mkdir(parents=True, exist_ok=True)
        self.paths.index_dir.mkdir(parents=True, exist_ok=True)
        self.paths.output_dir.mkdir(parents=True, exist_ok=True)


def load_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> AppConfig:
    path = Path(config_path)
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    if not path.exists():
        raise ConfigurationError(f"配置文件不存在：{path}")

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        config = AppConfig(**raw).resolve_paths()
    except (OSError, yaml.YAMLError, ValueError) as exc:
        raise ConfigurationError(f"配置文件无效：{path}；{exc}") from exc
    config.ensure_directories()
    return config


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    return load_config()
