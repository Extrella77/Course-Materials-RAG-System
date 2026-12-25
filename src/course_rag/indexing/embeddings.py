"""Local embedding factory."""

from __future__ import annotations

from langchain_huggingface import HuggingFaceEmbeddings


def create_huggingface_embeddings(
    model_name: str,
    device: str = "cpu",
    normalize_embeddings: bool = True,
) -> HuggingFaceEmbeddings:
    common_kwargs = {
        "model_name": model_name,
        "encode_kwargs": {"normalize_embeddings": normalize_embeddings},
    }
    try:
        return HuggingFaceEmbeddings(
            **common_kwargs,
            model_kwargs={"device": device, "local_files_only": True},
        )
    except OSError:
        return HuggingFaceEmbeddings(
            **common_kwargs,
            model_kwargs={"device": device},
        )
