"""Logging setup without secret-bearing configuration dumps."""

from __future__ import annotations

import logging


def configure_logging(level: str = "INFO") -> None:
    """Configure a concise process-wide logging format."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
