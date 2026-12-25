"""Shared Chinese tokenization for indexing and querying."""

from __future__ import annotations

import re

import jieba

TOKEN_PATTERN = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)


def tokenize_chinese(text: str) -> list[str]:
    return [
        token.lower()
        for token in jieba.lcut(text, cut_all=False)
        if token.strip() and TOKEN_PATTERN.fullmatch(token.strip())
    ]
