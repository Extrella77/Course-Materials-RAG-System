"""JSONL evaluation dataset loading and validation."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from course_rag.exceptions import EvaluationDatasetError
from course_rag.models import EvaluationItem


def load_evaluation_dataset(path: Path | str) -> list[EvaluationItem]:
    target = Path(path)
    if not target.is_file():
        raise EvaluationDatasetError(f"评估数据集不存在：{target}")

    items: list[EvaluationItem] = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = EvaluationItem.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise EvaluationDatasetError(f"评估数据第 {line_number} 行无效：{exc}") from exc
        if item.id in seen_ids:
            raise EvaluationDatasetError(f"评估数据 ID 重复：{item.id}")
        seen_ids.add(item.id)
        items.append(item)

    if not items:
        raise EvaluationDatasetError("评估数据集为空。")
    return items
