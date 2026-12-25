"""Evaluation report exports."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from course_rag.evaluation.runner import EvaluationRunResult


def create_run_id(corpus_id: str, strategy: str, top_k: int) -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}_{corpus_id}_{strategy}_k{top_k}"


def write_evaluation_report(
    result: EvaluationRunResult,
    output_root: Path,
    corpus_id: str,
    run_config: dict | None = None,
) -> dict[str, Path]:
    run_id = create_run_id(corpus_id, result.summary.strategy, result.summary.top_k)
    output_dir = output_root / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    summary_json = output_dir / "summary.json"
    summary_csv = output_dir / "summary.csv"
    item_csv = output_dir / "item_results.csv"
    config_json = output_dir / "run_config.json"
    chart_html = output_dir / "metrics.html"

    summary_json.write_text(result.summary.model_dump_json(indent=2), encoding="utf-8")
    pd.DataFrame([result.summary.model_dump()]).to_csv(
        summary_csv, index=False, encoding="utf-8-sig"
    )

    records = []
    for record in result.records:
        row = record.model_dump()
        row["retrieved_chunk_ids"] = json.dumps(row["retrieved_chunk_ids"], ensure_ascii=False)
        row["retrieved_sources"] = json.dumps(row["retrieved_sources"], ensure_ascii=False)
        records.append(row)
    pd.DataFrame(records).to_csv(item_csv, index=False, encoding="utf-8-sig")

    config_payload = {"corpus_id": corpus_id, **(run_config or {})}
    config_json.write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    figure = go.Figure(
        data=[
            go.Bar(
                x=["Hit Rate", "Recall", "MRR"],
                y=[result.summary.hit_rate, result.summary.recall, result.summary.mrr],
                text=[
                    f"{result.summary.hit_rate:.3f}",
                    f"{result.summary.recall:.3f}",
                    f"{result.summary.mrr:.3f}",
                ],
                textposition="auto",
            )
        ]
    )
    figure.update_layout(
        title=f"{result.summary.strategy} 检索效果（Top-{result.summary.top_k}）",
        yaxis_title="指标值",
        yaxis_range=[0, 1],
    )
    figure.write_html(chart_html, include_plotlyjs="cdn")

    return {
        "output_dir": output_dir,
        "summary_json": summary_json,
        "summary_csv": summary_csv,
        "item_csv": item_csv,
        "config_json": config_json,
        "chart_html": chart_html,
    }
