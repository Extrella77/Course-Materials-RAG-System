"""Evaluation report exports."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from course_rag.evaluation.answer_runner import AnswerEvaluationResult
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


def write_comparison_report(
    results: list[EvaluationRunResult],
    output_root: Path,
    corpus_id: str,
    run_config: dict | None = None,
) -> dict[str, Path]:
    if not results:
        raise ValueError("至少需要一个评估结果才能生成对比报告")

    top_k_values = {result.summary.top_k for result in results}
    if len(top_k_values) != 1:
        raise ValueError("同一对比报告中的 Top-K 必须一致")

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    top_k = next(iter(top_k_values))
    output_dir = output_root / f"{timestamp}_{corpus_id}_comparison_k{top_k}"
    output_dir.mkdir(parents=True, exist_ok=False)

    summary_json = output_dir / "comparison_summary.json"
    summary_csv = output_dir / "comparison_summary.csv"
    item_csv = output_dir / "comparison_item_results.csv"
    config_json = output_dir / "run_config.json"
    chart_html = output_dir / "metrics_comparison.html"

    summaries = [result.summary.model_dump() for result in results]
    summary_json.write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(summaries).to_csv(summary_csv, index=False, encoding="utf-8-sig")

    item_rows = []
    for result in results:
        for record in result.records:
            row = {"strategy": result.summary.strategy, **record.model_dump()}
            row["retrieved_chunk_ids"] = json.dumps(
                row["retrieved_chunk_ids"], ensure_ascii=False
            )
            row["retrieved_sources"] = json.dumps(
                row["retrieved_sources"], ensure_ascii=False
            )
            item_rows.append(row)
    pd.DataFrame(item_rows).to_csv(item_csv, index=False, encoding="utf-8-sig")

    config_payload = {
        "corpus_id": corpus_id,
        "strategies": [result.summary.strategy for result in results],
        "top_k": top_k,
        **(run_config or {}),
    }
    config_json.write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    figure = go.Figure()
    metric_names = ["Hit Rate", "Recall", "MRR"]
    for result in results:
        summary = result.summary
        figure.add_bar(
            name=summary.strategy,
            x=metric_names,
            y=[summary.hit_rate, summary.recall, summary.mrr],
            text=[
                f"{summary.hit_rate:.3f}",
                f"{summary.recall:.3f}",
                f"{summary.mrr:.3f}",
            ],
            textposition="auto",
        )
    figure.update_layout(
        title=f"三种检索策略效果对比（Top-{top_k}）",
        barmode="group",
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


def write_answer_evaluation_report(
    result: AnswerEvaluationResult,
    output_root: Path,
    corpus_id: str,
    run_config: dict | None = None,
) -> dict[str, Path]:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    summary = result.summary
    output_dir = output_root / (
        f"{timestamp}_{corpus_id}_answers_{summary.strategy}_k{summary.top_k}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    summary_json = output_dir / "answer_summary.json"
    summary_csv = output_dir / "answer_summary.csv"
    item_csv = output_dir / "answer_results.csv"
    config_json = output_dir / "run_config.json"

    summary_json.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    pd.DataFrame([summary.model_dump()]).to_csv(
        summary_csv, index=False, encoding="utf-8-sig"
    )

    records = []
    for record in result.records:
        row = record.model_dump()
        row["cited_sources"] = json.dumps(row["cited_sources"], ensure_ascii=False)
        records.append(row)
    pd.DataFrame(records).to_csv(item_csv, index=False, encoding="utf-8-sig")

    config_payload = {
        "corpus_id": corpus_id,
        "strategy": summary.strategy,
        "top_k": summary.top_k,
        **(run_config or {}),
    }
    config_json.write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "output_dir": output_dir,
        "summary_json": summary_json,
        "summary_csv": summary_csv,
        "item_csv": item_csv,
        "config_json": config_json,
    }
