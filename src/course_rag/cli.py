"""Command-line entry point for reproducible local workflows."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Annotated, Literal

import typer

from course_rag import __version__
from course_rag.config import DEFAULT_CONFIG_PATH, load_config
from course_rag.exceptions import CourseRAGError
from course_rag.logging_config import configure_logging

app = typer.Typer(
    name="course-rag",
    help="中文课程资料 RAG 问答与检索评估工具。",
    no_args_is_help=True,
)


def _safe_run(command) -> None:
    try:
        command()
    except CourseRAGError as exc:
        typer.echo(f"错误：{exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command()
def doctor(
    config: Annotated[
        Path,
        typer.Option("--config", help="YAML 配置文件路径。"),
    ] = DEFAULT_CONFIG_PATH,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="以 JSON 输出检查结果。"),
    ] = False,
    check_api: Annotated[
        bool,
        typer.Option("--check-api", help="执行一次最小 DeepSeek 请求，会消耗少量额度。"),
    ] = False,
) -> None:
    """Check local configuration without exposing the API key."""

    def run() -> None:
        settings = load_config(config)
        configure_logging(settings.runtime.course_rag_log_level)
        result = {
            "status": "ok",
            "application_version": __version__,
            "python_version": platform.python_version(),
            "python_supported": (3, 11) <= sys.version_info[:2] < (3, 13),
            "config_path": str(Path(config).resolve()),
            "source_dir": str(settings.paths.source_dir),
            "index_dir": str(settings.paths.index_dir),
            "output_dir": str(settings.paths.output_dir),
            "embedding_model": settings.embedding.model_name,
            "default_retrieval_strategy": settings.retrieval.strategy,
            "deepseek_configured": settings.runtime.deepseek_configured,
            "deepseek_model": settings.runtime.deepseek_model,
            "deepseek_base_url": settings.runtime.deepseek_base_url,
        }
        if check_api:
            from course_rag.generation.deepseek import DeepSeekGenerator

            result["deepseek_check"] = DeepSeekGenerator(settings).check_connection()
        if as_json:
            typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
            return

        typer.echo("课程资料 RAG 环境检查")
        typer.echo(f"- 应用版本：{result['application_version']}")
        typer.echo(f"- Python：{result['python_version']}")
        typer.echo(f"- 配置文件：{result['config_path']}")
        typer.echo(f"- Embedding：{result['embedding_model']}")
        typer.echo(f"- 默认检索：{result['default_retrieval_strategy']}")
        typer.echo(
            "- DeepSeek：已配置（密钥已隐藏）"
            if result["deepseek_configured"]
            else "- DeepSeek：未配置；本地检索与评估仍可使用"
        )
        if "deepseek_check" in result:
            typer.echo(f"- API 检查：{result['deepseek_check']}")

    _safe_run(run)


@app.command()
def version() -> None:
    """Print the application version."""
    typer.echo(__version__)


@app.command("index")
def index_command(
    source: Annotated[
        Path | None,
        typer.Option("--source", help="课程资料目录；默认使用配置中的 data/source。"),
    ] = None,
    config: Annotated[Path, typer.Option("--config")] = DEFAULT_CONFIG_PATH,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Build or reuse a local course-material index."""

    def run() -> None:
        from course_rag.indexing.builder import CorpusIndexBuilder

        settings = load_config(config)
        if source is not None:
            settings.paths.source_dir = source.resolve()
        built = CorpusIndexBuilder(settings).build()
        result = {
            "corpus_id": built.manifest.corpus_id,
            "file_count": len(built.manifest.files),
            "chunk_count": built.manifest.chunk_count,
            "index_path": str(built.index_path),
            "reused": built.reused,
        }
        if as_json:
            typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            typer.echo(f"语料 ID：{result['corpus_id']}")
            typer.echo(f"文件数：{result['file_count']}；片段数：{result['chunk_count']}")
            typer.echo(f"索引目录：{result['index_path']}")
            typer.echo("已复用现有索引" if built.reused else "索引构建完成")

    _safe_run(run)


@app.command("query")
def query_command(
    question: Annotated[str, typer.Argument(help="要询问的中文问题。")],
    strategy: Annotated[
        Literal["vector", "bm25", "hybrid"],
        typer.Option("--strategy"),
    ] = "hybrid",
    top_k: Annotated[int, typer.Option("--top-k", min=1, max=20)] = 3,
    config: Annotated[Path, typer.Option("--config")] = DEFAULT_CONFIG_PATH,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Retrieve course material and ask DeepSeek for a grounded answer."""

    def run() -> None:
        from course_rag.generation.deepseek import DeepSeekGenerator
        from course_rag.generation.service import QAService
        from course_rag.models import QARequest
        from course_rag.runtime import build_runtime

        settings = load_config(config)
        runtime = build_runtime(settings)
        response = QAService(
            runtime.select(strategy),
            DeepSeekGenerator(settings),
        ).answer(QARequest(question=question, strategy=strategy, top_k=top_k))
        if as_json:
            typer.echo(response.model_dump_json(indent=2))
            return
        typer.echo(response.answer)
        if response.citations:
            typer.echo("\n资料来源：")
            for citation in response.citations:
                typer.echo(f"[{citation.number}] {citation.file_name}，{citation.locator}")
        typer.echo(
            f"\n检索 {response.retrieval_latency_ms:.1f} ms；"
            f"生成 {response.generation_latency_ms:.1f} ms"
        )

    _safe_run(run)


@app.command("evaluate")
def evaluate_command(
    dataset: Annotated[
        Path,
        typer.Option("--dataset", help="JSONL 评估集。"),
    ] = Path("data/evaluation/sample_questions.jsonl"),
    strategy: Annotated[
        Literal["vector", "bm25", "hybrid"],
        typer.Option("--strategy"),
    ] = "hybrid",
    top_k: Annotated[int, typer.Option("--top-k", min=1, max=20)] = 3,
    config: Annotated[Path, typer.Option("--config")] = DEFAULT_CONFIG_PATH,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run deterministic retrieval evaluation without calling DeepSeek."""

    def run() -> None:
        from course_rag.evaluation.dataset import load_evaluation_dataset
        from course_rag.evaluation.reporting import write_evaluation_report
        from course_rag.evaluation.runner import run_retrieval_evaluation
        from course_rag.runtime import build_runtime

        settings = load_config(config)
        runtime = build_runtime(settings)
        items = load_evaluation_dataset(dataset)
        result = run_retrieval_evaluation(runtime.select(strategy), items, strategy, top_k)
        paths = write_evaluation_report(
            result,
            settings.paths.output_dir,
            runtime.built_index.manifest.corpus_id,
            run_config={
                "dataset": str(dataset.resolve()),
                "chunk_size": settings.chunking.chunk_size,
                "chunk_overlap": settings.chunking.chunk_overlap,
                "embedding_model": settings.embedding.model_name,
            },
        )
        if as_json:
            payload = {
                "summary": result.summary.model_dump(),
                "output_dir": str(paths["output_dir"]),
            }
            typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
            return
        summary = result.summary
        typer.echo(f"策略：{summary.strategy}；Top-K：{summary.top_k}")
        typer.echo(
            f"Hit Rate：{summary.hit_rate:.3f}；Recall：{summary.recall:.3f}；"
            f"MRR：{summary.mrr:.3f}"
        )
        typer.echo(f"平均检索耗时：{summary.average_latency_ms:.2f} ms")
        typer.echo(f"报告目录：{paths['output_dir']}")

    _safe_run(run)


@app.command("compare")
def compare_command(
    dataset: Annotated[
        Path,
        typer.Option("--dataset", help="JSONL 评估集。"),
    ] = Path("data/evaluation/sample_questions.jsonl"),
    top_k: Annotated[int, typer.Option("--top-k", min=1, max=20)] = 3,
    config: Annotated[Path, typer.Option("--config")] = DEFAULT_CONFIG_PATH,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Compare vector, BM25Plus, and hybrid retrieval in one report."""

    def run() -> None:
        from course_rag.evaluation.dataset import load_evaluation_dataset
        from course_rag.evaluation.reporting import write_comparison_report
        from course_rag.evaluation.runner import run_retrieval_evaluation
        from course_rag.runtime import build_runtime

        settings = load_config(config)
        runtime = build_runtime(settings)
        items = load_evaluation_dataset(dataset)
        strategies = ("vector", "bm25", "hybrid")
        results = [
            run_retrieval_evaluation(
                runtime.select(strategy),
                items,
                strategy,
                top_k,
            )
            for strategy in strategies
        ]
        paths = write_comparison_report(
            results,
            settings.paths.output_dir,
            runtime.built_index.manifest.corpus_id,
            run_config={
                "dataset": str(dataset.resolve()),
                "chunk_size": settings.chunking.chunk_size,
                "chunk_overlap": settings.chunking.chunk_overlap,
                "embedding_model": settings.embedding.model_name,
            },
        )
        summaries = [result.summary.model_dump() for result in results]
        if as_json:
            typer.echo(
                json.dumps(
                    {"summaries": summaries, "output_dir": str(paths["output_dir"])},
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return

        for summary in results:
            metrics = summary.summary
            typer.echo(
                f"{metrics.strategy}: Hit Rate={metrics.hit_rate:.3f}; "
                f"Recall={metrics.recall:.3f}; MRR={metrics.mrr:.3f}; "
                f"平均耗时={metrics.average_latency_ms:.2f} ms"
            )
        typer.echo(f"对比报告目录：{paths['output_dir']}")

    _safe_run(run)


@app.command("evaluate-answers")
def evaluate_answers_command(
    dataset: Annotated[
        Path,
        typer.Option("--dataset", help="包含可回答和资料外问题的 JSONL 评估集。"),
    ] = Path("data/evaluation/sample_questions.jsonl"),
    strategy: Annotated[
        Literal["vector", "bm25", "hybrid"],
        typer.Option("--strategy"),
    ] = "hybrid",
    top_k: Annotated[int, typer.Option("--top-k", min=1, max=20)] = 3,
    config: Annotated[Path, typer.Option("--config")] = DEFAULT_CONFIG_PATH,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Evaluate sourced answers and refusals; calls DeepSeek once per question."""

    def run() -> None:
        from course_rag.evaluation.answer_runner import run_answer_evaluation
        from course_rag.evaluation.dataset import load_evaluation_dataset
        from course_rag.evaluation.reporting import write_answer_evaluation_report
        from course_rag.generation.deepseek import DeepSeekGenerator
        from course_rag.generation.service import QAService
        from course_rag.runtime import build_runtime

        settings = load_config(config)
        runtime = build_runtime(settings)
        items = load_evaluation_dataset(dataset)
        service = QAService(
            runtime.select(strategy),
            DeepSeekGenerator(settings),
        )
        result = run_answer_evaluation(service, items, strategy, top_k)
        paths = write_answer_evaluation_report(
            result,
            settings.paths.output_dir,
            runtime.built_index.manifest.corpus_id,
            run_config={
                "dataset": str(dataset.resolve()),
                "model": settings.runtime.deepseek_model,
                "chunk_size": settings.chunking.chunk_size,
                "chunk_overlap": settings.chunking.chunk_overlap,
                "embedding_model": settings.embedding.model_name,
            },
        )

        summary = result.summary
        if as_json:
            typer.echo(
                json.dumps(
                    {
                        "summary": summary.model_dump(),
                        "output_dir": str(paths["output_dir"]),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return

        typer.echo(f"策略：{summary.strategy}；Top-K：{summary.top_k}")
        typer.echo(
            f"可回答问题正常回答率：{summary.answerable_response_rate:.3f}；"
            f"有来源答案比例：{summary.source_coverage_rate:.3f}；"
            f"资料外问题拒答率：{summary.refusal_rate:.3f}"
        )
        typer.echo(f"平均问答总耗时：{summary.average_total_latency_ms:.2f} ms")
        typer.echo(f"报告目录：{paths['output_dir']}")

    _safe_run(run)


if __name__ == "__main__":
    app()
