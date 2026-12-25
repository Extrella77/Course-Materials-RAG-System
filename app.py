"""Streamlit application for local course-material RAG workflows."""

from __future__ import annotations

import shutil
from pathlib import Path

import streamlit as st

from course_rag.config import PROJECT_ROOT, get_config
from course_rag.evaluation.dataset import load_evaluation_dataset
from course_rag.evaluation.reporting import write_comparison_report, write_evaluation_report
from course_rag.evaluation.runner import run_retrieval_evaluation
from course_rag.generation.deepseek import DeepSeekGenerator
from course_rag.generation.service import QAService
from course_rag.models import QARequest
from course_rag.runtime import RuntimeComponents, build_runtime

st.set_page_config(page_title="课程资料 RAG 系统", page_icon="📚", layout="wide")
config = get_config()


def current_runtime() -> RuntimeComponents | None:
    return st.session_state.get("runtime")


def save_uploaded_files(uploaded_files) -> int:
    saved = 0
    for uploaded in uploaded_files:
        suffix = Path(uploaded.name).suffix.lower()
        if suffix not in config.documents.allowed_extensions:
            continue
        target = config.paths.source_dir / Path(uploaded.name).name
        target.write_bytes(uploaded.getvalue())
        saved += 1
    return saved


st.title("基于 LangChain 的课程资料 RAG 问答与检索评估")
st.caption("本地解析、Embedding、检索和评估；DeepSeek 仅用于生成最终答案。")

with st.sidebar:
    st.subheader("运行配置")
    strategy = st.selectbox("检索方式", ["hybrid", "vector", "bm25"])
    top_k = st.slider("Top-K", min_value=1, max_value=10, value=config.retrieval.top_k)
    st.write(f"切片：{config.chunking.chunk_size} / 重叠 {config.chunking.chunk_overlap}")
    st.write(f"Embedding：`{config.embedding.model_name}`")
    st.write(
        "DeepSeek：已配置" if config.runtime.deepseek_configured else "DeepSeek：未配置"
    )
    runtime = current_runtime()
    if runtime:
        st.success(f"当前语料：{runtime.built_index.manifest.corpus_id}")
        st.write(f"片段数：{runtime.built_index.manifest.chunk_count}")
    else:
        st.info("请先在“资料管理”中构建索引。")

tab_documents, tab_qa, tab_evaluation = st.tabs(["资料管理", "RAG 问答", "检索评估"])

with tab_documents:
    st.subheader("课程资料")
    uploaded_files = st.file_uploader(
        "上传 PDF、DOCX 或 TXT",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )
    col_upload, col_samples, col_build = st.columns(3)
    with col_upload:
        if st.button("保存上传资料", disabled=not uploaded_files):
            count = save_uploaded_files(uploaded_files)
            st.success(f"已保存 {count} 个文件。")
    with col_samples:
        if st.button("使用仓库示例资料"):
            for sample in (PROJECT_ROOT / "data/samples").glob("*.txt"):
                shutil.copy2(sample, config.paths.source_dir / sample.name)
            st.success("示例资料已复制到 data/source。")
    with col_build:
        if st.button("构建或加载知识库", type="primary"):
            try:
                with st.spinner("正在加载模型并建立索引，首次运行可能需要数分钟……"):
                    st.session_state["runtime"] = build_runtime(config)
                runtime = current_runtime()
                action = "复用" if runtime and runtime.built_index.reused else "构建"
                st.success(f"索引{action}完成。")
            except Exception as exc:
                st.error(str(exc))

    source_files = sorted(
        path.name
        for path in config.paths.source_dir.iterdir()
        if path.is_file() and path.suffix.lower() in config.documents.allowed_extensions
    )
    st.write("当前资料：", source_files or "暂无")

with tab_qa:
    st.subheader("基于资料提问")
    question = st.text_area("问题", placeholder="例如：TCP 为什么需要三次握手？")
    if st.button("提交问题", type="primary", disabled=not question.strip()):
        runtime = current_runtime()
        if runtime is None:
            st.warning("请先构建知识库。")
        elif not config.runtime.deepseek_configured:
            st.warning("请在 .env 中配置 DEEPSEEK_API_KEY；本地检索评估不受影响。")
        else:
            try:
                with st.spinner("正在检索并生成答案……"):
                    response = QAService(
                        runtime.select(strategy), DeepSeekGenerator(config)
                    ).answer(QARequest(question=question, strategy=strategy, top_k=top_k))
                st.markdown(response.answer)
                st.caption(
                    f"检索 {response.retrieval_latency_ms:.1f} ms；"
                    f"生成 {response.generation_latency_ms:.1f} ms"
                )
                if response.citations:
                    st.subheader("资料来源")
                    for citation in response.citations:
                        with st.expander(
                            f"[{citation.number}] {citation.file_name}，{citation.locator}"
                        ):
                            st.write(citation.excerpt)
            except Exception as exc:
                st.error(str(exc))

with tab_evaluation:
    st.subheader("检索效果评估")
    dataset_path = st.text_input(
        "评估集路径",
        value=str(PROJECT_ROOT / "data/evaluation/sample_questions.jsonl"),
    )
    compare_all = st.checkbox("同时比较向量、BM25Plus 和混合检索", value=True)
    if st.button("运行评估", type="primary"):
        runtime = current_runtime()
        if runtime is None:
            st.warning("请先构建知识库。")
        else:
            try:
                with st.spinner("正在批量检索并计算指标……"):
                    items = load_evaluation_dataset(Path(dataset_path))
                    run_config = {
                        "dataset": dataset_path,
                        "chunk_size": config.chunking.chunk_size,
                        "chunk_overlap": config.chunking.chunk_overlap,
                    }
                    if compare_all:
                        strategies = ("vector", "bm25", "hybrid")
                        results = [
                            run_retrieval_evaluation(
                                runtime.select(item_strategy),
                                items,
                                item_strategy,
                                top_k,
                            )
                            for item_strategy in strategies
                        ]
                        paths = write_comparison_report(
                            results,
                            config.paths.output_dir,
                            runtime.built_index.manifest.corpus_id,
                            run_config=run_config,
                        )
                    else:
                        result = run_retrieval_evaluation(
                            runtime.select(strategy), items, strategy, top_k
                        )
                        paths = write_evaluation_report(
                            result,
                            config.paths.output_dir,
                            runtime.built_index.manifest.corpus_id,
                            run_config=run_config,
                        )

                if compare_all:
                    summaries = [result.summary.model_dump() for result in results]
                    st.dataframe(summaries, use_container_width=True)
                    st.success(f"三种策略对比报告已保存：{paths['output_dir']}")
                    st.download_button(
                        "下载对比汇总 CSV",
                        data=paths["summary_csv"].read_bytes(),
                        file_name="comparison_summary.csv",
                        mime="text/csv",
                    )
                else:
                    summary = result.summary
                    metric_columns = st.columns(4)
                    metric_columns[0].metric("Hit Rate", f"{summary.hit_rate:.3f}")
                    metric_columns[1].metric("Recall", f"{summary.recall:.3f}")
                    metric_columns[2].metric("MRR", f"{summary.mrr:.3f}")
                    metric_columns[3].metric(
                        "平均耗时", f"{summary.average_latency_ms:.1f} ms"
                    )
                    st.dataframe([record.model_dump() for record in result.records])
                    st.success(f"报告已保存：{paths['output_dir']}")
                    st.download_button(
                        "下载问题级 CSV",
                        data=paths["item_csv"].read_bytes(),
                        file_name="item_results.csv",
                        mime="text/csv",
                    )
            except Exception as exc:
                st.error(str(exc))
