"""Grounded-answer prompt construction."""

from __future__ import annotations

from course_rag.models import Citation, RetrievalResult

SYSTEM_PROMPT = """你是课程资料问答助手。
只使用用户消息中“资料片段”的内容回答问题，不使用未提供的外部知识。
如果资料不足以支持答案，必须明确回答“根据现有课程资料无法确定”。
不得编造资料名称、页码、定义、数据或结论。
使用简洁、准确的中文回答；引用资料时使用 [1]、[2] 形式的标记。"""


def build_context(results: list[RetrievalResult]) -> tuple[str, list[Citation]]:
    blocks: list[str] = []
    citations: list[Citation] = []
    for number, result in enumerate(results, start=1):
        chunk = result.chunk
        blocks.append(
            f"[{number}] 文件：{chunk.file_name}；位置：{chunk.locator}\n片段：{chunk.text}"
        )
        citations.append(
            Citation(
                number=number,
                file_name=chunk.file_name,
                locator=chunk.locator,
                chunk_id=chunk.chunk_id,
                excerpt=chunk.text[:240],
            )
        )
    return "\n\n".join(blocks), citations


def build_user_prompt(question: str, results: list[RetrievalResult]) -> tuple[str, list[Citation]]:
    context, citations = build_context(results)
    prompt = f"""资料片段：
{context}

问题：{question}

请依据资料片段作答。"""
    return prompt, citations
