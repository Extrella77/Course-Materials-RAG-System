"""LangChain Qwen adapter using Alibaba Cloud Model Studio's OpenAI-compatible API."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from course_rag.config import AppConfig
from course_rag.exceptions import ConfigurationError, QwenUnavailableError
from course_rag.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from course_rag.models import GenerationResult, RetrievalResult


class QwenGenerator:
    def __init__(self, config: AppConfig, client: ChatOpenAI | None = None) -> None:
        self.config = config
        runtime = config.runtime
        if client is None and not runtime.qwen_configured:
            raise ConfigurationError(
                "DASHSCOPE_API_KEY 未配置；请复制 .env.example 为 .env 并填写密钥。"
            )
        self.client = client or ChatOpenAI(
            model=runtime.qwen_model,
            api_key=runtime.dashscope_api_key,
            base_url=runtime.qwen_base_url,
            temperature=config.generation.temperature,
            max_tokens=config.generation.max_tokens,
            timeout=config.generation.request_timeout_seconds,
            max_retries=2,
            extra_body={"enable_thinking": False},
        )

    def generate(
        self,
        question: str,
        results: list[RetrievalResult],
    ) -> GenerationResult:
        user_prompt, _ = build_user_prompt(question, results)
        try:
            response = self.client.invoke(
                [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
            )
        except Exception as exc:  # provider errors vary across SDK versions
            raise QwenUnavailableError(self._friendly_error(exc)) from exc

        answer = self._content_to_text(response.content).strip()
        usage_source = getattr(response, "usage_metadata", None) or {}
        usage = {
            str(key): int(value)
            for key, value in usage_source.items()
            if isinstance(value, int)
        }
        return GenerationResult(
            answer=answer or "根据现有课程资料无法确定。",
            model_name=self.config.runtime.qwen_model,
            usage=usage,
        )

    def check_connection(self) -> str:
        try:
            response = self.client.invoke("只回复 OK")
        except Exception as exc:
            raise QwenUnavailableError(self._friendly_error(exc)) from exc
        return self._content_to_text(response.content).strip()

    @staticmethod
    def _content_to_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            return "".join(parts)
        return str(content)

    @staticmethod
    def _friendly_error(exc: Exception) -> str:
        message = str(exc)
        lowered = message.lower()
        if (
            "402" in lowered
            or "insufficient balance" in lowered
            or "allocationquota.free" in lowered
            or "quota" in lowered and "exceed" in lowered
        ):
            return "Qwen 免费额度或账户余额不足；本地检索与评估仍可使用。"
        if (
            "401" in lowered
            or "authentication" in lowered
            or "api key" in lowered
            or "invalidapikey" in lowered
        ):
            return "阿里云百炼 API Key 无效、未授权或不属于当前业务空间。"
        if "403" in lowered or "accessdenied" in lowered:
            return "Qwen 模型尚未开通，或当前账号没有访问权限。"
        if "429" in lowered or "rate limit" in lowered or "throttling" in lowered:
            return "Qwen 请求过于频繁，请稍后重试。"
        if "timeout" in lowered:
            return "Qwen 请求超时，请检查网络后重试。"
        return f"Qwen 调用失败：{message}"
