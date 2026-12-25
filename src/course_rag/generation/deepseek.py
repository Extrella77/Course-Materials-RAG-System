"""LangChain DeepSeek adapter with user-facing error classification."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_deepseek import ChatDeepSeek

from course_rag.config import AppConfig
from course_rag.exceptions import ConfigurationError, DeepSeekUnavailableError
from course_rag.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from course_rag.models import GenerationResult, RetrievalResult


class DeepSeekGenerator:
    def __init__(self, config: AppConfig, client: ChatDeepSeek | None = None) -> None:
        self.config = config
        runtime = config.runtime
        if client is None and not runtime.deepseek_configured:
            raise ConfigurationError(
                "DEEPSEEK_API_KEY 未配置；请复制 .env.example 为 .env 并填写密钥。"
            )
        self.client = client or ChatDeepSeek(
            model=runtime.deepseek_model,
            api_key=runtime.deepseek_api_key,
            base_url=runtime.deepseek_base_url,
            temperature=config.generation.temperature,
            max_tokens=config.generation.max_tokens,
            timeout=config.generation.request_timeout_seconds,
            max_retries=2,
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
            raise DeepSeekUnavailableError(self._friendly_error(exc)) from exc

        answer = self._content_to_text(response.content).strip()
        usage_source = getattr(response, "usage_metadata", None) or {}
        usage = {
            str(key): int(value)
            for key, value in usage_source.items()
            if isinstance(value, int)
        }
        return GenerationResult(
            answer=answer or "根据现有课程资料无法确定。",
            model_name=self.config.runtime.deepseek_model,
            usage=usage,
        )

    def check_connection(self) -> str:
        try:
            response = self.client.invoke("只回复 OK")
        except Exception as exc:
            raise DeepSeekUnavailableError(self._friendly_error(exc)) from exc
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
        if "402" in lowered or "insufficient balance" in lowered:
            return "DeepSeek 余额不足；本地检索与评估仍可使用。"
        if "401" in lowered or "authentication" in lowered or "api key" in lowered:
            return "DeepSeek API Key 无效或未授权。"
        if "429" in lowered or "rate limit" in lowered:
            return "DeepSeek 请求过于频繁，请稍后重试。"
        if "timeout" in lowered:
            return "DeepSeek 请求超时，请检查网络后重试。"
        return f"DeepSeek 调用失败：{message}"
