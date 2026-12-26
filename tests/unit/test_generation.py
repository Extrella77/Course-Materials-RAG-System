from langchain_core.messages import AIMessage

from course_rag.config import load_config
from course_rag.generation.prompts import build_context, build_user_prompt
from course_rag.generation.qwen import QwenGenerator
from course_rag.generation.service import REFUSAL_TEXT, QAService
from course_rag.models import Chunk, GenerationResult, QARequest, RetrievalResult


def make_result() -> RetrievalResult:
    return RetrievalResult(
        chunk=Chunk(
            chunk_id="c1",
            text="TCP 通过三次握手建立连接。",
            file_name="网络.pdf",
            file_hash="hash",
            source_type="pdf",
            page=8,
            chunk_index=0,
        ),
        score=0.9,
        rank=1,
        strategy="vector",
    )


class StaticRetriever:
    def __init__(self, results: list[RetrievalResult]) -> None:
        self.results = results

    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]:
        return self.results[:top_k]


class StaticGenerator:
    def generate(self, question: str, results: list[RetrievalResult]) -> GenerationResult:
        return GenerationResult(answer="TCP 使用三次握手。[1]", model_name="mock")


class RefusalGenerator:
    def generate(self, question: str, results: list[RetrievalResult]) -> GenerationResult:
        return GenerationResult(
            answer="根据现有课程资料无法确定该问题的答案。",
            model_name="mock",
        )


class FakeChatModel:
    def __init__(self, content="答案 [1]") -> None:
        self.content = content
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return AIMessage(content=self.content)


class CapturingChatModel:
    kwargs = {}

    def __init__(self, **kwargs) -> None:
        type(self).kwargs = kwargs


def test_prompt_contains_numbered_source_and_location() -> None:
    context, citations = build_context([make_result()])
    prompt, _ = build_user_prompt("TCP 如何建立连接？", [make_result()])

    assert "[1] 文件：网络.pdf；位置：第 8 页" in context
    assert "TCP 如何建立连接？" in prompt
    assert citations[0].chunk_id == "c1"


def test_qa_service_refuses_without_retrieval_results() -> None:
    response = QAService(StaticRetriever([]), StaticGenerator()).answer(
        QARequest(question="资料外问题")
    )

    assert response.answer == REFUSAL_TEXT
    assert response.answerable is False
    assert response.citations == []


def test_qa_service_returns_system_generated_citations() -> None:
    response = QAService(StaticRetriever([make_result()]), StaticGenerator()).answer(
        QARequest(question="TCP 如何建立连接？")
    )

    assert response.answerable is True
    assert response.citations[0].file_name == "网络.pdf"
    assert response.citations[0].locator == "第 8 页"
    assert response.model_name == "mock"


def test_qa_service_detects_refusal_without_exact_punctuation() -> None:
    response = QAService(StaticRetriever([make_result()]), RefusalGenerator()).answer(
        QARequest(question="资料不足的问题")
    )

    assert response.answerable is False


def test_qwen_adapter_accepts_injected_client(monkeypatch) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    config = load_config()
    client = FakeChatModel()
    generator = QwenGenerator(config, client=client)

    result = generator.generate("问题", [make_result()])

    assert result.answer == "答案 [1]"
    assert len(client.messages) == 2


def test_qwen_adapter_uses_dashscope_compatible_defaults(monkeypatch) -> None:
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    monkeypatch.setattr("course_rag.generation.qwen.ChatOpenAI", CapturingChatModel)

    QwenGenerator(load_config())

    assert CapturingChatModel.kwargs["model"] == "qwen4-max"
    assert str(CapturingChatModel.kwargs["base_url"]).endswith("/compatible-mode/v1")
    assert CapturingChatModel.kwargs["extra_body"] == {"enable_thinking": False}


def test_qwen_error_classification() -> None:
    assert "余额不足" in QwenGenerator._friendly_error(Exception("402 insufficient balance"))
    assert "API Key" in QwenGenerator._friendly_error(Exception("401 authentication"))
    assert "尚未开通" in QwenGenerator._friendly_error(Exception("403 AccessDenied"))
