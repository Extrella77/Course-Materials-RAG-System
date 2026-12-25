from streamlit.testing.v1 import AppTest

from course_rag.config import PROJECT_ROOT


def test_streamlit_app_renders_core_workflows() -> None:
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)

    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["资料管理", "RAG 问答", "检索评估"]
    assert any("同时比较" in checkbox.label for checkbox in app.checkbox)
