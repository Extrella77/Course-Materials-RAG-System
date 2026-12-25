from typer.testing import CliRunner

from course_rag.cli import app

runner = CliRunner()


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == "0.1.0"


def test_doctor_json_does_not_expose_secret(monkeypatch) -> None:
    monkeypatch.setenv("DASHSCOPE_API_KEY", "super-secret-value")

    result = runner.invoke(app, ["doctor", "--json"])

    assert result.exit_code == 0
    assert '"qwen_configured": true' in result.stdout
    assert '"qwen_model": "qwen4-max"' in result.stdout
    assert "super-secret-value" not in result.stdout
