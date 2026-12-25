from typer.testing import CliRunner

from course_rag.cli import app

runner = CliRunner()


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == "0.1.0"


def test_doctor_json_does_not_expose_secret(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "super-secret-value")

    result = runner.invoke(app, ["doctor", "--json"])

    assert result.exit_code == 0
    assert '"deepseek_configured": true' in result.stdout
    assert "super-secret-value" not in result.stdout
