"""The client's commands exist and describe themselves."""

from typer.testing import CliRunner

from m_kokoro.cli import app

runner = CliRunner()


def test_help_lists_the_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("speak", "stop", "status", "devices"):
        assert command in result.stdout
