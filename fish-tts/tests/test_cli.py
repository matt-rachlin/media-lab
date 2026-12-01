from typer.testing import CliRunner

from fish_tts.cli import app

runner = CliRunner()


def test_serve_command_exists():
    result = runner.invoke(app, ["serve", "--help"])
    assert result.exit_code == 0
    assert "Start the fish-tts daemon" in result.output
    assert "--config" in result.output
