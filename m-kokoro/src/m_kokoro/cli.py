from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(name="kokoroctl", help="Control the m-kokoro TTS daemon.")
console = Console()

voice_app = typer.Typer(help="Voice management commands.")
param_app = typer.Typer(help="Parameter management commands.")

app.add_typer(voice_app, name="voice")
app.add_typer(param_app, name="param")


def _socket_path() -> str:
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    path = os.environ.get("M_KOKORO_SOCKET", str(Path(runtime_dir) / "m-kokoro.sock"))
    return path


def _connect() -> socket.socket:
    path = _socket_path()
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(path)
        sock.settimeout(30.0)
        return sock
    except FileNotFoundError:
        console.print("[red]Daemon not running.[/red] Start with: systemctl --user start m-kokoro")
        raise SystemExit(1) from None
    except ConnectionRefusedError:
        console.print("[red]Daemon not responding.[/red]")
        raise SystemExit(1) from None


def _send_recv(msg: dict) -> dict:
    sock = _connect()
    try:
        sock.sendall((json.dumps(msg) + "\n").encode("utf-8"))
        data = b""
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            data += chunk
            if b"\n" in data:
                break
        if data:
            return json.loads(data.decode("utf-8").strip())
        return {}
    except TimeoutError:
        console.print("[red]Daemon timed out.[/red]")
        raise SystemExit(1) from None
    finally:
        sock.close()


@app.command("speek")
def speak(
    text: str = typer.Argument(None, help="Text to speak"),
    file: Path = typer.Option(None, "--file", "-f", help="Read text from file"),  # noqa: B008
    stdin: bool = typer.Option(False, "--stdin", help="Read text from stdin"),
):
    """Speak text."""
    if stdin:
        _stream_stdin()
        return
    if file:
        text = file.read_text()
    if not text:
        console.print("[red]Provide text, --file, or --stdin[/red]")
        raise SystemExit(1)
    _speak_and_wait(text)


def _speak_and_wait(text: str) -> None:
    sock = _connect()
    try:
        msg = json.dumps({"type": "speak", "text": text, "id": "speak"})
        sock.sendall((msg + "\n").encode("utf-8"))
        sock.settimeout(120.0)
        buf = b""
        while True:
            try:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if line.strip():
                        resp = json.loads(line.decode("utf-8"))
                        if resp.get("type") == "done":
                            return
                        if resp.get("type") == "error":
                            console.print(f"[red]Error: {resp.get('message')}[/red]")
                            raise SystemExit(1)
            except TimeoutError:
                console.print("[red]Timed out waiting for audio to finish.[/red]")
                break
    finally:
        sock.close()


def _stream_stdin() -> None:
    import uuid

    session = f"stdin-{uuid.uuid4().hex[:8]}"
    sock = _connect()

    fd = sys.stdin.fileno()
    try:
        while True:
            data = os.read(fd, 4096)
            if not data:
                break
            msg = json.dumps(
                {"type": "stream_text", "text": data.decode("utf-8"), "session": session}
            )
            sock.sendall((msg + "\n").encode("utf-8"))
        end_msg = json.dumps({"type": "end_stream", "session": session})
        sock.sendall((end_msg + "\n").encode("utf-8"))

        sock.settimeout(120.0)
        buf = b""
        while True:
            try:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if line.strip():
                        resp = json.loads(line.decode("utf-8"))
                        if resp.get("type") == "done":
                            return
                        if resp.get("type") == "error":
                            console.print(f"[red]Error: {resp.get('message')}[/red]")
                            return
            except TimeoutError:
                console.print("[red]Timed out waiting for audio to finish.[/red]")
                break
    finally:
        sock.close()


@app.command()
def stop(session: str = typer.Argument(None, help="Session to stop (all if omitted)")):
    """Stop speaking."""
    msg: dict = {"type": "stop", "id": "stop"}
    if session:
        msg["session"] = session
    resp = _send_recv(msg)
    if resp.get("type") == "ok":
        console.print("Stopped.")


@voice_app.command("list")
def voice_list():
    """List available voices."""
    resp = _send_recv({"type": "list_voices", "id": "lv"})
    if resp.get("type") == "result":
        for v in resp["data"]["voices"]:
            console.print(f"  {v}")


@voice_app.command("set")
def voice_set(name: str):
    """Switch to a different voice."""
    resp = _send_recv({"type": "set_voice", "voice": name, "id": "sv"})
    if resp.get("type") == "ok":
        console.print(f"Switched to voice: {name}")
    elif resp.get("type") == "error":
        console.print(f"[red]Error: {resp.get('message')}[/red]")
        raise SystemExit(1)


@param_app.command("set")
def param_set(key: str, value: str):
    """Set a runtime parameter."""
    try:
        typed_value: int | float = int(value)
    except ValueError:
        typed_value = float(value)
    resp = _send_recv({"type": "set_param", "param": key, "value": typed_value, "id": "sp"})
    if resp.get("type") == "ok":
        console.print(f"Set {key} = {typed_value}")
    elif resp.get("type") == "error":
        console.print(f"[red]Error: {resp.get('message')}[/red]")


@param_app.command("list")
def param_list():
    """Show current parameter values."""
    resp = _send_recv({"type": "status", "id": "st"})
    if resp.get("type") == "result":
        d = resp["data"]
        table = Table(title="Parameters")
        table.add_column("Parameter")
        table.add_column("Value")
        table.add_row("speed", str(d.get("speed", 1.0)))
        console.print(table)


@app.command()
def status():
    """Show daemon status."""
    resp = _send_recv({"type": "status", "id": "st"})
    if resp.get("type") == "result":
        d = resp["data"]
        table = Table(title="m-kokoro Status")
        table.add_column("Property")
        table.add_column("Value")
        table.add_row("Model", str(d.get("model", "none")))
        table.add_row("Voice", str(d.get("voice", "none")))
        table.add_row("Language", str(d.get("lang_code", "a")))
        table.add_row("Speed", str(d.get("speed", 1.0)))
        table.add_row("Speaking", str(d.get("speaking", False)))
        table.add_row("Active Sessions", str(d.get("active_sessions", [])))
        table.add_row("Queued Segments", str(d.get("queued_segments", 0)))
        console.print(table)


@app.command()
def devices():
    """List available audio output devices."""
    import sounddevice as sd_lib

    devs = sd_lib.query_devices()
    default_output = sd_lib.default.device[1] if hasattr(sd_lib.default, "device") else None
    for i, dev in enumerate(devs):
        if dev["max_output_channels"] > 0:
            default = " (default)" if i == default_output else ""
            console.print(f"  [{i}] {dev['name']}{default}")


if __name__ == "__main__":
    app()
