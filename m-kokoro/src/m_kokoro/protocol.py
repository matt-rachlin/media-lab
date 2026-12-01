from __future__ import annotations

import json

VALID_TYPES = frozenset(
    {
        "stream_text",
        "end_stream",
        "speak",
        "stop",
        "set_voice",
        "list_voices",
        "status",
        "set_param",
    }
)

ADJUSTABLE_PARAMS = frozenset({"speed"})

PARAM_RANGES: dict[str, tuple[float, float]] = {
    "speed": (0.5, 2.0),
}


class ProtocolError(Exception):
    pass


def _require(data: dict, field: str) -> object:
    if field not in data:
        raise ProtocolError(f"Missing required field: {field}")
    return data[field]


def parse_message(raw: str) -> dict:
    if not raw.strip():
        raise ProtocolError("Empty message")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ProtocolError(f"Invalid JSON: {e}") from e

    if not isinstance(data, dict):
        raise ProtocolError("Message must be a JSON object")

    msg_type = data.get("type")
    if msg_type not in VALID_TYPES:
        raise ProtocolError(f"Unknown or missing type: {msg_type!r}")

    msg: dict = {"type": msg_type, "id": data.get("id")}

    if msg_type == "stream_text":
        _require(data, "text")
        _require(data, "session")
        msg["text"] = data["text"]
        msg["session"] = data["session"]
        msg["voice"] = data.get("voice", "default")

    elif msg_type == "end_stream":
        _require(data, "session")
        msg["session"] = data["session"]

    elif msg_type == "speak":
        _require(data, "text")
        msg["text"] = data["text"]
        msg["voice"] = data.get("voice", "default")

    elif msg_type == "stop":
        msg["session"] = data.get("session")

    elif msg_type == "set_voice":
        _require(data, "voice")
        msg["voice"] = data["voice"]

    elif msg_type == "set_param":
        param = _require(data, "param")
        value = _require(data, "value")
        if param not in ADJUSTABLE_PARAMS:
            raise ProtocolError(f"Unknown adjustable param: {param!r}")
        if not isinstance(value, (int, float)):
            raise ProtocolError(f"param value must be a number, got {type(value).__name__}")
        lo, hi = PARAM_RANGES[param]
        if not (lo <= value <= hi):
            raise ProtocolError(f"param {param!r} value {value} out of range [{lo}, {hi}]")
        msg["param"] = data["param"]
        msg["value"] = value

    return msg


def serialize_message(msg: dict) -> str:
    return json.dumps(msg, separators=(",", ":")) + "\n"
