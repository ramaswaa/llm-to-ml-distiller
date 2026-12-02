"""Exercises the real Anthropic SDK against a local fake server. No key or network needed."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anthropic
import pytest

from llm_to_ml_distiller.agents import LabelBatch
from llm_to_ml_distiller.llm import ClaudeLLM, Ledger, LLMRefusal, usage_cost


def serve(payload: dict):
    seen: dict = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["content-length"]))
            seen["body"] = json.loads(body)
            seen["path"] = self.path
            seen["beta"] = self.headers.get("anthropic-beta", "")
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = anthropic.Anthropic(
        api_key="test", base_url=f"http://127.0.0.1:{server.server_port}", max_retries=0
    )
    return server, ClaudeLLM(client), seen


def message(content: list[dict], stop_reason: str = "end_turn") -> dict:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 1000,
            "output_tokens": 500,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 2000,
        },
    }


ARGS = {
    "model": "claude-opus-5-5",
    "system": "sys",
    "user": "usr",
    "schema": LabelBatch,
    "effort": "low",
    "max_tokens": 1000,
}


def test_structured_request_and_cost():
    text = json.dumps({"items": [{"id": 1, "label": "a", "confidence": "high"}]})
    server, llm, seen = serve(message([{"type": "text", "text": text}]))
    ledger = Ledger(1.0)
    try:
        result = llm.structured(ledger, **ARGS)
    finally:
        server.shutdown()
    assert result.items[0].label == "a"
    assert seen["path"].startswith("/v1/messages")
    assert seen["body"]["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in seen["beta"]
    assert seen["body"]["output_config"]["effort"] == "low"
    assert seen["body"]["output_config"]["format"]["type"] == "json_schema"
    assert "temperature" not in seen["body"] and "thinking" not in seen["body"]
    expected = (1000 * 4 + 500 * 20 + 2000 * 0.2) / 1_000_000
    assert ledger.spent == pytest.approx(expected)


def test_refusal_is_raised_and_still_billed():
    server, llm, _ = serve(message([], stop_reason="refusal"))
    ledger = Ledger(1.0)
    try:
        with pytest.raises(LLMRefusal):
            llm.structured(ledger, **ARGS)
    finally:
        server.shutdown()
    assert ledger.spent > 0


def test_tool_turn_returns_calls():
    block = {"type": "tool_use", "id": "t1", "name": "train_candidate", "input": {"c": 1}}
    server, llm, seen = serve(message([block], stop_reason="tool_use"))
    try:
        turn = llm.tool_turn(
            Ledger(1.0),
            model="claude-opus-5-5",
            system="s",
            messages=[{"role": "user", "content": "go"}],
            tools=[{"name": "x", "description": "d", "input_schema": {"type": "object"}}],
            effort="medium",
            max_tokens=100,
        )
    finally:
        server.shutdown()
    assert turn.calls[0].name == "train_candidate" and turn.calls[0].input == {"c": 1}
    assert seen["body"]["tool_choice"] == {"type": "auto"}


def test_haiku_price_and_no_fallback_param():
    usage = type("U", (), {"input_tokens": 1_000_000, "output_tokens": 0})()
    assert usage_cost("claude-haiku-5-5", usage) == pytest.approx(0.10)
    from llm_to_ml_distiller.llm import _fallback_args

    assert "fallbacks" not in _fallback_args("claude-haiku-5-5")
