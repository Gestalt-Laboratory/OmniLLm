"""Router: base URLs, catalog, SSE plumbing and the four client/backend combinations.

The translators themselves (ported from OmniRoute) have their own suites:
tests/test_omniroute_openai_to_claude.py and tests/test_omniroute_claude_to_openai.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.gateway import ActiveEngine, GatewayBackend, GatewayStore, create_gateway_app
from backend.gateway.translate import SSEReader, anthropic_messages_url
from backend.main import create_app
from micro_harness.secrets import SecretStore



# ── base URLs ────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "url,fmt,expected",
    [
        ("http://127.0.0.1:8080/v1/", "openai", "http://127.0.0.1:8080/v1"),
        ("https://api.deepseek.com", "openai", "https://api.deepseek.com"),  # no /v1: never rewritten
        ("https://generativelanguage.googleapis.com/v1beta/openai", "openai", "https://generativelanguage.googleapis.com/v1beta/openai"),
        ("https://models.github.ai/inference", "openai", "https://models.github.ai/inference"),
        ("https://api.anthropic.com", "anthropic", "https://api.anthropic.com"),
    ],
)
def test_backend_base_urls_follow_the_provider(url: str, fmt: str, expected: str) -> None:
    assert GatewayBackend(id="x", base_url=url, api_format=fmt).base_url == expected


def test_anthropic_messages_url() -> None:
    assert anthropic_messages_url("https://api.anthropic.com") == "https://api.anthropic.com/v1/messages"
    assert anthropic_messages_url("https://proxy.example/v1") == "https://proxy.example/v1/messages"


def test_auth_headers_cannot_be_set_as_extra_headers() -> None:
    b = GatewayBackend(id="x", base_url="http://h", extra_headers={"Authorization": "x", "X-Api-Key": "y", "X-Title": "OmniLLm"})
    assert b.extra_headers == {"X-Title": "OmniLLm"}


# ── OpenAI → Anthropic ───────────────────────────────────────────────────
def _anthropic_sse(events: list[dict]) -> bytes:
    return b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events)


ANTHROPIC_STREAM = [
    {"type": "message_start", "message": {"id": "msg_9", "usage": {"input_tokens": 12}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Ho"}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "la"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "t1", "name": "read", "input": {}}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"path":'}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": ' "a"}'}},
    {"type": "content_block_stop", "index": 1},
    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 7}},
    {"type": "message_stop"},
]


def _openai_events(raw: bytes) -> list:
    out = []
    for line in raw.decode().splitlines():
        if line.startswith("data: "):
            payload = line[6:]
            out.append(payload if payload == "[DONE]" else json.loads(payload))
    return out


# ── Anthropic → OpenAI ───────────────────────────────────────────────────
OPENAI_STREAM = (
    b'data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n\n'
    b'data: {"choices":[{"delta":{"reasoning_content":"mmm"}}]}\n\n'
    b'data: {"choices":[{"delta":{"content":"Ho"}}]}\n\n'
    b'data: {"choices":[{"delta":{"content":"la"}}]}\n\n'
    b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"Read","arguments":""}}]}}]}\n\n'
    b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\\"p\\": \\"a\\"}"}}]}}]}\n\n'
    b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
    b'data: {"choices":[],"usage":{"prompt_tokens":9,"completion_tokens":4}}\n\n'
    b"data: [DONE]\n\n"
)


def _anthropic_events(raw: bytes) -> list[dict]:
    return [json.loads(line[6:]) for line in raw.decode().splitlines() if line.startswith("data: ")]


# ── the four combinations through the app ────────────────────────────────
ENGINE = ActiveEngine(base_url="http://127.0.0.1:8080", model="qwen4", api_key="engine-key", engine="strata")


class Upstream:
    def __init__(self) -> None:
        self.calls: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        body = json.loads(request.content)
        if request.url.path.endswith("/messages"):
            if request.url.host == "bad.example":
                return httpx.Response(400, json={"type": "error", "error": {"type": "invalid_request_error", "message": "max_tokens: Field required"}})
            if body.get("stream"):
                return httpx.Response(200, content=_anthropic_sse(ANTHROPIC_STREAM), headers={"content-type": "text/event-stream"})
            return httpx.Response(
                200,
                json={"id": "msg_1", "type": "message", "content": [{"type": "text", "text": "hola desde claude"}], "stop_reason": "end_turn", "usage": {"input_tokens": 4, "output_tokens": 3}},
            )
        if body.get("stream"):
            return httpx.Response(200, content=OPENAI_STREAM, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "hola local"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 2, "completion_tokens": 2}})


@pytest.fixture()
def gw(tmp_path: Path):
    store = GatewayStore(tmp_path, SecretStore("omnillm-test", tmp_path / ".secrets.json", use_os_keyring=False))
    store.upsert_backend(GatewayBackend(id="claude", base_url="https://api.anthropic.com", api_format="anthropic", privacy="publico", api_key="sk-ant-x", models=["claude-x"]))
    store.upsert_backend(GatewayBackend(id="malo", base_url="https://bad.example", api_format="anthropic", privacy="publico", models=["m"]))
    store.upsert_backend(
        GatewayBackend(id="router", base_url="https://openrouter.ai/api/v1", privacy="publico", api_key="sk-or", models=["gpt-x"], extra_headers={"X-Title": "OmniLLm"})
    )
    _, key = store.create_client("cc")
    up = Upstream()
    app = create_gateway_app(store, lambda: ENGINE, transport=httpx.MockTransport(up))
    return TestClient(app, base_url="http://127.0.0.1:7870"), up, key


def test_openai_client_to_anthropic_backend(gw) -> None:
    client, up, key = gw
    r = client.post("/v1/chat/completions", json={"model": "claude/claude-x", "messages": [{"role": "user", "content": "hi"}]}, headers={"Authorization": f"Bearer {key}"})
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "hola desde claude"
    sent = up.calls[-1]
    assert str(sent.url) == "https://api.anthropic.com/v1/messages"
    assert sent.headers["x-api-key"] == "sk-ant-x" and sent.headers["anthropic-version"] == "2023-06-01"
    assert "authorization" not in sent.headers
    # OmniRoute default when the client sets no cap (Anthropic requires one).
    assert json.loads(sent.content)["max_tokens"] == 64000
    assert client.app.state.recent[-1]["api"] == "openai→anthropic"


def test_openai_client_streams_from_anthropic_backend(gw) -> None:
    client, _, key = gw
    r = client.post("/v1/chat/completions", json={"model": "claude/claude-x", "stream": True, "messages": [{"role": "user", "content": "hi"}]}, headers={"Authorization": f"Bearer {key}"})
    events = _openai_events(r.content)
    assert r.headers["content-type"].startswith("text/event-stream") and events[-1] == "[DONE]"
    assert "".join(e["choices"][0]["delta"].get("content", "") for e in events[:-1] if e.get("choices")) == "Hola"


def test_anthropic_client_to_local_engine(gw) -> None:
    client, up, key = gw
    body = {"model": "omnillm", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}]}
    r = client.post("/v1/messages", json=body, headers={"x-api-key": key, "anthropic-version": "2023-06-01"})
    assert r.status_code == 200
    assert r.json()["content"] == [{"type": "text", "text": "hola local"}] and r.json()["model"] == "omnillm"
    sent = up.calls[-1]
    assert str(sent.url) == "http://127.0.0.1:8080/v1/chat/completions"
    assert sent.headers["authorization"] == "Bearer engine-key"
    assert json.loads(sent.content)["model"] == "qwen4"


def test_anthropic_client_streams_from_local_engine(gw) -> None:
    client, _, key = gw
    body = {"model": "omnillm", "max_tokens": 50, "stream": True, "messages": [{"role": "user", "content": "hi"}]}
    r = client.post("/v1/messages", json=body, headers={"x-api-key": key})
    assert r.status_code == 200 and b"event: message_start" in r.content and b"event: message_stop" in r.content


def test_anthropic_client_to_anthropic_backend_is_passed_through(gw) -> None:
    client, up, key = gw
    body = {"model": "claude-x", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "enabled", "budget_tokens": 1024}}
    r = client.post("/v1/messages", json=body, headers={"x-api-key": key, "anthropic-beta": "interleaved-thinking-2025-05-14"})
    assert r.json()["content"][0]["text"] == "hola desde claude"
    sent = json.loads(up.calls[-1].content)
    assert sent["thinking"] == body["thinking"] and sent["model"] == "claude-x"
    assert up.calls[-1].headers["anthropic-beta"] == "interleaved-thinking-2025-05-14"


def test_openai_client_to_openai_backend_keeps_extra_headers(gw) -> None:
    client, up, key = gw
    client.post("/v1/chat/completions", json={"model": "router/gpt-x", "messages": []}, headers={"Authorization": f"Bearer {key}"})
    sent = up.calls[-1]
    assert str(sent.url) == "https://openrouter.ai/api/v1/chat/completions" and sent.headers["x-title"] == "OmniLLm"


def test_errors_come_back_in_the_clients_format(gw) -> None:
    client, _, key = gw
    r = client.post("/v1/messages", json={"model": "no-existe", "messages": []}, headers={"x-api-key": key})
    assert r.status_code == 404 and r.json()["type"] == "error" and r.json()["error"]["type"] == "not_found_error"
    r = client.post("/v1/messages", json={"model": "x"}, headers={"x-api-key": "omk_mala"})
    assert r.status_code == 401 and r.json()["error"]["type"] == "authentication_error"
    r = client.post("/v1/chat/completions", json={"model": "malo/m", "messages": []}, headers={"Authorization": f"Bearer {key}"})
    assert r.status_code == 400 and "max_tokens: Field required" in r.json()["error"]["message"]
    r = client.post("/v1/embeddings", json={"model": "claude/claude-x", "input": "x"}, headers={"Authorization": f"Bearer {key}"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_endpoint"


def test_count_tokens(gw) -> None:
    client, _, key = gw
    r = client.post("/v1/messages/count_tokens", json={"model": "omnillm", "messages": [{"role": "user", "content": "x" * 400}]}, headers={"x-api-key": key})
    assert r.status_code == 200 and r.json()["input_tokens"] > 100


def test_catalog_comes_from_omniroute_plus_local_servers(tmp_path: Path) -> None:
    with TestClient(create_app(data_dir=tmp_path), base_url="http://127.0.0.1:7860") as c:
        cat = {e["provider"]: e for e in c.get("/api/gateway/catalog").json()}
    assert len(cat) > 200 and "omnillm" not in cat
    assert cat["anthropic"]["api_format"] == "anthropic" and cat["anthropic"]["base_url"] == "https://api.anthropic.com"
    assert cat["anthropic"]["privacy"] == "publico" and cat["anthropic"]["models"]
    assert cat["openai"]["base_url"] == "https://api.openai.com/v1"
    assert cat["deepseek"]["base_url"] == "https://api.deepseek.com"
    assert cat["lmstudio"]["privacy"] == "privado" and cat["lmstudio"]["category"] == "local"
    assert cat["openrouter"]["extra_headers"]["X-Title"] == "OmniLLm"
    # Never consumer logins or scraped web UIs.
    assert not any(k.endswith("-web") for k in cat) and "chatgpt-web" not in cat and "cline" not in cat
    # Every template must be accepted as a backend.
    for e in cat.values():
        GatewayBackend(id="t", base_url=e["base_url"], api_format=e["api_format"], extra_headers=e["extra_headers"])


# ── SSE plumbing around the ported translators ───────────────────────────
def test_sse_reader_handles_split_lines_and_crlf() -> None:
    r = SSEReader()
    raw = b'event: x\r\ndata: {"a": 1}\r\n\r\ndata: [DONE]\n\n'
    out = []
    for i in range(len(raw)):
        out += r.feed(raw[i : i + 1])
    assert out == [{"a": 1}, "[DONE]"]


def test_stream_errors_reach_openai_clients(gw) -> None:
    from backend.gateway.omniroute.claude_to_openai_response import ClaudeToOpenAIStream
    from backend.gateway.translate import StreamTranslator

    tr = StreamTranslator("openai", ClaudeToOpenAIStream("x"), public_model="claude/claude-x")
    out = tr.feed(_anthropic_sse([ANTHROPIC_STREAM[0], {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}]))
    out += tr.finish() + tr.finish()  # finish is idempotent
    events = _openai_events(out)
    assert {"error": {"message": "Overloaded", "type": "overloaded_error"}} in events
    assert events.count("[DONE]") == 1
    assert all(e["model"] == "claude/claude-x" for e in events if isinstance(e, dict) and "model" in e)


def test_anthropic_clients_see_their_model_and_one_message_stop(gw) -> None:
    from backend.gateway.omniroute.openai_to_claude_response import OpenAIToClaudeStream
    from backend.gateway.translate import StreamTranslator

    tr = StreamTranslator("anthropic", OpenAIToClaudeStream("omnillm"), public_model="omnillm")
    out = tr.feed(OPENAI_STREAM) + tr.finish()
    events = _anthropic_events(out)
    assert events[0]["type"] == "message_start" and events[0]["message"]["model"] == "omnillm"
    assert [e["type"] for e in events].count("message_stop") == 1
    assert b"event: message_start\n" in out


def test_tool_names_anthropic_rejects_are_restored_for_the_client(gw) -> None:
    client, up, key = gw
    tools = [{"type": "function", "function": {"name": "mcp.server/read file", "parameters": {"type": "object", "properties": {}}}}]
    client.post("/v1/chat/completions", json={"model": "claude/claude-x", "tools": tools, "messages": [{"role": "user", "content": "hi"}]}, headers={"Authorization": f"Bearer {key}"})
    sent = json.loads(up.calls[-1].content)
    assert "_tool_name_map" not in sent
    import re

    assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", sent["tools"][0]["name"])


# ── catalog flags reach the backend ──────────────────────────────────────
def test_catalog_gives_context_window_and_reasoning_echo(tmp_path: Path) -> None:
    with TestClient(create_app(data_dir=tmp_path), base_url="http://127.0.0.1:7860") as c:
        cat = {e["provider"]: e for e in c.get("/api/gateway/catalog").json()}
    assert cat["deepseek"]["requires_reasoning_content_echo"] is True and cat["deepseek"]["context_window"] >= 128_000
    assert cat["openai"]["context_window"] and cat["lmstudio"]["context_window"] is None


def test_reasoning_echo_is_sent_to_thinking_mode_backends(tmp_path: Path) -> None:
    store = GatewayStore(tmp_path, SecretStore("omnillm-test", tmp_path / ".secrets.json", use_os_keyring=False))
    store.upsert_backend(GatewayBackend(id="ds", base_url="https://api.deepseek.com", privacy="publico", models=["deepseek-reasoner"], reasoning_content_echo=True))
    store.upsert_backend(GatewayBackend(id="otro", base_url="https://api.example.com/v1", privacy="publico", models=["m"]))
    _, key = store.create_client("cc")
    up = Upstream()
    c = TestClient(create_gateway_app(store, lambda: None, transport=httpx.MockTransport(up)), base_url="http://127.0.0.1:7870")
    history = [
        {"role": "user", "content": "lee a"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"p": "a"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "x"}]},
    ]
    tools = [{"name": "Read", "input_schema": {"type": "object", "properties": {"p": {"type": "string"}}}}]
    for model, expect in (("ds/deepseek-reasoner", True), ("otro/m", False)):
        c.post("/v1/messages", json={"model": model, "max_tokens": 50, "tools": tools, "messages": history}, headers={"x-api-key": key})
        assistant = next(m for m in json.loads(up.calls[-1].content)["messages"] if m["role"] == "assistant")
        assert ("reasoning_content" in assistant) is expect
        assert str(up.calls[-1].url).startswith("https://api.deepseek.com/chat/completions" if expect else "https://api.example.com/v1/")


def test_backend_context_window_sizes_the_context_package(tmp_path: Path) -> None:
    from backend.gateway.routing import resolve_route

    b = GatewayBackend(id="ds", base_url="https://api.deepseek.com", privacy="privado", models=["x"], context_window=1_000_000)
    assert resolve_route("ds/x", confidential=False, backends=[b], engine=None).context_window == 1_000_000
