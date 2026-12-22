"""Ordered fallback and saved composite routes (fusion/<id>, fallback/<id>). Fake backends only."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.gateway import ActiveEngine, GatewayBackend, GatewayStore, create_gateway_app
from backend.gateway.models import GatewayRoute
from backend.gateway.routing import list_models
from backend.main import create_app
from micro_harness.secrets import SecretStore

ENGINE = ActiveEngine(base_url="http://127.0.0.1:8080", model="qwen4", api_key="engine-key", engine="strata")
PRIVATE = GatewayBackend(id="empresa", base_url="http://10.0.0.5:8000", privacy="privado", api_key="priv-key", models=["a", "b", "c"])
PUBLIC = GatewayBackend(id="openrouter", base_url="https://openrouter.ai/api/v1", privacy="publico", api_key="pub-key", models=["gpt-x"])
CLAUDE = GatewayBackend(id="claude", base_url="https://api.anthropic.com", api_format="anthropic", privacy="publico", api_key="ant-key", models=["claude-x"])
DOWN = GatewayBackend(id="caido", base_url="http://down.invalid", privacy="privado", models=["m"])


class Fake:
    """Answers per upstream model: ``status[model]`` sets an error status; down.invalid never connects."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.status: dict[str, int] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append((str(request.url), body))
        if request.url.host == "down.invalid":
            raise httpx.ConnectError("down", request=request)
        model = body.get("model", "")
        if model in self.status:
            return httpx.Response(self.status[model], json={"error": {"message": f"{model}: {self.status[model]}"}})
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={"object": "list", "data": [{"embedding": [0.1]}], "model": model,
                                             "usage": {"prompt_tokens": 3, "total_tokens": 3}})
        if request.url.path.endswith("/v1/messages"):
            return httpx.Response(200, json={"id": "m", "type": "message", "role": "assistant", "model": model,
                                             "content": [{"type": "text", "text": f"de {model}"}], "stop_reason": "end_turn",
                                             "usage": {"input_tokens": 4, "output_tokens": 2}})
        if body.get("stream"):
            chunk = {"choices": [{"index": 0, "delta": {"content": f"de {model}"}}]}
            return httpx.Response(200, content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode(),
                                  headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"object": "chat.completion", "model": model,
                                         "choices": [{"index": 0, "message": {"role": "assistant", "content": f"de {model}"},
                                                      "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 9, "completion_tokens": 3}})


def _store(tmp_path: Path) -> GatewayStore:
    return GatewayStore(tmp_path, SecretStore("omnillm-test", tmp_path / ".secrets.json", use_os_keyring=False))


@pytest.fixture()
def gw(tmp_path: Path):
    store = _store(tmp_path)
    for b in (PRIVATE, PUBLIC, CLAUDE, DOWN):
        store.upsert_backend(b)
    _, normal = store.create_client("opencode")
    _, nda = store.create_client("nda-agent", nda=True)
    fake = Fake()
    app = create_gateway_app(store, lambda: ENGINE, transport=httpx.MockTransport(fake))
    return TestClient(app, base_url="http://127.0.0.1:7870"), fake, store, {"normal": normal, "nda": nda}


def _auth(key: str, **extra: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}", **extra}


def _fb(models: list[str], **body: Any) -> dict[str, Any]:
    return {"model": "fallback", "fallback": {"models": models}, "messages": [{"role": "user", "content": "hola"}], **body}


# ── ordered fallback ─────────────────────────────────────────────────────
def test_fallback_moves_on_after_a_backend_error(gw) -> None:
    client, fake, _, keys = gw
    fake.status["a"] = 503
    r = client.post("/v1/chat/completions", json=_fb(["empresa/a", "caido/m", "empresa/b"]), headers=_auth(keys["normal"]))
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "de b"
    assert r.headers["x-omnillm-fallback"] == "empresa/b"
    assert r.headers["x-omnillm-fallback-saltados"] == "empresa/a,caido/m"
    assert [b["model"] for _, b in fake.calls] == ["a", "m", "b"]
    assert all("fallback" not in b for _, b in fake.calls)  # the option never goes upstream
    rows = [(e["model"], e["status"], e["api"]) for e in client.app.state.recent]
    assert rows == [("empresa/a", 503, "openai·fallback:fallido"), ("caido/m", 502, "openai·fallback:fallido"),
                    ("empresa/b", 200, "openai·fallback")]
    assert client.app.state.recent[-1]["prompt_tokens"] == 9


def test_fallback_does_not_retry_a_bad_request(gw) -> None:
    client, fake, _, keys = gw
    fake.status["a"] = 400
    r = client.post("/v1/chat/completions", json=_fb(["empresa/a", "empresa/b"]), headers=_auth(keys["normal"]))
    assert r.status_code == 400 and len(fake.calls) == 1


def test_the_last_model_answers_whatever_it_answers(gw) -> None:
    client, fake, _, keys = gw
    fake.status.update({"a": 503, "b": 429})
    r = client.post("/v1/chat/completions", json=_fb(["empresa/a", "empresa/b"]), headers=_auth(keys["normal"]))
    assert r.status_code == 429 and "b: 429" in r.text
    assert r.headers["x-omnillm-fallback"] == "empresa/b"


def test_fallback_streams_from_the_model_that_answers(gw) -> None:
    client, fake, _, keys = gw
    fake.status["a"] = 429
    r = client.post("/v1/chat/completions", json=_fb(["empresa/a", "empresa/b"], stream=True), headers=_auth(keys["normal"]))
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert "de b" in r.text and r.text.endswith("data: [DONE]\n\n")


def test_unroutable_members_are_skipped(gw) -> None:
    client, fake, _, keys = gw
    r = client.post("/v1/chat/completions", json=_fb(["no-existe", "empresa/b"]), headers=_auth(keys["normal"]))
    assert r.status_code == 200 and r.headers["x-omnillm-fallback-saltados"] == "no-existe"
    r = client.post("/v1/chat/completions", json=_fb(["no-existe", "tampoco"]), headers=_auth(keys["normal"]))
    assert r.status_code == 404


def test_a_fallback_that_fails_everywhere_says_what_it_tried(gw) -> None:
    client, fake, _, keys = gw
    fake.status["a"] = 503
    r = client.post("/v1/chat/completions", json=_fb(["empresa/a", "caido/m"]), headers=_auth(keys["normal"]))
    assert r.status_code == 502 and r.json()["error"]["code"] == "upstream_unreachable"
    assert r.headers["x-omnillm-fallback"] == "caido/m" and r.headers["x-omnillm-fallback-saltados"] == "empresa/a"


@pytest.mark.parametrize("models", [["empresa/a", "openrouter/gpt-x"], ["openrouter/gpt-x", "empresa/a"]])
def test_nda_fallback_never_lists_a_public_model(gw, models: list[str]) -> None:
    client, fake, _, keys = gw
    for headers in (_auth(keys["nda"]), _auth(keys["normal"], **{"X-OmniLLm-Confidencial": "1"})):
        r = client.post("/v1/chat/completions", json=_fb(models), headers=headers)
        assert r.status_code == 403 and r.json()["error"]["code"] == "confidential_violation"
    assert fake.calls == []  # refused as a whole, even when the private one comes first


def test_fallback_works_on_every_endpoint(gw) -> None:
    client, fake, _, keys = gw
    # An Anthropic backend has no /embeddings: skipped like a failing one.
    r = client.post("/v1/embeddings", json={"model": "fallback", "fallback": {"models": ["claude/claude-x", "empresa/c"]}, "input": "x"},
                    headers=_auth(keys["normal"]))
    assert r.status_code == 200 and r.headers["x-omnillm-fallback"] == "empresa/c"
    fake.status["a"] = 500
    r = client.post("/v1/messages", json={"model": "fallback", "fallback": {"models": ["empresa/a", "claude/claude-x"]},
                                          "max_tokens": 10, "messages": [{"role": "user", "content": "hola"}]},
                    headers={"x-api-key": keys["normal"]})
    assert r.status_code == 200 and r.json()["content"][0]["text"] == "de claude-x"


# ── saved routes ─────────────────────────────────────────────────────────
def test_saved_routes_are_models_like_any_other(gw) -> None:
    client, fake, store, keys = gw
    store.upsert_route(GatewayRoute(id="robusto", kind="fallback", models=["empresa/a", "empresa/b"], description="Siempre responde"))
    store.upsert_route(GatewayRoute(id="consejo", kind="fusion", models=["local/qwen4", "empresa/a"], synthesizer="empresa/b"))
    fake.status["a"] = 503
    r = client.post("/v1/chat/completions", json={"model": "fallback/robusto", "messages": []}, headers=_auth(keys["normal"]))
    assert r.status_code == 200 and r.headers["x-omnillm-fallback"] == "empresa/b"
    fake.status.clear()
    r = client.post("/v1/chat/completions", json={"model": "fusion/consejo", "messages": [{"role": "user", "content": "x"}]},
                    headers=_auth(keys["normal"]))
    assert r.status_code == 200 and r.headers["x-omnillm-fusion"] == "local/qwen4,empresa/a"
    assert fake.calls[-1][1]["model"] == "b"  # the saved synthesizer
    models = {m["id"]: m for m in client.get("/v1/models", headers=_auth(keys["normal"])).json()["data"]}
    assert models["fallback/robusto"]["omnillm"]["route"] == {"kind": "fallback", "models": ["empresa/a", "empresa/b"],
                                                             "description": "Siempre responde"}
    assert models["fusion/consejo"]["omnillm"]["route"]["synthesizer"] == "empresa/b"
    assert models["fusion/consejo"]["omnillm"]["privacy"] == "privado"
    r = client.post("/v1/chat/completions", json={"model": "fallback/nada", "messages": []}, headers=_auth(keys["normal"]))
    assert r.status_code == 404


def test_nda_clients_only_see_all_private_routes() -> None:
    routes = [
        GatewayRoute(id="privada", kind="fallback", models=["empresa/a", "local/qwen4"]),
        GatewayRoute(id="mixta", kind="fallback", models=["empresa/a", "openrouter/gpt-x"]),
        GatewayRoute(id="apagada", kind="fallback", models=["empresa/a", "empresa/b"], enabled=False),
        GatewayRoute(id="sin-sintetizador", kind="fusion", models=["empresa/a", "empresa/b"], synthesizer="no-existe"),
        GatewayRoute(id="sin-motor", kind="fallback", models=["local/qwen4", "empresa/a"]),
    ]
    def ids(confidential: bool, engine: Any = ENGINE) -> set[str]:
        return {m.id for m in list_models(confidential=confidential, backends=[PRIVATE, PUBLIC], engine=engine, routes=routes)
                if m.route}
    assert ids(False) == {"fallback/privada", "fallback/mixta", "fallback/sin-motor"}
    assert ids(True) == {"fallback/privada", "fallback/sin-motor"}
    # With the local engine off, a fallback still serves from its other models.
    assert "fallback/sin-motor" in ids(True, engine=None)


def test_management_api_for_routes(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path)
    with TestClient(app, base_url="http://127.0.0.1:7860") as c:
        c.put("/api/gateway/backends/empresa", json=PRIVATE.model_dump())
        body = {"id": "robusto", "kind": "fallback", "models": ["empresa/a", "no-existe"]}
        saved = c.put("/api/gateway/routes/robusto", json=body).json()
        assert saved["name"] == "fallback/robusto" and saved["privacy"] == "privado"
        assert [u["model"] for u in saved["unavailable"]] == ["no-existe"]
        assert [r["id"] for r in c.get("/api/gateway/routes").json()] == ["robusto"]
        assert c.put("/api/gateway/routes/otro", json=body).status_code == 400  # id mismatch
        assert c.put("/api/gateway/routes/robusto", json={**body, "kind": "fusion"}).status_code == 409
        assert c.put("/api/gateway/routes/x", json={"id": "x", "kind": "fallback", "models": ["solo"]}).status_code == 422
        assert c.put("/api/gateway/routes/x", json={"id": "x", "kind": "fallback", "models": ["a", "b"],
                                                    "synthesizer": "a"}).status_code == 422
        reserved = PRIVATE.model_copy(update={"id": "fusion"}).model_dump()
        assert c.put("/api/gateway/backends/fusion", json=reserved).status_code == 400
        assert c.delete("/api/gateway/routes/robusto").json() == {"deleted": True}
        assert c.delete("/api/gateway/routes/robusto").status_code == 404
