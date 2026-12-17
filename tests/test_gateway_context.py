"""Router context stage: Context Kernel's context and specs on each user turn (ecosistema.md §2–§3)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.gateway import ActiveEngine, GatewayBackend, GatewayStore, create_gateway_app
from backend.gateway.ck_client import CLIENT_NAME, ContextEngineError, ContextKernelClient
from backend.gateway.context_stage import ContextStage, StageRefusal, budget_for, find_user_turn, format_specs, inject
from backend.gateway.models import ContextSettings, GatewayClient, RouteTarget
from backend.main import create_app
from micro_harness.secrets import SecretStore

PACKAGE = {
    "total_tokens": 120,
    "items": [
        {
            "note_id": "@demo/pagos-api",
            "section": "Endpoints",
            "granularity": "section",
            "warning": "Generada por IA, sin revisar",
            "source": "repo:demo@abc:src/pagos.py",
            "citations": ["@demo/moc"],
            "content": "POST /pagos crea un pago.",
        }
    ],
    "sin_proyecto": "[sin-proyecto] …",
}
REQS = {
    "status": "vigente",
    "digest": "0123456789abcdef",
    "count": 1,
    "capabilities": [{"id": "pagos", "requirements": [{"id": "pagos/idempotencia", "name": "Idempotencia", "text": "…", "scenarios": [{"name": "x", "checks": []}]}]}],
}
STDS = {
    "status": "vigente",
    "components": [{"id": "api", "path": "src", "language": "python", "naming": {"function": "snake_case"}, "checks": []}],
    "rules": [{"id": "no-print", "description": "Nada de print()", "paths": ["src/"]}],
}


class FakeEngine:
    """A streamable-HTTP MCP server answering with SSE, like Context Kernel's engine."""

    def __init__(self, token: str = "tok") -> None:
        self.token = token
        self.calls: list[tuple[str, dict]] = []
        self.client_names: list[str] = []
        self.error: str = ""
        self.package: dict[str, Any] = PACKAGE
        self.reqs: dict[str, Any] = REQS
        self.sessions = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.headers.get("authorization") != f"Bearer {self.token}":
            return httpx.Response(401)
        msg = json.loads(request.content)
        if msg.get("method") == "initialize":
            self.sessions += 1
            self.client_names.append(msg["params"]["clientInfo"]["name"])
            return self._sse(msg["id"], {"protocolVersion": "2025-06-18", "capabilities": {}}, session=f"s{self.sessions}")
        if "id" not in msg:
            return httpx.Response(202)
        assert request.headers.get("mcp-session-id") == f"s{self.sessions}"
        name, args = msg["params"]["name"], msg["params"]["arguments"]
        self.calls.append((name, args))
        if self.error:
            return self._sse(msg["id"], {"content": [{"type": "text", "text": f"Error executing tool {name}: {self.error}"}], "isError": True})
        result = {"get_context": self.package, "read_requirements": self.reqs, "read_standards": STDS}[name]
        return self._sse(msg["id"], {"content": [{"type": "text", "text": json.dumps(result)}], "isError": False})

    @staticmethod
    def _sse(rid: int, result: dict, session: str = "") -> httpx.Response:
        body = f"event: message\ndata: {json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': result})}\n\n"
        headers = {"content-type": "text/event-stream"}
        if session:
            headers["mcp-session-id"] = session
        return httpx.Response(200, content=body.encode(), headers=headers)


def target(privacy: str = "privado", window: int | None = 100_000) -> RouteTarget:
    return RouteTarget(backend_id="local", backend_name="x", base_url="http://e/v1", privacy=privacy, upstream_model="m", public_model="m", context_window=window)


def run(coro):
    return asyncio.run(coro)


# ── MCP client ───────────────────────────────────────────────────────────
def test_client_introduces_itself_and_reuses_its_session() -> None:
    eng = FakeEngine()
    ck = ContextKernelClient("http://ck/mcp", "tok", transport=httpx.MockTransport(eng))
    assert run(ck.call_tool("read_requirements", {"project": "demo"}))["status"] == "vigente"
    run(ck.call_tool("read_standards", {"project": "demo"}))
    assert eng.client_names == [CLIENT_NAME] and eng.sessions == 1


def test_client_errors() -> None:
    eng = FakeEngine()
    eng.error = "[confidencial] El proyecto «nda» es confidencial"
    ck = ContextKernelClient("http://ck/mcp", "tok", transport=httpx.MockTransport(eng))
    with pytest.raises(ContextEngineError) as e:
        run(ck.call_tool("get_context", {}))
    assert e.value.confidential  # the mark comes after "Error executing tool …:"
    bad = ContextKernelClient("http://ck/mcp", "otro", transport=httpx.MockTransport(eng))
    with pytest.raises(ContextEngineError) as e:
        run(bad.call_tool("get_context", {}))
    assert "401" in str(e.value) and not e.value.confidential


# ── turn, injection, specs ───────────────────────────────────────────────
def test_find_user_turn_skips_tool_results() -> None:
    oai = {"messages": [{"role": "user", "content": "¿cómo se crea un pago?"}, {"role": "assistant", "tool_calls": [{}]}, {"role": "tool", "content": "x"}]}
    assert find_user_turn(oai, "openai") == (0, "¿cómo se crea un pago?")
    ant = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hola"}]}, {"role": "assistant", "content": [{"type": "tool_use"}]}, {"role": "user", "content": [{"type": "tool_result", "content": "r"}]}]}
    assert find_user_turn(ant, "anthropic") == (0, "hola")
    assert find_user_turn({"messages": [{"role": "system", "content": "s"}]}, "openai") is None


def test_inject_never_touches_system_and_keeps_tool_results_first() -> None:
    body = {"system": "S", "messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "r"}, {"type": "text", "text": "y ahora?"}]}]}
    out = inject(body, "anthropic", 0, "<ctx/>")
    assert out["system"] == "S" and body["messages"][0]["content"][0]["type"] == "tool_result"  # input untouched
    assert [b["type"] for b in out["messages"][0]["content"]] == ["tool_result", "text", "text"]
    assert out["messages"][0]["content"][1]["text"] == "<ctx/>"
    assert inject({"messages": [{"role": "user", "content": "hola"}]}, "openai", 0, "<ctx/>")["messages"][0]["content"] == "<ctx/>\n\nhola"


def test_budget_follows_the_target_window() -> None:
    assert budget_for(target(window=100_000)) == 12_000
    assert budget_for(target(window=32_768)) == 3932
    assert budget_for(target(window=None)) == 3932
    assert budget_for(target(window=4096)) == 800


def test_invalid_specs_are_said() -> None:
    text = format_specs("demo", {"status": "no-valido", "errors": ["falta escenario"], "capabilities": []}, None)
    assert "no son válidas" in text and "falta escenario" in text
    assert format_specs("demo", {"status": "ausente"}, {"status": "sin-repositorio"}) == ""


# ── the stage ────────────────────────────────────────────────────────────
def stage_with(eng: FakeEngine, confidential_engine: FakeEngine | None = None) -> ContextStage:
    normal = ContextKernelClient("http://ck/mcp", "tok", transport=httpx.MockTransport(eng))
    conf = ContextKernelClient("http://ck-nda/mcp", "tok", transport=httpx.MockTransport(confidential_engine)) if confidential_engine else None
    return ContextStage(lambda engine: conf if engine == "confidencial" else normal)


def client(**kw) -> GatewayClient:
    return GatewayClient(id="cli", ck_project="demo", **kw)


def test_one_fetch_per_turn_and_the_same_block_on_later_steps() -> None:
    eng = FakeEngine()
    st = stage_with(eng)
    turn1 = {"messages": [{"role": "user", "content": "¿cómo se crea un pago?"}]}
    r1 = run(st.apply(turn1, "openai", client(), target()))
    block = r1.body["messages"][0]["content"]
    assert r1.status == "ok" and r1.notes == 1
    for needle in ("@demo/pagos-api", "Endpoints", "Aviso: Generada por IA", "Origen: repo:demo@abc:src/pagos.py", "Citas: @demo/moc", "pagos/idempotencia", "Prohibido (no-print)"):
        assert needle in block
    assert "sin_proyecto" not in block and "[sin-proyecto]" not in block
    get_calls = [c for c in eng.calls if c[0] == "get_context"]
    assert get_calls[0][1] == {"query": "¿cómo se crea un pago?", "token_budget": 12_000, "projects": ["demo"]}

    step2 = {"messages": turn1["messages"] + [{"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]}, {"role": "tool", "tool_call_id": "1", "content": "r"}]}
    r2 = run(st.apply(step2, "openai", client(), target()))
    assert r2.status == "cache" and r2.body["messages"][0]["content"] == block
    assert len([c for c in eng.calls if c[0] == "get_context"]) == 1

    turn2 = {"messages": step2["messages"] + [{"role": "assistant", "content": "hecho"}, {"role": "user", "content": "¿y los reembolsos?"}]}
    r3 = run(st.apply(turn2, "openai", client(), target()))
    assert r3.status == "ok" and r3.body["messages"][0]["content"] == "¿cómo se crea un pago?"  # old block dropped
    assert r3.body["messages"][-1]["content"].startswith("<contexto-del-proyecto")


def test_nda_project_needs_nda_client_and_private_backend_before_asking() -> None:
    eng, nda_eng = FakeEngine(), FakeEngine()
    st = stage_with(eng, nda_eng)
    body = {"messages": [{"role": "user", "content": "x"}]}
    for c, t in ((client(ck_engine="confidencial"), target()), (client(ck_engine="confidencial", nda=True), target("publico"))):
        with pytest.raises(StageRefusal) as e:
            run(st.apply(body, "openai", c, t))
        assert "[confidencial]" in str(e.value)
    assert nda_eng.calls == [] and eng.calls == []
    ok = run(st.apply(body, "openai", client(ck_engine="confidencial", nda=True), target()))
    assert ok.status == "ok" and nda_eng.calls and not eng.calls


def test_confidential_answers_are_refusals_other_errors_pass_without_context() -> None:
    eng = FakeEngine()
    st = stage_with(eng)
    body = {"messages": [{"role": "user", "content": "x"}]}
    eng.error = "[confidencial] No se pudo leer el registro de proyectos"
    with pytest.raises(StageRefusal):
        run(st.apply(body, "openai", client(), target()))
    eng.error = ""
    eng.package = {"items": [], "confidencial": "El proyecto «demo» es confidencial: se omite"}
    with pytest.raises(StageRefusal):
        run(st.apply({"messages": [{"role": "user", "content": "otra"}]}, "openai", client(), target()))
    eng.package = PACKAGE
    eng.error = "Proyecto desconocido: demo"
    r = run(st.apply({"messages": [{"role": "user", "content": "otra más"}]}, "openai", client(), target()))
    assert r.status == "error" and r.body["messages"][0]["content"] == "otra más"


def test_missing_confidential_engine_is_a_refusal() -> None:
    st = stage_with(FakeEngine())
    with pytest.raises(StageRefusal):
        run(st.apply({"messages": [{"role": "user", "content": "x"}]}, "openai", client(ck_engine="confidencial", nda=True), target()))


# ── store and router ─────────────────────────────────────────────────────
def _store(tmp_path: Path) -> GatewayStore:
    return GatewayStore(tmp_path, SecretStore("omnillm-test", tmp_path / ".secrets.json", use_os_keyring=False))


def test_nda_project_only_for_nda_clients_and_binding_survives_rotation(tmp_path: Path) -> None:
    s = _store(tmp_path)
    s.create_client("opencode")
    with pytest.raises(ValueError):
        s.update_client("opencode", ck_project="cliente-nda", ck_engine="confidencial")
    s.update_client("opencode", nda=True, ck_project="cliente-nda", ck_engine="confidencial", ck_specs=False)
    rotated, _ = s.rotate_client("opencode")
    assert (rotated.ck_project, rotated.ck_engine, rotated.ck_specs, rotated.nda) == ("cliente-nda", "confidencial", False, True)


def test_router_adds_context_on_the_users_turn(tmp_path: Path) -> None:
    s = _store(tmp_path)
    s.set_context_settings(ContextSettings(normal_url="http://ck/mcp"), {"normal": "tok"})
    _, key = s.create_client("cli")
    s.update_client("cli", ck_project="demo")
    eng = FakeEngine()
    upstream: list[httpx.Request] = []

    def transport(request: httpx.Request) -> httpx.Response:
        if request.url.host == "ck":
            return eng(request)
        upstream.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    engine = ActiveEngine(base_url="http://127.0.0.1:8080", model="qwen4", context_window=32_768)
    app = create_gateway_app(s, lambda: engine, transport=httpx.MockTransport(transport))
    c = TestClient(app, base_url="http://127.0.0.1:7870")
    r = c.post("/v1/chat/completions", json={"model": "omnillm", "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "¿pagos?"}]}, headers={"Authorization": f"Bearer {key}"})
    assert r.status_code == 200 and r.headers["x-omnillm-contexto"].startswith("ok")
    sent = json.loads(upstream[-1].content)
    assert sent["messages"][0] == {"role": "system", "content": "S"}
    assert sent["messages"][1]["content"].startswith('<contexto-del-proyecto proyecto="demo"')
    assert app.state.recent[-1]["context"] == "ok · 1 notas"
    get_ctx = next(a for n, a in eng.calls if n == "get_context")
    assert get_ctx["token_budget"] == 3932  # 12 % of the local engine's 32k window


def test_router_refuses_nda_context_for_a_public_backend(tmp_path: Path) -> None:
    s = _store(tmp_path)
    s.set_context_settings(ContextSettings(confidential_url="http://ck-nda/mcp"), {"confidencial": "tok"})
    s.upsert_backend(GatewayBackend(id="nube", base_url="https://api.example.com/v1", privacy="publico", models=["m"]))
    _, key = s.create_client("cli")
    s.update_client("cli", nda=True, ck_project="cliente-nda", ck_engine="confidencial")
    eng = FakeEngine()
    app = create_gateway_app(s, lambda: None, transport=httpx.MockTransport(eng))
    c = TestClient(app, base_url="http://127.0.0.1:7870")
    # An NDA client never reaches a public backend anyway (routing), and the engine is never asked.
    r = c.post("/v1/messages", json={"model": "nube/m", "max_tokens": 5, "messages": [{"role": "user", "content": "x"}]}, headers={"x-api-key": key})
    assert r.status_code == 403 and eng.calls == []


def test_management_masks_tokens_and_tests_the_engine(tmp_path: Path) -> None:
    with TestClient(create_app(data_dir=tmp_path), base_url="http://127.0.0.1:7860") as c:
        assert c.post("/api/gateway/context/test", json={"project": "demo"}).status_code == 409
        r = c.put("/api/gateway/context", json={"normal_url": "http://127.0.0.1:8766/mcp", "normal_token": "secreto-largo-123"}).json()
        assert r["normal_url"] == "http://127.0.0.1:8766/mcp" and "secreto-largo-123" not in json.dumps(r) and r["client_name"] == CLIENT_NAME
        # A masked token sent back keeps the stored one.
        c.put("/api/gateway/context", json={"normal_url": "http://127.0.0.1:8766/mcp", "normal_token": r["normal_token"]})
        assert c.app.state.gateway_store.context_token("normal") == "secreto-largo-123"
        assert c.put("/api/gateway/context", json={"normal_url": "ftp://x"}).status_code == 400
        c.post("/api/gateway/clients", json={"id": "cli"})
        assert c.patch("/api/gateway/clients/cli", json={"ck_project": "nda", "ck_engine": "confidencial"}).status_code == 400
