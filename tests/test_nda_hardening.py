"""NDA hardening: privacy from the URL, hub-checked projects, fail-closed engines, clean CK child envs."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.ck_router import _validate_hub_subpath, create_ck_router
from backend.gateway import ActiveEngine, GatewayBackend, GatewayStore, create_gateway_app
from backend.gateway.catalog import provider_catalog
from backend.gateway.ck_projects import HubProjectFlags, HubUnavailable
from backend.gateway.context_stage import ContextStage, StageRefusal
from backend.gateway.models import ContextSettings, GatewayClient, GatewayConfig, RouteError, RouteTarget, same_engine_endpoint
from backend.gateway.privacy import is_cloud_model, is_private_host, is_private_url
from backend.gateway.routing import list_models, resolve_route
from backend.main import create_app
from backend.services.ck_manager import (
    DEFAULT_CONFIDENTIAL_CLIENTS,
    ContextKernelConfig,
    ContextKernelManager,
    DetectedCkInstallation,
)
from micro_harness.secrets import SecretStore

LOCAL = "http://127.0.0.1:7860"


def run(coro):
    return asyncio.run(coro)


def _store(tmp_path: Path) -> GatewayStore:
    return GatewayStore(tmp_path, SecretStore("omnillm-test", tmp_path / ".secrets.json", use_os_keyring=False))


# ── 1. privacy is decided by the URL ──────────────────────────────────────
@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/v1",
        "http://127.8.9.10:8000",
        "http://localhost:11434/v1",
        "http://[::1]:8000",
        "http://10.0.0.5:8000",
        "http://172.16.3.4",
        "http://172.31.255.1",
        "http://192.168.1.20:1234/v1",
        "http://169.254.10.10",
        "http://[fd12:3456::1]:8000",
        "http://[fe80::1]:8000",
        "http://[::ffff:10.0.0.5]:8000",
    ],
)
def test_private_urls(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OMNILLM_PRIVATE_HOSTS", raising=False)
    assert is_private_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://api.openai.com/v1",
        "https://127.evil.example/v1",
        "http://localhost.evil.example",
        "http://172.32.0.1",
        "http://8.8.8.8",
        "http://[2001:db8::1]",
        "http://0.0.0.0:8000",
        "http://10.0.0.5:notaport",
        "ftp://10.0.0.5",
        "",
    ],
)
def test_public_urls(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OMNILLM_PRIVATE_HOSTS", raising=False)
    assert not is_private_url(url)


def test_private_hosts_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    assert not is_private_host("llm.empresa.corp")
    monkeypatch.setenv("OMNILLM_PRIVATE_HOSTS", " LLM.empresa.corp. , 100.64.0.0/10 ")
    assert is_private_url("https://llm.empresa.corp/v1")
    assert is_private_url("http://100.64.3.4:8000")
    assert not is_private_url("https://otro.empresa.corp/v1")


def test_ollama_cloud_models() -> None:
    assert is_cloud_model("gpt-oss:120b-cloud") and is_cloud_model("kimi-k2:cloud") and is_cloud_model("Deepseek-V3.1:671B-CLOUD")
    assert not is_cloud_model("qwen3:8b") and not is_cloud_model("cloudy-llama")


def test_put_backend_rejects_privado_for_a_public_host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OMNILLM_PRIVATE_HOSTS", raising=False)
    with TestClient(create_app(data_dir=tmp_path), base_url=LOCAL) as c:
        bad = {"id": "nube", "base_url": "https://api.deepseek.com", "privacy": "privado", "models": ["x"]}
        r = c.put("/api/gateway/backends/nube", json=bad)
        assert r.status_code == 400 and "api.deepseek.com" in r.json()["detail"]
        r = c.put("/api/gateway/backends/trampa", json={**bad, "id": "trampa", "base_url": "http://127.evil.example:8000"})
        assert r.status_code == 400
        assert c.put("/api/gateway/backends/nube", json={**bad, "privacy": "publico"}).status_code == 200
        lan = {"id": "lan", "base_url": "http://192.168.1.20:8000/v1", "privacy": "privado", "models": ["m"]}
        assert c.put("/api/gateway/backends/lan", json=lan).status_code == 200
        monkeypatch.setenv("OMNILLM_PRIVATE_HOSTS", "llm.empresa.corp")
        corp = {"id": "corp", "base_url": "https://llm.empresa.corp/v1", "privacy": "privado", "models": ["m"]}
        assert c.put("/api/gateway/backends/corp", json=corp).status_code == 200


def test_catalog_never_marks_a_cloud_provider_private() -> None:
    for p in provider_catalog():
        if p["privacy"] == "privado":
            assert p["category"] == "local" and is_private_url(p["base_url"]), p["provider"]
    assert any(p["category"] == "remote" for p in provider_catalog())
    assert all(p["privacy"] == "publico" for p in provider_catalog() if p["category"] == "remote")


ENGINE = ActiveEngine(base_url="http://127.0.0.1:8080", model="qwen4")
# Stored before the check existed: labelled privado but on the Internet.
MISLABELLED = GatewayBackend(id="falso", base_url="https://api.example.com/v1", privacy="privado", models=["m", "shared"])
LAN = GatewayBackend(id="lan", base_url="http://10.0.0.5:8000", privacy="privado", models=["shared", "gpt-oss:120b-cloud"])


def test_routing_refuses_a_mislabelled_backend_for_confidential_requests() -> None:
    with pytest.raises(RouteError) as e:
        resolve_route("falso/m", confidential=True, backends=[MISLABELLED], engine=ENGINE)
    assert e.value.status == 403
    with pytest.raises(RouteError) as e:
        resolve_route("m", confidential=True, backends=[MISLABELLED], engine=ENGINE)
    assert e.value.status == 403
    # A plain id prefers the really private backend.
    assert resolve_route("shared", confidential=True, backends=[MISLABELLED, LAN], engine=ENGINE).backend_id == "lan"
    # Not confidential: it still routes, shown as what it is.
    assert resolve_route("falso/m", confidential=False, backends=[MISLABELLED], engine=ENGINE).privacy == "publico"
    ids = {e.id for e in list_models(confidential=True, backends=[MISLABELLED, LAN], engine=ENGINE)}
    assert "falso/m" not in ids and "lan/shared" in ids and "lan/gpt-oss:120b-cloud" not in ids


def test_confidential_requests_refuse_ollama_cloud_models() -> None:
    cloud_engine = ActiveEngine(base_url="http://127.0.0.1:11434", model="gpt-oss:120b-cloud")
    for model, engine in (("local/kimi-k2:1t-cloud", ENGINE), ("omnillm", cloud_engine), ("lan/gpt-oss:120b-cloud", ENGINE)):
        with pytest.raises(RouteError) as e:
            resolve_route(model, confidential=True, backends=[LAN], engine=engine)
        assert e.value.status == 403 and "nube de Ollama" in e.value.message
    assert resolve_route("local/qwen3:8b", confidential=True, backends=[], engine=ENGINE).privacy == "privado"
    assert list_models(confidential=True, backends=[], engine=cloud_engine) == []


# ── 3/4. context stage: hub check and fail-closed confidential engine ───
class FakeCk:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.calls: list[str] = []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(name)
        if self.error:
            raise self.error
        if name == "get_context":
            return {"items": []}
        return {"status": "ninguno"}


def _target(privacy: str) -> RouteTarget:
    return RouteTarget(backend_id="b", backend_name="b", base_url="http://x", privacy=privacy, upstream_model="m", public_model="m")


BODY = {"messages": [{"role": "user", "content": "hola"}]}


def test_normal_engine_project_is_checked_with_the_hub_for_public_targets() -> None:
    ck = FakeCk()
    asked: list[str] = []
    flags = {"nda": True, "abierto": False}

    async def lookup(project: str) -> bool:
        asked.append(project)
        if project == "caido":
            raise HubUnavailable("ck-hub no responde")
        return flags.get(project, False)

    st = ContextStage(lambda _e: ck, confidential_project=lookup)  # type: ignore[arg-type,return-value]
    for project in ("nda", "caido"):
        with pytest.raises(StageRefusal) as e:
            run(st.apply(BODY, "openai", GatewayClient(id="c", ck_project=project), _target("publico")))
        assert "[confidencial]" in str(e.value)
    assert ck.calls == []
    assert run(st.apply(BODY, "openai", GatewayClient(id="c", ck_project="abierto"), _target("publico"))).status == "ok"
    # A private target needs no hub check (the hub may even be down).
    asked.clear()
    assert run(st.apply(BODY, "openai", GatewayClient(id="c", ck_project="caido"), _target("privado"))).status == "ok"
    assert asked == []


def test_confidential_engine_failure_is_a_refusal_normal_one_passes() -> None:
    from backend.gateway.ck_client import ContextEngineError

    down = FakeCk(ContextEngineError("No se pudo contactar con el motor de contexto (ConnectError)."))
    st = ContextStage(lambda _e: down)  # type: ignore[arg-type,return-value]
    nda = GatewayClient(id="c", nda=True, ck_project="p", ck_engine="confidencial")
    with pytest.raises(StageRefusal) as e:
        run(st.apply(BODY, "openai", nda, _target("privado")))
    assert str(e.value).startswith("[confidencial]")
    r = run(st.apply(BODY, "openai", GatewayClient(id="c", ck_project="p"), _target("privado")))
    assert r.status == "error" and r.body == BODY


def test_hub_project_flags_cache_and_fail_closed() -> None:
    now = [0.0]
    hits: list[str] = []
    state = {"status": 200}

    def hub(request: httpx.Request) -> httpx.Response:
        hits.append(request.url.path)
        if state["status"] != 200:
            return httpx.Response(state["status"])
        return httpx.Response(200, json={"items": [{"project_id": "nda", "confidential": True}, {"project_id": "abierto", "confidential": False}, {"project_id": "raro"}]})

    flags = HubProjectFlags(lambda: "http://127.0.0.1:8765", transport=httpx.MockTransport(hub), clock=lambda: now[0])
    assert run(flags.is_confidential("nda")) is True
    assert run(flags.is_confidential("abierto")) is False
    assert run(flags.is_confidential("raro")) is True  # no explicit False: treated as NDA
    assert hits == ["/api/projects"]
    now[0] = 31.0
    state["status"] = 500
    with pytest.raises(HubUnavailable):
        run(flags.is_confidential("abierto"))
    with pytest.raises(HubUnavailable):
        run(HubProjectFlags(lambda: "").is_confidential("x"))


def test_router_refuses_a_confidential_project_on_the_normal_engine(tmp_path: Path) -> None:
    s = _store(tmp_path)
    s.set_context_settings(ContextSettings(normal_url="http://ck/mcp"), {"normal": "tok"})
    s.upsert_backend(GatewayBackend(id="nube", base_url="https://api.example.com/v1", privacy="publico", models=["m"]))
    _, key = s.create_client("cli")
    s.update_client("cli", ck_project="nda")
    upstream: list[httpx.Request] = []

    def transport(request: httpx.Request) -> httpx.Response:
        upstream.append(request)
        return httpx.Response(200, json={"choices": []})

    async def lookup(project: str) -> bool:
        return project == "nda"

    app = create_gateway_app(s, lambda: None, transport=httpx.MockTransport(transport), confidential_project=lookup)
    c = TestClient(app, base_url="http://127.0.0.1:7870")
    r = c.post("/v1/chat/completions", json={"model": "nube/m", "messages": [{"role": "user", "content": "x"}]}, headers={"Authorization": f"Bearer {key}"})
    assert r.status_code == 403 and "[confidencial]" in r.json()["error"]["message"]
    assert upstream == []


def test_normal_and_confidential_engine_urls_must_differ(tmp_path: Path) -> None:
    assert same_engine_endpoint("http://127.0.0.1:8766/mcp", "http://localhost:8766/mcp/")
    assert not same_engine_endpoint("http://127.0.0.1:8766/mcp", "http://127.0.0.1:8767/mcp")
    assert not same_engine_endpoint("http://127.0.0.1:8766/mcp", "")
    with TestClient(create_app(data_dir=tmp_path), base_url=LOCAL) as c:
        r = c.put("/api/gateway/context", json={"normal_url": "http://127.0.0.1:8766/mcp", "confidential_url": "http://localhost:8766/mcp"})
        assert r.status_code == 400
        ok = c.put("/api/gateway/context", json={"normal_url": "http://127.0.0.1:8766/mcp", "confidential_url": "http://127.0.0.1:8767/mcp"})
        assert ok.status_code == 200
    # Stored before the check: the confidential engine counts as missing, so NDA projects are refused.
    s = _store(tmp_path / "viejo")
    s.set_context_settings(ContextSettings(normal_url="http://ck/mcp", confidential_url="http://ck/mcp"), {"normal": "t", "confidencial": "t"})
    app = create_gateway_app(s, lambda: None)
    assert app.state.ck_client("normal") is not None and app.state.ck_client("confidencial") is None


# ── 2/5. Context Kernel children ─────────────────────────────────────────
def test_micro_harness_is_not_a_default_confidential_client(tmp_path: Path) -> None:
    assert "micro-harness" not in DEFAULT_CONFIDENTIAL_CLIENTS.split(",")
    assert ContextKernelConfig().confidential_clients == DEFAULT_CONFIDENTIAL_CLIENTS
    data = tmp_path / "d"
    data.mkdir()
    # A config saved with the old default is migrated; a hand-written list is kept.
    (data / "context_kernel.json").write_text(json.dumps({"confidential_clients": "omnillm-router,micro-harness,opencode,dsh-mcp-client"}))
    assert ContextKernelManager(data, _store(data)).get_config().confidential_clients == DEFAULT_CONFIDENTIAL_CLIENTS
    (data / "context_kernel.json").write_text(json.dumps({"confidential_clients": "omnillm-router,micro-harness"}))
    assert ContextKernelManager(data, _store(data)).get_config().confidential_clients == "omnillm-router,micro-harness"


INST = DetectedCkInstallation(installed=True, repo_root=None, hub_cmd=["ck-hub"], engine_cmd=["context-kernel"], extra_bin_dirs=[], source="test")


def _child_envs(tmp_path: Path, provider: Any) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    store = _store(tmp_path)
    store.set_config(GatewayConfig(port=7870))
    mgr = ContextKernelManager(tmp_path, store, local_llm_url_provider=provider)
    hub = mgr._build_hub_env(INST)
    normal = mgr._build_engine_env(INST, hub_db=tmp_path / "hub.db", token="t1", confidential=False, confidential_clients="")
    conf = mgr._build_engine_env(INST, hub_db=tmp_path / "hub.db", token="t2", confidential=True, confidential_clients="")
    return hub, normal, conf


def test_ck_children_never_get_omnillm_secrets_or_foreign_cloud_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("OMNILLM_LAN_TOKEN", "OMNILLM_ALLOWED_HOSTS", "ANTHROPIC_API_KEY", "MISTRAL_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.setenv(var, "valor-de-prueba")
    hub, normal, conf = _child_envs(tmp_path, lambda: "http://127.0.0.1:8080/v1")
    for env in (hub, normal, conf):
        assert not any(k.startswith("OMNILLM_") for k in env)
        for var in ("ANTHROPIC_API_KEY", "MISTRAL_API_KEY", "GROQ_API_KEY"):
            assert var not in env
    # The normal engine keeps the embedding keys Context Kernel documents; the hub also its ingest LLM key.
    assert {"OPENROUTER_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"} <= set(normal) and "DEEPSEEK_API_KEY" not in normal
    assert {"OPENROUTER_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY"} <= set(hub)
    for var in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "DEEPSEEK_API_KEY"):
        assert var not in conf


def test_hub_llm_url_prefers_the_local_engine_and_never_the_router(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CK_LLM_BASE_URL", "http://127.0.0.1:7870/v1")
    monkeypatch.setenv("CK_LLM_API_KEY", "omk_prueba")
    hub, _, _ = _child_envs(tmp_path / "a", lambda: "http://127.0.0.1:8080/v1")
    assert hub["CK_LLM_BASE_URL"] == "http://127.0.0.1:8080/v1"
    hub, _, _ = _child_envs(tmp_path / "b", lambda: None)
    assert "CK_LLM_BASE_URL" not in hub and "CK_LLM_API_KEY" not in hub
    monkeypatch.setenv("CK_LLM_BASE_URL", "http://localhost:7870/v1")
    hub, _, _ = _child_envs(tmp_path / "c", lambda: None)
    assert "CK_LLM_BASE_URL" not in hub
    # Another local server the user configured is kept.
    monkeypatch.setenv("CK_LLM_BASE_URL", "http://127.0.0.1:1234/v1")
    hub, _, _ = _child_envs(tmp_path / "d", lambda: None)
    assert hub["CK_LLM_BASE_URL"] == "http://127.0.0.1:1234/v1"


# ── 6. hub proxy re-encodes path segments ────────────────────────────────
def test_hub_proxy_reencodes_each_segment(tmp_path: Path) -> None:
    assert _validate_hub_subpath("projects/a b/vault") == "projects/a%20b/vault"
    assert _validate_hub_subpath("sessions/x?y#z%") == "sessions/x%3Fy%23z%25"
    seen: list[str] = []

    def hub(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.raw_path.decode())
        return httpx.Response(200, json={"ok": True})

    mgr = ContextKernelManager(tmp_path, _store(tmp_path))
    mini = FastAPI()
    mini.include_router(create_ck_router(mgr, hub_transport=httpx.MockTransport(hub)), prefix="/api/context-kernel")
    with TestClient(mini) as c:
        assert c.get("/api/context-kernel/hub/sessions/abc%3Fadmin%3D1%23frag").status_code == 200
        assert c.get("/api/context-kernel/hub/projects/p1?full=1").status_code == 200
        assert c.get("/api/context-kernel/hub/projects/%2E%2E/secret").status_code == 400
    assert seen == ["/api/sessions/abc%3Fadmin%3D1%23frag", "/api/projects/p1?full=1"]
