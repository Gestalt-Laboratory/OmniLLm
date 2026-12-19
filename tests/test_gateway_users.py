"""Providers and users of the router: the main API providers first, one key per user and the projects published to it."""
from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.gateway import ActiveEngine, GatewayStore
from backend.gateway.catalog import FEATURED, provider_catalog
from backend.gateway.ck_projects import HubProjectFlags
from backend.gateway.management import create_gateway_router
from micro_harness.secrets import SecretStore


def test_the_main_providers_come_first_in_order() -> None:
    cat = provider_catalog()
    featured = [p["provider"] for p in cat if p.get("featured")]
    assert featured == list(FEATURED)
    assert [p["provider"] for p in cat[: len(FEATURED)]] == list(FEATURED)
    by_id = {p["provider"]: p for p in cat}
    assert by_id["opencode"]["base_url"] == "https://opencode.ai/inference/openai/v1"
    assert (by_id["opencode-anthropic"]["base_url"], by_id["opencode-anthropic"]["api_format"]) == (
        "https://opencode.ai/inference/anthropic", "anthropic")
    assert by_id["opencode-go"]["base_url"] == "https://opencode.ai/inference/go/openai/v1"
    assert "opencode-zen" not in by_id
    assert by_id["gemini"]["base_url"].startswith("https://generativelanguage.googleapis.com/")
    # Third-party APIs are never private.
    assert all(by_id[pid]["privacy"] == "publico" for pid in FEATURED)
    assert len({p["provider"] for p in cat}) == len(cat)  # no duplicates


class _Server:
    class app:  # noqa: N801 - mimics GatewayServer.app.state
        class state:  # noqa: N801
            recent: list = []
            usage = None


def _api(tmp_path: Path, hub_projects=None) -> tuple[TestClient, GatewayStore]:
    store = GatewayStore(tmp_path, SecretStore("omnillm-test", tmp_path / ".s.json", use_os_keyring=False),
                         external_context=None)
    app = FastAPI()
    app.include_router(create_gateway_router(store, _Server(), lambda: None, hub_projects), prefix="/api/gateway")
    return TestClient(app), store


def test_rotating_a_users_key_keeps_everything_but_the_key(tmp_path: Path) -> None:
    api, store = _api(tmp_path)
    created = api.post("/api/gateway/clients", json={"id": "ana", "name": "Ana", "nda": True, "person": "Ana"}).json()
    api.patch("/api/gateway/clients/ana", json={"ck_projects": ["vc-platform"]})
    rotated = api.post("/api/gateway/clients/ana/rotate").json()
    assert rotated["key"].startswith("omk_") and rotated["key"] != created["key"]
    assert (rotated["person"], rotated["nda"], rotated["ck_projects"]) == ("Ana", True, ["vc-platform"])
    assert store.authenticate(created["key"]) is None and store.authenticate(rotated["key"]).id == "ana"
    assert api.post("/api/gateway/clients/nadie/rotate").status_code == 404


def test_the_hub_projects_to_publish(tmp_path: Path) -> None:
    def hub(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"items": [
            {"project_id": "vc", "name": "VC Platform", "confidential": False},
            {"project_id": "nda", "name": "Cliente", "confidential": True, "context_mode": "estricto"},
        ]})

    flags = HubProjectFlags(lambda: "http://hub", transport=httpx.MockTransport(hub))
    api, _ = _api(tmp_path, flags.list_projects)
    assert api.get("/api/gateway/projects").json() == [
        {"project_id": "vc", "name": "VC Platform", "confidential": False, "context_mode": "libre"},
        {"project_id": "nda", "name": "Cliente", "confidential": True, "context_mode": "estricto"},
    ]
    no_hub, _ = _api(tmp_path / "x")
    assert no_hub.get("/api/gateway/projects").status_code == 503

    async def down() -> list:
        raise RuntimeError("caído")

    broken, _ = _api(tmp_path / "y", down)
    assert broken.get("/api/gateway/projects").status_code == 503


# ── an NDA project's requests only reach private backends ───────────────────────────────────────────
def _router_app(tmp_path: Path, nda_projects: set[str], hub: str = "ok"):
    from backend.gateway import GatewayBackend, create_gateway_app

    store = GatewayStore(tmp_path, SecretStore("omnillm-test", tmp_path / ".s.json", use_os_keyring=False),
                         external_context=None)
    store.upsert_backend(GatewayBackend(id="nube", base_url="https://api.nube.example/v1", privacy="publico",
                                        models=["gpt-x"]))
    store.upsert_backend(GatewayBackend(id="empresa", base_url="http://10.0.0.5:8000/v1", privacy="privado",
                                        models=["llama"]))
    _, key = store.create_client("dev", person="Ana")

    def transport(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    def mode(hub_url: str):
        def hub_transport(request: httpx.Request) -> httpx.Response:
            if hub == "down":
                return httpx.Response(500)
            return httpx.Response(200, json={"items": [
                {"project_id": p, "confidential": p in nda_projects} for p in ("normal", *nda_projects)]})
        return HubProjectFlags(lambda: hub_url, transport=httpx.MockTransport(hub_transport))

    flags = mode("" if hub == "none" else "http://hub")
    app = create_gateway_app(store, lambda: None, transport=httpx.MockTransport(transport),
                             nda_project=flags.forces_private)
    return TestClient(app, base_url="http://127.0.0.1:7870"), {"Authorization": f"Bearer {key}"}


def test_an_nda_project_never_reaches_a_public_backend(tmp_path: Path) -> None:
    c, auth = _router_app(tmp_path, {"cliente"})
    body = {"model": "nube/gpt-x", "messages": [{"role": "user", "content": "x"}]}
    r = c.post("/v1/chat/completions", json=body, headers=auth | {"X-OmniLLm-Project": "cliente"})
    assert r.status_code == 403 and "[confidencial]" in r.text
    assert c.post("/v1/chat/completions", json={**body, "model": "empresa/llama"},
                  headers=auth | {"X-OmniLLm-Project": "cliente"}).status_code == 200
    # A normal project, or none, goes anywhere.
    assert c.post("/v1/chat/completions", json=body, headers=auth | {"X-OmniLLm-Project": "normal"}).status_code == 200
    assert c.post("/v1/chat/completions", json=body, headers=auth).status_code == 200
    # Its model list only has the private ones.
    ids = [m["id"] for m in c.get("/v1/models", headers=auth | {"X-OmniLLm-Project": "cliente"}).json()["data"]]
    assert "empresa/llama" in ids and not any(i.startswith("nube/") for i in ids)
    ids_all = [m["id"] for m in c.get("/v1/models", headers=auth).json()["data"]]
    assert "nube/gpt-x" in ids_all


def test_an_unreadable_hub_fails_closed_and_no_hub_knows_nothing(tmp_path: Path) -> None:
    body = {"model": "nube/gpt-x", "messages": [{"role": "user", "content": "x"}]}
    down, auth = _router_app(tmp_path / "a", set(), hub="down")
    assert down.post("/v1/chat/completions", json=body, headers=auth | {"X-OmniLLm-Project": "normal"}).status_code == 403
    assert down.post("/v1/chat/completions", json=body, headers=auth).status_code == 200  # no project named
    none, auth2 = _router_app(tmp_path / "b", set(), hub="none")
    assert none.post("/v1/chat/completions", json=body, headers=auth2 | {"X-OmniLLm-Project": "x"}).status_code == 200


def test_an_anthropic_format_backend_sends_its_key_as_it_wants(tmp_path: Path) -> None:
    from backend.gateway import GatewayBackend, create_gateway_app

    store = GatewayStore(tmp_path, SecretStore("omnillm-test", tmp_path / ".s.json", use_os_keyring=False),
                         external_context=None)
    store.upsert_backend(GatewayBackend(id="anthropic", base_url="https://api.anthropic.example", api_format="anthropic",
                                        api_key="sk-ant", models=["claude-x"]))
    store.upsert_backend(GatewayBackend(id="opencode-anthropic", base_url="https://opencode.example/inference/anthropic",
                                        api_format="anthropic", api_key="oc-key", auth="bearer", models=["claude-x"]))
    _, key = store.create_client("dev")
    seen: list[httpx.Request] = []

    def transport(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"id": "m", "type": "message", "role": "assistant", "model": "claude-x",
                                         "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                                         "usage": {"input_tokens": 1, "output_tokens": 1}})

    c = TestClient(create_gateway_app(store, lambda: None, transport=httpx.MockTransport(transport)),
                   base_url="http://127.0.0.1:7870")
    for model in ("anthropic/claude-x", "opencode-anthropic/claude-x"):
        r = c.post("/v1/messages", json={"model": model, "max_tokens": 10, "messages": [{"role": "user", "content": "x"}]},
                   headers={"Authorization": f"Bearer {key}"})
        assert r.status_code == 200
    plain, bearer = seen
    assert plain.headers.get("x-api-key") == "sk-ant" and "authorization" not in plain.headers
    assert str(bearer.url) == "https://opencode.example/inference/anthropic/v1/messages"
    assert bearer.headers.get("authorization") == "Bearer oc-key" and "x-api-key" not in bearer.headers
