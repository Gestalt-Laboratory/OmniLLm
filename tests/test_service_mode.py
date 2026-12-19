"""Service mode (`OMNILLM_SERVICE=1`): OmniLLm as one service of the Plataforma, without an embedded MicroHarness."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import backend.main as backend_main

LOCAL = "http://127.0.0.1:7860"


@pytest.fixture
def make_client(tmp_path: Path, monkeypatch):
    clients = []

    def make(service: bool | None = None) -> TestClient:
        updates: list[str] = []
        monkeypatch.setattr(
            backend_main.UpdateManager, "startup_check_and_maybe_update", lambda self: updates.append(self.app_name)
        )
        app = backend_main.create_app(data_dir=tmp_path / f"data-{len(clients)}", service=service)
        client = TestClient(app, base_url=LOCAL)
        client.__enter__()
        client.updates = updates  # type: ignore[attr-defined]
        clients.append(client)
        return client

    yield make
    for c in clients:
        c.__exit__(None, None, None)


def test_service_mode_has_no_embedded_microharness(make_client):
    client = make_client(service=True)
    mode = client.get("/api/app/mode").json()
    assert mode["service"] is True
    assert mode["micro_harness_version"] == ""
    assert client.app.state.agent_harness is None
    for path in ("/api/agent/status", "/api/ck/hub/api/projects", "/api/updates/microharness/status"):
        assert client.get(path).status_code == 404, path
    assert client.get("/micro-harness/", follow_redirects=False).status_code == 404
    # Neither OmniLLm nor its MicroHarness updates itself at startup: the Plataforma pins the versions.
    assert client.updates == []  # type: ignore[attr-defined]
    # What OmniLLm itself serves is still there.
    assert client.get("/api/settings").status_code == 200
    assert client.get("/api/gateway/status").status_code == 200


def test_standalone_keeps_the_embedded_microharness(make_client):
    client = make_client(service=False)
    mode = client.get("/api/app/mode").json()
    assert mode["service"] is False and mode["micro_harness_version"]
    assert client.app.state.agent_harness is not None
    assert client.get("/api/agent/status").status_code == 200
    assert sorted(client.updates) == ["MicroHarness", "OmniLLm"]  # type: ignore[attr-defined]


@pytest.mark.parametrize("value, expected", [("1", True), ("true", True), ("", False), ("0", False), ("off", False)])
def test_service_mode_from_environment(monkeypatch, value: str, expected: bool):
    monkeypatch.setenv("OMNILLM_SERVICE", value)
    assert backend_main.service_mode_from_env() is expected


def test_internal_token_is_required_when_set(make_client, monkeypatch):
    """`OMNILLM_INTERNAL_TOKEN` (the Plataforma's): every request needs `X-Internal-Token`, from loopback too."""
    monkeypatch.setenv("OMNILLM_INTERNAL_TOKEN", "token-interno")
    client = make_client(service=True)
    assert client.get("/api/app/mode").status_code == 401
    assert client.get("/api/app/mode", headers={"X-Internal-Token": "otro"}).status_code == 401
    assert client.get("/api/app/mode", headers={"X-Internal-Token": "token-interno"}).json()["service"] is True


def test_hub_flags_send_the_hub_token():
    import asyncio

    import httpx

    from backend.gateway.ck_env import load_external_context
    from backend.gateway.ck_projects import HubProjectFlags

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"items": [{"project_id": "p", "confidential": False}]})

    flags = HubProjectFlags(lambda: "http://127.0.0.1:8765", hub_token=lambda: "token-hub",
                            transport=httpx.MockTransport(handler))
    assert asyncio.run(flags.is_confidential("p")) is False
    assert seen[0].headers["authorization"] == "Bearer token-hub"
    ext = load_external_context({"OMNILLM_CK_HUB_URL": "http://127.0.0.1:8765", "OMNILLM_CK_HUB_TOKEN": " t "})
    assert ext is not None and ext.hub_token == "t"
