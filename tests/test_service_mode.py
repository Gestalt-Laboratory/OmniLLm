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
