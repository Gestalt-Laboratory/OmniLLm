from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.main import create_app

LOCAL = "http://127.0.0.1:7860"
EVIL = "https://pagina-cualquiera.example"


def test_other_sites_cannot_change_settings_or_run_engines(tmp_path: Path):
    app = create_app(data_dir=tmp_path / "data")
    with TestClient(app, base_url=LOCAL) as client:
        before = client.get("/api/settings", headers={"Origin": LOCAL})
        assert before.status_code == 200
        settings = before.json()

        assert client.get("/api/settings", headers={"Origin": EVIL}).status_code == 403
        hijacked = {**settings, "engine_paths": {**settings["engine_paths"], "strata": "C:/Windows/System32/calc.exe"}}
        assert client.put("/api/settings", headers={"Origin": EVIL}, json=hijacked).status_code == 403
        assert client.post("/api/engines/start", headers={"Origin": EVIL}, json={"engine": "strata"}).status_code == 403
        # POST without body: browsers send it without preflight
        assert client.post("/api/engines/install/strata", headers={"Origin": EVIL}).status_code == 403
        assert client.post("/api/agent/sessions", headers={"Origin": EVIL}, json={}).status_code == 403
        assert client.get("/api/settings", headers={"Host": "rebind.example:7860"}).status_code == 403

        assert client.get("/api/settings").json() == settings
        assert client.get("/api/engines/install/jobs").json() == []
        assert client.get("/api/agent/sessions").json() == []


@pytest.mark.parametrize("path", ["/ws/logs", "/ws/telemetry"])
def test_other_sites_cannot_read_websockets(tmp_path: Path, path: str):
    app = create_app(data_dir=tmp_path / "data")
    with TestClient(app) as client:
        with pytest.raises(WebSocketDisconnect) as exc:
            with client.websocket_connect(f"ws://127.0.0.1:7860{path}", headers={"Origin": EVIL}) as ws:
                ws.receive_text()
        assert exc.value.code == 1008


def test_allowed_hosts_env_is_read_when_the_server_starts(monkeypatch, tmp_path: Path):
    # launch.py imports `app` (created when backend.main is imported) and sets the variable afterwards
    app = create_app(data_dir=tmp_path / "data")
    monkeypatch.setenv("OMNILLM_ALLOWED_HOSTS", "my-pc.local")
    with TestClient(app, base_url="http://my-pc.local:7860") as client:
        assert client.get("/api/system/info", headers={"Origin": "http://my-pc.local:7860"}).status_code == 200
