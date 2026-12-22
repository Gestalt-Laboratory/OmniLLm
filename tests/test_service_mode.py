"""Service mode (`OMNILLM_SERVICE=1`): OmniLLm as one service of the Plataforma, without an embedded MicroHarness."""

import sys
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


# ── the router and the engines behind the Plataforma's gateway ───────────────
def _gateway_json(data: Path, **config) -> None:
    import json

    data.mkdir(parents=True, exist_ok=True)
    (data / "gateway.json").write_text(json.dumps({"config": {"enabled": False, "port": 7870, **config}}))


def test_service_mode_puts_the_router_on_this_machine_before_starting_it(tmp_path: Path, caplog):
    import json

    _gateway_json(tmp_path / "svc", host="0.0.0.0", allowed_hosts=["mi-pc", "192.168.50.130"])
    with caplog.at_level("WARNING", logger="omnillm.gateway"):
        app = backend_main.create_app(data_dir=tmp_path / "svc", service=True)
    cfg = app.state.gateway_store.get_config()
    assert (cfg.host, cfg.allowed_hosts, cfg.port) == ("127.0.0.1", [], 7870)
    assert json.loads((tmp_path / "svc" / "gateway.json").read_text())["config"]["host"] == "127.0.0.1"
    assert any("solo escucha en este equipo" in r.getMessage() for r in caplog.records)
    # Standalone OmniLLm keeps what was saved.
    _gateway_json(tmp_path / "solo", host="0.0.0.0", allowed_hosts=["mi-pc"])
    solo = backend_main.create_app(data_dir=tmp_path / "solo", service=False).state.gateway_store.get_config()
    assert (solo.host, solo.allowed_hosts) == ("0.0.0.0", ["mi-pc"])


def test_service_mode_router_config_stays_on_this_machine(make_client):
    from backend.gateway.management import SERVICE_LISTEN_MESSAGE

    client = make_client(service=True)
    for body in ({"host": "0.0.0.0"}, {"host": "192.168.1.20"}, {"host": "127.0.0.1", "allowed_hosts": ["mi-pc"]}):
        r = client.put("/api/gateway/config", json={"enabled": False, "port": 7870, **body})
        assert r.status_code == 400 and r.json()["detail"] == SERVICE_LISTEN_MESSAGE, body
    r = client.put("/api/gateway/config", json={"enabled": False, "host": "localhost", "port": 7871})
    assert r.status_code == 200 and r.json()["config"]["host"] == "127.0.0.1" and r.json()["behind_platform"] is True
    standalone = make_client(service=False)
    lan = {"enabled": False, "host": "0.0.0.0", "port": 7870}
    assert standalone.put("/api/gateway/config", json=lan).status_code == 200
    assert standalone.get("/api/gateway/status").json()["behind_platform"] is False


def test_service_mode_does_not_configure_clients_with_router_keys(make_client):
    client = make_client(service=True)
    for target in ("opencode", "deepseek-harness"):
        r = client.post(f"/api/clients/configure/{target}?via=router")
        assert r.status_code == 409 and r.json()["detail"] == backend_main.CONNECT_THROUGH_PLATFORM
    assert client.app.state.gateway_store.list_clients() == []


def test_service_mode_router_trusts_the_platform_token(make_client, monkeypatch):
    import secrets

    token = secrets.token_urlsafe(32)
    monkeypatch.setenv("OMNILLM_ROUTER_TOKEN", token)
    headers = {"X-Plataforma-Token": token, "X-Plataforma-Cuenta": "ana", "X-Plataforma-NDA": "0",
               "X-Plataforma-Proyectos": "web"}
    service = make_client(service=True)
    router = TestClient(service.app.state.gateway_server.app, base_url="http://127.0.0.1:7870")
    assert router.get("/v1/omnillm/client", headers=headers).json()["id"] == "ana"
    standalone = make_client(service=False)
    router = TestClient(standalone.app.state.gateway_server.app, base_url="http://127.0.0.1:7870")
    assert router.get("/v1/omnillm/client", headers=headers).status_code == 401


@pytest.mark.skipif(sys.platform == "win32", reason="a POSIX script stands in for the engine")
def test_service_mode_engines_listen_on_this_machine_with_an_internal_key(make_client, tmp_path: Path):
    from backend.models import AppSettings
    from backend.services.process_manager import LOCAL_ONLY_REFUSAL
    from tests.test_engine_local_only import _fake_engine

    client = make_client(service=True)
    base = {"engine": "llamacpp", "model_path": str(tmp_path / "m.gguf"), "port": 18096}
    for asked in ({"allow_external": True}, {"host": "0.0.0.0"}, {"host": "192.168.1.20"}):
        for path in ("/api/engines/preview", "/api/engines/start"):
            r = client.post(path, json={**base, **asked})
            assert r.status_code == 400 and r.json()["detail"] == LOCAL_ONLY_REFUSAL, (path, asked)
    # The browser's key (a masked one, say) is ignored: no 400 for it, and nothing listens beyond this machine.
    prev = client.post("/api/engines/preview", json={**base, "api_key": "****", "allow_unauthenticated_external": True})
    assert prev.status_code == 200
    shown = prev.json()
    assert (shown["bind_host"], shown["external_access"], shown["external_urls"]) == ("127.0.0.1", False, [])
    client.app.state.store.save_settings(AppSettings(engine_paths={"llamacpp": str(_fake_engine(tmp_path))}))
    try:
        started = client.post("/api/engines/start", json={**base, "api_key": "****"})
        assert started.status_code == 200
        st = started.json()
        assert (st["config"]["api_key"], st["key_managed"], st["bind_host"]) == ("", True, "127.0.0.1")
        assert client.get("/api/engines/status").json()["config"]["api_key"] == ""
        assert len(client.app.state.proc_mgr.get_state().config.api_key) >= 40  # used inside, never returned
    finally:
        assert client.post("/api/engines/stop").json()["config"]["api_key"] == ""


def test_service_mode_stops_a_network_engine_at_startup_and_the_router_ignores_one(tmp_path: Path, monkeypatch):
    import httpx

    from backend.models import LaunchConfig, ServerState
    from backend.services import process_manager as pm_mod
    from backend.services.process_manager import STOPPED_NETWORK_ENGINE

    data = tmp_path / "data"
    data.mkdir()
    network = ServerState(
        status="running", engine="llamacpp", model_name="Demo", api_url="http://127.0.0.1:18097",
        health_url="http://127.0.0.1:18097/health", bind_host="0.0.0.0", external_access=True,
        config=LaunchConfig(engine="llamacpp", model_path="d.gguf", allow_external=True, port=18097),
    )
    (data / "active_engine.json").write_text(network.model_dump_json())
    monkeypatch.setattr(pm_mod.httpx, "get", lambda url, timeout=None, **kw: httpx.Response(
        200, json={"status": "ok"}, request=httpx.Request("GET", url)))
    app = backend_main.create_app(data_dir=data, service=True)
    st = app.state.proc_mgr.get_state()
    assert (st.status, st.error) == ("stopped", STOPPED_NETWORK_ENGINE)
    assert not (data / "active_engine.json").exists()
    # Should one ever run beyond this machine, the router would not use it.
    monkeypatch.setattr(app.state.proc_mgr, "get_state", lambda **kw: network)
    _, key = app.state.gateway_store.create_client("cli")
    router = TestClient(app.state.gateway_server.app, base_url="http://127.0.0.1:7870")
    ids = [m["id"] for m in router.get("/v1/models", headers={"Authorization": f"Bearer {key}"}).json()["data"]]
    assert "omnillm" not in ids


def _engine_health_ok(monkeypatch) -> None:
    """The adoption's health check answers 200 (no engine is reached)."""
    import httpx

    from backend.services import process_manager as pm_mod

    monkeypatch.setattr(pm_mod.httpx, "get", lambda url, timeout=None, **kw: httpx.Response(
        200, json={"status": "ok", "loaded": True}, request=httpx.Request("GET", url)))


def test_service_mode_stops_at_startup_a_strata_whose_extra_args_opened_the_network(tmp_path: Path, monkeypatch):
    """A standalone OmniLLm saved 127.0.0.1 for a Strata whose `--access lan` (extra arguments, before the filter
    refused it) won over OmniLLm's own `--access local`: in service mode it is stopped, not adopted."""
    from backend.engines.strata import StrataAdapter
    from backend.models import LaunchConfig, ServerState
    from backend.services.process_manager import STOPPED_NETWORK_ENGINE

    data = tmp_path / "data"
    data.mkdir()
    saved = ServerState(
        status="running", engine="strata", model_name="qwen4", api_url="http://127.0.0.1:18099",
        health_url="http://127.0.0.1:18099/health",
        config=LaunchConfig(engine="strata", model_path="/m/q.gguf", port=18099, extra_args="--access lan"),
    )
    (data / "active_engine.json").write_text(saved.model_dump_json())
    stops: list[str] = []
    # Never the real `strata launch --stop`: the settings of a new data folder find the Strata of this machine.
    monkeypatch.setattr(StrataAdapter, "stop_extra", lambda self, config, settings: stops.append(config.extra_args))
    _engine_health_ok(monkeypatch)
    app = backend_main.create_app(data_dir=data, service=True)
    st = app.state.proc_mgr.get_state()
    assert (st.status, st.error, stops) == ("stopped", STOPPED_NETWORK_ENGINE, ["--access lan"])
    assert not (data / "active_engine.json").exists()


def test_service_mode_router_judges_the_engine_as_the_adoption_does(tmp_path: Path, monkeypatch):
    """The router leaves out an engine whose extra arguments may have opened the network, and keeps a service-mode
    launch whatever came before its last flags (they keep it on this machine)."""
    from backend.models import LaunchConfig, ServerState

    app = backend_main.create_app(data_dir=tmp_path / "data", service=True)
    _, key = app.state.gateway_store.create_client("cli")
    router = TestClient(app.state.gateway_server.app, base_url="http://127.0.0.1:7870")

    def models(state: ServerState) -> list[str]:
        monkeypatch.setattr(app.state.proc_mgr, "get_state", lambda **kw: state)
        return [m["id"] for m in router.get("/v1/models", headers={"Authorization": f"Bearer {key}"}).json()["data"]]

    here = {"status": "running", "model_name": "Demo", "api_url": "http://127.0.0.1:18098",
            "health_url": "http://127.0.0.1:18098/health", "bind_host": "127.0.0.1", "external_access": False}
    legacy = ServerState(engine="strata", **here, config=LaunchConfig(
        engine="strata", model_path="d.gguf", port=18098, extra_args="--access lan"))
    assert "omnillm" not in models(legacy)
    own = ServerState(engine="vllm", key_managed=True, **here, config=LaunchConfig(
        engine="vllm", model_path="d", port=18098, extra_args="--ho 0.0.0.0"))
    assert "omnillm" in models(own)


def test_service_mode_telemetry_gets_the_internal_key_from_the_running_engine(tmp_path: Path, monkeypatch):
    """`create_app` hands the telemetry the running engine's key: Strata asks for it on /metrics (never sent to
    /health). It stays out of the API."""
    import asyncio
    import secrets as std_secrets

    import httpx

    from backend.models import LaunchConfig, ServerState, TelemetrySnapshot
    from backend.services.process_manager import ACTIVE_KEY_SECRET
    from micro_harness.secrets import SecretStore

    data = tmp_path / "data"
    data.mkdir()
    key = std_secrets.token_urlsafe(32)
    own = ServerState(
        status="running", engine="strata", model_name="qwen4", api_url="http://127.0.0.1:18100",
        health_url="http://127.0.0.1:18100/health", key_managed=True,
        config=LaunchConfig(engine="strata", model_path="/m/q.gguf", port=18100),
    )
    (data / "active_engine.json").write_text(own.model_dump_json())
    SecretStore("omnillm", data / ".secrets.json", use_os_keyring=False).set_secret(ACTIVE_KEY_SECRET, key)
    _engine_health_ok(monkeypatch)
    app = backend_main.create_app(data_dir=data, service=True)
    assert app.state.proc_mgr.get_state().error == ""  # its own engine: adopted quietly, with its internal key

    seen: dict[str, str | None] = {}

    def engine(request: httpx.Request) -> httpx.Response:
        seen[request.url.path] = request.headers.get("authorization")
        return httpx.Response(200, json={"status": "ok"})

    async def one_round() -> None:
        telemetry = app.state.telemetry
        await telemetry._client.aclose()
        telemetry._client = httpx.AsyncClient(transport=httpx.MockTransport(engine))
        telemetry._collect_hardware_sync = lambda: TelemetrySnapshot(timestamp=0.0, cpu_percent=0.0)
        telemetry.start()
        for _ in range(100):
            if "/metrics" in seen:
                break
            await asyncio.sleep(0.02)
        await telemetry.stop()

    asyncio.run(one_round())
    assert seen == {"/health": None, "/metrics": f"Bearer {key}"}
    assert TestClient(app, base_url=LOCAL).get("/api/engines/status").json()["config"]["api_key"] == ""


@pytest.mark.parametrize("token", ["", "corto"])
def test_service_mode_without_a_router_token_says_so(tmp_path: Path, monkeypatch, caplog, token: str):
    monkeypatch.setenv("OMNILLM_ROUTER_TOKEN", token)
    with caplog.at_level("WARNING", logger="omnillm.gateway"):
        backend_main.create_app(data_dir=tmp_path / "data", service=True)
    assert any("OMNILLM_ROUTER_TOKEN" in r.getMessage() for r in caplog.records)
    caplog.clear()
    with caplog.at_level("WARNING", logger="omnillm.gateway"):
        backend_main.create_app(data_dir=tmp_path / "solo", service=False)
    assert not any("OMNILLM_ROUTER_TOKEN" in r.getMessage() for r in caplog.records)
