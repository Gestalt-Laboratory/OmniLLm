"""Model router (gateway): routing rules, NDA isolation, keys and the proxy."""
from __future__ import annotations

import asyncio
import json
import socket
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.gateway import ActiveEngine, GatewayBackend, GatewayConfig, GatewayServer, GatewayStore, create_gateway_app
from backend.gateway.models import RouteError
from backend.gateway.routing import is_confidential, list_models, resolve_route
from backend.main import create_app
from micro_harness.secrets import SecretStore

ENGINE = ActiveEngine(base_url="http://127.0.0.1:8080", model="qwen4", api_key="engine-key", engine="strata")
PUBLIC = GatewayBackend(id="openrouter", base_url="https://openrouter.ai/api/v1", privacy="publico", api_key="pub-key", models=["gpt-x", "shared"])
PRIVATE = GatewayBackend(id="empresa", base_url="http://10.0.0.5:8000", privacy="privado", api_key="priv-key", models=["shared", "llama-70b"])


# ── routing rules ────────────────────────────────────────────────────────
@pytest.mark.parametrize("alias", ["", "omnillm", "default", "activo", "OmniLLm"])
def test_aliases_go_to_the_local_engine(alias: str) -> None:
    t = resolve_route(alias, confidential=False, backends=[PUBLIC], engine=ENGINE)
    assert (t.backend_id, t.upstream_model, t.privacy, t.api_key) == ("local", "qwen4", "privado", "engine-key")


def test_alias_without_engine_is_503() -> None:
    with pytest.raises(RouteError) as e:
        resolve_route("omnillm", confidential=False, backends=[PUBLIC], engine=None)
    assert e.value.status == 503


def test_prefixed_model_goes_to_that_backend_unchanged() -> None:
    t = resolve_route("openrouter/anthropic/claude-x", confidential=False, backends=[PUBLIC], engine=ENGINE)
    assert (t.backend_id, t.upstream_model, t.base_url) == ("openrouter", "anthropic/claude-x", "https://openrouter.ai/api/v1")


def test_plain_model_prefers_private_backends() -> None:
    t = resolve_route("shared", confidential=False, backends=[PUBLIC, PRIVATE], engine=ENGINE)
    assert t.backend_id == "empresa"


def test_plain_model_matching_the_engine_goes_local() -> None:
    t = resolve_route("qwen4", confidential=True, backends=[PUBLIC], engine=ENGINE)
    assert t.backend_id == "local"


def test_confidential_request_never_reaches_a_public_backend() -> None:
    for model in ("gpt-x", "openrouter/gpt-x"):
        with pytest.raises(RouteError) as e:
            resolve_route(model, confidential=True, backends=[PUBLIC, PRIVATE], engine=ENGINE)
        assert e.value.status == 403 and e.value.message.startswith("[confidencial]")


def test_confidential_plain_model_skips_public_copies() -> None:
    t = resolve_route("shared", confidential=True, backends=[PUBLIC, PRIVATE], engine=ENGINE)
    assert t.backend_id == "empresa"


def test_unknown_and_disabled_backends_are_404() -> None:
    disabled = PRIVATE.model_copy(update={"enabled": False})
    with pytest.raises(RouteError) as e:
        resolve_route("llama-70b", confidential=False, backends=[disabled], engine=ENGINE)
    assert e.value.status == 404


def test_header_can_only_tighten() -> None:
    assert is_confidential(True, None) and is_confidential(True, "0")
    assert is_confidential(False, "1") and is_confidential(False, "sí")
    assert not is_confidential(False, None) and not is_confidential(False, "no")


def test_list_models_hides_public_backends_from_confidential_clients() -> None:
    ids = {m.id for m in list_models(confidential=True, backends=[PUBLIC, PRIVATE], engine=ENGINE)}
    assert ids == {"omnillm", "local/qwen4", "empresa/shared", "empresa/llama-70b"}
    ids_all = {m.id for m in list_models(confidential=False, backends=[PUBLIC, PRIVATE], engine=ENGINE)}
    assert "openrouter/gpt-x" in ids_all


def test_backend_id_validation() -> None:
    for bad in ("local", "Bad Id", "-x", ""):
        with pytest.raises(ValueError):
            GatewayBackend(id=bad, base_url="http://x")
    with pytest.raises(ValueError):
        GatewayBackend(id="ok", base_url="ftp://x")


# ── store ────────────────────────────────────────────────────────────────
def _store(tmp_path: Path) -> GatewayStore:
    return GatewayStore(tmp_path, SecretStore("omnillm-test", tmp_path / ".secrets.json", use_os_keyring=False))


def test_backend_keys_stay_out_of_gateway_json(tmp_path: Path) -> None:
    s = _store(tmp_path)
    s.upsert_backend(PUBLIC)
    assert "pub-key" not in (tmp_path / "gateway.json").read_text()
    assert s.list_backends(mask=True)[0].api_key != "pub-key"
    # A masked key sent back by the UI keeps the stored one.
    s.upsert_backend(PUBLIC.model_copy(update={"api_key": s.list_backends(mask=True)[0].api_key}))
    assert _store(tmp_path).get_backend("openrouter").api_key == "pub-key"


def test_client_keys_are_only_stored_hashed(tmp_path: Path) -> None:
    s = _store(tmp_path)
    client, key = s.create_client("opencode", nda=True)
    assert key.startswith("omk_") and key not in (tmp_path / "gateway.json").read_text()
    assert s.authenticate(key).id == "opencode"
    assert s.authenticate(key + "x") is None and s.authenticate("") is None
    with pytest.raises(ValueError):
        s.create_client("opencode")


# ── proxy app ────────────────────────────────────────────────────────────
class Upstream:
    def __init__(self) -> None:
        self.calls: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        body = json.loads(request.content)
        if request.url.host == "down.invalid":
            raise httpx.ConnectError("down", request=request)
        if body.get("stream"):
            sse = b'data: {"choices":[{"delta":{"content":"ho"}}]}\n\ndata: {"choices":[{"delta":{"content":"la"}}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"echo_model": body["model"], "object": "chat.completion"})


@pytest.fixture()
def gw(tmp_path: Path):
    store = _store(tmp_path)
    store.upsert_backend(PUBLIC)
    store.upsert_backend(PRIVATE)
    store.upsert_backend(GatewayBackend(id="caido", base_url="http://down.invalid", privacy="privado", models=["m"]))
    _, normal = store.create_client("opencode")
    _, nda = store.create_client("nda-agent", nda=True)
    upstream = Upstream()
    app = create_gateway_app(store, lambda: ENGINE, transport=httpx.MockTransport(upstream))
    client = TestClient(app, base_url="http://127.0.0.1:7870")
    return client, upstream, {"normal": normal, "nda": nda}


def _auth(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def test_requests_need_a_client_key(gw) -> None:
    client, upstream, _ = gw
    assert client.get("/v1/models").status_code == 401
    r = client.post("/v1/chat/completions", json={"model": "omnillm"}, headers=_auth("omk_wrong"))
    assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key"
    assert upstream.calls == []


def test_chat_is_proxied_with_the_backend_key_and_model(gw) -> None:
    client, upstream, keys = gw
    r = client.post("/v1/chat/completions", json={"model": "omnillm", "messages": []}, headers=_auth(keys["normal"]))
    assert r.status_code == 200 and r.json()["echo_model"] == "qwen4"
    assert r.headers["x-omnillm-backend"] == "local" and r.headers["x-omnillm-privacy"] == "privado"
    sent = upstream.calls[-1]
    assert str(sent.url) == "http://127.0.0.1:8080/v1/chat/completions"
    assert sent.headers["authorization"] == "Bearer engine-key"  # never the client's own key


def test_streaming_is_passed_through(gw) -> None:
    client, _, keys = gw
    r = client.post("/v1/chat/completions", json={"model": "empresa/llama-70b", "stream": True}, headers=_auth(keys["normal"]))
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert b'"content":"ho"' in r.content and r.content.endswith(b"data: [DONE]\n\n")


def test_nda_client_cannot_reach_public_backends(gw) -> None:
    client, upstream, keys = gw
    r = client.post("/v1/chat/completions", json={"model": "openrouter/gpt-x"}, headers=_auth(keys["nda"]))
    assert r.status_code == 403 and r.json()["error"]["code"] == "confidential_violation"
    assert upstream.calls == []
    ids = {m["id"] for m in client.get("/v1/models", headers=_auth(keys["nda"])).json()["data"]}
    assert not any(i.startswith("openrouter/") for i in ids)


def test_confidential_header_tightens_a_normal_client(gw) -> None:
    client, upstream, keys = gw
    headers = {**_auth(keys["normal"]), "X-OmniLLm-Confidencial": "1"}
    r = client.post("/v1/embeddings", json={"model": "gpt-x", "input": "x"}, headers=headers)
    assert r.status_code == 403 and upstream.calls == []


def test_browsers_and_foreign_hosts_are_refused(gw) -> None:
    client, _, keys = gw
    r = client.get("/v1/models", headers={**_auth(keys["normal"]), "Origin": "https://evil.example"})
    assert r.status_code == 403
    r = client.get("/v1/models", headers={**_auth(keys["normal"]), "Host": "evil.example"})
    assert r.status_code == 403


def _fake_own_ips(monkeypatch, *ips: str) -> None:
    from backend.gateway import self_hosts

    own = tuple(self_hosts.OwnAddress(ip, 6 if ":" in ip else 4, False) for ip in ips)
    monkeypatch.setattr(self_hosts, "_collect", lambda: own)
    monkeypatch.setattr(self_hosts, "_cache", (0.0, ()))


def test_a_loopback_router_does_not_accept_this_machines_ip(gw, monkeypatch) -> None:
    _fake_own_ips(monkeypatch, "192.168.50.130")
    client, _, keys = gw  # listens on 127.0.0.1
    r = client.get("/v1/models", headers={**_auth(keys["normal"]), "Host": "192.168.50.130"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "host_refused"


def test_a_lan_router_accepts_its_ip_but_not_client_ips_or_spoofable_names(tmp_path, monkeypatch) -> None:
    """A LAN client calls the router by this machine's IP: no need to list it in ``allowed_hosts``."""
    _fake_own_ips(monkeypatch, "192.168.50.130")
    store = _store(tmp_path)
    store.set_config(GatewayConfig(enabled=True, host="0.0.0.0", port=7870, allowed_hosts=["mi-pc"]))
    _, key = store.create_client("lan")
    client = TestClient(create_gateway_app(store, lambda: ENGINE, transport=httpx.MockTransport(Upstream())))

    def code(host: str) -> int:
        return client.get("/v1/models", headers={**_auth(key), "Host": host}).status_code

    assert code("192.168.50.130:7870") == 200
    assert code("MI-PC:7870") == 200
    # allowed_hosts is not a client allowlist, and names that can be spoofed on the LAN are not added on their own.
    for host in ("192.168.50.219", "mi-pc.local", "evil.example"):
        assert code(host) == 403, host


def test_own_ips_skip_loopback_link_local_and_put_virtual_interfaces_last(monkeypatch) -> None:
    from types import SimpleNamespace

    from backend.gateway import self_hosts

    addrs = {
        "docker0": [SimpleNamespace(family=socket.AF_INET, address="172.17.0.1")],
        "lo": [SimpleNamespace(family=socket.AF_INET, address="127.0.0.1")],
        "tun0": [SimpleNamespace(family=socket.AF_INET, address="10.10.0.30")],
        "eno1": [
            SimpleNamespace(family=socket.AF_INET, address="192.168.50.130"),
            SimpleNamespace(family=socket.AF_INET6, address="fe80::1%eno1"),
            SimpleNamespace(family=socket.AF_INET6, address="fd00::5"),
            SimpleNamespace(family=getattr(socket, "AF_PACKET", -1), address="aa:bb"),
        ],
    }
    monkeypatch.setattr(self_hosts.psutil, "net_if_addrs", lambda: addrs)
    monkeypatch.setattr(self_hosts, "_cache", (0.0, ()))
    assert self_hosts.own_ips("0.0.0.0") == ["192.168.50.130", "172.17.0.1", "10.10.0.30"]
    assert self_hosts.own_ips("::") == ["192.168.50.130", "fd00::5", "172.17.0.1", "10.10.0.30"]
    assert self_hosts.own_ips("192.168.50.130") == ["192.168.50.130"]
    assert self_hosts.own_ips("::1") == []


def test_unreachable_backend_is_502_and_bad_json_400(gw) -> None:
    client, _, keys = gw
    r = client.post("/v1/chat/completions", json={"model": "caido/m"}, headers=_auth(keys["normal"]))
    assert r.status_code == 502 and r.json()["error"]["code"] == "upstream_unreachable"
    r = client.post("/v1/chat/completions", content=b"{nope", headers=_auth(keys["normal"]))
    assert r.status_code == 400


def test_recent_log_keeps_metadata_only(gw) -> None:
    client, _, keys = gw
    client.post("/v1/chat/completions", json={"model": "omnillm", "messages": [{"role": "user", "content": "SECRETO"}]}, headers=_auth(keys["normal"]))
    entry = client.app.state.recent[-1]
    assert entry["backend"] == "local" and entry["client"] == "opencode"
    assert "SECRETO" not in json.dumps(list(client.app.state.recent))


# ── management API and real server ───────────────────────────────────────
def test_management_api(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path)
    with TestClient(app, base_url="http://127.0.0.1:7860") as c:
        created = c.post("/api/gateway/clients", json={"id": "opencode", "nda": True}).json()
        assert created["key"].startswith("omk_") and "key_hash" not in created
        listed = c.get("/api/gateway/clients").json()
        assert "key" not in listed[0] and "key_hash" not in listed[0]
        saved = c.put("/api/gateway/backends/openrouter", json=PUBLIC.model_dump()).json()
        assert saved["api_key"] != "pub-key"
        # Never a public address; every interface or a private IP of this machine, for agents on other machines.
        assert c.put("/api/gateway/config", json={"enabled": False, "host": "8.8.8.8", "port": 7870}).status_code == 400
        assert c.put("/api/gateway/config", json={"enabled": False, "host": "servidor.lan", "port": 7870}).status_code == 400
        assert c.put("/api/gateway/config", json={"enabled": False, "host": "0.0.0.0", "port": 7870}).status_code == 200
        assert c.put("/api/gateway/config", json={"enabled": False, "host": "127.0.0.1", "port": 7870}).status_code == 200
        status = c.get("/api/gateway/status").json()
        assert status["running"] is False and status["backends"] == 1 and status["clients"] == 1


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_server_listens_and_stops(tmp_path: Path) -> None:
    async def scenario() -> None:
        store = _store(tmp_path)
        _, key = store.create_client("cli")
        server = GatewayServer(create_gateway_app(store, lambda: None))
        port = _free_port()
        await server.start(GatewayConfig(enabled=True, host="127.0.0.1", port=port))
        assert server.running and server.error == ""
        async with httpx.AsyncClient() as http:
            r = await http.get(f"http://127.0.0.1:{port}/v1/models", headers=_auth(key))
            assert r.status_code == 200 and r.json()["data"] == []
        await server.stop()
        assert not server.running

    asyncio.run(scenario())


# ── telemetry of the local engine ────────────────────────────────────────
class Recorder:
    def __init__(self) -> None:
        self.progress: list[dict] = []
        self.complete: list[dict] = []

    def on_progress(self, **kw) -> None:
        self.progress.append(kw)

    def on_complete(self, **kw) -> None:
        self.complete.append(kw)


def _telemetry_app(tmp_path: Path):
    store = _store(tmp_path)
    store.upsert_backend(PRIVATE)
    _, key = store.create_client("cli")
    rec = Recorder()

    def upstream(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body.get("stream"):
            sse = (
                b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
                b'data: {"choices":[{"delta":{"content":"b"}}]}\n\n'
                b'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":2}}\n\ndata: [DONE]\n\n'
            )
            return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 3}})

    app = create_gateway_app(
        store,
        lambda: ENGINE,
        transport=httpx.MockTransport(upstream),
        on_local_progress=rec.on_progress,
        on_local_complete=rec.on_complete,
    )
    return TestClient(app, base_url="http://127.0.0.1:7870"), rec, key


def test_local_engine_requests_feed_telemetry(tmp_path: Path) -> None:
    client, rec, key = _telemetry_app(tmp_path)
    client.post("/v1/chat/completions", json={"model": "omnillm", "stream": True}, headers=_auth(key))
    assert len(rec.progress) == 2
    assert rec.complete[-1]["prompt_tokens"] == 7 and rec.complete[-1]["output_tokens"] == 2
    client.post("/v1/chat/completions", json={"model": "omnillm"}, headers=_auth(key))
    assert rec.complete[-1]["prompt_tokens"] == 5 and rec.complete[-1]["output_tokens"] == 3


def test_other_backends_do_not_touch_local_telemetry(tmp_path: Path) -> None:
    client, rec, key = _telemetry_app(tmp_path)
    client.post("/v1/chat/completions", json={"model": "empresa/llama-70b", "stream": True}, headers=_auth(key))
    assert rec.progress == [] and rec.complete == []


# ── connectors through the router ────────────────────────────────────────
def test_rotate_client_keeps_nda_and_invalidates_old_key(tmp_path: Path) -> None:
    s = _store(tmp_path)
    _, old = s.create_client("opencode", nda=True)
    client, new = s.rotate_client("opencode")
    assert client.nda and new != old
    assert s.authenticate(old) is None and s.authenticate(new).id == "opencode"


def test_connectors_point_at_the_router_when_it_runs(tmp_path: Path, monkeypatch) -> None:
    from backend.models import LaunchConfig, ServerState

    oc_path = tmp_path / "opencode.jsonc"
    dsh_path = tmp_path / "cordis.patch.yml"
    app = create_app(data_dir=tmp_path / "data")
    app.state.client_paths = {"opencode": oc_path, "deepseek-harness": dsh_path}
    running = ServerState(
        status="running",
        engine="llamacpp",
        model_name="Demo",
        api_url="http://127.0.0.1:8088",
        config=LaunchConfig(engine="llamacpp", model_path=str(tmp_path / "d.gguf"), model_name="Demo", api_key="engine-secret", port=8088),
    )
    with TestClient(app, base_url="http://127.0.0.1:7860") as c:
        monkeypatch.setattr(app.state.proc_mgr, "get_state", lambda: running)
        monkeypatch.setattr("backend.main.resolve_served_model_id", lambda url, fb, key="": "Demo")

        # Router stopped: asking for it explicitly is a conflict, the default still uses the engine.
        assert c.post("/api/clients/configure/opencode?via=router").status_code == 409
        assert c.post("/api/clients/configure/opencode").json()["via"] == "motor"

        app.state.gateway_server.listening = GatewayConfig(enabled=True, host="127.0.0.1", port=7870)
        r = c.post("/api/clients/configure/opencode").json()
        assert r["via"] == "router" and r["model_id"] == "omnillm" and r["base_url"] == "http://127.0.0.1:7870/v1"
        cfg = oc_path.read_text()
        assert "engine-secret" not in cfg and "omk_" in cfg
        key = json.loads(cfg)["providers"]["omnillm"]["settings"]["apiKey"]
        assert app.state.gateway_store.authenticate(key).id == "opencode"
        assert key not in r["preview"]

        r = c.post("/api/clients/configure/deepseek-harness").json()
        assert r["via"] == "router" and "http://127.0.0.1:7870/v1" in dsh_path.read_text()
        app.state.gateway_server.listening = None


# ── OpenAI Chat Completions compatibility healing ───────────────────────
def _openai_compat_app(tmp_path: Path, handler) -> tuple[TestClient, str]:
    s = _store(tmp_path)
    s.upsert_backend(
        GatewayBackend(
            id="openai",
            name="OpenAI",
            base_url="https://api.openai.com/v1",
            api_format="openai",
            privacy="publico",
            api_key="sk-test",
            models=["gpt-5.4"],
        )
    )
    _, key = s.create_client("dev")
    app = create_gateway_app(s, lambda: None, transport=httpx.MockTransport(handler))
    return TestClient(app, base_url="http://127.0.0.1:7870"), key


def test_openai_tools_reasoning_effort_conflict_heals_and_caches(tmp_path: Path) -> None:
    seen: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen.append(body)
        if body.get("tools") and body.get("reasoning_effort") != "none":
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": (
                            "On this model, function tools conflict with the requested 'reasoning_effort' "
                            "in Chat Completions. To disable reasoning in Chat, set 'reasoning_effort' to 'none'. "
                            "For reasoning across tool turns, check whether /v1/responses supports your model and settings."
                        ),
                        "type": "invalid_request_error",
                    }
                },
            )
        return httpx.Response(200, json={"id": "c1", "choices": [{"message": {"role": "assistant", "content": "ok"}}]})

    client, key = _openai_compat_app(tmp_path, handler)
    payload = {
        "model": "openai/gpt-5.4",
        "messages": [{"role": "user", "content": "hola"}],
        "tools": [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}],
        "reasoning_effort": "medium",
    }
    r1 = client.post("/v1/chat/completions", json=payload, headers=_auth(key))
    assert r1.status_code == 200
    assert len(seen) == 2
    assert seen[0]["reasoning_effort"] == "medium"
    assert seen[1]["reasoning_effort"] == "none"

    # Second call remembers the quirk and sends reasoning_effort="none" on the first attempt.
    seen.clear()
    r2 = client.post("/v1/chat/completions", json=payload, headers=_auth(key))
    assert r2.status_code == 200
    assert len(seen) == 1
    assert seen[0]["reasoning_effort"] == "none"


def test_openai_compat_chains_max_completion_tokens_and_temperature(tmp_path: Path) -> None:
    seen: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen.append(body)
        if "max_tokens" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead."}},
            )
        if "temperature" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "Unsupported value: 'temperature' does not support 0.2 with this model. Only the default (1) value is supported."}},
            )
        return httpx.Response(200, json={"id": "c2", "choices": [{"message": {"role": "assistant", "content": "ok"}}]})

    client, key = _openai_compat_app(tmp_path, handler)
    r = client.post(
        "/v1/chat/completions",
        json={"model": "openai/gpt-5.4", "messages": [{"role": "user", "content": "hola"}], "max_tokens": 500, "temperature": 0.2},
        headers=_auth(key),
    )
    assert r.status_code == 200
    assert len(seen) == 3
    assert "max_tokens" not in seen[-1]
    assert seen[-1]["max_completion_tokens"] == 500
    assert "temperature" not in seen[-1]


def test_openai_compat_normalizes_off_to_none_and_passes_unrelated_400(tmp_path: Path) -> None:
    seen: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen.append(body)
        return httpx.Response(400, json={"error": {"message": "Invalid prompt format."}})

    client, key = _openai_compat_app(tmp_path, handler)
    r = client.post(
        "/v1/chat/completions",
        json={"model": "openai/gpt-5.4", "messages": [{"role": "user", "content": "hola"}], "reasoning_effort": "off"},
        headers=_auth(key),
    )
    assert r.status_code == 400
    assert len(seen) == 1
    assert seen[0]["reasoning_effort"] == "none"
    assert r.json()["error"]["message"] == "Invalid prompt format."


def test_anthropic_adaptive_thinking_400_heals_and_caches(tmp_path: Path) -> None:
    seen: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen.append(body)
        if isinstance(body.get("thinking"), dict) and body["thinking"].get("type") == "enabled":
            return httpx.Response(
                400,
                json={
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": (
                            '"thinking.type.enabled" is not supported for this model. '
                            'Use "thinking.type.adaptive" and "output_config.effort" to control thinking behavior.'
                        ),
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-4-6",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 5, "output_tokens": 2},
            },
        )

    s = _store(tmp_path)
    s.upsert_backend(
        GatewayBackend(
            id="anthropic",
            name="Anthropic",
            base_url="https://api.anthropic.com",
            api_format="anthropic",
            privacy="publico",
            api_key="sk-ant-test",
            models=["claude-opus-4-6"],
        )
    )
    _, key = s.create_client("dev")
    app = create_gateway_app(s, lambda: None, transport=httpx.MockTransport(handler))
    client = TestClient(app, base_url="http://127.0.0.1:7870")

    payload = {
        "model": "anthropic/claude-opus-4-6",
        "messages": [{"role": "user", "content": "hola"}],
        "reasoning_effort": "medium",
        "temperature": 0.3,
    }
    r1 = client.post("/v1/chat/completions", json=payload, headers=_auth(key))
    assert r1.status_code == 200
    assert len(seen) == 2
    assert seen[0]["thinking"]["type"] == "enabled"
    assert seen[1]["thinking"] == {"type": "adaptive"}
    assert seen[1]["output_config"]["effort"] == "medium"
    assert "temperature" not in seen[1]

    seen.clear()
    r2 = client.post("/v1/chat/completions", json=payload, headers=_auth(key))
    assert r2.status_code == 200
    assert len(seen) == 1
    assert seen[0]["thinking"] == {"type": "adaptive"}
    assert seen[0]["output_config"]["effort"] == "medium"


def test_upsert_backend_strips_api_key_whitespace(tmp_path: Path) -> None:
    s = _store(tmp_path)
    saved = s.upsert_backend(
        GatewayBackend(
            id="openrouter",
            name="OpenRouter",
            base_url="https://openrouter.ai/api/v1",
            api_format="openai",
            privacy="publico",
            api_key="  sk-or-v1-cleanme\n ",
            models=["auto"],
        )
    )
    assert saved.api_key == "sk-or-v1-cleanme"
    assert s.get_backend("openrouter").api_key == "sk-or-v1-cleanme"
