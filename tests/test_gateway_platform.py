"""The router behind the Plataforma's gateway (service mode): the trusted branch (`X-Plataforma-*`), loopback only."""
from __future__ import annotations

import secrets
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.gateway import GatewayConfig, create_gateway_app
from backend.gateway.app import parse_platform_projects
from tests.test_gateway import ENGINE, PRIVATE, PUBLIC, Upstream, _auth, _fake_own_ips, _store

LOCAL = "http://127.0.0.1:7870"
TOKEN = secrets.token_urlsafe(32)  # what the Plataforma generates at each start (>= 32 characters)


class Hub:
    """ck-hub's registry as the router asks it (`nda_project`): records every project it is asked about."""

    def __init__(self, nda: set[str] = frozenset()) -> None:
        self.nda = set(nda)
        self.asked: list[str] = []

    async def __call__(self, project: str) -> bool:
        self.asked.append(project)
        return project in self.nda


def _app(tmp_path: Path, *, service: bool = True, token: str = TOKEN, hub: Hub | None = None, config=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    store = _store(tmp_path)
    store.upsert_backend(PUBLIC)
    store.upsert_backend(PRIVATE)
    if config is not None:
        store.set_config(config)
    upstream = Upstream()
    app = create_gateway_app(
        store, lambda: ENGINE, transport=httpx.MockTransport(upstream), nda_project=hub, confidential_project=hub,
        service=service, router_token=token,
    )
    return TestClient(app, base_url=LOCAL), upstream, store


def _platform(account: str = "ana", nda: str = "0", projects: str = "", token: str = TOKEN) -> dict[str, str]:
    return {
        "X-Plataforma-Token": token, "X-Plataforma-Cuenta": account, "X-Plataforma-NDA": nda,
        "X-Plataforma-Proyectos": projects,
    }


def test_the_gateway_vouches_for_an_account(tmp_path: Path) -> None:
    client, upstream, _ = _app(tmp_path)
    who = client.get("/v1/omnillm/client", headers=_platform("ana", "1", "web, ck/opencode,web"))
    assert who.status_code == 200
    assert who.json() == {
        "object": "omnillm.client", "id": "ana", "nda": True, "context_projects": ["web", "ck/opencode"],
    }
    r = client.post("/v1/chat/completions", json={"model": "omnillm", "messages": []}, headers=_platform("ana"))
    assert r.status_code == 200 and r.json()["echo_model"] == "qwen4"
    # The engine gets the engine's key, never anything of the Plataforma's.
    sent = upstream.calls[-1]
    assert sent.headers["authorization"] == "Bearer engine-key"
    assert not any(h.startswith("x-plataforma") for h in sent.headers)
    # The usage ledger: client = person = the account.
    entry = client.app.state.recent[-1]
    assert (entry["client"], entry["person"]) == ("ana", "ana")


def test_an_anthropic_client_through_the_gateway(tmp_path: Path) -> None:
    client, _, _ = _app(tmp_path)
    r = client.post("/v1/messages/count_tokens", json={"messages": [{"role": "user", "content": "hola"}]},
                    headers=_platform("bot-1"))
    assert r.status_code == 200 and r.json()["input_tokens"] > 0
    bad = client.post("/v1/messages", json={"model": "omnillm"}, headers=_platform("bot-1", token="x" * 40))
    assert bad.status_code == 401 and bad.json()["type"] == "error"
    assert bad.json()["error"]["type"] == "authentication_error"


@pytest.mark.parametrize(
    "headers",
    [
        _platform(token="otro-token-de-al-menos-32-caracteres-xx"),
        _platform(token=""),
        {k: v for k, v in _platform().items() if k != "X-Plataforma-Token"},
        {"X-Plataforma-Cuenta": "ana"},  # an account without the token
        {k: v for k, v in _platform().items() if k != "X-Plataforma-Cuenta"},
        {k: v for k, v in _platform().items() if k != "X-Plataforma-NDA"},
        _platform(account=""),
        _platform(account="Ana"),  # only valid once normalised: never normalised
        _platform(account="ana.b"),
        _platform(account=" ana"),
        _platform(account="microharness"),
        _platform(account="asesor"),
        _platform(account="x" * 41),
        _platform(nda="2"),
        _platform(nda="true"),
        _platform(nda=""),
        _platform(projects="web,no valido"),
        _platform(projects="../etc"),
        _platform(projects="-x"),
    ],
)
def test_invalid_platform_headers_are_refused(tmp_path: Path, headers: dict[str, str]) -> None:
    client, upstream, _ = _app(tmp_path)
    for path in ("/v1/models", "/v1/omnillm/client"):
        r = client.get(path, headers=headers)
        assert r.status_code == 401 and r.json()["error"]["code"] == "platform_auth_failed", path
    assert client.post("/v1/chat/completions", json={"model": "omnillm"}, headers=headers).status_code == 401
    assert upstream.calls == []


def test_a_repeated_platform_header_is_refused(tmp_path: Path) -> None:
    client, _, _ = _app(tmp_path)
    for name in ("X-Plataforma-Cuenta", "X-Plataforma-NDA", "X-Plataforma-Token", "X-Plataforma-Proyectos"):
        headers = list(_platform().items()) + [(name, _platform()[name])]
        assert client.get("/v1/omnillm/client", headers=headers).status_code == 401, name


def test_platform_headers_are_never_combined_with_a_router_key(tmp_path: Path) -> None:
    client, _, store = _app(tmp_path)
    _, key = store.create_client("opencode")
    assert client.get("/v1/models", headers=_auth(key)).status_code == 200
    # A valid omk_ key does not rescue a bad token, nor an account header sent without one.
    assert client.get("/v1/models", headers={**_auth(key), **_platform(token="y" * 40)}).status_code == 401
    assert client.get("/v1/models", headers={**_auth(key), "X-Plataforma-Cuenta": "opencode"}).status_code == 401


def test_the_account_is_never_a_saved_client_of_the_same_id(tmp_path: Path) -> None:
    client, _, store = _app(tmp_path)
    store.create_client("ana", nda=False)
    store.update_client("ana", ck_projects=["*"])
    who = client.get("/v1/omnillm/client", headers=_platform("ana", "1", "")).json()
    assert who["nda"] is True and who["context_projects"] == []


@pytest.mark.parametrize("service, token", [(False, TOKEN), (True, ""), (True, "corto"), (True, " " * 40)])
def test_without_the_trusted_branch_platform_headers_are_refused(tmp_path: Path, service: bool, token: str) -> None:
    client, _, store = _app(tmp_path, service=service, token=token)
    r = client.get("/v1/omnillm/client", headers=_platform(token=token))
    assert r.status_code == 401
    # Router keys keep working, in service mode too (MicroHarness, Asesor, older keys of this machine).
    _, key = store.create_client("microharness")
    assert client.get("/v1/omnillm/client", headers=_auth(key)).json()["id"] == "microharness"


def test_no_key_and_an_empty_internal_token_is_401(tmp_path: Path) -> None:
    client, _, _ = _app(tmp_path, token="")
    assert client.get("/v1/models", headers={"X-Internal-Token": ""}).status_code == 401
    assert client.get("/v1/models", headers={"X-Plataforma-Token": "", "X-Plataforma-Cuenta": "ana"}).status_code == 401


def test_an_nda_account_only_reaches_private_backends(tmp_path: Path) -> None:
    client, upstream, _ = _app(tmp_path)
    r = client.post("/v1/chat/completions", json={"model": "openrouter/gpt-x"}, headers=_platform("ana", "1"))
    assert r.status_code == 403 and r.json()["error"]["code"] == "confidential_violation"
    assert upstream.calls == []
    ids = {m["id"] for m in client.get("/v1/models", headers=_platform("ana", "1")).json()["data"]}
    assert ids and not any(i.startswith("openrouter/") for i in ids)
    ok = client.post("/v1/chat/completions", json={"model": "openrouter/gpt-x"}, headers=_platform("ana", "0"))
    assert ok.status_code == 200


@pytest.mark.parametrize("project", ["secreto", "no-existe", "abierto"])
def test_a_project_the_account_is_not_allowed_is_confidential_without_asking_the_hub(tmp_path: Path, project: str):
    """Same answer for any name it may not use: nothing tells which projects exist or which are NDA."""
    hub = Hub(nda={"secreto"})
    client, upstream, _ = _app(tmp_path, hub=hub)
    headers = {**_platform("ana", "0", "otro"), "X-OmniLLm-Project": project}
    r = client.post("/v1/chat/completions", json={"model": "openrouter/gpt-x"}, headers=headers)
    assert r.status_code == 403 and r.json()["error"]["code"] == "confidential_violation"
    ids = {m["id"] for m in client.get("/v1/models", headers=headers).json()["data"]}
    assert not any(i.startswith("openrouter/") for i in ids)
    assert hub.asked == [] and upstream.calls == []
    # Private backends still answer it.
    assert client.post("/v1/chat/completions", json={"model": "empresa/llama-70b"}, headers=headers).status_code == 200


def test_an_allowed_project_is_checked_in_the_hub(tmp_path: Path) -> None:
    hub = Hub(nda={"secreto"})
    client, _, _ = _app(tmp_path, hub=hub)
    open_ = {**_platform("ana", "0", "abierto,secreto"), "X-OmniLLm-Project": "abierto"}
    assert client.post("/v1/chat/completions", json={"model": "openrouter/gpt-x"}, headers=open_).status_code == 200
    nda = {**_platform("ana", "0", "abierto,secreto"), "X-OmniLLm-Project": "secreto"}
    assert client.post("/v1/chat/completions", json={"model": "openrouter/gpt-x"}, headers=nda).status_code == 403
    every = {**_platform("bea", "0", "*"), "X-OmniLLm-Project": "abierto"}
    assert client.post("/v1/chat/completions", json={"model": "openrouter/gpt-x"}, headers=every).status_code == 200
    assert "abierto" in hub.asked and "secreto" in hub.asked


def test_in_service_mode_the_router_only_answers_loopback_hosts(tmp_path: Path, monkeypatch) -> None:
    _fake_own_ips(monkeypatch, "192.168.50.130")
    lan = GatewayConfig(enabled=True, host="0.0.0.0", port=7870, allowed_hosts=["mi-pc"])
    client, _, store = _app(tmp_path, config=lan)
    _, key = store.create_client("cli")

    def code(host: str) -> int:
        return client.get("/v1/models", headers={**_auth(key), "Host": host}).status_code

    assert code("127.0.0.1:7870") == 200 and code("localhost:7870") == 200
    for host in ("192.168.50.130:7870", "mi-pc:7870", "evil.example"):
        assert code(host) == 403, host
    # Standalone OmniLLm keeps its LAN router.
    standalone, _, store2 = _app(tmp_path / "solo", service=False, config=lan)
    _, key2 = store2.create_client("cli")
    assert standalone.get("/v1/models", headers={**_auth(key2), "Host": "192.168.50.130:7870"}).status_code == 200


def test_parse_platform_projects() -> None:
    assert parse_platform_projects("") == []
    assert parse_platform_projects("*") == ["*"]
    assert parse_platform_projects(" a , b,,a ") == ["a", "b"]
    assert parse_platform_projects("ck/opencode,vc-platform:1.2") == ["ck/opencode", "vc-platform:1.2"]
    for bad in ("a b", "-a", "a,/b", "x" * 81, "a\nb"):
        assert parse_platform_projects(bad) is None, bad
