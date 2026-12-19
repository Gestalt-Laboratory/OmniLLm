"""The router serving agents on other company machines: private addresses only, its host names, NDA keys."""
from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.gateway import GatewayConfig, create_gateway_app
from backend.gateway.management import listen_host_error
from tests.test_gateway import ENGINE, _auth, _store


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "0.0.0.0", "::", "192.168.1.10", "10.0.0.5", "fd00::5"])
def test_the_router_listens_on_this_machine_or_a_private_network(host: str) -> None:
    assert listen_host_error(host) == ""


@pytest.mark.parametrize("host", ["8.8.8.8", "2001:4860:4860::8888", "servidor.lan", "example.com"])
def test_never_on_a_public_address_or_a_name(host: str) -> None:
    assert listen_host_error(host)


def test_allowed_hosts_are_bare_names() -> None:
    cfg = GatewayConfig(host="0.0.0.0", allowed_hosts=[" Servidor.LAN. ", "192.168.1.10", "servidor.lan", ""])
    assert cfg.allowed_hosts == ["servidor.lan", "192.168.1.10"]
    assert cfg.listens_beyond_loopback and not GatewayConfig().listens_beyond_loopback
    with pytest.raises(ValueError):
        GatewayConfig(allowed_hosts=["http://servidor:7870"])


def _app(tmp_path: Path, config: GatewayConfig):
    store = _store(tmp_path)
    store.set_config(config)
    _, normal = store.create_client("portatil")
    _, nda = store.create_client("portatil-nda", nda=True)
    app = create_gateway_app(store, lambda: ENGINE, transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
    return app, normal, nda


def test_other_machines_call_it_by_its_allowed_names(tmp_path: Path) -> None:
    app, normal, _ = _app(tmp_path, GatewayConfig(enabled=True, host="0.0.0.0", allowed_hosts=["192.168.1.10"]))
    by_ip = TestClient(app, base_url="http://192.168.1.10:7870")
    assert by_ip.get("/v1/models", headers=_auth(normal)).status_code == 200
    rebound = TestClient(app, base_url="http://atacante.example:7870")
    assert rebound.get("/v1/models", headers=_auth(normal)).json()["error"]["code"] == "host_refused"
    # Its key is still required.
    assert by_ip.get("/v1/models").status_code == 401


def test_a_key_says_whether_it_is_an_nda_client(tmp_path: Path) -> None:
    app, normal, nda = _app(tmp_path, GatewayConfig())
    c = TestClient(app, base_url="http://127.0.0.1:7870")
    assert c.get("/v1/omnillm/client", headers=_auth(nda)).json() == {"object": "omnillm.client", "id": "portatil-nda", "nda": True,
                                                                    "context_projects": []}
    assert c.get("/v1/omnillm/client", headers=_auth(normal)).json()["nda"] is False
    assert c.get("/v1/omnillm/client").status_code == 401
    assert c.get("/v1/omnillm/client", headers=_auth("omk_falsa")).status_code == 401
