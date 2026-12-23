"""What goes to this machine or to a private backend never goes through a proxy.

httpx sends every request, loopback included, through the environment's proxy (the system's on Windows and macOS), and
reads no address range in ``NO_PROXY``: a confidential chat with the local engine reached the company's proxy in clear.
"""
from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.gateway import ActiveEngine, GatewayBackend, GatewayStore, create_gateway_app
from backend.gateway.ck_client import ContextKernelClient
from backend.gateway.ck_projects import HubProjectFlags
from backend.gateway.models import GatewayRoute
from backend.services.client_connectors import resolve_served_model_id
from micro_harness.secrets import SecretStore

SECRET = "SECRETO-NDA de la oferta"


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, handler: type[BaseHTTPRequestHandler]) -> None:
        super().__init__(("127.0.0.1", 0), handler)
        self.seen: list[str] = []
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args: object) -> None: ...

    def _reply(self, status: int, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self) -> str:
        return self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()


class _Proxy(_Handler):
    def _any(self) -> None:
        self.server.seen.append(f"{self.command} {self.path} {self._body()}")  # type: ignore[attr-defined]
        self._reply(502, {"error": "proxy"})

    do_GET = do_POST = do_CONNECT = _any


class _Machine(_Handler):
    """The engine, ck-hub and the context engine of this machine."""

    def do_GET(self) -> None:
        if self.path.endswith("/api/projects"):
            self._reply(200, {"items": [{"project_id": "contrato-x", "confidential": True}]})
        else:
            self._reply(200, {"object": "list", "data": [{"id": "served"}]})

    def do_POST(self) -> None:
        body = json.loads(self._body())
        self.server.seen.append(self.path)  # type: ignore[attr-defined]
        if self.path.endswith("/mcp"):
            text = {"type": "text", "text": "{\"items\": []}"}
            self._reply(200, {"jsonrpc": "2.0", "id": body.get("id"), "result": {"content": [text]}})
        else:
            message = {"role": "assistant", "content": "ok"}
            self._reply(200, {"choices": [{"message": message, "finish_reason": "stop"}]})


@pytest.fixture
def machine() -> Iterator[_Server]:
    server = _Server(_Machine)
    yield server
    server.shutdown()


@pytest.fixture
def proxy(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Server]:
    server = _Server(_Proxy)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(name, server.url)
        monkeypatch.setenv(name.lower(), server.url)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "localhost,127.0.0.0/8,::1")  # GNOME's default list
    yield server
    server.shutdown()


def test_the_proxy_of_this_test_is_the_one_httpx_would_use(proxy: _Server, machine: _Server) -> None:
    assert httpx.get(f"{machine.url}/v1/models").status_code == 502
    assert proxy.seen


def test_confidential_requests_go_straight_to_their_private_backend(tmp_path: Path, proxy: _Server, machine: _Server) -> None:
    store = GatewayStore(tmp_path, SecretStore("omnillm-test", tmp_path / ".secrets.json", use_os_keyring=False))
    for name in ("uno", "dos"):
        store.upsert_backend(GatewayBackend(id=name, base_url=f"{machine.url}/v1", privacy="privado", api_key="clave", models=["m"]))
    store.upsert_route(GatewayRoute(id="panel", kind="fusion", models=["uno/m", "dos/m"], synthesizer="uno/m"))
    store.upsert_route(GatewayRoute(id="orden", kind="fallback", models=["uno/m", "dos/m"]))
    _, key = store.create_client("nda", nda=True)
    engine = ActiveEngine(base_url=machine.url, model="served", engine="llamacpp")
    client = TestClient(create_gateway_app(store, lambda: engine), base_url="http://127.0.0.1:7870")
    for model in ("uno/m", "omnillm", "fusion/panel", "fallback/orden"):
        for stream in (False, True):
            body = {"model": model, "stream": stream, "messages": [{"role": "user", "content": SECRET}]}
            answer = client.post("/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"})
            assert answer.status_code == 200, (model, stream, answer.text)
    assert machine.seen and proxy.seen == []


def test_the_hub_and_the_context_engine_are_asked_directly(proxy: _Server, machine: _Server) -> None:
    flags = HubProjectFlags(lambda: machine.url, hub_token=lambda: "token")
    # Through the proxy, whoever runs it could answer that an NDA project is not one.
    assert asyncio.run(flags.forces_private("contrato-x")) is True
    assert asyncio.run(ContextKernelClient(f"{machine.url}/mcp", "token").call_tool("get_context", {"query": SECRET})) == {"items": []}
    assert resolve_served_model_id(machine.url, api_key="clave") == "served"
    assert proxy.seen == []
