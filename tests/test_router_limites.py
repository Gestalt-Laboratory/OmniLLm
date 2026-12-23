"""What one account or one request may take from the router: regressions of the review of the December 2026 audit."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from backend.ck_router import create_ck_router
from backend.gateway import GatewayBackend, GatewayConfig, GatewayStore, create_gateway_app
from micro_harness.secrets import SecretStore

ANSWER = {"id": "c", "object": "chat.completion",
          "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
          "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


def _router(tmp_path: Path, handler=lambda r: httpx.Response(200, json=ANSWER)) -> tuple[GatewayStore, FastAPI, dict[str, str]]:
    store = GatewayStore(tmp_path, SecretStore("omnillm-test", tmp_path / ".secrets.json", use_os_keyring=False))
    store.upsert_backend(GatewayBackend(id="oa", base_url="http://10.0.0.5:8000/v1", privacy="privado", models=["m"]))
    _, key = store.create_client("ana", "ana", False, "")
    app = create_gateway_app(store, lambda: None, transport=httpx.MockTransport(handler))
    return store, app, {"Authorization": f"Bearer {key}"}


def _limit(store: GatewayStore, places: int, wait_s: float) -> None:
    store.set_config(GatewayConfig.model_validate({"limits": {"per_account": places, "wait_s": wait_s}}))


def _client(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1", timeout=30)


def test_without_waiting_only_the_requests_past_the_limit_get_a_429(tmp_path: Path) -> None:
    async def backend(_: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.1)
        return httpx.Response(200, json=ANSWER)

    async def scenario() -> None:
        store, app, auth = _router(tmp_path, backend)
        _limit(store, 2, 0)
        async with _client(app) as http:
            ask = lambda: http.post("/v1/chat/completions", json={"model": "oa/m", "messages": []}, headers=auth)  # noqa: E731
            assert (await ask()).status_code == 200
            answers = await asyncio.gather(*(ask() for _ in range(5)))
            assert sorted(a.status_code for a in answers) == [200, 200, 429, 429, 429]
            assert (await ask()).status_code == 200  # the places came back

    asyncio.run(scenario())


@pytest.mark.parametrize("wait_s,expected", [(20, [200] * 4), (0, [200] + [429] * 3)])
def test_counting_tokens_also_takes_a_place(tmp_path: Path, wait_s: float, expected: list[int]) -> None:
    now = most = 0

    async def body():
        nonlocal now, most
        now += 1
        most = max(most, now)
        yield b'{"messages": '
        await asyncio.sleep(0.1)
        now -= 1
        yield b"[]}"

    async def scenario() -> None:
        store, app, auth = _router(tmp_path)
        _limit(store, 1, wait_s)
        async with _client(app) as http:
            ask = lambda: http.post("/v1/messages/count_tokens", content=body(), headers=auth)  # noqa: E731
            answers = await asyncio.gather(*(ask() for _ in range(4)))
            assert sorted(a.status_code for a in answers) == expected and most == 1  # never two bodies at a time
            assert all(a.json()["type"] == "error" for a in answers if a.status_code == 429)  # as Anthropic writes it
            assert (await ask()).status_code == 200  # the place came back

    asyncio.run(scenario())


@pytest.mark.parametrize("path,most", [("/v1/messages/count_tokens", 34), ("/ck/hub/projects", 3)])  # 32 MB and 1 MB
def test_a_body_over_the_limit_is_not_read_whole(tmp_path: Path, path: str, most: int) -> None:
    _, app, auth = _router(tmp_path)
    if path.startswith("/ck"):  # the management API's way to ck-hub
        app = FastAPI()
        app.include_router(create_ck_router(SimpleNamespace(hub_base_url=lambda: "http://127.0.0.1:1")), prefix="/ck")
    read, sent = 0, []

    async def receive() -> dict:
        nonlocal read
        read += 1
        return {"type": "http.request", "body": b"x" * 2**20, "more_body": read < 100}

    async def send(message: dict) -> None:
        sent.append(message)

    headers = [(k.lower().encode(), v.encode()) for k, v in {**auth, "host": "127.0.0.1", "content-type": "application/json"}.items()]
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
             "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "", "headers": headers,
             "client": ("127.0.0.1", 5), "server": ("127.0.0.1", 7870)}
    asyncio.run(app(scope, receive, send))
    assert sent[0]["status"] == 413 and read <= most
