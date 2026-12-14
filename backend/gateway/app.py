"""The gateway's own ASGI app: OpenAI-compatible inference only.

It runs on its own port, apart from OmniLLm's management API, so exposing it
never exposes engine launching, MCP, the agent or settings. Every request needs
a client key (``Authorization: Bearer omk_…``); browsers are refused.
"""
from __future__ import annotations

import json
import logging
import time
from collections import deque
from typing import Any, AsyncIterator, Callable, Deque, Iterable, Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
from starlette.types import ASGIApp, Receive, Scope, Send

from backend.gateway.models import LOCAL_BACKEND_ID, ActiveEngine, GatewayClient, RouteError, RouteTarget
from backend.gateway.routing import CONFIDENTIAL_HEADER, is_confidential, list_models, resolve_route
from backend.gateway.store import GatewayStore
from micro_harness.local_only import host_name, is_loopback_host

logger = logging.getLogger("omnillm.gateway")

MAX_BODY_BYTES = 32 * 1024 * 1024
UPSTREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0)
PROXIED_PATHS = ("chat/completions", "completions", "embeddings")

ProgressFn = Callable[..., None]
CompleteFn = Callable[..., None]


def openai_error(status: int, code: str, message: str) -> JSONResponse:
    err_type = "invalid_request_error" if status < 500 else "server_error"
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": err_type, "code": code}})


class GatewayGuardMiddleware:
    """Refuse browsers and unexpected ``Host`` headers (DNS rebinding)."""

    def __init__(self, app: ASGIApp, allowed_hosts: Callable[[], Iterable[str]]) -> None:
        self.app = app
        self._allowed_hosts = allowed_hosts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        if headers.get("origin") or headers.get("sec-fetch-site", "") in ("cross-site", "same-site"):
            await openai_error(403, "browser_refused", "El router de OmniLLm no acepta peticiones desde navegadores.")(scope, receive, send)
            return
        host = host_name(headers.get("host", ""))
        allowed = {h.lower() for h in self._allowed_hosts() if h}
        if not (is_loopback_host(host) or host in allowed):
            await openai_error(403, "host_refused", "Host no permitido para el router de OmniLLm.")(scope, receive, send)
            return
        await self.app(scope, receive, send)


class UsageMeter:
    """Watches an OpenAI SSE stream (or a JSON answer) to measure TTFT, speed and usage.

    Only used for the local engine, whose GPU OmniLLm's telemetry shows.
    """

    def __init__(self, on_progress: Optional[ProgressFn], on_complete: Optional[CompleteFn]) -> None:
        self._on_progress = on_progress
        self._on_complete = on_complete
        self._t0 = time.perf_counter()
        self._first: Optional[float] = None
        self._chunks = 0
        self._prompt = 0
        self._output = 0
        self._buf = b""

    def _event(self, data: dict[str, Any]) -> None:
        usage = data.get("usage")
        if isinstance(usage, dict):
            self._prompt = int(usage.get("prompt_tokens") or self._prompt or 0)
            self._output = int(usage.get("completion_tokens") or self._output or 0)
        for choice in data.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                now = time.perf_counter()
                if self._first is None:
                    self._first = now
                self._chunks += 1
                if self._on_progress:
                    tps = (self._output or self._chunks) / max(0.05, now - self._first)
                    self._on_progress(decode_tps=tps, ttft_ms=(self._first - self._t0) * 1000.0)

    def feed(self, chunk: bytes) -> None:
        self._buf += chunk
        while b"\n" in self._buf:
            line, self._buf = self._buf.split(b"\n", 1)
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                continue
            try:
                data = json.loads(payload)
            except ValueError:
                continue
            if isinstance(data, dict):
                self._event(data)

    def json_answer(self, content: bytes) -> None:
        try:
            data = json.loads(content)
        except ValueError:
            return
        if isinstance(data, dict) and isinstance(data.get("usage"), dict):
            self._prompt = int(data["usage"].get("prompt_tokens") or 0)
            self._output = int(data["usage"].get("completion_tokens") or 0)

    def finish(self) -> None:
        if not self._on_complete:
            return
        out = self._output or self._chunks
        if out <= 0 and self._prompt <= 0:
            return
        now = time.perf_counter()
        first = self._first or self._t0
        tps = out / max(0.05, now - first) if out > 0 else 0.0
        ttft = (first - self._t0) * 1000.0 if self._first else 0.0
        self._on_complete(prompt_tokens=self._prompt, output_tokens=out, decode_tps=tps, ttft_ms=ttft)


def _bearer(request: Request) -> str:
    auth = request.headers.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("x-api-key", "").strip()


def create_gateway_app(
    store: GatewayStore,
    active_engine: Callable[[], Optional[ActiveEngine]],
    *,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    on_local_progress: Optional[ProgressFn] = None,
    on_local_complete: Optional[CompleteFn] = None,
) -> FastAPI:
    """Build the gateway app.

    ``transport`` lets tests replace the upstream network; ``on_local_*`` feed
    OmniLLm's telemetry with the requests served by the local engine.
    """
    app = FastAPI(title="OmniLLm Router", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(GatewayGuardMiddleware, allowed_hosts=lambda: [store.get_config().host])
    recent: Deque[dict[str, Any]] = deque(maxlen=200)
    app.state.recent = recent

    def authenticate(request: Request) -> GatewayClient | JSONResponse:
        client = store.authenticate(_bearer(request))
        if client is None:
            return openai_error(401, "invalid_api_key", "Clave del router no válida o ausente (Authorization: Bearer omk_…).")
        return client

    def record(client: GatewayClient, target: Optional[RouteTarget], model: str, confidential: bool, status: int, t0: float) -> None:
        # Metadata only: prompts and answers are never logged.
        entry = {
            "ts": time.time(),
            "client": client.id,
            "model": model,
            "backend": target.backend_id if target else "",
            "privacy": target.privacy if target else "",
            "confidential": confidential,
            "status": status,
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        recent.append(entry)
        logger.info("gateway %s", json.dumps(entry, ensure_ascii=False))

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models(request: Request) -> Any:
        client = authenticate(request)
        if isinstance(client, JSONResponse):
            return client
        confidential = is_confidential(client.nda, request.headers.get(CONFIDENTIAL_HEADER))
        entries = list_models(confidential=confidential, backends=store.list_backends(), engine=active_engine())
        return {
            "object": "list",
            "data": [
                {
                    "id": e.id,
                    "object": "model",
                    "created": 0,
                    "owned_by": e.owned_by,
                    "omnillm": {"backend": e.backend_id, "privacy": e.privacy, "alias_of": e.alias_of},
                }
                for e in entries
            ],
        }

    async def proxy(path: str, request: Request) -> Response:
        t0 = time.perf_counter()
        client = authenticate(request)
        if isinstance(client, JSONResponse):
            return client
        confidential = is_confidential(client.nda, request.headers.get(CONFIDENTIAL_HEADER))

        raw = await request.body()
        if len(raw) > MAX_BODY_BYTES:
            record(client, None, "", confidential, 413, t0)
            return openai_error(413, "request_too_large", "La petición supera el tamaño máximo del router.")
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            record(client, None, "", confidential, 400, t0)
            return openai_error(400, "invalid_json", "El cuerpo no es JSON válido.")
        if not isinstance(body, dict):
            record(client, None, "", confidential, 400, t0)
            return openai_error(400, "invalid_json", "El cuerpo debe ser un objeto JSON.")

        model = str(body.get("model") or "")
        try:
            target = resolve_route(model, confidential=confidential, backends=store.list_backends(), engine=active_engine())
        except RouteError as exc:
            record(client, None, model, confidential, exc.status, t0)
            return openai_error(exc.status, exc.code, exc.message)

        body["model"] = target.upstream_model
        headers = {"Content-Type": "application/json", "Accept": request.headers.get("accept", "application/json")}
        if target.api_key:
            headers["Authorization"] = f"Bearer {target.api_key}"
        url = f"{target.base_url}/v1/{path}"

        http = httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT, transport=transport, follow_redirects=False)
        try:
            upstream_req = http.build_request("POST", url, content=json.dumps(body).encode("utf-8"), headers=headers)
            upstream = await http.send(upstream_req, stream=True)
        except httpx.HTTPError as exc:
            await http.aclose()
            record(client, target, model, confidential, 502, t0)
            return openai_error(502, "upstream_unreachable", f"No se pudo contactar con el backend '{target.backend_name}': {type(exc).__name__}.")

        resp_headers = {"X-OmniLLm-Backend": target.backend_id, "X-OmniLLm-Privacy": target.privacy}
        media_type = upstream.headers.get("content-type", "application/json")
        streaming = bool(body.get("stream")) and upstream.status_code < 400
        if not streaming:
            record(client, target, model, confidential, upstream.status_code, t0)

        meter: Optional[UsageMeter] = None
        if target.backend_id == LOCAL_BACKEND_ID and path != "embeddings" and upstream.status_code < 400:
            meter = UsageMeter(on_local_progress, on_local_complete)

        if streaming:
            async def close() -> None:
                await upstream.aclose()
                await http.aclose()

            async def relay() -> AsyncIterator[bytes]:
                async for chunk in upstream.aiter_bytes():  # decoded: content-encoding is not forwarded
                    if meter is not None:
                        meter.feed(chunk)
                    yield chunk
                if meter is not None:
                    meter.finish()
                # Recorded at the end, so `ms` is the whole answer and not just the headers.
                record(client, target, model, confidential, upstream.status_code, t0)

            return StreamingResponse(
                relay(),
                status_code=upstream.status_code,
                media_type=media_type,
                headers=resp_headers,
                background=BackgroundTask(close),
            )
        try:
            content = await upstream.aread()
        finally:
            await upstream.aclose()
            await http.aclose()
        if meter is not None:
            meter.json_answer(content)
            meter.finish()
        return Response(content=content, status_code=upstream.status_code, media_type=media_type, headers=resp_headers)

    for proxied in PROXIED_PATHS:
        async def handler(request: Request, _p: str = proxied) -> Response:
            return await proxy(_p, request)

        app.add_api_route(f"/v1/{proxied}", handler, methods=["POST"])

    return app
