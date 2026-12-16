"""Strict allowlist enforcement for remote (non-loopback) LAN clients.

In LAN mode (`OMNILLM_LAN_TOKEN`), `LocalOnlyMiddleware` verifies origin/host and
the shared LAN token. This middleware enforces least-privilege authorization on
top of authentication: remote clients may only load the read-only/chat UI and
call an explicit allowlist of non-administrative inference/status endpoints.
All administrative, filesystem, engine-control, settings, connector, update,
and agent-execution endpoints remain loopback-only.
"""
from __future__ import annotations

import ipaddress
import posixpath
from typing import Any, Awaitable, Callable, MutableMapping

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

REMOTE_ALLOWED_HTTP_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("GET", "/api/app/mode"),
        ("GET", "/api/engines/status"),
        ("GET", "/api/models/local"),
        ("GET", "/api/telemetry/history"),
        ("POST", "/api/chat/stream"),
    }
)

REMOTE_ALLOWED_WS_PATHS: frozenset[str] = frozenset({"/ws/telemetry"})

_BLOCKED_UI_PREFIXES: tuple[str, ...] = (
    "/api",
    "/ws",
    "/micro-harness",
    "/docs",
    "/redoc",
    "/openapi.json",
)


def is_remote_client_scope(scope: Scope) -> bool:
    """Return True when the ASGI client address is an explicit non-loopback IP."""
    client = scope.get("client")
    if not client or not isinstance(client, (tuple, list)):
        return False
    ip = str(client[0] or "").strip().lower()
    if not ip or ip in ("testclient", "localhost"):
        return False
    try:
        addr = ipaddress.ip_address(ip.split("%", 1)[0])
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            return not addr.ipv4_mapped.is_loopback
        return not addr.is_loopback
    except ValueError:
        return not (ip in ("127.0.0.1", "::1") or ip.startswith("127."))


def normalize_request_path(raw_path: str) -> str:
    """Normalize an HTTP/WebSocket path to a canonical single-slash POSIX path."""
    cleaned = "/" + (raw_path or "/").lstrip("/")
    norm = posixpath.normpath(cleaned)
    return norm if norm.startswith("/") else f"/{norm}"


def is_remote_request_allowed(scope_type: str, method: str, raw_path: str) -> bool:
    """Return True if a remote (non-loopback) client may access the given endpoint."""
    norm_path = normalize_request_path(raw_path)
    if scope_type == "websocket":
        return norm_path in REMOTE_ALLOWED_WS_PATHS
    if scope_type != "http":
        return True

    upper_method = (method or "GET").upper()
    if (upper_method, norm_path) in REMOTE_ALLOWED_HTTP_ROUTES:
        return True

    if upper_method in ("GET", "HEAD"):
        low = norm_path.lower()
        if not any(low == prefix or low.startswith(f"{prefix}/") for prefix in _BLOCKED_UI_PREFIXES):
            return True

    return False


class RemoteLanAllowlistMiddleware:
    """Deny remote LAN clients access to every route outside the safe allowlist."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    @staticmethod
    async def _send_forbidden(send: Send) -> None:
        body = "Acción restringida: esta ruta solo está permitida desde el equipo local.".encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 403,
                "headers": [
                    (b"content-type", b"text/plain; charset=utf-8"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        scope_type = scope.get("type")
        if scope_type not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        if is_remote_client_scope(scope):
            method = str(scope.get("method") or "GET")
            path = str(scope.get("path") or "/")
            if not is_remote_request_allowed(str(scope_type), method, path):
                if scope_type == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                    return
                await self._send_forbidden(send)
                return

        await self.app(scope, receive, send)
