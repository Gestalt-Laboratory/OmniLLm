"""Minimal MCP client (streamable HTTP) for a Context Kernel engine.

The router only needs ``initialize`` and ``tools/call``. The engine runs with
``--transport streamable-http --read-only`` and, usually, ``CK_HTTP_TOKEN``;
it keeps a session per client (``Mcp-Session-Id``) and may answer a POST with
plain JSON or with an SSE stream carrying the JSON-RPC response.

The router introduces itself as ``omnillm-router`` (``clientInfo.name``): a
confidential engine only serves the clients listed in ``CK_CONFIDENTIAL_CLIENTS``.
"""
from __future__ import annotations

import asyncio
import itertools
import json
from typing import Any, Optional

import httpx

from backend.gateway.privacy import direct_transport

CLIENT_NAME = "omnillm-router"
PROTOCOL_VERSION = "2025-06-18"
CONFIDENTIAL_MARK = "[confidencial]"
TIMEOUT = httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=5.0)


class ContextEngineError(Exception):
    """The engine could not be reached or failed. ``confidential`` means a refusal, never "carry on"."""

    def __init__(self, message: str, *, confidential: bool = False) -> None:
        super().__init__(message)
        self.confidential = confidential


def is_confidential_refusal(text: str) -> bool:
    # The mark is the contract; it can come after "Error executing tool …:".
    return CONFIDENTIAL_MARK in (text or "")


class ContextKernelClient:
    def __init__(
        self,
        url: str,
        token: str = "",
        *,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        client_version: str = "1",
    ) -> None:
        self.url = url
        self.token = token
        self._transport = transport
        self._client_version = client_version
        self._session_id: Optional[str] = None
        self._protocol = PROTOCOL_VERSION
        self._ids = itertools.count(1)
        self._lock = asyncio.Lock()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
            headers["MCP-Protocol-Version"] = self._protocol
        return headers

    @staticmethod
    def _parse(resp: httpx.Response, request_id: int) -> dict[str, Any]:
        ctype = resp.headers.get("content-type", "")
        messages: list[Any] = []
        if "text/event-stream" in ctype:
            for line in resp.text.splitlines():
                if line.startswith("data:"):
                    payload = line[5:].strip()
                    if payload:
                        try:
                            messages.append(json.loads(payload))
                        except ValueError:
                            continue
        else:
            try:
                parsed = resp.json()
            except ValueError as exc:
                raise ContextEngineError(f"Respuesta no válida del motor de contexto (HTTP {resp.status_code}).") from exc
            messages = parsed if isinstance(parsed, list) else [parsed]
        for msg in messages:
            if isinstance(msg, dict) and msg.get("id") == request_id:
                return msg
        raise ContextEngineError("El motor de contexto no devolvió respuesta a la petición.")

    async def _post(self, http: httpx.AsyncClient, payload: dict[str, Any]) -> httpx.Response:
        try:
            return await http.post(self.url, json=payload, headers=self._headers())
        except httpx.HTTPError as exc:
            raise ContextEngineError(f"No se pudo contactar con el motor de contexto ({type(exc).__name__}).") from exc

    async def _initialize(self, http: httpx.AsyncClient) -> None:
        self._session_id = None
        rid = next(self._ids)
        resp = await self._post(
            http,
            {
                "jsonrpc": "2.0",
                "id": rid,
                "method": "initialize",
                "params": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": CLIENT_NAME, "version": self._client_version},
                },
            },
        )
        if resp.status_code == 401:
            raise ContextEngineError("El motor de contexto rechazó el token (401).")
        if resp.status_code >= 400:
            raise ContextEngineError(f"El motor de contexto respondió HTTP {resp.status_code} al iniciar sesión.")
        msg = self._parse(resp, rid)
        if "error" in msg:
            raise ContextEngineError(f"El motor de contexto rechazó la sesión: {msg['error'].get('message', '')}")
        self._protocol = str((msg.get("result") or {}).get("protocolVersion") or PROTOCOL_VERSION)
        self._session_id = resp.headers.get("mcp-session-id")
        # The spec requires it; some servers reject calls until it arrives.
        await self._post(http, {"jsonrpc": "2.0", "method": "notifications/initialized"})

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Call a tool and return its JSON result. Tool errors raise :class:`ContextEngineError`."""
        async with self._lock:
            async with httpx.AsyncClient(timeout=TIMEOUT, transport=self._transport or direct_transport(self.url), follow_redirects=False) as http:
                for attempt in range(2):
                    if self._session_id is None:
                        await self._initialize(http)
                    rid = next(self._ids)
                    resp = await self._post(
                        http,
                        {"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": name, "arguments": arguments}},
                    )
                    if resp.status_code in (400, 404) and attempt == 0 and self._session_id:
                        # Session expired (engine restarted): start a new one once.
                        self._session_id = None
                        continue
                    if resp.status_code == 401:
                        raise ContextEngineError("El motor de contexto rechazó el token (401).")
                    if resp.status_code >= 400:
                        raise ContextEngineError(f"El motor de contexto respondió HTTP {resp.status_code}.")
                    msg = self._parse(resp, rid)
                    break
        if "error" in msg:
            text = str(msg["error"].get("message", ""))
            raise ContextEngineError(text, confidential=is_confidential_refusal(text))
        result = msg.get("result") or {}
        texts = [c.get("text", "") for c in result.get("content") or [] if isinstance(c, dict) and c.get("type") == "text"]
        joined = "\n".join(texts)
        if result.get("isError"):
            raise ContextEngineError(joined or "Error del motor de contexto.", confidential=is_confidential_refusal(joined))
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            # FastMCP wraps non-object returns as {"result": …}.
            inner = structured.get("result")
            return inner if isinstance(inner, dict) and len(structured) == 1 else structured
        try:
            parsed = json.loads(joined)
        except ValueError as exc:
            raise ContextEngineError("El motor de contexto devolvió un resultado que no es JSON.") from exc
        if not isinstance(parsed, dict):
            raise ContextEngineError("El motor de contexto devolvió un resultado inesperado.")
        return parsed
