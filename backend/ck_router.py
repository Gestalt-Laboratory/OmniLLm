"""FastAPI management and local proxy router for Context Kernel (``/api/context-kernel``).

Lives behind OmniLLm's ``LocalOnlyMiddleware`` and is included in ``lan_restricted_prefixes``:
only requests originating on this machine can manage Context Kernel or query ``ck-hub``.
"""
from __future__ import annotations

import json
from typing import Any, Optional
from urllib.parse import quote, urlparse

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from backend.services.ck_manager import ContextKernelConfig, ContextKernelManager

_ALLOWED_HUB_SEGMENTS = frozenset({"overview", "projects", "sessions", "vault", "jobs", "wizard", "actions", "setup"})
_MAX_PROXY_BODY_BYTES = 1024 * 1024
_PROXY_TIMEOUT = httpx.Timeout(connect=3.0, read=30.0, write=10.0, pool=5.0)


def _validate_hub_subpath(subpath: str) -> str:
    clean = (subpath or "").strip().lstrip("/")
    if not clean:
        raise HTTPException(400, "Falta la ruta del API de ck-hub.")
    if "\\" in clean or "\x00" in clean or "://" in clean:
        raise HTTPException(400, "Ruta de ck-hub no válida.")
    parts = [p for p in clean.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise HTTPException(400, "Ruta de ck-hub no permitida.")
    if parts[0] not in _ALLOWED_HUB_SEGMENTS:
        raise HTTPException(400, f"Prefijo de API de ck-hub no permitido: '{parts[0]}'.")
    # Checks above run on the decoded segments; each one is re-encoded so a decoded "?", "#", "%" or
    # "/" (from %3F, %23, %25, %2F) stays inside its segment instead of changing the upstream URL.
    return "/".join(quote(p, safe="") for p in parts)


def create_ck_router(
    manager: ContextKernelManager,
    *,
    hub_transport: Optional[httpx.AsyncBaseTransport] = None,
) -> APIRouter:
    router = APIRouter()

    @router.get("/status")
    async def get_status() -> dict[str, Any]:
        return manager.status()

    @router.get("/config")
    async def get_config() -> ContextKernelConfig:
        return manager.get_config()

    @router.put("/config")
    async def put_config(config: ContextKernelConfig) -> dict[str, Any]:
        was_running = manager.any_running()
        manager.set_config(config)
        if was_running:
            await manager.stop()
            try:
                await manager.start()
            except RuntimeError as exc:
                raise HTTPException(409, str(exc)) from exc
        elif config.enabled and not was_running and not manager.managed_externally:
            # Saving with enabled=True does not force-start unless user clicks Iniciar or restarts app;
            # keep URLs synced in GatewayStore when sync_gateway is active.
            manager.ensure_tokens()
        return manager.status()

    @router.post("/start")
    async def start_services() -> dict[str, Any]:
        try:
            return await manager.start()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.post("/stop")
    async def stop_services() -> dict[str, Any]:
        return await manager.stop()

    @router.post("/rotate-tokens")
    async def rotate_tokens() -> dict[str, Any]:
        try:
            return await manager.rotate_tokens()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get("/logs")
    async def get_logs() -> dict[str, list[str]]:
        return manager.get_logs()

    @router.api_route("/hub/{subpath:path}", methods=["GET", "POST", "PUT", "DELETE"])
    async def proxy_hub(subpath: str, request: Request) -> JSONResponse:
        clean_subpath = _validate_hub_subpath(subpath)
        base_url = manager.hub_base_url()
        parsed_base = urlparse(base_url)
        target_url = f"{base_url}/api/{clean_subpath}"
        if request.url.query:
            target_url = f"{target_url}?{request.url.query}"

        raw_body: Optional[bytes] = None
        if request.method in ("POST", "PUT"):
            received = bytearray()
            async for piece in request.stream():  # not `body()`: that keeps all of it before the limit is looked at
                received += piece
                if len(received) > _MAX_PROXY_BODY_BYTES:
                    raise HTTPException(413, "El cuerpo de la petición supera el límite de 1 MiB.")
            raw_body = bytes(received)
            if raw_body:
                try:
                    json.loads(raw_body.decode("utf-8"))
                except (UnicodeDecodeError, ValueError) as exc:
                    raise HTTPException(400, "El cuerpo enviado a ck-hub debe ser JSON válido.") from exc
            else:
                raw_body = b"{}"

        headers = {
            "Accept": "application/json",
            "Host": parsed_base.netloc or "127.0.0.1:8765",
        }
        if raw_body is not None:
            headers["Content-Type"] = "application/json"

        try:
            async with httpx.AsyncClient(
                timeout=_PROXY_TIMEOUT,
                transport=hub_transport,
                follow_redirects=False,
                trust_env=False,
            ) as http:
                resp = await http.request(
                    request.method,
                    target_url,
                    content=raw_body,
                    headers=headers,
                )
        except httpx.HTTPError as exc:
            raise HTTPException(
                503,
                "El servicio ck-hub no está activo o no responde. Inicia Context Kernel desde esta página.",
            ) from exc

        try:
            payload = resp.json()
        except ValueError:
            payload = {"detail": resp.text or f"HTTP {resp.status_code}"}
        return JSONResponse(status_code=resp.status_code, content=payload)

    return router
