"""Management API of the gateway, mounted on OmniLLm's own app at ``/api/gateway``.

It lives behind OmniLLm's ``LocalOnlyMiddleware`` and is listed among the paths
remote LAN clients cannot use: only this machine configures the router.
"""
from __future__ import annotations

import ipaddress

from typing import Any, Callable, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.gateway.ck_client import CLIENT_NAME, ContextEngineError
from backend.gateway.ck_env import MANAGED_MESSAGE, ContextManagedExternally
from backend.gateway.models import (
    SAME_ENGINE_MESSAGE,
    ActiveEngine,
    CkEngine,
    ContextSettings,
    GatewayBackend,
    GatewayConfig,
    same_engine_endpoint,
)
from backend.gateway.server import GatewayServer
from backend.gateway.store import GatewayStore
from micro_harness.local_only import is_loopback_host
from micro_harness.secrets import mask_secret
from backend.gateway.catalog import provider_catalog
from backend.gateway.privacy import NOT_PRIVATE_HOST_MESSAGE, is_private_host, is_private_url, url_host


class ClientCreate(BaseModel):
    id: str
    name: str = ""
    nda: bool = False


class ClientUpdate(BaseModel):
    name: Optional[str] = None
    nda: Optional[bool] = None
    ck_project: Optional[str] = None
    ck_engine: Optional[CkEngine] = None
    ck_specs: Optional[bool] = None


class ContextUpdate(BaseModel):
    normal_url: str = ""
    confidential_url: str = ""
    #: None or masked = keep the stored token; "" = delete it.
    normal_token: Optional[str] = None
    confidential_token: Optional[str] = None


class ContextTest(BaseModel):
    engine: CkEngine = "normal"
    project: str



def listen_host_error(host: str) -> str:
    """Why the router can't listen on *host*, or "": loopback, every interface or a private IP of this machine.

    Never a public address: confidential (NDA) requests travel to it, and they must not leave the company's
    machines. Clients still need their key (``omk_…``) and must call it by one of ``allowed_hosts``."""
    clean = (host or "").strip().strip("[]").lower()
    if is_loopback_host(clean) or clean in ("0.0.0.0", "::"):
        return ""
    try:
        ip = ipaddress.ip_address(clean)
    except ValueError:
        return "El router escucha en loopback, en todas las interfaces (0.0.0.0) o en una IP privada de este equipo."
    if not is_private_host(str(ip)) or ip.is_unspecified:
        return f"{clean} no es una dirección privada: el router no escucha en una IP pública."
    return ""

def create_gateway_router(
    store: GatewayStore,
    server: GatewayServer,
    active_engine: Callable[[], Optional[ActiveEngine]],
) -> APIRouter:
    router = APIRouter()

    def status() -> dict[str, Any]:
        cfg = store.get_config()
        listening = server.listening
        engine = active_engine()
        shown = ""
        if listening:
            name = listening.host if listening.host not in ("0.0.0.0", "::") else next(iter(listening.allowed_hosts), "")
            shown = f"http://{name or '127.0.0.1'}:{listening.port}/v1"
        return {
            "config": cfg.model_dump(),
            "running": server.running,
            "url": shown,
            "error": server.error,
            "local_engine": {"running": engine is not None, "model": engine.model if engine else ""},
            "backends": len(store.list_backends()),
            "clients": len(store.list_clients()),
        }

    @router.get("/status")
    async def get_status() -> dict[str, Any]:
        return status()

    @router.put("/config")
    async def put_config(config: GatewayConfig) -> dict[str, Any]:
        err = listen_host_error(config.host)
        if err:
            raise HTTPException(400, err)
        store.set_config(config)
        if config.enabled:
            await server.start(config)
            if server.error:
                raise HTTPException(409, server.error)
        else:
            await server.stop()
        return status()

    @router.get("/recent")
    async def recent() -> list[dict[str, Any]]:
        return list(server.app.state.recent)

    # ── Context Kernel engines ───────────────────────────────────────────
    def context_view() -> dict[str, Any]:
        s = store.get_context_settings()
        return {
            "normal_url": s.normal_url,
            "confidential_url": s.confidential_url,
            "normal_token": mask_secret(store.context_token("normal")),
            "confidential_token": mask_secret(store.context_token("confidencial")),
            "client_name": CLIENT_NAME,
            # The platform (or whoever launched OmniLLm) gave the engines through OMNILLM_CK_*: read-only here.
            "managed_externally": store.context_managed_externally,
        }

    @router.get("/context")
    async def get_context_settings() -> dict[str, Any]:
        return context_view()

    @router.put("/context")
    async def put_context_settings(body: ContextUpdate) -> dict[str, Any]:
        try:
            settings = ContextSettings(normal_url=body.normal_url, confidential_url=body.confidential_url)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if settings.normal_url and same_engine_endpoint(settings.normal_url, settings.confidential_url):
            raise HTTPException(400, SAME_ENGINE_MESSAGE)
        try:
            store.set_context_settings(settings, {"normal": body.normal_token, "confidencial": body.confidential_token})
        except ContextManagedExternally as exc:
            raise HTTPException(409, MANAGED_MESSAGE) from exc
        return context_view()

    @router.post("/context/test")
    async def test_context(body: ContextTest) -> dict[str, Any]:
        """Ask the engine for a project's specs and a tiny package: is it reachable and does it know the project?"""
        ck = server.app.state.ck_client(body.engine)
        if ck is None:
            raise HTTPException(409, "Ese motor de contexto no está configurado.")
        try:
            reqs = await ck.call_tool("read_requirements", {"project": body.project})
            pkg = await ck.call_tool("get_context", {"query": "resumen del proyecto", "token_budget": 400, "projects": [body.project]})
        except ContextEngineError as exc:
            return {"ok": False, "confidential": exc.confidential, "error": str(exc)}
        return {
            "ok": True,
            "requirements_status": reqs.get("status"),
            "requirements": reqs.get("count", 0),
            "notes": len(pkg.get("items") or []),
            "confidential_notice": pkg.get("confidencial"),
        }

    # ── catalog ──────────────────────────────────────────────────────────
    @router.get("/catalog")
    async def catalog() -> list[dict[str, Any]]:
        """Backend templates: OmniRoute's provider registry plus local servers."""
        return provider_catalog()

    # ── backends ─────────────────────────────────────────────────────────
    @router.get("/backends")
    async def list_backends() -> list[GatewayBackend]:
        return store.list_backends(mask=True)

    @router.put("/backends/{backend_id}")
    async def put_backend(backend_id: str, backend: GatewayBackend) -> GatewayBackend:
        if backend.id != backend_id.strip().lower():
            raise HTTPException(400, "El id de la ruta y el del cuerpo no coinciden.")
        if backend.privacy == "privado" and not is_private_url(backend.base_url):
            # Privacy is where the server is, not a label: NDA requests trust it.
            raise HTTPException(400, NOT_PRIVATE_HOST_MESSAGE.format(host=url_host(backend.base_url) or backend.base_url))
        saved = store.upsert_backend(backend)
        return next(b for b in store.list_backends(mask=True) if b.id == saved.id)

    @router.delete("/backends/{backend_id}")
    async def delete_backend(backend_id: str) -> dict[str, bool]:
        if not store.delete_backend(backend_id):
            raise HTTPException(404, "Backend no encontrado.")
        return {"deleted": True}

    # ── clients ──────────────────────────────────────────────────────────
    @router.get("/clients")
    async def list_clients() -> list[dict[str, Any]]:
        return [c.model_dump(exclude={"key_hash"}) for c in store.list_clients()]

    @router.post("/clients")
    async def create_client(body: ClientCreate) -> dict[str, Any]:
        try:
            client, key = store.create_client(body.id, body.name, body.nda)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {**client.model_dump(exclude={"key_hash"}), "key": key, "note": "Guarda la clave: no se volverá a mostrar."}

    @router.patch("/clients/{client_id}")
    async def update_client(client_id: str, body: ClientUpdate) -> dict[str, Any]:
        try:
            client = store.update_client(
                client_id, name=body.name, nda=body.nda, ck_project=body.ck_project, ck_engine=body.ck_engine, ck_specs=body.ck_specs
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if client is None:
            raise HTTPException(404, "Cliente no encontrado.")
        return client.model_dump(exclude={"key_hash"})

    @router.delete("/clients/{client_id}")
    async def delete_client(client_id: str) -> dict[str, bool]:
        if not store.delete_client(client_id):
            raise HTTPException(404, "Cliente no encontrado.")
        return {"deleted": True}

    return router
