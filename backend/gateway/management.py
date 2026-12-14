"""Management API of the gateway, mounted on OmniLLm's own app at ``/api/gateway``.

It lives behind OmniLLm's ``LocalOnlyMiddleware`` and is listed among the paths
remote LAN clients cannot use: only this machine configures the router.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.gateway.models import ActiveEngine, GatewayBackend, GatewayConfig
from backend.gateway.server import GatewayServer
from backend.gateway.store import GatewayStore
from micro_harness.local_only import is_loopback_host
from backend.gateway.catalog import provider_catalog


class ClientCreate(BaseModel):
    id: str
    name: str = ""
    nda: bool = False


class ClientUpdate(BaseModel):
    name: Optional[str] = None
    nda: Optional[bool] = None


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
        return {
            "config": cfg.model_dump(),
            "running": server.running,
            "url": f"http://{listening.host}:{listening.port}/v1" if listening else "",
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
        if not is_loopback_host(config.host):
            # Serving other machines comes with the shared-models network (issue #24).
            raise HTTPException(400, "Por ahora el router solo escucha en loopback (127.0.0.1 / localhost).")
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
        client = store.update_client(client_id, name=body.name, nda=body.nda)
        if client is None:
            raise HTTPException(404, "Cliente no encontrado.")
        return client.model_dump(exclude={"key_hash"})

    @router.delete("/clients/{client_id}")
    async def delete_client(client_id: str) -> dict[str, bool]:
        if not store.delete_client(client_id):
            raise HTTPException(404, "Cliente no encontrado.")
        return {"deleted": True}

    return router
