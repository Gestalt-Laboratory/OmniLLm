"""Management API of the gateway, mounted on OmniLLm's own app at ``/api/gateway``.

It lives behind OmniLLm's ``LocalOnlyMiddleware`` and is listed among the paths
remote LAN clients cannot use: only this machine configures the router.
"""
from __future__ import annotations

import datetime as dt
import ipaddress

from typing import Any, Awaitable, Callable, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel

from backend.gateway.ck_client import CLIENT_NAME, ContextEngineError
from backend.gateway.ck_env import MANAGED_MESSAGE, ContextManagedExternally
from backend.gateway.models import (
    PRIVATE_ENGINE_MESSAGE,
    SERVER_CHANGED_MESSAGE,
    may_keep_secret,
    SAME_ENGINE_MESSAGE,
    ActiveEngine,
    CkEngine,
    ContextSettings,
    ROUTE_KINDS,
    GatewayBackend,
    GatewayConfig,
    GatewayRoute,
    RouteError,
    same_engine_endpoint,
)
from backend.gateway.routing import resolve_route, route_privacy
from backend.gateway.self_hosts import own_ips
from backend.gateway.server import GatewayServer
from backend.gateway.store import GatewayStore
from backend.gateway.usage import GROUP_COLUMNS, UsageLedger, UsageSettings
from micro_harness.local_only import is_loopback_host
from micro_harness.secrets import is_masked_or_empty, mask_secret
from backend.gateway.catalog import provider_catalog
from backend.gateway.privacy import NOT_PRIVATE_HOST_MESSAGE, is_private_host, is_private_url, url_host


class ClientCreate(BaseModel):
    id: str
    name: str = ""
    nda: bool = False
    person: str = ""


class ClientUpdate(BaseModel):
    name: Optional[str] = None
    nda: Optional[bool] = None
    ck_project: Optional[str] = None
    ck_engine: Optional[CkEngine] = None
    ck_specs: Optional[bool] = None
    person: Optional[str] = None
    ck_projects: Optional[list[str]] = None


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
    machines. Clients still need their key (``omk_…``) and call it by this machine's IP (``self_hosts.own_ips``)
    or by one of the names in ``allowed_hosts``."""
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


#: Service mode: the router listens on this machine only; other machines and programs use the Plataforma's gateway.
SERVICE_LOOPBACK_HOST = "127.0.0.1"
SERVICE_LISTEN_MESSAGE = (
    "En la Plataforma el router solo escucha en este equipo; los demás entran por la pasarela"
)


def service_config(config: GatewayConfig) -> tuple[GatewayConfig, bool]:
    """*config* as service mode runs it (on 127.0.0.1, without ``allowed_hosts``), and whether that changed it."""
    if config.host == SERVICE_LOOPBACK_HOST and not config.allowed_hosts:
        return config, False
    return config.model_copy(update={"host": SERVICE_LOOPBACK_HOST, "allowed_hosts": []}), True


def create_gateway_router(
    store: GatewayStore,
    server: GatewayServer,
    active_engine: Callable[[], Optional[ActiveEngine]],
    hub_projects: Optional[Callable[[], Awaitable[list[dict[str, Any]]]]] = None,
    service: bool = False,
) -> APIRouter:
    """``hub_projects`` lists the Context Kernel projects (``HubProjectFlags.list_projects``) that an
    administrator publishes to each user (their key's ``ck_projects``).

    ``service`` (the Plataforma's service mode): the router only listens on this machine
    (``SERVICE_LISTEN_MESSAGE``)."""
    router = APIRouter()

    def status() -> dict[str, Any]:
        cfg = store.get_config()
        listening = server.listening
        engine = active_engine()
        shown = ""
        lan_hosts: list[str] = []
        if listening and not is_loopback_host(listening.host):
            # What other machines can call it by: this machine's IPs, then the names set in allowed_hosts.
            lan_hosts = list(dict.fromkeys([*own_ips(listening.host), *listening.allowed_hosts]))
        if listening:
            name = lan_hosts[0] if lan_hosts else "127.0.0.1"
            shown = f"http://{f'[{name}]' if ':' in name else name}:{listening.port}/v1"
        return {
            "config": cfg.model_dump(),
            "running": server.running,
            "url": shown,
            "lan_hosts": lan_hosts,
            "error": server.error,
            "local_engine": {"running": engine is not None, "model": engine.model if engine else ""},
            "backends": len(store.list_backends()),
            "clients": len(store.list_clients()),
            # Service mode: an internal router; agents and other machines come in through the Plataforma's gateway.
            "behind_platform": service,
        }

    @router.get("/status")
    async def get_status() -> dict[str, Any]:
        return status()

    @router.put("/config")
    async def put_config(config: GatewayConfig) -> dict[str, Any]:
        if "limits" not in config.model_fields_set:  # the Router page doesn't send them: saving the port keeps them
            config = config.model_copy(update={"limits": store.get_config().limits})
        if service:
            if not is_loopback_host(config.host) or config.allowed_hosts:
                raise HTTPException(400, SERVICE_LISTEN_MESSAGE)
            config, _ = service_config(config)  # "localhost", "::1": the address the gateway calls it by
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
        if store.context_managed_externally:
            raise HTTPException(409, MANAGED_MESSAGE)
        try:
            settings = ContextSettings(normal_url=body.normal_url, confidential_url=body.confidential_url)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if settings.normal_url and same_engine_endpoint(settings.normal_url, settings.confidential_url):
            raise HTTPException(400, SAME_ENGINE_MESSAGE)
        if settings.confidential_url and not is_private_url(settings.confidential_url):
            raise HTTPException(400, PRIVATE_ENGINE_MESSAGE.format(host=url_host(settings.confidential_url) or settings.confidential_url))
        # Here and not in the store: OmniLLm's own Context Kernel manager changes ports and keeps its tokens.
        old = store.get_context_settings()
        for engine, before, after, token in (("normal", old.normal_url, settings.normal_url, body.normal_token),
                                             ("confidencial", old.confidential_url, settings.confidential_url, body.confidential_token)):
            kept = token is None or (token and is_masked_or_empty(token))
            if after and kept and store.context_token(engine) and not may_keep_secret(before, after):
                raise HTTPException(400, SERVER_CHANGED_MESSAGE.format(what=f"motor {engine}"))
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
        if backend.id in ROUTE_KINDS and store.get_backend(backend.id) is None:
            raise HTTPException(400, f"'{backend.id}' está reservado para las rutas compuestas del router (fusion/…, fallback/…).")
        if backend.privacy == "privado" and not is_private_url(backend.base_url):
            # Privacy is where the server is, not a label: NDA requests trust it.
            raise HTTPException(400, NOT_PRIVATE_HOST_MESSAGE.format(host=url_host(backend.base_url) or backend.base_url))
        previous = store.get_backend(backend.id)
        if (previous and previous.api_key and backend.api_key and is_masked_or_empty(backend.api_key)
                and not may_keep_secret(previous.base_url, backend.base_url)):
            raise HTTPException(400, SERVER_CHANGED_MESSAGE.format(what=backend.name or backend.id))
        saved = store.upsert_backend(backend)
        return next(b for b in store.list_backends(mask=True) if b.id == saved.id)

    @router.delete("/backends/{backend_id}")
    async def delete_backend(backend_id: str) -> dict[str, bool]:
        if not store.delete_backend(backend_id):
            raise HTTPException(404, "Backend no encontrado.")
        return {"deleted": True}

    # ── composite routes (fusion, fallback) ──────────────────────────────
    def route_view(route: GatewayRoute) -> dict[str, Any]:
        """The route plus what it can do now: its privacy and the members that can't be routed (engine off…)."""
        backends, engine = store.list_backends(), active_engine()
        unavailable: list[dict[str, str]] = []
        names = [*route.models, *([route.synthesizer_model] if route.kind == "fusion" else [])]
        for name in dict.fromkeys(names):
            try:
                resolve_route(name, confidential=False, backends=backends, engine=engine)
            except RouteError as exc:
                unavailable.append({"model": name, "reason": exc.message})
        return {
            **route.model_dump(),
            "name": route.public_name,
            "privacy": route_privacy(route, backends, engine) or "",
            "unavailable": unavailable,
        }

    @router.get("/routes")
    async def list_routes() -> list[dict[str, Any]]:
        return [route_view(r) for r in store.list_routes()]

    @router.put("/routes/{route_id}")
    async def put_route(route_id: str, route: GatewayRoute) -> dict[str, Any]:
        if route.id != route_id.strip().lower():
            raise HTTPException(400, "El id de la ruta y el del cuerpo no coinciden.")
        clash = next((r for r in store.list_routes() if r.id == route.id and r.kind != route.kind), None)
        if clash is not None:
            raise HTTPException(409, f"Ya hay una ruta «{clash.public_name}» con ese id.")
        return route_view(store.upsert_route(route))

    @router.delete("/routes/{route_id}")
    async def delete_route(route_id: str) -> dict[str, bool]:
        if not store.delete_route(route_id):
            raise HTTPException(404, "Ruta no encontrada.")
        return {"deleted": True}

    # ── clients ──────────────────────────────────────────────────────────
    @router.get("/clients")
    async def list_clients() -> list[dict[str, Any]]:
        return [c.model_dump(exclude={"key_hash"}) for c in store.list_clients()]

    @router.post("/clients")
    async def create_client(body: ClientCreate) -> dict[str, Any]:
        try:
            client, key = store.create_client(body.id, body.name, body.nda, body.person[:80])
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {**client.model_dump(exclude={"key_hash"}), "key": key, "note": "Guarda la clave: no se volverá a mostrar."}

    @router.patch("/clients/{client_id}")
    async def update_client(client_id: str, body: ClientUpdate) -> dict[str, Any]:
        try:
            client = store.update_client(
                client_id, name=body.name, nda=body.nda, ck_project=body.ck_project, ck_engine=body.ck_engine,
                ck_specs=body.ck_specs, person=body.person[:80] if body.person is not None else None,
                ck_projects=body.ck_projects,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if client is None:
            raise HTTPException(404, "Cliente no encontrado.")
        return client.model_dump(exclude={"key_hash"})

    @router.post("/clients/{client_id}/rotate")
    async def rotate_client(client_id: str) -> dict[str, Any]:
        """A new key for a user (the old one stops working); name, person, NDA and projects stay."""
        current = next((c for c in store.list_clients() if c.id == client_id), None)
        if current is None:
            raise HTTPException(404, "Cliente no encontrado.")
        client, key = store.rotate_client(client_id, name=current.name)  # keeps person, NDA and projects
        return {**client.model_dump(exclude={"key_hash"}), "key": key, "note": "Guarda la clave: no se volverá a mostrar."}

    @router.get("/projects")
    async def list_hub_projects() -> list[dict[str, Any]]:
        if hub_projects is None:
            raise HTTPException(503, "No hay hub de Context Kernel configurado.")
        try:
            return await hub_projects()
        except Exception as exc:  # noqa: BLE001 - HubUnavailable and the like
            raise HTTPException(503, f"No se pudo leer el hub: {exc}") from exc

    @router.delete("/clients/{client_id}")
    async def delete_client(client_id: str) -> dict[str, bool]:
        if not store.delete_client(client_id):
            raise HTTPException(404, "Cliente no encontrado.")
        return {"deleted": True}

    # ── usage ledger ─────────────────────────────────────────────────────
    def ledger() -> UsageLedger:
        led = getattr(server.app.state, "usage", None)
        if led is None:
            raise HTTPException(404, "El registro de uso no está activo.")
        return led

    def window(since: str, until: str) -> tuple[Optional[float], Optional[float]]:
        """``since``/``until`` as dates (YYYY-MM-DD, both included, local time)."""
        try:
            start = dt.datetime.fromisoformat(since).timestamp() if since else None
            end = (dt.datetime.fromisoformat(until) + dt.timedelta(days=1)).timestamp() if until else None
        except ValueError as exc:
            raise HTTPException(400, "Fechas en formato AAAA-MM-DD.") from exc
        return start, end

    def filters(person: Optional[str], project: Optional[str], client: Optional[str], model: Optional[str],
                backend: Optional[str]) -> dict[str, str]:
        given = {"person": person, "project": project, "client": client, "model": model, "backend": backend}
        return {k: v for k, v in given.items() if v is not None}

    @router.get("/usage/settings")
    async def get_usage_settings() -> UsageSettings:
        return store.get_usage_settings()

    @router.put("/usage/settings")
    async def put_usage_settings(settings: UsageSettings) -> UsageSettings:
        return store.set_usage_settings(settings)

    @router.get("/usage")
    async def usage_summary(
        group_by: str = "person",
        since: str = "",
        until: str = "",
        person: Optional[str] = Query(None),
        project: Optional[str] = Query(None),
        client: Optional[str] = Query(None),
        model: Optional[str] = Query(None),
        backend: Optional[str] = Query(None),
    ) -> dict[str, Any]:
        keys = [k.strip() for k in group_by.split(",") if k.strip()]
        unknown = [k for k in keys if k not in GROUP_COLUMNS]
        if unknown or not keys:
            raise HTTPException(400, f"group_by admite: {', '.join(GROUP_COLUMNS)}.")
        start, end = window(since, until)
        led = ledger()
        flt = filters(person, project, client, model, backend)
        rows = led.summary(keys, start, end, flt)
        total = led.summary(["month"], start, end, flt)
        totals = {
            k: sum(r[k] or 0 for r in total)
            for k in ("requests", "errors", "prompt_tokens", "output_tokens", "cache_read_tokens", "estimated", "cost", "seconds")
        }
        totals["cost"] = round(totals["cost"], 6)
        return {
            "currency": store.get_usage_settings().currency, "group_by": keys, "rows": rows, "totals": totals,
            "location": str(led.path),
        }

    @router.get("/usage.csv")
    async def usage_csv(
        since: str = "",
        until: str = "",
        person: Optional[str] = Query(None),
        project: Optional[str] = Query(None),
        client: Optional[str] = Query(None),
        model: Optional[str] = Query(None),
        backend: Optional[str] = Query(None),
    ) -> Response:
        start, end = window(since, until)
        body = ledger().csv(start, end, filters(person, project, client, model, backend))
        return Response(
            content=body, media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="omnillm-uso.csv"'},
        )

    return router
