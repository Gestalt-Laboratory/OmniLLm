"""Which Context Kernel projects are confidential (NDA), as ck-hub's registry says.

The router asks before sending a normal-engine project's context to a backend
that is not private: a client bound to the normal engine with an NDA project
(misconfigured, or a project marked NDA later) must not get its context sent to
a third-party API. ``GET /api/projects`` on the hub lists every project with
its ``confidential`` flag; the list is cached for :data:`PROJECTS_TTL_S`.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Callable, Optional

import httpx

from backend.gateway.privacy import direct_transport

PROJECTS_TTL_S = 30.0
_TIMEOUT = httpx.Timeout(connect=2.0, read=10.0, write=5.0, pool=2.0)


class HubUnavailable(Exception):
    """ck-hub could not be read: the caller must fail closed."""


class HubProjectFlags:
    def __init__(
        self,
        hub_url: Callable[[], str],
        *,
        hub_token: Callable[[], str] = lambda: "",
        transport: Optional[httpx.AsyncBaseTransport] = None,
        ttl_s: float = PROJECTS_TTL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._hub_url = hub_url
        self._hub_token = hub_token
        self._transport = transport
        self._ttl_s = ttl_s
        self._clock = clock
        self._cache: Optional[tuple[float, str, dict[str, tuple[bool, str]]]] = None
        self._items: list[dict[str, Any]] = []
        self._lock = asyncio.Lock()

    async def _fetch(self, base: str) -> dict[str, tuple[bool, str]]:
        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT, transport=self._transport or direct_transport(base), follow_redirects=False) as http:
                headers = {"Accept": "application/json"}
                token = (self._hub_token() or "").strip()
                if token:
                    headers["Authorization"] = f"Bearer {token}"
                resp = await http.get(f"{base.rstrip('/')}/api/projects", headers=headers)
        except httpx.HTTPError as exc:
            raise HubUnavailable(f"No se pudo contactar con ck-hub ({type(exc).__name__}).") from exc
        if resp.status_code != 200:
            raise HubUnavailable(f"ck-hub respondió HTTP {resp.status_code} al listar los proyectos.")
        try:
            payload: Any = resp.json()
        except ValueError as exc:
            raise HubUnavailable("ck-hub devolvió una lista de proyectos que no es JSON.") from exc
        items = payload.get("items") if isinstance(payload, dict) else None
        if not isinstance(items, list):
            raise HubUnavailable("ck-hub devolvió una lista de proyectos inesperada.")
        self._items = [
            {"project_id": i["project_id"], "name": str(i.get("name") or i["project_id"]),
             "confidential": i.get("confidential") is not False,
             "context_mode": i.get("context_mode") if i.get("context_mode") in ("ligero", "estricto") else "libre"}
            for i in items if isinstance(i, dict) and isinstance(i.get("project_id"), str)
        ]
        flags: dict[str, tuple[bool, str]] = {}
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("project_id"), str):
                # Anything but an explicit False counts as confidential.
                mode = item.get("context_mode")
                flags[item["project_id"]] = (
                    item.get("confidential") is not False,
                    mode if mode in ("ligero", "estricto") else "libre",
                )
        return flags

    async def _projects(self) -> dict[str, tuple[bool, str]]:
        base = (self._hub_url() or "").strip()
        if not base:
            raise HubUnavailable("No hay ck-hub configurado para comprobar el proyecto.")
        async with self._lock:
            now = self._clock()
            if self._cache is None or self._cache[0] <= now or self._cache[1] != base:
                self._cache = (now + self._ttl_s, base, await self._fetch(base))
            return self._cache[2]

    async def list_projects(self) -> list[dict[str, Any]]:
        """Every project of the hub (id, name, NDA, context mode), for publishing projects to users."""
        await self._projects()
        return list(self._items)

    async def forces_private(self, project: str) -> bool:
        """Whether a request naming ``project`` must only reach private backends: the hub marks it NDA, or the hub is
        configured but can't be read (fail closed). Without a hub at all nothing is known: False."""
        if not (self._hub_url() or "").strip():
            return False
        try:
            return await self.is_confidential(project)
        except HubUnavailable:
            return True

    async def is_confidential(self, project: str) -> bool:
        """True if ``project`` is confidential; :class:`HubUnavailable` if the hub can't say."""
        return (await self._projects()).get(project.lower(), (False, "libre"))[0]  # the hub's ids are lowercase

    async def knows(self, project: str) -> bool:
        """Whether the hub lists ``project``. Without a hub nothing is known (True); one that can't be read: False."""
        if not (self._hub_url() or "").strip():
            return True
        try:
            return project.lower() in await self._projects()
        except HubUnavailable:
            return False

    async def context_mode(self, project: str) -> str:
        """The mode ``project`` fixes for its turns (``ligero``/``estricto``), or ``libre``; HubUnavailable if unknown."""
        return (await self._projects()).get(project.lower(), (False, "libre"))[1]
