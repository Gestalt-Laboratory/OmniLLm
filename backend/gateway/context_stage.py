"""Context stage: adds a Context Kernel project's context and specs to a user turn.

Contract: Context Kernel's ``spec/ecosistema.md`` §2–§3 (v0.1).

* **When**: once per user turn, with the user's own words as the query. The
  turn is the latest user message that is not just tool results; the package is
  fetched the first time the router sees that turn and cached, and every later
  step of the same agent loop gets the *same* block again (otherwise the model
  would lose it after the first tool call and the prompt prefix would change).
* **Where**: at the start of that user message, never in the system prompt
  (changing the start of the conversation invalidates the engine's prompt cache).
  When a new turn starts, the previous turn's block is no longer sent.
* **How much**: ~12 % of the target model's context window.
* **What**: every note keeps its id, section, source, citations and, above all,
  its warning. Requirements are summarised; invalid specs are said, not hidden.
* **NDA**: an NDA project is served by the confidential engine, only to an
  ``nda`` client and a ``privado`` backend, checked before asking anything. Any
  ``[confidencial]`` answer is a refusal, never "no context, carry on", and so is
  any failure of the confidential engine. A normal-engine project headed for a
  backend that is not private is first checked against ck-hub's registry
  (``confidential_project``): confidential, or the hub can't be read, is a
  refusal. Other normal-engine failures let the request through without
  context, marked in the log.
"""
from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from backend.gateway.ck_client import ContextEngineError, ContextKernelClient
from backend.gateway.models import ApiFormat, GatewayClient, RouteTarget

DEFAULT_WINDOW = 32_768
BUDGET_SHARE = 0.12
MIN_BUDGET = 800
MAX_BUDGET = 12_000
CACHE_TTL_S = 6 * 3600
CACHE_MAX = 500
SPECS_TTL_S = 60
MAX_REQUIREMENT_LINES = 60

NDA_CLIENT_REFUSAL = (
    "[confidencial] El proyecto «{project}» es confidencial (NDA): su contexto solo se envía a clientes "
    "marcados NDA y a backends privados. Esta petición no cumple esas condiciones."
)


HUB_UNREADABLE_REFUSAL = (
    "[confidencial] No se pudo comprobar en ck-hub si el proyecto «{project}» es confidencial (NDA), y el backend "
    "pedido no es privado: no se envía su contexto. {detail}"
)
CONFIDENTIAL_ENGINE_FAILED = (
    "[confidencial] El motor de contexto confidencial no respondió para el proyecto «{project}»: la petición se "
    "detiene en lugar de seguir sin contexto. {detail}"
)


class StageRefusal(Exception):
    """The request must not go on (HTTP 403)."""


@dataclass
class StageResult:
    body: dict[str, Any]
    status: str  # "ok", "cache", "sin-turno", "error", "desactivado", "no-permitido"
    notes: int = 0
    detail: str = ""
    mode: str = ""  # the mode applied: "ligero" or "estricto"
    note_ids: tuple[str, ...] = ()  # the notes injected, for the client's citations (X-OmniLLm-Context-Notes)


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") in ("text", "input_text") and isinstance(p.get("text"), str)
        )
    return ""


def find_user_turn(body: dict[str, Any], fmt: ApiFormat) -> Optional[tuple[int, str]]:
    """Index and text of the latest real user message (not only tool results)."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return None
    for idx in range(len(messages) - 1, -1, -1):
        m = messages[idx]
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        content = m.get("content")
        if fmt == "anthropic" and isinstance(content, list):
            text = "\n".join(
                b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
            )
        else:
            text = _text_of(content)
        if text.strip():
            return idx, text.strip()
    return None


def inject(body: dict[str, Any], fmt: ApiFormat, idx: int, block: str) -> dict[str, Any]:
    """A copy of ``body`` with ``block`` at the start of message ``idx``."""
    out = dict(body)
    messages = list(body["messages"])
    msg = dict(messages[idx])
    content = msg.get("content")
    if isinstance(content, str) or content is None:
        msg["content"] = f"{block}\n\n{content or ''}"
    else:
        parts = list(content)
        insert_at = 0
        if fmt == "anthropic":
            # Tool results must stay first in a user message that answers tool calls.
            while insert_at < len(parts) and isinstance(parts[insert_at], dict) and parts[insert_at].get("type") == "tool_result":
                insert_at += 1
        parts.insert(insert_at, {"type": "text", "text": block})
        msg["content"] = parts
    messages[idx] = msg
    out["messages"] = messages
    return out


def budget_for(target: RouteTarget) -> int:
    window = target.context_window or DEFAULT_WINDOW
    return max(MIN_BUDGET, min(int(window * BUDGET_SHARE), MAX_BUDGET))


def format_package(project: str, package: dict[str, Any]) -> tuple[str, int]:
    items = [i for i in package.get("items") or [] if isinstance(i, dict)]
    lines = [
        f'<contexto-del-proyecto proyecto="{project}" fuente="Context Kernel">',
        "Contexto recuperado por el router para esta pregunta. Cita las notas por su id. "
        "Los avisos indican lo que no está verificado o puede estar desfasado.",
    ]
    if not items:
        lines.append("(No hay notas relevantes para esta pregunta.)")
    for it in items:
        head = f"### {it.get('note_id', '?')}"
        if it.get("section"):
            head += f" — {it['section']}"
        if it.get("granularity"):
            head += f" ({it['granularity']})"
        lines.append("")
        lines.append(head)
        if it.get("warning"):
            lines.append(f"Aviso: {it['warning']}")
        meta = []
        if it.get("source"):
            meta.append(f"Origen: {it['source']}")
        if it.get("citations"):
            meta.append("Citas: " + ", ".join(str(c) for c in it["citations"]))
        if meta:
            lines.append(" · ".join(meta))
        if it.get("content"):
            lines.append(str(it["content"]).strip())
    lines.append("</contexto-del-proyecto>")
    return "\n".join(lines), len(items)


def format_specs(project: str, reqs: Optional[dict[str, Any]], stds: Optional[dict[str, Any]]) -> str:
    lines: list[str] = []
    if reqs and reqs.get("status") in ("vigente", "no-valido"):
        attrs = f'proyecto="{project}" estado="{reqs.get("status")}"'
        if reqs.get("digest"):
            attrs += f' huella="{str(reqs["digest"])[:12]}"'
        lines.append(f"<requisitos-del-proyecto {attrs}>")
        if reqs.get("status") == "no-valido":
            lines.append("ATENCIÓN: las especificaciones del proyecto no son válidas: " + "; ".join(str(e) for e in reqs.get("errors") or []))
        lines.append("Todo cambio debe cumplir estos requisitos; cita sus ids.")
        count = 0
        for cap in reqs.get("capabilities") or []:
            for r in cap.get("requirements") or []:
                if count >= MAX_REQUIREMENT_LINES:
                    break
                scenarios = len(r.get("scenarios") or [])
                lines.append(f"- {r.get('id')}: {r.get('name')} ({scenarios} escenario{'s' if scenarios != 1 else ''})")
                count += 1
        total = int(reqs.get("count") or count)
        if total > count:
            lines.append(f"(y {total - count} más)")
        lines.append("</requisitos-del-proyecto>")
    if stds and stds.get("status") in ("vigente", "borrador", "no-valido"):
        lines.append(f'<perfil-tecnico proyecto="{project}" estado="{stds.get("status")}">')
        if stds.get("status") == "no-valido":
            lines.append("ATENCIÓN: el perfil técnico no es válido: " + "; ".join(str(e) for e in stds.get("errors") or []))
        for c in stds.get("components") or []:
            naming = ", ".join(f"{k}={v}" for k, v in (c.get("naming") or {}).items())
            runtime = f" ({c['runtime']})" if c.get("runtime") else ""
            lines.append(f"- {c.get('id')} [{c.get('path')}]: {c.get('language')}{runtime}" + (f"; nombres: {naming}" if naming else ""))
        for r in stds.get("rules") or []:
            lines.append(f"- Prohibido ({r.get('id')}): {r.get('description')}")
        lines.append("</perfil-tecnico>")
    return "\n".join(lines)


class ContextStage:
    def __init__(
        self,
        clients: Callable[[str], Optional[ContextKernelClient]],
        clock: Callable[[], float] = time.monotonic,
        *,
        confidential_project: Optional[Callable[[str], Awaitable[bool]]] = None,
        project_mode: Optional[Callable[[str], Awaitable[str]]] = None,
    ) -> None:
        """``clients(engine)`` gives the MCP client of the ``normal`` or ``confidencial`` engine, or None.

        ``confidential_project(project)`` says whether ck-hub marks the project NDA, raising
        ``ck_projects.HubUnavailable`` when it can't tell (``HubProjectFlags.is_confidential``).
        """
        self._clients = clients
        self._clock = clock
        self._confidential_project = confidential_project
        self._project_mode = project_mode
        self._blocks: "OrderedDict[str, tuple[float, str, int, tuple[str, ...]]]" = OrderedDict()
        self._specs: dict[tuple[str, str], tuple[float, str]] = {}

    def _cache_get(self, key: str) -> Optional[tuple[str, int, tuple[str, ...]]]:
        hit = self._blocks.get(key)
        if hit is None or hit[0] < self._clock():
            self._blocks.pop(key, None)
            return None
        self._blocks.move_to_end(key)
        return hit[1], hit[2], hit[3]

    def _cache_put(self, key: str, block: str, notes: int, note_ids: tuple[str, ...] = ()) -> None:
        self._blocks[key] = (self._clock() + CACHE_TTL_S, block, notes, note_ids)
        self._blocks.move_to_end(key)
        while len(self._blocks) > CACHE_MAX:
            self._blocks.popitem(last=False)

    async def _specs_block(self, ck: ContextKernelClient, engine: str, project: str) -> str:
        key = (engine, project)
        hit = self._specs.get(key)
        if hit and hit[0] > self._clock():
            return hit[1]
        reqs = await ck.call_tool("read_requirements", {"project": project})
        try:
            stds: Optional[dict[str, Any]] = await ck.call_tool("read_standards", {"project": project})
        except ContextEngineError as exc:
            if exc.confidential:
                raise
            stds = None
        block = format_specs(project, reqs, stds)
        self._specs[key] = (self._clock() + SPECS_TTL_S, block)
        return block

    async def apply(
        self,
        body: dict[str, Any],
        fmt: ApiFormat,
        client: GatewayClient,
        target: RouteTarget,
        requested: str = "",
        mode: str = "",
        confidential: bool = False,
    ) -> StageResult:
        """The project is the key's fixed ``ck_project`` or, without one, ``requested`` (the client's
        ``X-OmniLLm-Project``) when the key allows it (``ck_projects``); its engine is then the hub's call.

        ``mode`` is the client's ``X-OmniLLm-Context``: ``ligero`` (the context package), ``estricto`` (plus the
        requirements and the technical profile) or ``off``; without it, the key's ``ck_specs``. A project that fixes
        its mode in the hub (``context_mode``) wins, ``off`` included.

        ``confidential``: the request's text never goes to the normal engine, whose embeddings may be a cloud service.
        The confidential one serves normal projects too (those with local embeddings); if it can't, the request goes on
        without context (``sin-motor-local``)."""
        project = client.ck_project.strip()
        engine = client.ck_engine
        if not project:
            project = (requested or "").strip()
            if not project:
                return StageResult(body, "desactivado")
            if not client.allows_project(project):
                return StageResult(body, "no-permitido", detail=f"la clave {client.id} no tiene permitido el proyecto {project}")
            if self._confidential_project is None:
                raise StageRefusal(HUB_UNREADABLE_REFUSAL.format(project=project, detail="Sin registro del hub.").strip())
            try:
                nda = await self._confidential_project(project)
            except Exception as exc:  # fail closed: without the registry we don't know which engine may serve it
                raise StageRefusal(HUB_UNREADABLE_REFUSAL.format(project=project, detail=exc).strip()) from exc
            engine = "confidencial" if nda else "normal"
        if engine == "confidencial" and (not client.nda or target.privacy != "privado"):
            # Checked before asking the engine anything.
            raise StageRefusal(NDA_CLIENT_REFUSAL.format(project=project))
        private_text = confidential and engine == "normal"
        if private_text and not client.nda and self._confidential_project is None:
            return StageResult(body, "sin-motor-local", detail="Sin registro del hub: no se sabe si el proyecto es NDA.")
        if engine == "normal" and self._confidential_project is not None and (
            target.privacy != "privado" or (private_text and not client.nda)
        ):
            # The client's engine is configuration, not a guarantee (and the confidential engine would serve an NDA
            # project to a client that is not NDA): ask the hub (fail closed).
            try:
                nda = await self._confidential_project(project)
            except Exception as exc:  # HubUnavailable or anything unexpected: fail closed
                raise StageRefusal(HUB_UNREADABLE_REFUSAL.format(project=project, detail=exc).strip()) from exc
            if nda:
                raise StageRefusal(NDA_CLIENT_REFUSAL.format(project=project))
        effective = await self._effective_mode(project, mode, client)
        if effective == "off":
            return StageResult(body, "desactivado")
        turn = find_user_turn(body, fmt)
        if turn is None:
            return StageResult(body, "sin-turno")
        idx, text = turn
        consulted = "confidencial" if private_text else engine
        key = hashlib.sha256(
            f"{client.id}\x00{consulted}\x00{project}\x00{effective}\x00{idx}\x00{text}".encode("utf-8")
        ).hexdigest()
        cached = self._cache_get(key)
        if cached is not None:
            return StageResult(inject(body, fmt, idx, cached[0]), "cache", cached[1], mode=effective, note_ids=cached[2])

        ck = self._clients(consulted)
        if ck is None:
            if private_text:
                return StageResult(body, "sin-motor-local", detail="No hay motor confidencial, y el texto de una petición confidencial no va al normal.")
            if engine == "confidencial":
                raise StageRefusal(f"[confidencial] No hay motor de contexto confidencial configurado para el proyecto «{project}».")
            return StageResult(body, "error", detail="No hay motor de contexto configurado.")
        try:
            package = await ck.call_tool(
                "get_context", {"query": text, "token_budget": budget_for(target), "projects": [project]}
            )
            if package.get("confidencial"):
                # A normal engine leaves out confidential projects with a notice: that is a refusal too.
                raise ContextEngineError(f"[confidencial] {package['confidencial']}", confidential=True)
            ctx_block, notes = format_package(project, package)
            parts = [ctx_block]
            if effective == "estricto":
                specs = await self._specs_block(ck, consulted, project)
                if specs:
                    parts.append(specs)
        except ContextEngineError as exc:
            if private_text:
                # Not an NDA project (checked above), or an NDA client: the engine refused its cloud embeddings, or
                # failed. The text stays here, so the request can go on.
                return StageResult(body, "sin-motor-local", detail=str(exc))
            if exc.confidential:
                raise StageRefusal(str(exc)) from exc
            if engine == "confidencial":
                # Fail closed: an NDA project never goes on without its engine's answer.
                raise StageRefusal(CONFIDENTIAL_ENGINE_FAILED.format(project=project, detail=exc).strip()) from exc
            return StageResult(body, "error", detail=str(exc))
        block = "\n\n".join(parts)
        ids = tuple(
            str(i["note_id"]) for i in package.get("items") or [] if isinstance(i, dict) and i.get("note_id")
        )
        self._cache_put(key, block, notes, ids)
        return StageResult(inject(body, fmt, idx, block), "ok", notes, mode=effective, note_ids=ids)

    async def _effective_mode(self, project: str, requested: str, client: GatewayClient) -> str:
        """The project's fixed mode, else the client's, else the key's default. A hub that can't be read fixes
        nothing (the mode is the team's rule, not a confidentiality check: that one fails closed above)."""
        if self._project_mode is not None:
            try:
                fixed = await self._project_mode(project)
            except Exception:  # noqa: BLE001
                fixed = "libre"
            if fixed in ("ligero", "estricto"):
                return fixed
        clean = (requested or "").strip().lower()
        if clean in ("off", "0", "no", "false"):
            return "off"
        if clean in ("ligero", "estricto"):
            return clean
        return "estricto" if client.ck_specs else "ligero"

