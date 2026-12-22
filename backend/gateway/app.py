"""The gateway's own ASGI app: OpenAI-compatible inference only.

It runs on its own port, apart from OmniLLm's management API, so exposing it
never exposes engine launching, MCP, the agent or settings. Every request needs
a client key (``Authorization: Bearer omk_…``); browsers are refused.

In the Plataforma's service mode the router only listens on this machine and the Plataforma's gateway (``pasarela``)
is its door for everyone else: it authenticates each account with that account's key and forwards the request with
its own token (``OMNILLM_ROUTER_TOKEN``) and the account's name, NDA flag and projects (``X-Plataforma-*``). That is
the trusted branch of ``authenticate``; ``omk_`` keys keep working for the programs of this machine.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
from collections import deque
from typing import Any, AsyncIterator, Awaitable, Callable, Deque, Iterable, Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
from starlette.types import ASGIApp, Receive, Scope, Send

from backend.gateway.ck_client import ContextKernelClient
from backend.gateway.context_stage import ContextStage, StageRefusal
from backend.gateway import composite, fusion
from backend.gateway.models import (
    LOCAL_BACKEND_ID,
    PROJECT_ID_RE,
    ActiveEngine,
    ApiFormat,
    GatewayClient,
    RouteError,
    RouteTarget,
    same_engine_endpoint,
    validate_id,
)
from backend.gateway.routing import CONFIDENTIAL_HEADER, is_confidential, list_models, resolve_route
from backend.gateway.store import GatewayStore
from backend.gateway.self_hosts import own_ips
from backend.gateway.omniroute.claude_to_openai import ToolHistoryError, claude_to_openai_request
from backend.gateway.omniroute.claude_to_openai_response import ClaudeToOpenAIStream, claude_to_openai_response
from backend.gateway.omniroute.openai_to_claude import openai_to_claude_request
from backend.gateway.omniroute.openai_to_claude_response import (
    MalformedToolCallArgumentsError,
    OpenAIToClaudeStream,
    openai_to_claude_response,
)
from backend.gateway.translate import ANTHROPIC_VERSION, StreamTranslator, anthropic_messages_url, estimate_input_tokens
from backend.gateway.usage import PROJECT_HEADER, TokenCounter, UsageLedger, clean_project

#: The client's context mode for one request: `ligero`, `estricto` or `off` (a project may fix it in the hub).
CONTEXT_HEADER = "x-omnillm-context"
CONTEXT_NOTES_HEADER = "X-OmniLLm-Context-Notes"
from micro_harness.local_only import host_name, is_loopback_host

logger = logging.getLogger("omnillm.gateway")

MAX_BODY_BYTES = 32 * 1024 * 1024
UPSTREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0)
PROXIED_PATHS = ("chat/completions", "completions", "embeddings")

#: The Plataforma's gateway in front of the router (service mode): its token, and the account it authenticated with
#: that account's key, the account's NDA flag (``0``/``1``) and its projects (``*``, ids separated by commas, or empty).
PLATFORM_TOKEN_HEADER = "x-plataforma-token"
PLATFORM_ACCOUNT_HEADER = "x-plataforma-cuenta"
PLATFORM_NDA_HEADER = "x-plataforma-nda"
PLATFORM_PROJECTS_HEADER = "x-plataforma-proyectos"
PLATFORM_HEADERS = (PLATFORM_TOKEN_HEADER, PLATFORM_ACCOUNT_HEADER, PLATFORM_NDA_HEADER, PLATFORM_PROJECTS_HEADER)
#: The Plataforma's own router clients (its agent and the Asesor), with their own ``omk_`` keys: never an account.
INTERNAL_CLIENTS = frozenset({"microharness", "asesor"})
#: Shortest ``router_token`` that turns the trusted branch on.
MIN_ROUTER_TOKEN_LENGTH = 32
PLATFORM_REFUSAL = (
    "Petición no válida para el router: no viene de la pasarela de la Plataforma o sus cabeceras X-Plataforma-* "
    "no son válidas."
)

ProgressFn = Callable[..., None]
CompleteFn = Callable[..., None]


def openai_error(status: int, code: str, message: str) -> JSONResponse:
    err_type = "invalid_request_error" if status < 500 else "server_error"
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": err_type, "code": code}})


_ANTHROPIC_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    429: "rate_limit_error",
}


def anthropic_error(status: int, message: str) -> JSONResponse:
    err_type = _ANTHROPIC_ERROR_TYPES.get(status, "api_error")
    return JSONResponse(status_code=status, content={"type": "error", "error": {"type": err_type, "message": message}})


def upstream_error_message(data: Any, raw: bytes) -> str:
    """The message inside an OpenAI or Anthropic error body, or the raw text."""
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if isinstance(err, str):
            return err
    return raw.decode("utf-8", "replace")[:500] or "respuesta vacía"


class GatewayGuardMiddleware:
    """Refuse browsers and unexpected ``Host`` headers (DNS rebinding).

    Loopback, this machine's IPs when listening beyond loopback (``self_hosts.own_ips``) and the configured names
    (``allowed_hosts``) are accepted; in the Plataforma's service mode, loopback only (``create_gateway_app``)."""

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


def backend_auth_headers(target: RouteTarget, headers: dict[str, str]) -> None:
    """The backend's own key (never the client's), as its API wants it."""
    if not target.api_key:
        return
    if target.api_format == "anthropic" and target.auth != "bearer":
        headers["x-api-key"] = target.api_key
    else:  # OpenAI-compatible APIs, and Anthropic-format APIs that take a bearer key (OpenCode)
        headers["Authorization"] = f"Bearer {target.api_key}"


def _bearer(request: Request) -> str:
    auth = request.headers.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("x-api-key", "").strip()


def parse_platform_projects(raw: str) -> Optional[list[str]]:
    """``X-Plataforma-Proyectos``: ``*``, project ids separated by commas, or empty (none). None if one is not an id."""
    out: list[str] = []
    for piece in (raw or "").split(","):
        name = piece.strip()
        if not name:
            continue
        if name != "*" and not PROJECT_ID_RE.fullmatch(name):
            return None
        if name not in out:
            out.append(name)
    return out


def platform_account(request: Request, router_token: str) -> Optional[GatewayClient]:
    """The account the Plataforma's gateway vouches for, as a client that is never stored; None when the token is
    wrong or a ``X-Plataforma-*`` header is missing, repeated or invalid. ``router_token`` "" = no trusted branch."""
    if not router_token:
        return None
    values = {name: request.headers.getlist(name) for name in PLATFORM_HEADERS}
    if any(len(v) > 1 for v in values.values()):
        return None

    def one(name: str) -> str:
        return values[name][0] if values[name] else ""

    if not hmac.compare_digest(one(PLATFORM_TOKEN_HEADER).encode("utf-8"), router_token.encode("utf-8")):
        return None
    account = one(PLATFORM_ACCOUNT_HEADER)
    try:
        # As sent: an account that only passes once normalised ("Ana", "ana.b") is not one the router may name.
        if not account or account in INTERNAL_CLIENTS or validate_id(account) != account:
            return None
    except ValueError:
        return None
    nda = one(PLATFORM_NDA_HEADER)
    if nda not in ("0", "1"):
        return None
    projects = parse_platform_projects(one(PLATFORM_PROJECTS_HEADER))
    if projects is None:
        return None
    return GatewayClient(id=account, name=account, person=account, nda=nda == "1", ck_projects=projects)


def create_gateway_app(
    store: GatewayStore,
    active_engine: Callable[[], Optional[ActiveEngine]],
    *,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    on_local_progress: Optional[ProgressFn] = None,
    on_local_complete: Optional[CompleteFn] = None,
    context_stage: Optional[ContextStage] = None,
    confidential_project: Optional[Callable[[str], Awaitable[bool]]] = None,
    usage: Optional[UsageLedger] = None,
    project_mode: Optional[Callable[[str], Awaitable[str]]] = None,
    nda_project: Optional[Callable[[str], Awaitable[bool]]] = None,
    service: bool = False,
    router_token: str = "",
) -> FastAPI:
    """Build the gateway app.

    ``transport`` lets tests replace the upstream network; ``on_local_*`` feed
    OmniLLm's telemetry with the requests served by the local engine;
    ``confidential_project`` asks ck-hub whether a project is NDA (see ``ContextStage``);
    ``usage`` keeps one row per request (tokens and cost, never the text: ``backend.gateway.usage``);
    ``nda_project(project)`` says whether a request naming that project (the key's or ``X-OmniLLm-Project``) must
    only reach private backends, like a confidential one (``HubProjectFlags.forces_private``).

    ``service`` (the Plataforma's service mode): only loopback ``Host`` headers, and, with a ``router_token`` of at
    least 32 characters (``OMNILLM_ROUTER_TOKEN``), the trusted branch for the Plataforma's gateway
    (``platform_account``). Without that branch any ``X-Plataforma-*`` header is refused.
    """
    trusted_token = (router_token or "").strip()
    if not service or len(trusted_token) < MIN_ROUTER_TOKEN_LENGTH:
        trusted_token = ""

    async def forced_private(project: str) -> bool:
        if not project or nda_project is None:
            return False
        try:
            return bool(await nda_project(project))
        except Exception:  # noqa: BLE001 - fail closed
            return True
    app = FastAPI(title="OmniLLm Router", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        GatewayGuardMiddleware,
        # Service mode: loopback only (everyone else comes through the Plataforma's gateway).
        allowed_hosts=(lambda: []) if service else (
            lambda: [store.get_config().host, *store.get_config().allowed_hosts, *own_ips(store.get_config().host)]
        ),
    )
    recent: Deque[dict[str, Any]] = deque(maxlen=200)
    app.state.recent = recent
    app.state.usage = usage

    # One MCP client (and session) per configured engine, rebuilt when its URL or token changes.
    ck_clients: dict[str, tuple[tuple[str, str], ContextKernelClient]] = {}

    def ck_client(engine: str) -> Optional[ContextKernelClient]:
        settings = store.get_context_settings()
        url = settings.confidential_url if engine == "confidencial" else settings.normal_url
        if not url:
            return None
        if engine == "confidencial" and same_engine_endpoint(url, settings.normal_url):
            # Stored before the check in the management API: the normal engine is no NDA engine.
            return None
        ident = (url, store.context_token(engine))
        cached = ck_clients.get(engine)
        if cached is None or cached[0] != ident:
            ck_clients[engine] = (ident, ContextKernelClient(url, ident[1], transport=transport))
        return ck_clients[engine][1]

    stage = context_stage or ContextStage(ck_client, confidential_project=confidential_project, project_mode=project_mode)
    app.state.context_stage = stage
    app.state.ck_client = ck_client

    def fail(fmt: ApiFormat, status: int, code: str, message: str) -> JSONResponse:
        return anthropic_error(status, message) if fmt == "anthropic" else openai_error(status, code, message)

    def authenticate(request: Request, fmt: ApiFormat = "openai") -> GatewayClient | JSONResponse:
        if any(name in request.headers for name in PLATFORM_HEADERS):
            # The Plataforma's gateway vouches for an account: never tried as an omk_ key, never a saved client.
            account = platform_account(request, trusted_token)
            if account is None:
                return fail(fmt, 401, "platform_auth_failed", PLATFORM_REFUSAL)
            request.state.platform_account = True
            return account
        client = store.authenticate(_bearer(request))
        if client is None:
            return fail(fmt, 401, "invalid_api_key", "Clave del router no válida o ausente (Authorization: Bearer omk_… o x-api-key).")
        return client

    async def request_scope(request: Request, client: GatewayClient) -> tuple[str, bool]:
        """The project a request names, and whether it is confidential: an NDA client, the header (which can only
        tighten) or an NDA project. A Plataforma account naming a project it is not allowed is confidential without
        asking the hub: the same answer for every such name, so none tells which projects exist or are NDA."""
        confidential = is_confidential(client.nda, request.headers.get(CONFIDENTIAL_HEADER))
        # The key's project wins; otherwise the one the client names (its agent's workspace, say).
        project = client.ck_project or clean_project(request.headers.get(PROJECT_HEADER, ""))
        if getattr(request.state, "platform_account", False) and project and not client.allows_project(project):
            return project, True
        # An NDA project's request only reaches private backends, whatever the client asks or its key allows.
        if not confidential and await forced_private(project):
            confidential = True
        return project, confidential

    def record(
        client: GatewayClient,
        target: Optional[RouteTarget],
        model: str,
        confidential: bool,
        status: int,
        t0: float,
        inbound: ApiFormat = "openai",
        context: str = "",
        counter: Optional[TokenCounter] = None,
        project: str = "",
        estimate_body: Optional[dict[str, Any]] = None,
        role: str = "",
    ) -> None:
        # Metadata only: prompts and answers are never logged.
        prompt, cached, output, estimated = counter.totals() if counter else (0, 0, 0, False)
        if estimated and not prompt and estimate_body is not None:
            prompt = estimate_input_tokens(estimate_body)  # a stream without usage: ~4 characters per token
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        settings = store.get_usage_settings()
        cost = store.tariff_for(target.backend_id).cost(prompt, cached, output, ms) if target and status < 400 else 0.0
        entry = {
            "ts": time.time(),
            "client": client.id,
            "person": client.person,
            "project": project,
            "model": model,
            "backend": target.backend_id if target else "",
            "privacy": target.privacy if target else "",
            "confidential": confidential,
            "status": status,
            "ms": ms,
            "api": (inbound if not target or target.api_format == inbound else f"{inbound}→{target.api_format}")
            + (f"·{role}" if role else ""),
            "context": context,
            "prompt_tokens": prompt,
            "output_tokens": output,
            "cache_read_tokens": cached,
            "estimated": estimated,
            "cost": cost,
            "currency": settings.currency,
        }
        recent.append(entry)
        logger.info("gateway %s", json.dumps(entry, ensure_ascii=False))
        if usage is not None:
            try:
                usage.add({**entry, "client_id": client.id, "client_name": client.name})
            except Exception:  # noqa: BLE001 - the ledger never fails a request
                logger.exception("gateway: no se pudo registrar el uso")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/omnillm/client")
    async def whoami(request: Request) -> Any:
        """Who this key is: an agent on another machine checks it is an NDA client (``nda``: only private backends,
        whatever it asks) before sending confidential material."""
        client = authenticate(request)
        if isinstance(client, JSONResponse):
            return client
        projects = ([client.ck_project] if client.ck_project else []) + [p for p in client.ck_projects if p != client.ck_project]
        # `context_projects`: the projects whose context this router adds to the client's turns (its agent then
        # doesn't add it too). "*" = any project the client names.
        return {"object": "omnillm.client", "id": client.id, "nda": bool(client.nda), "context_projects": projects}

    @app.get("/v1/models")
    async def models(request: Request) -> Any:
        client = authenticate(request)
        if isinstance(client, JSONResponse):
            return client
        _, confidential = await request_scope(request, client)  # an NDA project: only the private models are offered
        entries = list_models(confidential=confidential, backends=store.list_backends(), engine=active_engine(),
                              routes=store.list_routes())
        return {
            "object": "list",
            "data": [
                {
                    "id": e.id,
                    "object": "model",
                    "created": 0,
                    "owned_by": e.owned_by,
                    "omnillm": {"backend": e.backend_id, "privacy": e.privacy, "alias_of": e.alias_of,
                                **({"route": e.route} if e.route else {})},
                }
                for e in entries
            ],
        }

    async def read_json(request: Request) -> dict[str, Any] | tuple[int, str, str]:
        raw = await request.body()
        if len(raw) > MAX_BODY_BYTES:
            return 413, "request_too_large", "La petición supera el tamaño máximo del router."
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            return 400, "invalid_json", "El cuerpo no es JSON válido."
        if not isinstance(body, dict):
            return 400, "invalid_json", "El cuerpo debe ser un objeto JSON."
        return body

    async def panel_call(
        client: GatewayClient, target: RouteTarget, body: dict[str, Any]
    ) -> tuple[fusion.Draft, int, Optional[TokenCounter], dict[str, Any], Optional[dict[str, Any]]]:
        """One fusion call: an OpenAI chat body sent without streaming; its answer as a draft and in OpenAI format."""
        headers = {"Content-Type": "application/json", "Accept": "application/json", **target.extra_headers}
        backend_auth_headers(target, headers)
        connection_id = f"{target.backend_id}:{client.id}"
        tool_name_map: Optional[dict[str, str]] = None
        try:
            if target.api_format == "anthropic":
                url = anthropic_messages_url(target.base_url)
                headers["anthropic-version"] = ANTHROPIC_VERSION
                upstream_body = openai_to_claude_request(
                    body, target.upstream_model, stream=False, provider=target.backend_id,
                    connection_id=connection_id, options={"system_cache_ttl": None},
                )
                tool_name_map = upstream_body.pop("_tool_name_map", None)
            else:
                url = f"{target.base_url}/chat/completions"
                upstream_body = {**body, "model": target.upstream_model}
        except Exception as exc:  # noqa: BLE001 - a request this backend can't take: one failed draft
            return fusion.Draft(target.public_model, error=f"petición no traducible: {exc}"), 400, None, body, None
        try:
            async with httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT, transport=transport, follow_redirects=False) as http:
                r = await http.post(url, content=json.dumps(upstream_body).encode("utf-8"), headers=headers)
        except httpx.HTTPError as exc:
            return fusion.Draft(target.public_model, error=f"backend inalcanzable: {type(exc).__name__}"), 502, None, upstream_body, None
        content = r.content
        try:
            data = json.loads(content or b"{}")
        except ValueError:
            data = None
        if r.status_code >= 400:
            return fusion.Draft(target.public_model, error=upstream_error_message(data, content)), r.status_code, None, upstream_body, None
        counter = TokenCounter(target.api_format)
        counter.json_answer(content)
        if target.api_format == "anthropic" and isinstance(data, dict):
            try:
                data = claude_to_openai_response(
                    data, target.public_model, provider=target.backend_id, connection_id=connection_id, tool_name_map=tool_name_map
                )
            except Exception as exc:  # noqa: BLE001
                return fusion.Draft(target.public_model, error=str(exc)), 502, counter, upstream_body, None
        answer = data if isinstance(data, dict) else None
        return fusion.draft_from_answer(target.public_model, data), r.status_code, counter, upstream_body, answer

    async def proxy(inbound: ApiFormat, path: str, request: Request) -> Response:
        """Route one request; ``inbound`` is the API the client speaks, ``path`` its endpoint."""
        t0 = time.perf_counter()
        client = authenticate(request, inbound)
        if isinstance(client, JSONResponse):
            return client
        project, confidential = await request_scope(request, client)

        parsed = await read_json(request)
        if isinstance(parsed, tuple):
            record(client, None, "", confidential, parsed[0], t0, inbound, project=project)
            return fail(inbound, *parsed)
        body = parsed

        model = str(body.get("model") or "")
        # Composite routes (fusion/…, fallback/…): every member is resolved, and NDA-checked, before any call.
        try:
            spec = composite.parse(model, body, store.list_routes())
        except RouteError as exc:
            record(client, None, model, confidential, exc.status, t0, inbound, project=project)
            return fail(inbound, exc.status, exc.code, exc.message)
        if spec is not None:
            body = composite.strip(body)
        backends, engine = store.list_backends(), active_engine()
        candidates: list[RouteTarget] = []     # fallback: in order; otherwise just the target
        panel_targets: list[RouteTarget] = []  # fusion
        unresolved: list[str] = []             # members that can't be routed now (engine down, model gone…)
        try:
            if spec is None:
                target = resolve_route(model, confidential=confidential, backends=backends, engine=engine)
                candidates = [target]
            else:
                if spec.kind == "fusion" and (inbound != "openai" or path != "chat/completions"):
                    raise RouteError(400, "unsupported_endpoint", "El modo fusion solo está disponible en /v1/chat/completions.")
                first_error: Optional[RouteError] = None
                members: list[RouteTarget] = []
                for name in spec.models:
                    try:
                        members.append(resolve_route(name, confidential=confidential, backends=backends, engine=engine))
                    except RouteError as exc:
                        if exc.status == 403:
                            raise  # NDA: one public member refuses the whole request, never a silent skip
                        unresolved.append(name)
                        first_error = first_error or exc
                        logger.warning("gateway %s: %s no disponible: %s", spec.name, name, exc.message)
                if spec.kind == "fusion":
                    panel_targets = members
                    target = resolve_route(spec.synthesizer, confidential=confidential, backends=backends, engine=engine)
                    candidates = [target]
                else:
                    if not members:
                        assert first_error is not None
                        raise first_error
                    candidates = members
                    target = members[0]
        except RouteError as exc:
            record(client, None, model, confidential, exc.status, t0, inbound, project=project)
            return fail(inbound, exc.status, exc.code, exc.message)
        if spec is None:
            ledger_model, role = model, ""
        elif spec.kind == "fusion":
            ledger_model, role = spec.synthesizer, fusion.SYNTH_ROLE
        else:
            ledger_model, role = target.public_model, composite.FALLBACK_ROLE

        # Context Kernel: the project's context and specs on the user's turn (contract v0.1).
        ctx_note = ""
        ctx_note_ids = ""
        if (client.ck_project or project) and path in ("chat/completions", "messages"):
            stage_target = target
            every = [*candidates, *panel_targets]
            if len(every) > 1:
                # The context may reach every member: checked against the least private one, sized for the
                # smallest window.
                windows = [t.context_window for t in every if t.context_window]
                stage_target = target.model_copy(update={
                    "privacy": "privado" if all(t.privacy == "privado" for t in every) else "publico",
                    "context_window": min(windows) if windows else target.context_window,
                })
            try:
                staged = await stage.apply(
                    body, inbound, client, stage_target, requested=project, mode=request.headers.get(CONTEXT_HEADER, "")
                )
            except StageRefusal as exc:
                record(client, target, model, confidential, 403, t0, inbound, context="rechazado", project=project)
                return fail(inbound, 403, "confidential_violation", str(exc))
            body = staged.body
            ctx_note_ids = ",".join(
                n for n in staged.note_ids if n.isascii() and "," not in n and n.isprintable()
            )[:4000]
            ctx_note = staged.status + (
                f" · {staged.notes} notas · {staged.mode}" if staged.status in ("ok", "cache") else ""
            )
            if staged.detail:
                logger.warning("gateway context: %s", staged.detail)

        route_headers: dict[str, str] = {}
        def context_headers() -> dict[str, str]:
            out: dict[str, str] = {}
            if ctx_note:
                out["X-OmniLLm-Contexto"] = ctx_note.replace("·", "-")
            if ctx_note_ids:
                # The notes the client's agent may cite (its strict mode only accepts citations of delivered notes).
                out[CONTEXT_NOTES_HEADER] = ctx_note_ids
            return out

        def answer_in_hand(data: dict[str, Any], by: RouteTarget) -> Response:
            """A fusion answer already received (the solver's, approved or calling tools), as the client asked it."""
            headers = {"X-OmniLLm-Backend": by.backend_id, "X-OmniLLm-Privacy": by.privacy, **route_headers, **context_headers()}
            out = {**data, "model": model}
            if body.get("stream"):
                include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
                return Response(fusion.answer_as_sse(out, model, include_usage), media_type="text/event-stream", headers=headers)
            return JSONResponse(out, headers=headers)

        async def call_and_record(t: RouteTarget, b: dict[str, Any], role_name: str) -> tuple[fusion.Draft, Optional[dict[str, Any]]]:
            p0 = time.perf_counter()
            draft, status, counter, sent, data = await panel_call(client, t, b)
            record(client, t, t.public_model, confidential, status, p0, inbound, ctx_note,
                   counter=counter, project=project, estimate_body=sent, role=role_name)
            if draft.error:
                logger.warning("gateway fusion: %s falló: %s", t.public_model, draft.error[:300])
            return draft, data

        def no_answer(drafts_failed: list[fusion.Draft]) -> JSONResponse:
            record(client, target, ledger_model, confidential, 502, t0, inbound, ctx_note, project=project, role=role)
            detail = "; ".join([f"{n}: no disponible" for n in unresolved] + [f"{d.model}: {d.error[:200]}" for d in drafts_failed])
            return fail(inbound, 502, "fusion_panel_failed", f"Ningún modelo de la fusion respondió ({detail}).")

        if spec is not None and spec.kind == "fusion" and spec.mode == "revision":
            # Solve → review → fix. The first model that answers is the solver; the ones after it review.
            solver: Optional[RouteTarget] = None
            answer: Optional[fusion.Draft] = None
            answer_data: Optional[dict[str, Any]] = None
            failed_drafts: list[fusion.Draft] = []
            reviewers: list[RouteTarget] = []
            sbody = fusion.solver_body(body)
            for idx, cand in enumerate(panel_targets):
                draft, data = await call_and_record(cand, sbody, fusion.SOLVER_ROLE)
                if not draft.error and data is not None:
                    solver, answer, answer_data, reviewers = cand, draft, data, panel_targets[idx + 1:]
                    break
                failed_drafts.append(draft)
            failed = unresolved + [d.model for d in failed_drafts]
            if failed:
                route_headers[fusion.FUSION_FAILED_HEADER] = ",".join(failed)
            if solver is None or answer is None or answer_data is None:
                return no_answer(failed_drafts)
            route_headers[fusion.FUSION_HEADER] = solver.public_model
            if answer.tool_calls or not answer.text or not reviewers:
                # An agent's tool step (or nobody left to review): the solver's answer as is.
                route_headers[fusion.FUSION_STEP_HEADER] = "herramientas" if answer.tool_calls else "sin-revision"
                return answer_in_hand(answer_data, solver)
            rbody = fusion.review_body(body, answer, spec.panel_max_tokens)
            reviews = [d for d, _ in await asyncio.gather(*(call_and_record(t, rbody, fusion.REVIEW_ROLE) for t in reviewers))]
            done = [r for r in reviews if r.ok]
            failed += [r.model for r in reviews if not r.ok]
            if failed:
                route_headers[fusion.FUSION_FAILED_HEADER] = ",".join(failed)
            route_headers[fusion.FUSION_HEADER] = ",".join([solver.public_model, *(r.model for r in done)])
            objections = [r for r in done if not fusion.is_approved(r)]
            if not objections:
                route_headers[fusion.FUSION_STEP_HEADER] = "aprobado" if done else "sin-revision"
                return answer_in_hand(answer_data, solver)
            # The solver fixes its own answer (its conversation and answer are in its backend's cache), unless the
            # route names another reviser.
            reviser = target if spec.synthesizer_named else solver
            body = fusion.fix_body(body, answer, objections, reviser.upstream_model)
            target, candidates = reviser, [reviser]
            ledger_model, role = reviser.public_model, fusion.FIX_ROLE
            route_headers[fusion.FUSION_STEP_HEADER] = "corregido"
            t0 = time.perf_counter()  # the fix's row measures its own call (time-priced tariffs)
        elif spec is not None and spec.kind == "fusion":
            if not spec.every_turn and not fusion.is_user_turn(body):
                # An agent continuing after a tool result: the synthesizer alone, without a panel.
                role = fusion.DIRECT_ROLE
                route_headers[fusion.FUSION_STEP_HEADER] = "directo"
            else:
                pbody = fusion.panel_body(body, spec.panel_max_tokens)
                drafts = [d for d, _ in await asyncio.gather(*(call_and_record(pt, pbody, fusion.PANEL_ROLE) for pt in panel_targets))]
                good = [d.model for d in drafts if d.ok]
                failed = unresolved + [d.model for d in drafts if not d.ok]
                if not good:
                    return no_answer([d for d in drafts if not d.ok])
                route_headers[fusion.FUSION_HEADER] = ",".join(good)
                route_headers[fusion.FUSION_STEP_HEADER] = "panel"
                if failed:
                    route_headers[fusion.FUSION_FAILED_HEADER] = ",".join(failed)
                body = fusion.synth_body(body, drafts, spec.synthesizer)
                t0 = time.perf_counter()  # the synthesizer's row measures its own call (time-priced tariffs)

        stream = bool(body.get("stream"))
        fallback = spec is not None and spec.kind == "fallback"
        skipped: list[str] = list(unresolved)

        def prepare(target: RouteTarget) -> tuple[str, dict[str, str], dict[str, Any], Optional[dict[str, str]]]:
            """URL, headers and body of the upstream request; :class:`RouteError` if this backend can't take it."""
            headers = {"Content-Type": "application/json", "Accept": request.headers.get("accept", "application/json")}
            headers.update(target.extra_headers)
            backend_auth_headers(target, headers)
            tool_name_map: Optional[dict[str, str]] = None
            if target.api_format == "anthropic":
                if inbound == "openai" and path != "chat/completions":
                    raise RouteError(400, "unsupported_endpoint", f"El backend '{target.backend_name}' (Anthropic) no ofrece /v1/{path}.")
                url = anthropic_messages_url(target.base_url)
                headers["anthropic-version"] = request.headers.get("anthropic-version") or ANTHROPIC_VERSION
                if inbound == "anthropic" and request.headers.get("anthropic-beta"):
                    headers["anthropic-beta"] = request.headers["anthropic-beta"]
                if inbound == "anthropic":
                    upstream_body = {**body, "model": target.upstream_model}
                else:
                    upstream_body = openai_to_claude_request(
                        body,
                        target.upstream_model,
                        stream=stream,
                        provider=target.backend_id,
                        # Signed Claude thinking is replayed only to the same backend for the same client.
                        connection_id=f"{target.backend_id}:{client.id}",
                        # 5-minute cache markers: 1-hour writes cost twice the input price.
                        options={"system_cache_ttl": None},
                    )
                    tool_name_map = upstream_body.pop("_tool_name_map", None)
            else:
                upstream_path = "chat/completions" if inbound == "anthropic" else path
                url = f"{target.base_url}/{upstream_path}"
                if inbound == "anthropic":
                    try:
                        upstream_body = claude_to_openai_request(
                            body,
                            target.upstream_model,
                            stream=stream,
                            # Anthropic server tools (web search…) can't run on another backend.
                            options={"drop_server_web_search": True, "reasoning_content_echo": target.reasoning_content_echo},
                        )
                    except ToolHistoryError as exc:
                        raise RouteError(400, "invalid_request", str(exc)) from exc
                    if stream:
                        upstream_body["stream_options"] = {"include_usage": True}
                else:
                    upstream_body = {**body, "model": target.upstream_model}
            return url, headers, upstream_body, tool_name_map

        def fallback_headers(target: RouteTarget) -> dict[str, str]:
            """Which model answered (or failed last) and which were skipped, on every fallback answer."""
            if not fallback:
                return {}
            out = {composite.FALLBACK_HEADER: target.public_model}
            if skipped:
                out[composite.FALLBACK_SKIPPED_HEADER] = ",".join(skipped)
            return out

        def failed_with_headers(target: RouteTarget, status: int, code: str, message: str) -> JSONResponse:
            resp = fail(inbound, status, code, message)
            resp.headers.update(fallback_headers(target))
            return resp

        # One attempt per candidate: a fallback moves on before the client has received a single byte.
        for i, target in enumerate(candidates):
            last = i == len(candidates) - 1
            if i:
                t0 = time.perf_counter()
            if fallback:
                ledger_model = target.public_model
            try:
                url, headers, upstream_body, tool_name_map = prepare(target)
            except RouteError as exc:
                if not last:
                    record(client, target, ledger_model, confidential, exc.status, t0, inbound, ctx_note,
                           project=project, role=composite.FALLBACK_FAILED_ROLE)
                    skipped.append(target.public_model)
                    continue
                record(client, target, ledger_model, confidential, exc.status, t0, inbound, ctx_note, project=project, role=role)
                return failed_with_headers(target, exc.status, exc.code, exc.message)
            http = httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT, transport=transport, follow_redirects=False)
            try:
                upstream_req = http.build_request("POST", url, content=json.dumps(upstream_body).encode("utf-8"), headers=headers)
                upstream = await http.send(upstream_req, stream=True)
            except httpx.HTTPError as exc:
                await http.aclose()
                if fallback and not last:
                    record(client, target, ledger_model, confidential, 502, t0, inbound, ctx_note,
                           project=project, role=composite.FALLBACK_FAILED_ROLE)
                    logger.warning("gateway fallback: %s inalcanzable (%s)", target.public_model, type(exc).__name__)
                    skipped.append(target.public_model)
                    continue
                record(client, target, ledger_model, confidential, 502, t0, inbound, ctx_note, project=project, role=role)
                return failed_with_headers(
                    target, 502, "upstream_unreachable", f"No se pudo contactar con el backend '{target.backend_name}': {type(exc).__name__}."
                )
            if fallback and not last and upstream.status_code in composite.RETRY_STATUSES:
                await upstream.aclose()
                await http.aclose()
                record(client, target, ledger_model, confidential, upstream.status_code, t0, inbound, ctx_note,
                       project=project, role=composite.FALLBACK_FAILED_ROLE)
                logger.warning("gateway fallback: %s respondió %s", target.public_model, upstream.status_code)
                skipped.append(target.public_model)
                continue
            break
        route_headers.update(fallback_headers(target))
        outbound: ApiFormat = target.api_format
        connection_id = f"{target.backend_id}:{client.id}"

        resp_headers = {"X-OmniLLm-Backend": target.backend_id, "X-OmniLLm-Privacy": target.privacy, **route_headers}
        if ctx_note:
            resp_headers["X-OmniLLm-Contexto"] = ctx_note.replace("·", "-")
        if ctx_note_ids:
            # The notes the client's agent may cite (its strict mode only accepts citations of delivered notes).
            resp_headers[CONTEXT_NOTES_HEADER] = ctx_note_ids
        translated = inbound != outbound
        ok = upstream.status_code < 400
        streaming = stream and ok
        # Options for the OpenAI → Anthropic answer (Anthropic clients on OpenAI-compatible backends).
        claude_answer_options = {
            "client_tools": body.get("tools") if inbound == "anthropic" else None,
            "requested_thinking": bool(body.get("thinking")) if inbound == "anthropic" else None,
            # Local engines often put <think>…</think> in the content.
            "parse_think_tags": True if target.backend_id == LOCAL_BACKEND_ID else None,
            "provider": target.backend_id,
        }

        # Tokens as the backend reports them, in its own format, for the usage ledger (every backend).
        counter = TokenCounter(outbound) if ok else None
        meter: Optional[UsageMeter] = None
        if target.backend_id == LOCAL_BACKEND_ID and path != "embeddings" and ok:
            meter = UsageMeter(on_local_progress, on_local_complete)

        if streaming:
            translator: Optional[StreamTranslator] = None
            if translated and inbound == "openai":
                include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
                translator = StreamTranslator(
                    "openai",
                    ClaudeToOpenAIStream(
                        model,
                        include_usage=include_usage,
                        provider=target.backend_id,
                        connection_id=connection_id,
                        tool_name_map=tool_name_map,
                    ),
                    public_model=model,
                )
            elif translated:
                translator = StreamTranslator("anthropic", OpenAIToClaudeStream(model, options=claude_answer_options), public_model=model)

            async def close() -> None:
                await upstream.aclose()
                await http.aclose()

            async def relay() -> AsyncIterator[bytes]:
                async for chunk in upstream.aiter_bytes():  # decoded: content-encoding is not forwarded
                    if meter is not None:
                        meter.feed(chunk)
                    if counter is not None:
                        counter.feed(chunk)
                    if translator is not None:
                        out = translator.feed(chunk)
                        if out:
                            yield out
                    else:
                        yield chunk
                if translator is not None:
                    tail = translator.finish()
                    if tail:
                        yield tail
                if meter is not None:
                    meter.finish()
                # Recorded at the end, so `ms` is the whole answer and not just the headers.
                record(client, target, ledger_model, confidential, upstream.status_code, t0, inbound, ctx_note,
                       counter=counter, project=project, estimate_body=upstream_body, role=role)

            media_type = "text/event-stream" if translated else upstream.headers.get("content-type", "text/event-stream")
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
        if counter is not None:
            counter.json_answer(content)
        record(client, target, ledger_model, confidential, upstream.status_code, t0, inbound, ctx_note,
               counter=counter, project=project, estimate_body=upstream_body, role=role)
        if meter is not None:
            meter.json_answer(content)
            meter.finish()

        if not translated:
            return Response(
                content=content,
                status_code=upstream.status_code,
                media_type=upstream.headers.get("content-type", "application/json"),
                headers=resp_headers,
            )
        try:
            data = json.loads(content or b"{}")
        except ValueError:
            data = None
        if not ok or not isinstance(data, dict):
            message = upstream_error_message(data, content)
            resp = fail(inbound, upstream.status_code if not ok else 502, "upstream_error", f"Backend '{target.backend_name}': {message}")
            resp.headers.update(resp_headers)
            return resp
        try:
            if inbound == "openai":
                out = claude_to_openai_response(
                    data, model, provider=target.backend_id, connection_id=connection_id, tool_name_map=tool_name_map
                )
            else:
                out = openai_to_claude_response(data, model, options=claude_answer_options)
        except MalformedToolCallArgumentsError as exc:
            resp = fail(inbound, 502, "upstream_error", f"Backend '{target.backend_name}': {exc}")
            resp.headers.update(resp_headers)
            return resp
        out["model"] = model  # the client sees the name it asked for
        return JSONResponse(out, status_code=upstream.status_code, headers=resp_headers)

    for proxied in PROXIED_PATHS:
        async def handler(request: Request, _p: str = proxied) -> Response:
            return await proxy("openai", _p, request)

        app.add_api_route(f"/v1/{proxied}", handler, methods=["POST"])

    @app.post("/v1/messages")
    async def messages(request: Request) -> Response:
        return await proxy("anthropic", "messages", request)

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request) -> Response:
        client = authenticate(request, "anthropic")
        if isinstance(client, JSONResponse):
            return client
        parsed = await read_json(request)
        if isinstance(parsed, tuple):
            return fail("anthropic", *parsed)
        return JSONResponse({"input_tokens": estimate_input_tokens(parsed)})

    return app
