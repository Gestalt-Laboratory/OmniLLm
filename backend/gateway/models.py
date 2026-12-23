"""Data models of the OmniLLm model router (gateway).

The gateway is an OpenAI-compatible endpoint on its own port that agents
(OpenCode, DeepSeek Harness, Claude Code through a compatible client, scripts...)
use instead of the URL of a particular engine. Each request is routed to a
*backend*: the engine OmniLLm is running on this machine, or an external
OpenAI-compatible API.

Every backend is either ``privado`` (a server under your control: this machine,
your LAN, your company) or ``publico`` (a third-party API). Confidential (NDA)
requests are only ever routed to ``privado`` backends: there is no fallback.
"""
from __future__ import annotations

import ipaddress
import re
from typing import Literal, Optional
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.gateway.usage import Tariff, UsageSettings

Privacy = Literal["privado", "publico"]
#: Wire protocol of a backend (and of a client request).
ApiFormat = Literal["openai", "anthropic"]

#: Id of the built-in backend that points at the engine OmniLLm is running.
LOCAL_BACKEND_ID = "local"
#: Model names that mean "whatever the local engine is serving".
ACTIVE_MODEL_ALIASES = frozenset({"", "omnillm", "default", "activo", "active"})
#: Virtual model families of composite routes (``backend.gateway.composite``): ``fusion/<id>``, ``fallback/<id>``.
RouteKind = Literal["fusion", "fallback"]
ROUTE_KINDS: tuple[str, ...] = ("fusion", "fallback")
#: How a fusion works (``backend.gateway.fusion``): ``revision`` = solve → review → fix; ``sintesis`` = panel → synthesis.
FusionMode = Literal["revision", "sintesis"]
#: Longest model name a request may carry (a local engine may name its model by its path): it is kept in the usage
#: ledger and in memory, and goes to the log.
MAX_MODEL_CHARS = 512
MIN_ROUTE_MODELS = 2
MAX_ROUTE_MODELS = 8

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
#: A Context Kernel project id (``ck_projects``; the Plataforma validates its accounts' projects with the same rule).
PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,79}$")


def validate_id(value: str) -> str:
    clean = (value or "").strip().lower()
    if not _ID_RE.match(clean):
        raise ValueError("El id solo admite minúsculas, dígitos, '-' y '_' (máx. 40) y no puede empezar por '-' o '_'.")
    return clean


class GatewayBackend(BaseModel):
    """An external API the gateway can route to, OpenAI-compatible or Anthropic Messages.

    ``base_url`` is the API base exactly as its provider documents it: for
    OpenAI-compatible APIs the prefix ``/chat/completions`` hangs from
    (``https://api.openai.com/v1``, ``https://api.deepseek.com``,
    ``https://generativelanguage.googleapis.com/v1beta/openai``…), for Anthropic
    the host (``https://api.anthropic.com``). It is never rewritten: providers
    differ on whether ``/v1`` is part of it.
    ``api_key`` never leaves the server unmasked; it lives in the secret store.
    """

    id: str
    name: str = ""
    base_url: str
    api_format: ApiFormat = "openai"
    privacy: Privacy = "publico"
    api_key: str = ""
    #: Model ids this backend serves, as clients name them without prefix.
    models: list[str] = Field(default_factory=list)
    #: Fixed headers the provider wants (e.g. OpenRouter's X-Title). Never auth.
    extra_headers: dict[str, str] = Field(default_factory=dict)
    #: Catalog entry it was created from (``openai``, ``anthropic``, ``openrouter``…), informative.
    provider: str = ""
    #: Context window of its models, in tokens; sizes the Context Kernel package (unknown: 32k).
    context_window: Optional[int] = Field(default=None, ge=1024)
    #: Thinking-mode APIs (DeepSeek, Kimi…) answer 400 when a previous assistant turn
    #: lacks `reasoning_content`; the router then adds a placeholder (catalog flag).
    reasoning_content_echo: bool = False
    #: Its price, for the usage ledger (``backend.gateway.usage``); all zero = free.
    tariff: Tariff = Field(default_factory=Tariff)
    #: How its key is sent to an Anthropic-format API: ``x-api-key`` (Anthropic's own) or ``bearer``
    #: (``Authorization: Bearer``, e.g. OpenCode). None = the format's default. OpenAI-format APIs always use bearer.
    auth: Optional[Literal["x-api-key", "bearer"]] = None
    enabled: bool = True

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        clean = validate_id(v)
        if clean == LOCAL_BACKEND_ID:
            raise ValueError(f"'{LOCAL_BACKEND_ID}' está reservado para el motor local de OmniLLm.")
        return clean

    @field_validator("base_url")
    @classmethod
    def _check_url(cls, v: str) -> str:
        clean = (v or "").strip().rstrip("/")
        if not (clean.startswith("http://") or clean.startswith("https://")):
            raise ValueError("base_url debe empezar por http:// o https://")
        return clean

    @field_validator("extra_headers")
    @classmethod
    def _check_headers(cls, v: dict[str, str]) -> dict[str, str]:
        banned = {"authorization", "x-api-key", "host", "content-length", "cookie"}
        return {str(k): str(val) for k, val in v.items() if str(k).strip() and str(k).lower() not in banned}


    @field_validator("models")
    @classmethod
    def _check_models(cls, v: list[str]) -> list[str]:
        return list(dict.fromkeys(m.strip() for m in v if m and m.strip()))


def is_composite_name(model: str) -> bool:
    m = (model or "").strip().lower()
    return any(m == k or m.startswith(k + "/") for k in ROUTE_KINDS)


class GatewayRoute(BaseModel):
    """A composite route the administrator saves: clients ask for it as ``<kind>/<id>`` and see it in /v1/models.

    ``fusion``: every model in ``models`` answers (the panel) and ``synthesizer`` (default: the first) writes the
    answer. ``fallback``: ``models`` are tried in order until one answers. Members are model names as a client would
    write them (``local/qwen4``, ``empresa/llama-70b``…), resolved on every request by the usual routing rules.
    The same model validates the options a client sends in the body (``{"model": "fusion", "fusion": {...}}``).
    """

    id: str
    kind: RouteKind
    description: str = Field(default="", max_length=300)
    models: list[str] = Field(default_factory=list)
    synthesizer: str = ""
    panel_max_tokens: Optional[int] = Field(default=None, ge=1)
    #: Fusion only. ``revision``: the first model answers, the others review it, it fixes what they find.
    #: ``sintesis``: every model answers and the synthesizer combines them.
    mode: FusionMode = "sintesis"
    #: Fusion ``sintesis`` only: run the panel on every turn, not just on the user's (tool-result turns too).
    every_turn: bool = False
    enabled: bool = True

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        return validate_id(v)

    @field_validator("models")
    @classmethod
    def _check_models(cls, v: list[str]) -> list[str]:
        # A model may repeat: it reviews itself (revision), answers twice (sintesis) or is retried (fallback).
        clean = [m.strip() for m in v if isinstance(m, str) and m.strip()]
        if not MIN_ROUTE_MODELS <= len(clean) <= MAX_ROUTE_MODELS:
            raise ValueError(f"Hacen falta entre {MIN_ROUTE_MODELS} y {MAX_ROUTE_MODELS} modelos.")
        if any(is_composite_name(m) for m in clean):
            raise ValueError("Un modelo de la ruta no puede ser otra ruta (fusion/… o fallback/…).")
        if any(len(m) > MAX_MODEL_CHARS for m in clean):
            raise ValueError(f"El nombre de un modelo no puede pasar de {MAX_MODEL_CHARS} caracteres.")
        return clean

    @field_validator("panel_max_tokens", mode="before")
    @classmethod
    def _no_bool(cls, v: object) -> object:
        if isinstance(v, bool):
            raise ValueError("debe ser un entero positivo")
        return v

    @field_validator("synthesizer")
    @classmethod
    def _check_synth(cls, v: str) -> str:
        clean = (v or "").strip()
        if is_composite_name(clean):
            raise ValueError("El sintetizador no puede ser otra ruta.")
        if len(clean) > MAX_MODEL_CHARS:
            raise ValueError(f"El nombre de un modelo no puede pasar de {MAX_MODEL_CHARS} caracteres.")
        return clean

    @model_validator(mode="after")
    def _kind_options(self) -> "GatewayRoute":
        if self.kind != "fusion" and (self.synthesizer or self.panel_max_tokens or self.mode != "sintesis" or self.every_turn):
            raise ValueError("«synthesizer», «panel_max_tokens», «mode» y «every_turn» solo valen para fusion.")
        if self.mode == "revision" and self.every_turn:
            raise ValueError("«every_turn» solo vale para el modo sintesis: en revision cada turno ya pasa por el resolutor.")
        return self

    @property
    def public_name(self) -> str:
        return f"{self.kind}/{self.id}"

    @property
    def synthesizer_model(self) -> str:
        return self.synthesizer or (self.models[0] if self.models else "")


CkEngine = Literal["normal", "confidencial"]


class GatewayClient(BaseModel):
    """An agent or user allowed to call the gateway.

    Only the SHA-256 of its key is stored; the key is shown once, when created.
    A client marked ``nda`` can only reach ``privado`` backends, whatever it asks.

    ``ck_project`` (a Context Kernel project id) makes the router add that
    project's context, and with ``ck_specs`` its requirements, to each user turn.
    An NDA project is served by the confidential engine (``ck_engine``) and only
    to an ``nda`` client.
    """

    id: str
    name: str = ""
    nda: bool = False
    key_hash: str = ""
    key_hint: str = ""
    created_at: float = 0.0
    #: Who this key belongs to (a person or a team), for the usage ledger; "" = the client itself.
    person: str = Field(default="", max_length=80)
    ck_project: str = ""
    ck_engine: CkEngine = "normal"
    ck_specs: bool = True
    #: Projects this key may ask for per request (`X-OmniLLm-Project`) when it has no fixed `ck_project`; "*" = all.
    #: The hub's registry decides each one's engine (an NDA project: confidential engine, nda key, private backend).
    ck_projects: list[str] = Field(default_factory=list)

    @field_validator("ck_projects")
    @classmethod
    def _check_projects(cls, v: list[str]) -> list[str]:
        out: list[str] = []
        for raw in v or []:
            name = str(raw or "").strip()
            if not name:
                continue
            if name != "*" and not PROJECT_ID_RE.match(name):
                raise ValueError(f"«{raw}» no es un id de proyecto.")
            if name not in out:
                out.append(name)
        return out

    def allows_project(self, project: str) -> bool:
        return bool(project) and ("*" in self.ck_projects or project in self.ck_projects or project == self.ck_project)

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        return validate_id(v)


class AccountLimits(BaseModel):
    """Requests an account may have running at a time (0 = no limit); the rest wait up to ``wait_s`` for their turn
    (0 = they don't wait: a 429 at once)."""

    per_account: int = Field(default=16, ge=0, le=1000)
    #: The Plataforma's own clients: one key for everyone who uses its console.
    internal: int = Field(default=64, ge=0, le=1000)
    wait_s: float = Field(default=120.0, ge=0, le=280)


class GatewayConfig(BaseModel):
    """Listening settings of the gateway.

    ``host`` is loopback (this machine only), every interface (``0.0.0.0``/``::``) or a private IP of this machine,
    so agents on other company machines can use it (``management.listen_host_error``). Those agents may call it by
    this machine's IPs, always accepted then (``self_hosts.own_ips``); ``allowed_hosts`` adds names (its host name,
    a DNS alias). Any other ``Host`` is refused (DNS rebinding). ``allowed_hosts`` is not a list of client
    machines: who may connect is decided by the firewall and each client's key.
    """

    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = Field(default=7870, ge=1, le=65535)
    allowed_hosts: list[str] = Field(default_factory=list)
    limits: AccountLimits = Field(default_factory=AccountLimits)

    @field_validator("host")
    @classmethod
    def _clean_host(cls, v: str) -> str:
        return (v or "").strip().strip("[]").lower() or "127.0.0.1"

    @field_validator("allowed_hosts")
    @classmethod
    def _clean_allowed(cls, v: list[str]) -> list[str]:
        out: list[str] = []
        for raw in v or []:
            name = str(raw or "").strip().lower().rstrip(".").strip("[]")
            if not name:
                continue
            if any(ch in name for ch in "/@ ?#") or not all(ch.isalnum() or ch in ".-:_" for ch in name):
                raise ValueError(f"«{raw}» no es un nombre de host (sin esquema, puerto ni ruta: 192.168.1.10, servidor.lan).")
            if name not in out:
                out.append(name)
        return out

    @property
    def listens_beyond_loopback(self) -> bool:
        return self.host not in ("127.0.0.1", "localhost", "::1") and not self.host.startswith("127.")


class ContextSettings(BaseModel):
    """Where the Context Kernel engines listen (their tokens live in the secret store).

    Two engines, never one: the normal one for normal projects and a confidential
    one (``CK_CONFIDENTIAL=1``, ``CK_CONFIDENTIAL_CLIENTS=omnillm-router``) for NDA ones.
    """

    normal_url: str = ""
    confidential_url: str = ""

    @field_validator("normal_url", "confidential_url")
    @classmethod
    def _check_url(cls, v: str) -> str:
        clean = (v or "").strip()
        if clean and not clean.startswith(("http://", "https://")):
            raise ValueError("La URL del motor de contexto debe empezar por http:// o https:// (p. ej. http://127.0.0.1:8766/mcp).")
        return clean


def _endpoint_key(url: str) -> Optional[tuple[str, str, int, str]]:
    try:
        parts = urlsplit((url or "").strip())
        port = parts.port
    except ValueError:
        return None
    host = (parts.hostname or "").rstrip(".")
    if not host:
        return None
    scheme = parts.scheme.lower()
    try:
        ip = ipaddress.ip_address(host)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if ip.is_loopback:
            host = "loopback"
    except ValueError:
        if host == "localhost":
            host = "loopback"
    return scheme, host, port or (443 if scheme == "https" else 80), parts.path.rstrip("/") or "/"


def same_engine_endpoint(a: str, b: str) -> bool:
    """True if two engine URLs reach the same server (``localhost`` and ``127.0.0.1`` alike)."""
    ka, kb = _endpoint_key(a), _endpoint_key(b)
    return ka is not None and ka == kb


def may_keep_secret(old_url: str, new_url: str) -> bool:
    """Whether a secret typed for ``old_url`` may go to ``new_url``: same scheme, host and port, or this machine."""
    old, new = _endpoint_key(old_url), _endpoint_key(new_url)
    return new is not None and (new[1] == "loopback" or (old is not None and old[:3] == new[:3]))


SERVER_CHANGED_MESSAGE = (
    "Has cambiado el servidor de «{what}»: escribe otra vez su clave. La guardada solo se manda al servidor para el "
    "que se escribió."
)
PRIVATE_ENGINE_MESSAGE = (
    "El motor confidencial recibe texto NDA: tiene que estar en este equipo, en una red privada o en un host incluido "
    "en OMNILLM_PRIVATE_HOSTS. «{host}» no lo está."
)

SAME_ENGINE_MESSAGE = (
    "El motor normal y el confidencial no pueden ser el mismo: un proyecto NDA solo se sirve desde un motor "
    "arrancado en modo confidencial (CK_CONFIDENTIAL=1) en su propio puerto."
)


class GatewayState(BaseModel):
    """Everything the gateway persists (``gateway.json``), secrets excluded."""

    config: GatewayConfig = Field(default_factory=GatewayConfig)
    context: ContextSettings = Field(default_factory=ContextSettings)
    backends: list[GatewayBackend] = Field(default_factory=list)
    clients: list[GatewayClient] = Field(default_factory=list)
    routes: list[GatewayRoute] = Field(default_factory=list)
    usage: UsageSettings = Field(default_factory=UsageSettings)


class ActiveEngine(BaseModel):
    """The engine OmniLLm is running, as the gateway sees it."""

    base_url: str
    model: str
    api_key: str = ""
    engine: str = ""
    context_window: Optional[int] = None
    #: The id the engine itself reports on /v1/models. ``model`` is OmniLLm's label (a preset name, a file name),
    #: which an engine such as Strata may reject as a different model; requests for it are sent with this id.
    served_model: str = ""


class RouteTarget(BaseModel):
    """Where one request goes."""

    backend_id: str
    backend_name: str
    base_url: str
    api_format: ApiFormat = "openai"
    api_key: str = ""
    extra_headers: dict[str, str] = Field(default_factory=dict)
    privacy: Privacy
    upstream_model: str
    public_model: str
    context_window: Optional[int] = None
    reasoning_content_echo: bool = False
    auth: Optional[Literal["x-api-key", "bearer"]] = None


class RouteError(Exception):
    """A request that cannot be routed; carries the HTTP status and OpenAI error code."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class ModelEntry(BaseModel):
    """One line of ``GET /v1/models``."""

    id: str
    backend_id: str
    privacy: Privacy
    upstream_model: str
    owned_by: str = "omnillm"
    alias_of: Optional[str] = None
    #: A composite route: its kind, models and description.
    route: Optional[dict] = None
