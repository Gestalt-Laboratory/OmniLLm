"""Composite routes: one virtual model name, several real models behind it.

* ``fusion``: a panel of models answers and a synthesizer writes the answer (``backend.gateway.fusion``).
* ``fallback``: the models are tried in order until one answers.

A client asks for one in two ways:

* a route the administrator saved: ``"model": "fusion/<id>"`` or ``"fallback/<id>"``, listed in ``/v1/models``,
  so a client that only knows model names (OpenCode, Claude Code…) uses it like any other model;
* ad hoc, in the body: ``{"model": "fusion", "fusion": {"models": [...], "synthesizer": "..."}}`` or
  ``{"model": "fallback", "fallback": {"models": [...]}}``.

Pure: no I/O. The gateway app resolves the members and makes the calls.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional

from pydantic import ValidationError

from backend.gateway.models import ROUTE_KINDS, GatewayRoute, RouteError

#: The upstream answers after which a fallback tries the next model: the backend (not the request) is the problem.
#: 400, 413 and 422 are not here: the next model would get the same bad request.
RETRY_STATUSES = frozenset({401, 403, 404, 408, 409, 425, 429, 500, 502, 503, 504, 529})

FALLBACK_HEADER = "X-OmniLLm-Fallback"
FALLBACK_SKIPPED_HEADER = "X-OmniLLm-Fallback-Saltados"
FALLBACK_ROLE = "fallback"
FALLBACK_FAILED_ROLE = "fallback:fallido"


@dataclass
class CompositeSpec:
    kind: str
    models: list[str]
    synthesizer: str = ""
    #: Whether the synthesizer (or reviser) was named, or is the first model by default.
    synthesizer_named: bool = False
    panel_max_tokens: Optional[int] = None
    mode: str = "sintesis"
    every_turn: bool = False
    #: ``fusion/<id>`` for a saved route, ``fusion`` / ``fallback`` ad hoc.
    name: str = ""


def composite_kind(model: str) -> Optional[str]:
    m = (model or "").strip().lower()
    for kind in ROUTE_KINDS:
        if m == kind or m.startswith(kind + "/"):
            return kind
    return None


def _spec(route: GatewayRoute, name: str) -> CompositeSpec:
    return CompositeSpec(
        kind=route.kind,
        models=list(route.models),
        synthesizer=route.synthesizer_model if route.kind == "fusion" else "",
        synthesizer_named=bool(route.synthesizer),
        panel_max_tokens=route.panel_max_tokens,
        mode=route.mode,
        every_turn=route.every_turn,
        name=name,
    )


def _validation_message(exc: ValidationError) -> str:
    return "; ".join(str(e.get("msg", "")).removeprefix("Value error, ") for e in exc.errors()) or str(exc)


def parse(model: str, body: dict[str, Any], routes: Iterable[GatewayRoute]) -> Optional[CompositeSpec]:
    """The composite route ``model`` names, or None for a plain model; :class:`RouteError` if it is not valid."""
    kind = composite_kind(model)
    if kind is None:
        return None
    name = (model or "").strip()
    if "/" in name:
        route_id = name.split("/", 1)[1].strip().lower()
        for r in routes:
            if r.kind == kind and r.id == route_id and r.enabled:
                return _spec(r, f"{kind}/{r.id}")
        raise RouteError(404, "model_not_found", f"No hay ninguna ruta «{name}». Consulta GET /v1/models.")
    raw = body.get(kind)
    if not isinstance(raw, dict):
        example = '{"models": ["a", "b"], "synthesizer": "a"}' if kind == "fusion" else '{"models": ["a", "b"]}'
        raise RouteError(400, f"invalid_{kind}", f"«{kind}» necesita el campo «{kind}» con sus modelos: {example}, "
                                                  f"o una ruta guardada ({kind}/<id>).")
    allowed = {"models", "synthesizer", "panel_max_tokens", "mode", "every_turn"} if kind == "fusion" else {"models"}
    unknown = set(raw) - allowed
    if unknown:
        raise RouteError(400, f"invalid_{kind}", f"Opciones desconocidas en «{kind}»: {', '.join(sorted(unknown))}.")
    try:
        route = GatewayRoute(id="peticion", kind=kind, **raw)
    except ValidationError as exc:
        raise RouteError(400, f"invalid_{kind}", f"«{kind}» no es válido: {_validation_message(exc)}") from exc
    except TypeError as exc:
        raise RouteError(400, f"invalid_{kind}", f"«{kind}» no es válido: {exc}") from exc
    return _spec(route, kind)


def strip(body: dict[str, Any]) -> dict[str, Any]:
    """The body without the composite options: they never go upstream."""
    return {k: v for k, v in body.items() if k not in ROUTE_KINDS}
