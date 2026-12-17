"""Pure routing rules of the gateway: no I/O, so every rule is unit-testable.

Model names a client can use:

* ``omnillm`` (or ``default``, ``activo``, empty): the engine OmniLLm runs now.
* ``local/<model>``: the local engine, explicitly.
* ``<backend>/<model>``: that backend, with ``<model>`` sent upstream as is.
* ``<model>``: the first backend that declares it, ``privado`` ones first.

A confidential request (an ``nda`` client, or the ``X-OmniLLm-Confidencial``
header, which can only tighten) never reaches a ``publico`` backend: it fails
with 403 instead of falling back.
"""
from __future__ import annotations

from typing import Iterable, Optional

from backend.gateway.models import (
    ACTIVE_MODEL_ALIASES,
    LOCAL_BACKEND_ID,
    ActiveEngine,
    GatewayBackend,
    ModelEntry,
    RouteError,
    RouteTarget,
)

CONFIDENTIAL_HEADER = "x-omnillm-confidencial"
_TRUE = frozenset({"1", "true", "si", "sí", "yes", "on"})

NDA_REFUSAL = (
    "[confidencial] Esta petición es confidencial (NDA) y el modelo pedido está en un "
    "backend público. Usa un modelo de un backend privado (el motor local u otro servidor propio)."
)


def is_confidential(client_nda: bool, header_value: Optional[str]) -> bool:
    """A request is confidential if its client is, or if it asks to be."""
    if client_nda:
        return True
    return (header_value or "").strip().lower() in _TRUE


def _local_target(engine: Optional[ActiveEngine], public_model: str, upstream: str = "") -> RouteTarget:
    if engine is None:
        raise RouteError(
            503,
            "engine_not_running",
            "No hay ningún motor ejecutándose en OmniLLm. Lanza un modelo en el Lanzador o usa otro backend.",
        )
    return RouteTarget(
        backend_id=LOCAL_BACKEND_ID,
        backend_name="Motor local de OmniLLm",
        # OmniLLm's engines are OpenAI-compatible and serve under /v1.
        base_url=f"{engine.base_url.rstrip('/')}/v1",
        api_format="openai",
        api_key=engine.api_key,
        privacy="privado",
        upstream_model=upstream or engine.model,
        public_model=public_model,
        context_window=engine.context_window,
    )


def _backend_target(backend: GatewayBackend, upstream: str, public_model: str) -> RouteTarget:
    return RouteTarget(
        backend_id=backend.id,
        backend_name=backend.name or backend.id,
        base_url=backend.base_url,
        api_format=backend.api_format,
        api_key=backend.api_key,
        extra_headers=dict(backend.extra_headers),
        privacy=backend.privacy,
        upstream_model=upstream,
        public_model=public_model,
        context_window=backend.context_window,
        reasoning_content_echo=backend.reasoning_content_echo,
    )


def resolve_route(
    model: Optional[str],
    *,
    confidential: bool,
    backends: Iterable[GatewayBackend],
    engine: Optional[ActiveEngine],
) -> RouteTarget:
    """Pick the backend for ``model``, or raise :class:`RouteError`."""
    requested = (model or "").strip()
    enabled = [b for b in backends if b.enabled]
    by_id = {b.id: b for b in enabled}

    target: Optional[RouteTarget] = None
    if requested.lower() in ACTIVE_MODEL_ALIASES:
        target = _local_target(engine, requested or "omnillm")
    elif "/" in requested:
        prefix, rest = requested.split("/", 1)
        prefix_l = prefix.lower()
        if prefix_l == LOCAL_BACKEND_ID:
            target = _local_target(engine, requested, upstream=rest.strip())
        elif prefix_l in by_id:
            if not rest.strip():
                raise RouteError(400, "model_not_found", f"Falta el modelo tras '{prefix}/'.")
            target = _backend_target(by_id[prefix_l], rest.strip(), requested)

    if target is None:
        # Plain model id: the local engine if it serves it, then declared models, private first.
        candidates: list[RouteTarget] = []
        if engine is not None and requested == engine.model:
            candidates.append(_local_target(engine, requested))
        ordered = sorted(enabled, key=lambda b: 0 if b.privacy == "privado" else 1)
        for b in ordered:
            if requested in b.models:
                candidates.append(_backend_target(b, requested, requested))
        if confidential:
            private = [c for c in candidates if c.privacy == "privado"]
            if not private and candidates:
                raise RouteError(403, "confidential_violation", NDA_REFUSAL)
            candidates = private
        if not candidates:
            raise RouteError(
                404,
                "model_not_found",
                f"El modelo '{requested}' no está en ningún backend. Consulta GET /v1/models.",
            )
        target = candidates[0]

    if confidential and target.privacy != "privado":
        raise RouteError(403, "confidential_violation", NDA_REFUSAL)
    return target


def list_models(
    *,
    confidential: bool,
    backends: Iterable[GatewayBackend],
    engine: Optional[ActiveEngine],
) -> list[ModelEntry]:
    """What a client may ask for; a confidential client only sees private backends."""
    entries: list[ModelEntry] = []
    if engine is not None:
        entries.append(
            ModelEntry(
                id="omnillm",
                backend_id=LOCAL_BACKEND_ID,
                privacy="privado",
                upstream_model=engine.model,
                alias_of=f"{LOCAL_BACKEND_ID}/{engine.model}",
            )
        )
        entries.append(
            ModelEntry(
                id=f"{LOCAL_BACKEND_ID}/{engine.model}",
                backend_id=LOCAL_BACKEND_ID,
                privacy="privado",
                upstream_model=engine.model,
            )
        )
    for b in backends:
        if not b.enabled or (confidential and b.privacy != "privado"):
            continue
        for m in b.models:
            entries.append(
                ModelEntry(id=f"{b.id}/{m}", backend_id=b.id, privacy=b.privacy, upstream_model=m, owned_by=b.id)
            )
    return entries
