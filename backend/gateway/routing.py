"""Pure routing rules of the gateway: no I/O, so every rule is unit-testable.

Model names a client can use:

* ``omnillm`` (or ``default``, ``activo``, empty): the engine OmniLLm runs now.
* ``local/<model>``: the local engine, explicitly.
* ``<backend>/<model>``: that backend, with ``<model>`` sent upstream as is.
* ``<model>``: the first backend that declares it, ``privado`` ones first.

A confidential request (an ``nda`` client, or the ``X-OmniLLm-Confidencial``
header, which can only tighten) never reaches a ``publico`` backend: it fails
with 403 instead of falling back.

The stored ``privado`` label is not trusted on its own (it may predate the
check in the management API): a target is private only if its URL is
(``privacy.is_private_url``) and its model is not one Ollama runs in its cloud.
"""
from __future__ import annotations

from typing import Iterable, Optional

from backend.gateway.models import (
    ACTIVE_MODEL_ALIASES,
    LOCAL_BACKEND_ID,
    ActiveEngine,
    GatewayBackend,
    GatewayRoute,
    ModelEntry,
    RouteError,
    Privacy,
    RouteTarget,
)
from backend.gateway.privacy import is_cloud_model, is_private_url

CONFIDENTIAL_HEADER = "x-omnillm-confidencial"
#: What a client sends to say «not confidential»; anything else marks the request, as in Context Kernel (CK-018).
_FALSE = frozenset({"", "0", "false", "no", "off"})

NDA_REFUSAL = (
    "[confidencial] Esta petición es confidencial (NDA) y el modelo pedido está en un "
    "backend público. Usa un modelo de un backend privado (el motor local u otro servidor propio)."
)


NDA_CLOUD_MODEL_REFUSAL = (
    "[confidencial] Esta petición es confidencial (NDA) y el modelo pedido («{model}») se ejecuta en la nube "
    "de Ollama, no en este equipo. Usa un modelo local."
)


def effective_privacy(declared: Privacy, base_url: str, model: str = "") -> Privacy:
    """``privado`` only if declared so, its URL is private and the model is not an Ollama cloud model."""
    if declared != "privado" or not is_private_url(base_url) or is_cloud_model(model):
        return "publico"
    return "privado"


def is_confidential(client_nda: bool, header_value: Optional[str]) -> bool:
    """A request is confidential if its client is, or if it asks to be."""
    if client_nda:
        return True
    return (header_value or "").strip().lower() not in _FALSE


def _local_target(engine: Optional[ActiveEngine], public_model: str, upstream: str = "") -> RouteTarget:
    if engine is None:
        raise RouteError(
            503,
            "engine_not_running",
            "No hay ningún motor ejecutándose en OmniLLm. Lanza un modelo en el Lanzador o usa otro backend.",
        )
    requested = upstream or engine.model
    # OmniLLm's label for the running model is not always a name the engine accepts (Strata rejects a file
    # name it maps to another catalog model): ask for it by the id the engine reports. Other names go as given.
    sent = engine.served_model if engine.served_model and requested == engine.model else requested
    # Private only if both the name asked for and the name sent are (an Ollama cloud name is public).
    private = all(effective_privacy("privado", engine.base_url, m) == "privado" for m in {requested, sent})
    return RouteTarget(
        backend_id=LOCAL_BACKEND_ID,
        backend_name="Motor local de OmniLLm",
        # OmniLLm's engines are OpenAI-compatible and serve under /v1.
        base_url=f"{engine.base_url.rstrip('/')}/v1",
        api_format="openai",
        api_key=engine.api_key,
        privacy="privado" if private else "publico",
        upstream_model=sent,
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
        privacy=effective_privacy(backend.privacy, backend.base_url, upstream),
        upstream_model=upstream,
        public_model=public_model,
        context_window=backend.context_window,
        reasoning_content_echo=backend.reasoning_content_echo,
        auth=backend.auth,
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
        elif engine is not None and engine.served_model and requested == engine.served_model:
            # The id the engine itself reports (what its own /v1/models and OmniLLm's connectors name it).
            candidates.append(_local_target(engine, requested, upstream=requested))
        ordered = sorted(enabled, key=lambda b: 0 if effective_privacy(b.privacy, b.base_url) == "privado" else 1)
        for b in ordered:
            if requested in b.models:
                candidates.append(_backend_target(b, requested, requested))
        if confidential:
            private = [c for c in candidates if c.privacy == "privado"]
            if not private and candidates:
                _refuse_confidential(candidates[0])
            candidates = private
        if not candidates:
            raise RouteError(
                404,
                "model_not_found",
                f"El modelo '{requested}' no está en ningún backend. Consulta GET /v1/models.",
            )
        target = candidates[0]

    if confidential and target.privacy != "privado":
        _refuse_confidential(target)
    return target


def _refuse_confidential(target: RouteTarget) -> None:
    if is_cloud_model(target.upstream_model):
        raise RouteError(403, "confidential_violation", NDA_CLOUD_MODEL_REFUSAL.format(model=target.upstream_model))
    raise RouteError(403, "confidential_violation", NDA_REFUSAL)


def route_privacy(route: GatewayRoute, backends: list[GatewayBackend], engine: Optional[ActiveEngine]) -> Optional[Privacy]:
    """``privado`` if every member that can be routed now is private, ``publico`` if one isn't, None if the route
    can't serve at all (no member routable, or a fusion without its synthesizer)."""
    names = [*route.models, *([route.synthesizer_model] if route.kind == "fusion" else [])]
    resolved: list[RouteTarget] = []
    for name in names:
        try:
            resolved.append(resolve_route(name, confidential=False, backends=backends, engine=engine))
        except RouteError:
            if route.kind == "fusion" and name == route.synthesizer_model:
                return None
    if not resolved:
        return None
    return "privado" if all(t.privacy == "privado" for t in resolved) else "publico"


def list_models(
    *,
    confidential: bool,
    backends: Iterable[GatewayBackend],
    engine: Optional[ActiveEngine],
    routes: Iterable[GatewayRoute] = (),
) -> list[ModelEntry]:
    """What a client may ask for; a confidential client only sees private backends and all-private routes."""
    backends = list(backends)
    entries: list[ModelEntry] = []
    engine_privacy = effective_privacy("privado", engine.base_url, engine.model) if engine is not None else "publico"
    if engine is not None and not (confidential and engine_privacy != "privado"):
        entries.append(
            ModelEntry(
                id="omnillm",
                backend_id=LOCAL_BACKEND_ID,
                privacy=engine_privacy,
                upstream_model=engine.model,
                alias_of=f"{LOCAL_BACKEND_ID}/{engine.model}",
            )
        )
        entries.append(
            ModelEntry(
                id=f"{LOCAL_BACKEND_ID}/{engine.model}",
                backend_id=LOCAL_BACKEND_ID,
                privacy=engine_privacy,
                upstream_model=engine.model,
            )
        )
    for b in backends:
        if not b.enabled:
            continue
        for m in b.models:
            privacy = effective_privacy(b.privacy, b.base_url, m)
            if confidential and privacy != "privado":
                continue
            entries.append(ModelEntry(id=f"{b.id}/{m}", backend_id=b.id, privacy=privacy, upstream_model=m, owned_by=b.id))
    for r in routes:
        if not r.enabled:
            continue
        privacy = route_privacy(r, backends, engine)
        if privacy is None or (confidential and privacy != "privado"):
            continue
        info: dict = {"kind": r.kind, "models": list(r.models), "description": r.description}
        if r.kind == "fusion":
            info["synthesizer"] = r.synthesizer_model
        entries.append(ModelEntry(id=r.public_name, backend_id=r.kind, privacy=privacy,
                                  upstream_model=",".join(r.models), route=info))
    return entries
