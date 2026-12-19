"""Context Kernel engines and hub given by whoever launches OmniLLm, through the environment.

Inside the platform (the `Plataforma` repo) the platform supervises ck-hub and the two MCP engines and tells
OmniLLm where they are; OmniLLm must then use those and not start its own (`ck_manager`), or there would be two of
each. Outside it nothing changes: without these variables the URLs come from the gateway settings and the tokens
from the keyring, as before.

- ``OMNILLM_CK_ENGINE_URL`` / ``OMNILLM_CK_ENGINE_TOKEN``: the normal engine (``…/mcp``) and its bearer token.
- ``OMNILLM_CK_CONFIDENTIAL_ENGINE_URL`` / ``OMNILLM_CK_CONFIDENTIAL_ENGINE_TOKEN``: the confidential one. It must
  be on this machine or a private network (``privacy.is_private_url``): NDA context never travels to a public host.
  An address that isn't is dropped and the confidential engine counts as missing, so NDA requests are refused.
- ``OMNILLM_CK_HUB_URL``: ck-hub's API, which says which projects are confidential.

Any of them set means "managed outside": the engine settings can't be edited from the UI or the API, and
`ck_manager` neither starts its services nor rewrites those settings.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional

from backend.gateway.privacy import is_private_url

logger = logging.getLogger(__name__)

ENV_ENGINE_URL = "OMNILLM_CK_ENGINE_URL"
ENV_ENGINE_TOKEN = "OMNILLM_CK_ENGINE_TOKEN"
ENV_CONFIDENTIAL_URL = "OMNILLM_CK_CONFIDENTIAL_ENGINE_URL"
ENV_CONFIDENTIAL_TOKEN = "OMNILLM_CK_CONFIDENTIAL_ENGINE_TOKEN"
ENV_HUB_URL = "OMNILLM_CK_HUB_URL"
# A hub started with `CK_HUB_TOKEN` (the platform's) only answers requests that carry it as a bearer token.
ENV_HUB_TOKEN = "OMNILLM_CK_HUB_TOKEN"
ENV_VARS = (ENV_ENGINE_URL, ENV_ENGINE_TOKEN, ENV_CONFIDENTIAL_URL, ENV_CONFIDENTIAL_TOKEN, ENV_HUB_URL)

MANAGED_MESSAGE = (
    "Los motores de Context Kernel los gestiona quien arrancó OmniLLm (variables OMNILLM_CK_*, p. ej. la plataforma): "
    "no se cambian desde aquí."
)


class ContextManagedExternally(RuntimeError):
    """The engine settings come from the environment and can't be changed."""


@dataclass(frozen=True)
class ExternalContext:
    normal_url: str
    normal_token: str
    confidential_url: str
    confidential_token: str
    hub_url: str
    hub_token: str = ""

    def token(self, engine: str) -> str:
        return self.confidential_token if engine == "confidencial" else self.normal_token


def _url(value: str) -> str:
    clean = (value or "").strip()
    if clean and not clean.startswith(("http://", "https://")):
        logger.error("Context Kernel: %s no es una URL http(s); se ignora", clean)
        return ""
    return clean


def load_external_context(environ: Optional[Mapping[str, str]] = None) -> Optional[ExternalContext]:
    """The engines given through the environment, or None when none of the variables is set."""
    env = os.environ if environ is None else environ
    if not any((env.get(k) or "").strip() for k in ENV_VARS):
        return None
    confidential = _url(env.get(ENV_CONFIDENTIAL_URL, ""))
    if confidential and not is_private_url(confidential):
        logger.error("Context Kernel: el motor confidencial %s no está en este equipo ni en una red privada; "
                     "se ignora y los proyectos NDA quedan sin motor", confidential)
        confidential = ""
    return ExternalContext(
        normal_url=_url(env.get(ENV_ENGINE_URL, "")),
        normal_token=(env.get(ENV_ENGINE_TOKEN) or "").strip(),
        confidential_url=confidential,
        confidential_token=(env.get(ENV_CONFIDENTIAL_TOKEN) or "").strip(),
        hub_url=_url(env.get(ENV_HUB_URL, "")).rstrip("/"),
        hub_token=(env.get(ENV_HUB_TOKEN) or "").strip(),
    )
