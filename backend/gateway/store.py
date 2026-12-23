"""Persistence of the gateway: ``gateway.json`` plus the secret store.

Backend API keys live in the OS credential store (or the 0o600 fallback file);
client keys are never stored, only their SHA-256.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import time
from pathlib import Path
from typing import Optional

from backend.gateway.ck_env import ContextManagedExternally, ExternalContext, load_external_context
from backend.gateway.models import (
    may_keep_secret,
    LOCAL_BACKEND_ID,
    CkEngine,
    ContextSettings,
    GatewayBackend,
    GatewayClient,
    GatewayConfig,
    GatewayRoute,
    GatewayState,
)
from backend.gateway.usage import Tariff, UsageSettings
from micro_harness.secrets import SecretStore, is_masked_or_empty, mask_secret, write_private_text

KEY_PREFIX = "omk_"


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class GatewayStore:
    def __init__(
        self,
        data_dir: Path,
        secrets_store: SecretStore,
        external_context: Optional[ExternalContext] | bool = True,
    ) -> None:
        """``external_context``: the engines given through the environment (``ck_env``). ``True`` (default) reads
        the process environment, ``None``/``False`` ignores it."""
        self.path = Path(data_dir) / "gateway.json"
        self._secrets = secrets_store
        self.external_context: Optional[ExternalContext] = (
            load_external_context() if external_context is True
            else (external_context if isinstance(external_context, ExternalContext) else None)
        )
        self._lock = threading.RLock()
        self._state = self._load()

    # ── persistence ──────────────────────────────────────────────────────
    @staticmethod
    def _secret_key(backend_id: str) -> str:
        return f"gateway_backend_{backend_id}"

    def _load(self) -> GatewayState:
        if not self.path.exists():
            return GatewayState()
        try:
            state = GatewayState.model_validate(json.loads(self.path.read_text(encoding="utf-8")))
        except Exception:
            # A damaged file must not take the app down: start empty, keep the file for inspection.
            return GatewayState()
        for b in state.backends:
            b.api_key = self._secrets.get_secret(self._secret_key(b.id))
        return state

    def _save(self) -> None:
        on_disk = self._state.model_copy(deep=True)
        for b in on_disk.backends:
            b.api_key = ""
        write_private_text(self.path, on_disk.model_dump_json(indent=2) + "\n")

    # ── config ───────────────────────────────────────────────────────────
    def get_config(self) -> GatewayConfig:
        with self._lock:
            return self._state.config.model_copy()

    def set_config(self, config: GatewayConfig) -> GatewayConfig:
        with self._lock:
            self._state.config = config.model_copy()
            self._save()
            return self.get_config()

    # ── usage ledger ─────────────────────────────────────────────────────
    def get_usage_settings(self) -> UsageSettings:
        with self._lock:
            return self._state.usage.model_copy(deep=True)

    def set_usage_settings(self, settings: UsageSettings) -> UsageSettings:
        with self._lock:
            self._state.usage = settings.model_copy(deep=True)
            self._save()
            return self.get_usage_settings()

    def tariff_for(self, backend_id: str) -> Tariff:
        """The tariff a request to ``backend_id`` is charged at: the local engine's, or the backend's own."""
        if backend_id == LOCAL_BACKEND_ID:
            return self.get_usage_settings().local
        backend = self.get_backend(backend_id)
        return backend.tariff.model_copy() if backend else Tariff()

    # ── Context Kernel engines ───────────────────────────────────────────
    _CK_TOKEN_KEYS = {"normal": "gateway_ck_normal", "confidencial": "gateway_ck_confidencial"}

    def get_context_settings(self) -> ContextSettings:
        ext = self.external_context
        if ext is not None:
            return ContextSettings(normal_url=ext.normal_url, confidential_url=ext.confidential_url)
        with self._lock:
            return self._state.context.model_copy()

    def context_token(self, engine: str) -> str:
        if self.external_context is not None:
            return self.external_context.token(engine)
        return self._secrets.get_secret(self._CK_TOKEN_KEYS[engine])

    @property
    def context_managed_externally(self) -> bool:
        return self.external_context is not None

    def set_context_settings(self, settings: ContextSettings, tokens: dict[str, Optional[str]]) -> ContextSettings:
        """Save the engine URLs; a token given as None or masked keeps the stored one, "" deletes it.

        Refused (``ContextManagedExternally``) when the engines come from the environment."""
        if self.external_context is not None:
            raise ContextManagedExternally("context settings come from the environment")
        with self._lock:
            self._state.context = settings.model_copy()
            for engine, key in self._CK_TOKEN_KEYS.items():
                token = tokens.get(engine)
                if token is None or (token and is_masked_or_empty(token)):
                    continue
                if token:
                    self._secrets.set_secret(key, token)
                else:
                    self._secrets.delete_secret(key)
            self._save()
            return self.get_context_settings()

    # ── backends ─────────────────────────────────────────────────────────
    def list_backends(self, *, mask: bool = False) -> list[GatewayBackend]:
        with self._lock:
            out = [b.model_copy(deep=True) for b in self._state.backends]
        if mask:
            for b in out:
                b.api_key = mask_secret(b.api_key)
        return out

    def get_backend(self, backend_id: str) -> Optional[GatewayBackend]:
        with self._lock:
            for b in self._state.backends:
                if b.id == backend_id:
                    return b.model_copy(deep=True)
        return None

    def upsert_backend(self, backend: GatewayBackend) -> GatewayBackend:
        """Create or replace a backend. A masked or empty key keeps the stored one."""
        with self._lock:
            existing = self.get_backend(backend.id)
            incoming = backend.model_copy(deep=True)
            if is_masked_or_empty(incoming.api_key):
                # The stored key belongs to the server it was typed for.
                keep = existing is not None and may_keep_secret(existing.base_url, incoming.base_url)
                incoming.api_key = existing.api_key if keep else ""
            else:
                incoming.api_key = incoming.api_key.strip()
            if existing and "tariff" not in backend.model_fields_set:
                incoming.tariff = existing.tariff.model_copy()  # an older UI that doesn't send it keeps the price
            if incoming.api_key:
                self._secrets.set_secret(self._secret_key(incoming.id), incoming.api_key)
            else:
                self._secrets.delete_secret(self._secret_key(incoming.id))
            self._state.backends = [b for b in self._state.backends if b.id != incoming.id] + [incoming]
            self._save()
            return incoming

    def delete_backend(self, backend_id: str) -> bool:
        with self._lock:
            before = len(self._state.backends)
            self._state.backends = [b for b in self._state.backends if b.id != backend_id]
            if len(self._state.backends) == before:
                return False
            self._secrets.delete_secret(self._secret_key(backend_id))
            self._save()
            return True

    # ── composite routes ─────────────────────────────────────────────────
    def list_routes(self) -> list[GatewayRoute]:
        with self._lock:
            return [r.model_copy(deep=True) for r in self._state.routes]

    def upsert_route(self, route: GatewayRoute) -> GatewayRoute:
        with self._lock:
            incoming = route.model_copy(deep=True)
            self._state.routes = [r for r in self._state.routes if r.id != incoming.id] + [incoming]
            self._save()
            return incoming

    def delete_route(self, route_id: str) -> bool:
        with self._lock:
            before = len(self._state.routes)
            self._state.routes = [r for r in self._state.routes if r.id != route_id]
            if len(self._state.routes) == before:
                return False
            self._save()
            return True

    # ── clients ──────────────────────────────────────────────────────────
    def list_clients(self) -> list[GatewayClient]:
        with self._lock:
            return [c.model_copy() for c in self._state.clients]

    def create_client(
        self, client_id: str, name: str = "", nda: bool = False, person: str = ""
    ) -> tuple[GatewayClient, str]:
        """Create a client and return it with its key, which is never retrievable again."""
        key = KEY_PREFIX + secrets.token_urlsafe(32)
        client = GatewayClient(
            id=client_id,
            name=name,
            nda=nda,
            person=person.strip(),
            key_hash=hash_key(key),
            key_hint=f"{KEY_PREFIX}…{key[-4:]}",
            created_at=time.time(),
        )
        with self._lock:
            if any(c.id == client.id for c in self._state.clients):
                raise ValueError(f"Ya existe un cliente con id '{client.id}'.")
            self._state.clients.append(client)
            self._save()
        return client.model_copy(), key

    def rotate_client(self, client_id: str, name: str = "", nda_default: bool = False) -> tuple[GatewayClient, str]:
        """Give ``client_id`` a new key, keeping its NDA flag (a connector rewrites its config)."""
        with self._lock:
            existing = next((c for c in self._state.clients if c.id == client_id), None)
            nda = existing.nda if existing else nda_default
            if existing:
                self._state.clients = [c for c in self._state.clients if c.id != client_id]
            client, key = self.create_client(
                client_id, name or (existing.name if existing else ""), nda, existing.person if existing else ""
            )
            if existing and (existing.ck_project or existing.ck_engine != "normal" or not existing.ck_specs
                             or existing.ck_projects):
                # Keep its Context Kernel projects across key rotations.
                client = self.update_client(
                    client_id, ck_project=existing.ck_project, ck_engine=existing.ck_engine, ck_specs=existing.ck_specs,
                    ck_projects=existing.ck_projects,
                ) or client
            return client, key

    def update_client(
        self,
        client_id: str,
        *,
        name: Optional[str] = None,
        nda: Optional[bool] = None,
        ck_project: Optional[str] = None,
        ck_engine: Optional[CkEngine] = None,
        ck_specs: Optional[bool] = None,
        person: Optional[str] = None,
        ck_projects: Optional[list[str]] = None,
    ) -> Optional[GatewayClient]:
        """Update a client. An NDA project (confidential engine) needs an ``nda`` client: ValueError."""
        with self._lock:
            for c in self._state.clients:
                if c.id == client_id:
                    updated = c.model_copy()
                    if name is not None:
                        updated.name = name
                    if nda is not None:
                        updated.nda = nda
                    if ck_project is not None:
                        updated.ck_project = ck_project.strip()
                    if ck_engine is not None:
                        updated.ck_engine = ck_engine
                    if ck_specs is not None:
                        updated.ck_specs = ck_specs
                    if person is not None:
                        updated.person = person.strip()
                    if ck_projects is not None:
                        updated = GatewayClient.model_validate({**updated.model_dump(), "ck_projects": ck_projects})
                    if updated.ck_engine == "confidencial" and not updated.nda:
                        raise ValueError("Un proyecto confidencial (NDA) solo puede asociarse a un cliente marcado NDA.")
                    c.__dict__.update(updated.__dict__)
                    self._save()
                    return c.model_copy()
        return None

    def delete_client(self, client_id: str) -> bool:
        with self._lock:
            before = len(self._state.clients)
            self._state.clients = [c for c in self._state.clients if c.id != client_id]
            if len(self._state.clients) == before:
                return False
            self._save()
            return True

    def authenticate(self, key: str) -> Optional[GatewayClient]:
        """The client owning ``key``, compared in constant time."""
        if not key:
            return None
        digest = hash_key(key)
        with self._lock:
            for c in self._state.clients:
                if c.key_hash and hmac.compare_digest(c.key_hash, digest):
                    return c.model_copy()
        return None
