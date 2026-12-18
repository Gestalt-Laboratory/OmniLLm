"""Context Kernel engines and hub given through the environment (``OMNILLM_CK_*``), as the platform does."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.gateway import GatewayStore, create_gateway_app
from backend.gateway.ck_env import (
    ENV_CONFIDENTIAL_TOKEN,
    ENV_CONFIDENTIAL_URL,
    ENV_ENGINE_TOKEN,
    ENV_ENGINE_URL,
    ENV_HUB_URL,
    ENV_VARS,
    ContextManagedExternally,
    load_external_context,
)
from backend.gateway.models import ContextSettings
from backend.main import create_app
from backend.services.ck_manager import ContextKernelConfig, ContextKernelManager
from micro_harness.secrets import SecretStore

LOCAL = "http://127.0.0.1:7860"
ENTORNO = {
    ENV_ENGINE_URL: "http://127.0.0.1:41001/mcp",
    ENV_ENGINE_TOKEN: "tok-normal",
    ENV_CONFIDENTIAL_URL: "http://127.0.0.1:41002/mcp",
    ENV_CONFIDENTIAL_TOKEN: "tok-nda",
    ENV_HUB_URL: "http://127.0.0.1:41000/",
}


def _secrets(tmp_path: Path) -> SecretStore:
    return SecretStore("omnillm-test", tmp_path / ".secrets.json", use_os_keyring=False)


@pytest.fixture(autouse=True)
def _sin_entorno(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def test_without_variables_nothing_changes(tmp_path: Path) -> None:
    assert load_external_context({}) is None
    store = GatewayStore(tmp_path, _secrets(tmp_path))
    assert not store.context_managed_externally
    store.set_context_settings(ContextSettings(normal_url="http://127.0.0.1:8766/mcp"), {"normal": "guardado"})
    assert store.get_context_settings().normal_url == "http://127.0.0.1:8766/mcp"
    assert store.context_token("normal") == "guardado"


def test_variables_win_over_saved_settings_and_keyring(tmp_path: Path) -> None:
    secrets = _secrets(tmp_path)
    GatewayStore(tmp_path, secrets, external_context=None).set_context_settings(
        ContextSettings(normal_url="http://127.0.0.1:8766/mcp", confidential_url="http://127.0.0.1:8767/mcp"),
        {"normal": "viejo", "confidencial": "viejo-nda"},
    )
    store = GatewayStore(tmp_path, secrets, external_context=load_external_context(ENTORNO))
    s = store.get_context_settings()
    assert (s.normal_url, s.confidential_url) == (ENTORNO[ENV_ENGINE_URL], ENTORNO[ENV_CONFIDENTIAL_URL])
    assert store.context_token("normal") == "tok-normal" and store.context_token("confidencial") == "tok-nda"
    with pytest.raises(ContextManagedExternally):
        store.set_context_settings(ContextSettings(normal_url="http://127.0.0.1:9/mcp"), {})
    # The gateway's MCP clients use them.
    app = create_gateway_app(store, lambda: None)
    assert app.state.ck_client("normal") is not None and app.state.ck_client("confidencial") is not None


def test_a_public_confidential_engine_is_dropped(tmp_path: Path) -> None:
    ext = load_external_context({**ENTORNO, ENV_CONFIDENTIAL_URL: "https://motor.example.com/mcp"})
    assert ext is not None and ext.confidential_url == "" and ext.normal_url == ENTORNO[ENV_ENGINE_URL]
    store = GatewayStore(tmp_path, _secrets(tmp_path), external_context=ext)
    # No confidential engine: the context stage refuses NDA requests (fail closed).
    assert create_gateway_app(store, lambda: None).state.ck_client("confidencial") is None
    assert load_external_context({ENV_ENGINE_URL: "ftp://x"}).normal_url == ""  # type: ignore[union-attr]


def test_ck_manager_starts_nothing_and_points_at_the_given_hub(tmp_path: Path) -> None:
    store = GatewayStore(tmp_path, _secrets(tmp_path), external_context=load_external_context(ENTORNO))
    mgr = ContextKernelManager(tmp_path, store)
    assert mgr.managed_externally and mgr.hub_base_url() == "http://127.0.0.1:41000"
    with pytest.raises(RuntimeError, match="OMNILLM_CK_"):
        asyncio.run(mgr.start())
    with pytest.raises(RuntimeError):
        mgr.ensure_tokens()
    with pytest.raises(RuntimeError):
        asyncio.run(mgr.rotate_tokens())
    # Saving its own config doesn't touch the engine settings either.
    mgr.set_config(ContextKernelConfig(enabled=True, sync_gateway=True))
    assert store.get_context_settings().normal_url == ENTORNO[ENV_ENGINE_URL]
    assert mgr.status()["managed_externally"] is True


def test_api_reports_and_refuses_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in ENTORNO.items():
        monkeypatch.setenv(k, v)
    with TestClient(create_app(data_dir=tmp_path), base_url=LOCAL) as c:
        vista = c.get("/api/gateway/context").json()
        assert vista["managed_externally"] is True and vista["normal_url"] == ENTORNO[ENV_ENGINE_URL]
        assert "tok-normal" not in str(vista)  # masked
        r = c.put("/api/gateway/context", json={"normal_url": "http://127.0.0.1:9/mcp", "confidential_url": ""})
        assert r.status_code == 409 and "OMNILLM_CK_" in r.json()["detail"]
        assert c.post("/api/context-kernel/start").status_code == 409


def test_embedded_context_kernel_page_uses_the_owned_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`/api/ck` (the embedded MicroHarness's «Context Kernel» page) is mounted, points at the hub OmniLLm owns —
    here the platform's — and never starts another one."""
    import os
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        libre = s.getsockname()[1]  # nothing listens there once closed
    hub = f"http://127.0.0.1:{libre}"
    monkeypatch.setenv(ENV_HUB_URL, hub)
    # Registered with monkeypatch so the values create_app sets are undone afterwards.
    monkeypatch.setenv("CK_HUB_URL", "")
    monkeypatch.setenv("CK_HUB_AUTOSTART", "")
    monkeypatch.delenv("CK_HUB_URL")
    monkeypatch.delenv("CK_HUB_AUTOSTART")
    with TestClient(create_app(data_dir=tmp_path), base_url=LOCAL) as c:
        assert os.environ["CK_HUB_URL"] == hub and os.environ["CK_HUB_AUTOSTART"] == "0"
        info = c.get("/api/ck/info")
        assert info.status_code == 200
        assert info.json()["hubUrl"] == hub and info.json()["running"] is False


def test_given_hub_settings_win(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    monkeypatch.setenv("CK_HUB_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("CK_HUB_AUTOSTART", "1")
    create_app(data_dir=tmp_path)
    assert os.environ["CK_HUB_URL"] == "http://127.0.0.1:1" and os.environ["CK_HUB_AUTOSTART"] == "1"
