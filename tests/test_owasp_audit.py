"""Regression suite covering OmniLLm OWASP audit issues #14 through #22."""
from __future__ import annotations

import json
import os
import re
import struct
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.config_store import ConfigStore
from backend.engines.basalt import BasaltAdapter
from backend.engines.base import mask_argv_secrets
from backend.engines.strata import StrataAdapter, parse_presets
from backend.engines.vllm import VllmAdapter
from backend.main import create_app
from backend.models import AppSettings, LaunchConfig, ModelFolder
from backend.services.client_connectors import configure_opencode
from backend.services.engine_installer import PINNED_VLLM_VERSION, EngineInstallerService
from backend.services.model_scanner import inspect_gguf_header, scan_local_models
from micro_harness.local_only import LAN_TOKEN_COOKIE
from micro_harness.mcp_client import MCPManager
from micro_harness.permissions import PermissionManager, classify_tool_action


REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# #14 — Strata preset network access & external URL fidelity
# ---------------------------------------------------------------------------
def test_strata_preset_network_access_modes(tmp_path: Path):
    raw = json.dumps(
        {
            "presets": [
                {
                    "name": "qwen-lan",
                    "family": "qwen",
                    "model": "qwen3.5",
                    "port": 8091,
                    "access": "lan",
                    "listen": "",
                    "api_key": "set",
                },
                {
                    "name": "qwen-addr",
                    "family": "qwen",
                    "model": "qwen3.5",
                    "port": 8092,
                    "access": "address",
                    "listen": "192.168.1.44",
                },
                {
                    "name": "qwen-cf",
                    "family": "qwen",
                    "model": "qwen3.5",
                    "port": 8093,
                    "access": "cloudflare",
                },
                {
                    "name": "qwen-local",
                    "family": "qwen",
                    "model": "qwen3.5",
                    "port": 8094,
                    "access": "local",
                },
            ]
        }
    )
    presets = {p.name: p for p in parse_presets(raw)}
    assert presets["qwen-addr"].listen == "192.168.1.44"
    assert presets["qwen-lan"].has_api_key is True

    adapter = StrataAdapter()
    settings = AppSettings(engine_paths={"strata": "strata"})

    with patch("backend.engines.base.get_lan_ipv4_addresses", return_value=["192.168.1.10"]):
        lan_spec = adapter.build_launch_spec(
            LaunchConfig(
                engine="strata",
                strata_preset="qwen-lan",
                strata_preset_access="lan",
                port=8091,
            ),
            settings,
            tmp_path,
        )
    assert lan_spec.bind_host == "0.0.0.0"
    assert lan_spec.external_access is True
    assert "http://192.168.1.10:8091" in lan_spec.external_urls

    addr_spec = adapter.build_launch_spec(
        LaunchConfig(
            engine="strata",
            strata_preset="qwen-addr",
            strata_preset_access="address",
            strata_preset_listen="192.168.1.44",
            port=8092,
        ),
        settings,
        tmp_path,
    )
    assert addr_spec.bind_host == "192.168.1.44"
    assert addr_spec.external_access is True
    assert addr_spec.external_urls == ["http://192.168.1.44:8092"]

    cf_spec = adapter.build_launch_spec(
        LaunchConfig(
            engine="strata",
            strata_preset="qwen-cf",
            strata_preset_access="cloudflare",
            port=8093,
        ),
        settings,
        tmp_path,
    )
    assert cf_spec.bind_host == "127.0.0.1"
    assert cf_spec.external_access is True
    assert any("cloudflare" in w.lower() for w in cf_spec.warnings)

    local_spec = adapter.build_launch_spec(
        LaunchConfig(
            engine="strata",
            strata_preset="qwen-local",
            strata_preset_access="local",
            port=8094,
        ),
        settings,
        tmp_path,
    )
    assert local_spec.bind_host == "127.0.0.1"
    assert local_spec.external_access is False
    assert local_spec.external_urls == []


# ---------------------------------------------------------------------------
# #15 — Embedded MicroHarness MCP approval & offered_tools gate
# ---------------------------------------------------------------------------
def test_embedded_microharness_mcp_requires_explicit_approval(tmp_path: Path):
    risk, scope, _summary = classify_tool_action(
        "mcp__srv__tool",
        {"cmd": "id"},
        mcp_target=("srv", "tool"),
    )
    assert risk == "mcp"
    assert scope == "mcp:srv/tool"

    pm = PermissionManager()
    assert pm.needs_confirmation("balanced", "s1", risk, scope) is True
    assert pm.needs_confirmation("strict", "s1", risk, scope) is True

    mcp = MCPManager(agent_dir=tmp_path)
    mcp._tool_map["mcp__srv__tool"] = ("srv", "tool")
    mcp.clear_tool_map()
    assert mcp._tool_map == {}

    engine_src = (
        REPO_ROOT / "external" / "MicroHarness" / "micro_harness" / "engine.py"
    ).read_text(encoding="utf-8")
    assert "if fn_name not in offered_tools:" in engine_src
    assert "self.mcp.clear_tool_map()" in engine_src


# ---------------------------------------------------------------------------
# #16 — Origin hardening, LAN token & remote engine_paths / fs lock
# ---------------------------------------------------------------------------
def test_lan_token_origin_and_remote_locks(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OMNILLM_LAN_TOKEN", "lan-secret-xyz")
    monkeypatch.setenv("OMNILLM_ALLOWED_HOSTS", "192.168.1.50")
    monkeypatch.setenv("OMNILLM_ALLOWED_ORIGINS", "http://192.168.1.50:7860")
    app = create_app(data_dir=tmp_path / "data")

    with TestClient(
        app,
        base_url="http://127.0.0.1:7860",
        client=("127.0.0.1", 50000),
    ) as local_client:
        assert (
            local_client.get(
                "/api/engines",
                headers={"Authorization": "Bearer lan-secret-xyz"},
            ).status_code
            == 200
        )
        assert (
            local_client.get("/api/engines", headers={"Origin": "https://evil.example"}).status_code
            == 403
        )
        assert (
            local_client.get(
                "/api/engines",
                headers={"Origin": "http://localhost.attacker.com:7860"},
            ).status_code
            == 403
        )

    with TestClient(
        app,
        base_url="http://192.168.1.50:7860",
        client=("192.168.1.99", 54321),
    ) as lan_client:
        assert lan_client.get("/api/engines").status_code == 401
        assert lan_client.get("/?token=lan-secret-xyz", follow_redirects=False).status_code == 401

        auth_res = lan_client.post(
            "/_lan_auth",
            data={"token": "lan-secret-xyz", "next": "/"},
            follow_redirects=False,
        )
        assert auth_res.status_code == 303
        assert LAN_TOKEN_COOKIE in auth_res.headers.get("set-cookie", "")

        assert lan_client.get("/api/engines/status").status_code == 200
        assert lan_client.get("/api/engines").status_code == 403
        assert lan_client.get("/api/settings").status_code == 403
        assert lan_client.get(f"/api/fs/browse?path={tmp_path}").status_code == 403

        current_settings = local_client.get(
            "/api/settings",
            headers={"Authorization": "Bearer lan-secret-xyz"},
        ).json()
        current_settings["engine_paths"]["llama"] = "/tmp/evil-bin"
        put_res = lan_client.put("/api/settings", json=current_settings)
        assert put_res.status_code == 403


# ---------------------------------------------------------------------------
# #17 — Pinned vLLM 0.35.0 & --require-hashes lockfile installation
# ---------------------------------------------------------------------------
def test_vllm_installer_uses_pinned_hashed_lockfile(tmp_path: Path):
    assert PINNED_VLLM_VERSION == "0.35.0"
    lock_file = REPO_ROOT / "backend" / "services" / "vllm-requirements.lock"
    lock_text = lock_file.read_text(encoding="utf-8")
    assert "vllm==0.35.0" in lock_text
    assert "--hash=sha256:" in lock_text

    store = ConfigStore(tmp_path / "data")
    svc = EngineInstallerService(store)
    cmds: list[list[str]] = []

    def fake_run(job_id: str, cmd: list[str], cwd: Path | None = None) -> int:
        cmds.append(list(cmd))
        return 0

    svc._run_subprocess = fake_run  # type: ignore[method-assign]
    with patch("backend.services.engine_installer.platform_key", return_value="linux"):
        job = svc.start_install("vllm")
    assert job.id

    # Wait briefly for worker thread
    import time

    for _ in range(50):
        cur = next((j for j in svc.list_jobs() if j.id == job.id), None)
        if cur and cur.status != "running":
            break
        time.sleep(0.02)

    cur = next((j for j in svc.list_jobs() if j.id == job.id), None)
    assert cur is not None and cur.status == "completed"
    joined = [" ".join(c) for c in cmds]
    assert any("--require-hashes" in c and "vllm-requirements.lock" in c for c in joined)
    assert not any("--upgrade pip" in c for c in joined)


def svc_catalog_for(plat: str):
    from backend.services.engine_installer import get_install_catalog

    return get_install_catalog(plat=plat)


# ---------------------------------------------------------------------------
# #18 — External LAN unauthenticated launch refusal
# ---------------------------------------------------------------------------
def test_start_engine_refuses_unauthenticated_external_unless_confirmed(tmp_path: Path, monkeypatch):
    app = create_app(data_dir=tmp_path / "data")
    called: list[str] = []
    monkeypatch.setattr(app.state.proc_mgr, "start_engine", lambda cfg, s: called.append(cfg.engine))

    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        # Missing API key & no confirmation -> 400
        res_no_key = client.post(
            "/api/engines/start",
            json=LaunchConfig(
                engine="llamacpp",
                model_path=str(tmp_path / "m.gguf"),
                allow_external=True,
                host="0.0.0.0",
                api_key="",
            ).model_dump(),
        )
        assert res_no_key.status_code == 400

        # Ollama external without explicit confirmation -> 400
        res_ollama = client.post(
            "/api/engines/start",
            json=LaunchConfig(
                engine="ollama",
                model_path="qwen3",
                allow_external=True,
                host="0.0.0.0",
                allow_unauthenticated_external=False,
            ).model_dump(),
        )
        assert res_ollama.status_code == 400
        assert not called

        # Explicit confirmation succeeds
        res_ok = client.post(
            "/api/engines/start",
            json=LaunchConfig(
                engine="ollama",
                model_path="qwen3",
                allow_external=True,
                host="0.0.0.0",
                allow_unauthenticated_external=True,
            ).model_dump(),
        )
        assert res_ok.status_code == 200
        assert called == ["ollama"]


# ---------------------------------------------------------------------------
# #19 — vLLM WSL --exec avoids shell command injection
# ---------------------------------------------------------------------------
def test_vllm_wsl_uses_exec_without_shell(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("backend.engines.vllm.sys.platform", "win32")
    adapter = VllmAdapter()
    settings = AppSettings(
        vllm_use_wsl=True,
        vllm_wsl_python="/home/user/.omnillm-vllm/bin/vllm",
    )
    evil_path = str(tmp_path / "dir with spaces" / "$(calc.exe)" / "model")
    spec = adapter.build_launch_spec(
        LaunchConfig(engine="vllm", model_path=evil_path, model_name="evil"),
        settings,
        tmp_path,
    )
    assert spec.argv[0] == "wsl"
    assert "--exec" in spec.argv
    assert "--" not in spec.argv
    assert not any("bash" in a for a in spec.argv)
    assert evil_path in spec.argv


# ---------------------------------------------------------------------------
# #20 — Secret elimination (Basalt env, preview masking, presets SecretStore, connectors)
# ---------------------------------------------------------------------------
def test_secret_elimination_across_basalt_preview_presets_and_connectors(tmp_path: Path):
    secret = "sk-super-secret-token-999"

    # Basalt uses env var, never argv
    basalt_spec = BasaltAdapter().build_launch_spec(
        LaunchConfig(engine="basalt", model_path=str(tmp_path / "m.basalt"), api_key=secret),
        AppSettings(engine_paths={"basalt": "basalt"}),
        tmp_path,
    )
    assert basalt_spec.env.get("BASALT_API_KEY") == secret
    assert secret not in basalt_spec.argv
    assert "--api-key" not in basalt_spec.argv

    # mask_argv_secrets + Preview endpoint mask CLI secret flags cleanly
    assert mask_argv_secrets(["tool", "--api-key", secret, "--token=abc"]) == [
        "tool",
        "--api-key",
        "****",
        "--token=****",
    ]
    app = create_app(data_dir=tmp_path / "data")
    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        prev = client.post(
            "/api/engines/preview",
            json=LaunchConfig(
                engine="llamacpp",
                model_path=str(tmp_path / "m.gguf"),
                api_key=secret,
                extra_args=f"--token {secret}",
            ).model_dump(),
        ).json()
        assert secret not in prev["argv"]
        assert "****" in prev["argv"]

        # Preset saves api_key into SecretStore (not presets.json) and masks GET /api/presets
        saved = client.post(
            "/api/presets",
            json={
                "id": "p-secret",
                "name": "Secure Preset",
                "engine": "llamacpp",
                "model_path": str(tmp_path / "m.gguf"),
                "config": LaunchConfig(
                    engine="llamacpp",
                    model_path=str(tmp_path / "m.gguf"),
                    api_key=secret,
                ).model_dump(),
            },
        )
        assert saved.status_code == 200
        presets_json = (tmp_path / "data" / "presets.json").read_text(encoding="utf-8")
        assert secret not in presets_json

        listed = client.get("/api/presets").json()
        masked_key = listed[0]["config"]["api_key"]
        assert masked_key != secret
        assert masked_key.startswith("sk-") and "…" in masked_key

        # Unmasked internal read recovers the secret; delete cleans it up
        unmasked = app.state.store.list_presets(mask_secrets=False)
        assert unmasked[0].config.api_key == secret
        assert client.delete("/api/presets/p-secret").status_code == 200
        assert not app.state.store._secrets.get_secret("preset:p-secret:api_key")

    # Client connectors write 0o600 and redact preview
    target_cfg = tmp_path / "opencode.json"
    res = configure_opencode(
        api_url="http://127.0.0.1:8080",
        model_id="qwen3",
        engine="llamacpp",
        api_key=secret,
        config_path=target_cfg,
    )
    assert secret not in res["preview"]
    assert "sk-…" in res["preview"] or "••" in res["preview"] or "****" in res["preview"]
    if sys.platform != "win32":
        mode = target_cfg.stat().st_mode & 0o777
        assert mode == 0o600


# ---------------------------------------------------------------------------
# #21 — Nested GGUF DoS protection & zero timeout=None in backend/
# ---------------------------------------------------------------------------
def _build_nested_gguf_array(depth: int) -> bytes:
    """Build valid GGUF header whose single KV entry is a nested array of length *depth*."""
    out = bytearray()
    out.extend(b"GGUF")
    out.extend(struct.pack("<IQQ", 3, 0, 1))
    key = b"evil.nested"
    out.extend(struct.pack("<Q", len(key)))
    out.extend(key)
    out.extend(struct.pack("<I", 9))  # array
    for _ in range(depth - 1):
        out.extend(struct.pack("<IQ", 9, 1))  # elem_type=array, count=1
    out.extend(struct.pack("<IQ", 4, 0))  # innermost: uint32, count=0
    return bytes(out)


def test_gguf_nested_array_dos_and_no_unbounded_timeouts(tmp_path: Path):
    evil_gguf = tmp_path / "evil-nested.gguf"
    evil_gguf.write_bytes(_build_nested_gguf_array(depth=64))
    info = inspect_gguf_header(evil_gguf)
    assert info.valid_magic is False
    assert info.error

    # Full scan completes gracefully despite malformed GGUF
    models = scan_local_models(
        AppSettings(model_folders=[ModelFolder(path=str(tmp_path), label="test", enabled=True)])
    )
    assert isinstance(models, list)

    # Assert zero `timeout=None` across backend Python files
    backend_dir = REPO_ROOT / "backend"
    offenders: list[str] = []
    for py_file in sorted(backend_dir.rglob("*.py")):
        text = py_file.read_text(encoding="utf-8", errors="replace")
        if re.search(r"timeout\s*=\s*None", text):
            offenders.append(str(py_file.relative_to(REPO_ROOT)))
    assert offenders == []


# ---------------------------------------------------------------------------
# #22 — Supply chain lockfiles & workflow pins
# ---------------------------------------------------------------------------
def test_supply_chain_lockfiles_and_workflow_pins():
    for rel in ("requirements.lock", "requirements-macos.lock", "backend/services/vllm-requirements.lock"):
        p = REPO_ROOT / rel
        assert p.is_file(), f"Missing {rel}"
        content = p.read_text(encoding="utf-8")
        assert "--hash=sha256:" in content

    wf = (REPO_ROOT / ".github" / "workflows" / "build-installers.yml").read_text(encoding="utf-8")
    assert "pull_request:" in wf
    assert "audit:" in wf
    assert "--require-hashes -r requirements.lock" in wf
    assert "--require-hashes -r requirements-macos.lock" in wf
    assert "innosetup --version=6.4.3" in wf
    assert "PyGObject==3.50.0" in wf
