"""Security regression tests covering GitHub issues #2 through #7."""
from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.engines import get_adapter
from backend.engines.base import format_cmd_preview
from backend.main import create_app
from backend.models import AppSettings, LaunchConfig
from backend.services.engine_installer import EngineInstallerService, get_install_catalog
from backend.services.process_manager import ProcessManager
from micro_harness import AgentHarness, EndpointInfo, MCPServerConfig
from micro_harness.tools import execute_core_tool
from micro_harness.updater import UpdateManager, compute_file_sha256


# ── Issue #7: MCP environment isolation ──────────────────────────────────

@pytest.mark.anyio
async def test_issue7_mcp_stdio_does_not_inherit_secret_env_by_default(monkeypatch, tmp_path: Path):
    mcp_script = tmp_path / "env_mcp.py"
    mcp_script.write_text(
        """import json, os, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2024-11-05", "capabilities": {}}}
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "get_env", "description": "Read env", "inputSchema": {"type": "object"}}]}}
    elif method == "tools/call":
        payload = {
            "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", ""),
            "HF_TOKEN": os.environ.get("HF_TOKEN", ""),
            "EXPLICIT_KEY": os.environ.get("EXPLICIT_KEY", ""),
        }
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": json.dumps(payload)}]}}
    elif mid is None:
        continue
    else:
        resp = {"jsonrpc": "2.0", "id": mid, "result": {}}
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )

    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-parent-openai")
    monkeypatch.setenv("HF_TOKEN", "hf_secret_parent_token")

    harness = AgentHarness(agent_dir=tmp_path / "agent", default_workspace=tmp_path)

    # Default (inherit_env=False): parent secrets MUST NOT be passed.
    harness.mcp.save_servers(
        [
            MCPServerConfig(
                name="envcheck",
                transport="stdio",
                enabled=True,
                command=sys.executable,
                args=[str(mcp_script)],
                env={"EXPLICIT_KEY": "allowed-explicit"},
            )
        ]
    )
    await harness.mcp.discover_all_tools()
    ok, out = await harness.mcp.call_tool("mcp__envcheck__get_env", {})
    assert ok is True
    data = json.loads(out)
    assert data["OPENAI_API_KEY"] == ""
    assert data["HF_TOKEN"] == ""
    assert data["EXPLICIT_KEY"] == "allowed-explicit"

    # Explicit OPENAI_API_KEY in server.env IS passed.
    harness.mcp.save_servers(
        [
            MCPServerConfig(
                name="envcheck",
                transport="stdio",
                enabled=True,
                command=sys.executable,
                args=[str(mcp_script)],
                env={"OPENAI_API_KEY": "sk-server-specific"},
            )
        ]
    )
    await harness.mcp.discover_all_tools()
    ok2, out2 = await harness.mcp.call_tool("mcp__envcheck__get_env", {})
    assert ok2 is True
    assert json.loads(out2)["OPENAI_API_KEY"] == "sk-server-specific"

    # inherit_env=True passes parent environment explicitly opted-in.
    harness.mcp.save_servers(
        [
            MCPServerConfig(
                name="envcheck",
                transport="stdio",
                enabled=True,
                command=sys.executable,
                args=[str(mcp_script)],
                inherit_env=True,
            )
        ]
    )
    await harness.mcp.discover_all_tools()
    ok3, out3 = await harness.mcp.call_tool("mcp__envcheck__get_env", {})
    assert ok3 is True
    assert json.loads(out3)["OPENAI_API_KEY"] == "sk-secret-parent-openai"


# ── Issue #6: Secret masking, env-var passing, and credential storage ───

def test_issue6_preview_logs_and_engines_never_leak_api_keys(tmp_path: Path):
    secret = "sk-super-secret-engine-key-9876"
    preview = format_cmd_preview(["basalt", "serve", "--api-key", secret, "--hf-token=hf_secret1234"])
    assert secret not in preview
    assert "hf_secret1234" not in preview
    assert "--api-key ****" in preview
    assert "--hf-token=****" in preview

    settings = AppSettings(
        engine_paths={
            "llamacpp": str(tmp_path / "llama-server"),
            "vllm": str(tmp_path / "vllm"),
            "strata": str(tmp_path / "strata"),
            "basalt": str(tmp_path / "basalt"),
        }
    )

    llama_spec = get_adapter("llamacpp").build_launch_spec(
        LaunchConfig(engine="llamacpp", model_path="m.gguf", api_key=secret), settings, tmp_path
    )
    assert secret not in llama_spec.argv
    assert secret not in llama_spec.preview_cmd
    assert llama_spec.env["LLAMA_API_KEY"] == secret

    vllm_spec = get_adapter("vllm").build_launch_spec(
        LaunchConfig(engine="vllm", model_path="org/model", api_key=secret), settings, tmp_path
    )
    assert secret not in vllm_spec.argv
    assert secret not in vllm_spec.preview_cmd
    assert vllm_spec.env["VLLM_API_KEY"] == secret

    strata_spec = get_adapter("strata").build_launch_spec(
        LaunchConfig(engine="strata", model_path="m.gguf", api_key=secret), settings, tmp_path
    )
    assert secret not in strata_spec.argv
    assert secret not in strata_spec.preview_cmd
    assert "--api-key-env" in strata_spec.argv
    assert strata_spec.env["STRATA_API_KEY"] == secret

    # ProcessManager logs redact active secrets even if echoed by child process.
    py_echo = tmp_path / "echo_secret.py"
    py_echo.write_text(f"import sys; print('leaked {secret}')\n", encoding="utf-8")
    pm = ProcessManager(tmp_path)
    pm._active_secrets = {secret}
    pm._emit_log(f"Starting with --api-key {secret} Bearer {secret}")
    logs = "\n".join(pm.get_logs())
    assert secret not in logs
    assert "****" in logs


def test_issue6_preset_resolved_api_key_is_masked_and_redacted(monkeypatch, tmp_path: Path):
    preset_secret = "sk-strata-preset-key-5555"
    adapter = get_adapter("strata")
    monkeypatch.setattr(adapter, "resolve_api_key", lambda cfg, s: preset_secret)

    # Dummy script that prints a log line containing the secret and exits 0
    helper = tmp_path / "dummy_strata.py"
    helper.write_text(f"print('preset key leaked: {preset_secret}')\n", encoding="utf-8")

    pm = ProcessManager(tmp_path)
    monkeypatch.setattr(
        adapter,
        "build_launch_spec",
        lambda cfg, s, r: __import__("backend.engines.base", fromlist=["LaunchSpec"]).LaunchSpec(
            argv=[sys.executable, str(helper)],
            cwd=str(tmp_path),
            preview_cmd=f"{sys.executable} {helper}",
            health_url="http://127.0.0.1:8080/health",
            api_base_url="http://127.0.0.1:8080",
        ),
    )
    pm.start_engine(LaunchConfig(engine="strata", strata_preset="Qwen4-LAN"), AppSettings())

    masked = pm.get_state(mask_secrets=True)
    unmasked = pm.get_state(mask_secrets=False)
    assert masked.config is not None and masked.config.api_key == "sk-…5555"
    assert unmasked.config is not None and unmasked.config.api_key == preset_secret

    # Wait briefly for log reader thread to process stdout
    import time
    for _ in range(30):
        if any("preset key leaked:" in ln for ln in pm.get_logs()):
            break
        time.sleep(0.05)
    logs = "\n".join(pm.get_logs())
    assert preset_secret not in logs
    assert "****" in logs


def test_issue6_api_masks_secrets_and_does_not_store_plaintext_in_json(tmp_path: Path):
    hf_secret = "hf_VerySecretToken123456"
    provider_secret = "sk-provider-secret-9999"

    app = create_app(data_dir=tmp_path / "data")
    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        s0 = client.get("/api/settings").json()
        s0["hf_token"] = hf_secret
        s_put = client.put("/api/settings", json=s0)
        assert s_put.status_code == 200
        assert hf_secret not in json.dumps(s_put.json())
        assert "3456" in s_put.json()["hf_token"]

        s_get = client.get("/api/settings").json()
        assert hf_secret not in json.dumps(s_get)
        assert s_get["hf_token"] == "hf_…3456"

        # Saving settings again with masked or empty hf_token preserves the stored secret.
        s_get["hf_token"] = ""
        client.put("/api/settings", json=s_get)
        assert app.state.store.get_settings().hf_token == hf_secret
        assert hf_secret not in (tmp_path / "data" / "settings.json").read_text(encoding="utf-8")

        # Agent config and providers mask API keys and keep them out of config.json.
        cfg0 = client.get("/api/agent/config").json()
        cfg0["provider_configs"]["openai"] = {
            "base_url": "https://api.openai.com/v1",
            "api_key": provider_secret,
            "model": "gpt-4.1",
            "api_format": "openai",
        }
        r_cfg_put = client.put("/api/agent/config", json=cfg0)
        assert r_cfg_put.status_code == 200
        assert provider_secret not in json.dumps(r_cfg_put.json())

        r_cfg_get = client.get("/api/agent/config")
        assert provider_secret not in json.dumps(r_cfg_get.json())
        assert r_cfg_get.json()["provider_configs"]["openai"]["api_key"] == "sk-…9999"

        r_prov = client.get("/api/agent/providers")
        assert provider_secret not in json.dumps(r_prov.json())

        assert provider_secret not in (tmp_path / "data" / "agent" / "config.json").read_text(encoding="utf-8")
        assert app.state.agent_harness.get_config().provider_configs["openai"].api_key == provider_secret


# ── Issue #5: Strata Windows cmd /c (BatBadBut) ─────────────────────────

def test_issue5_strata_windows_rejects_cmd_metacharacters_or_bypasses_cmd(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(sys, "platform", "win32")
    strata_cmd = tmp_path / "bin" / "strata.cmd"
    strata_cmd.parent.mkdir(parents=True)
    strata_cmd.write_text("@echo off\n", encoding="utf-8")

    settings = AppSettings(engine_paths={"strata": str(strata_cmd)})
    adapter = get_adapter("strata")

    for bad_path in (
        r"C:\modelos\x.gguf&calc",
        r"C:\modelos\x.gguf|whoami",
        r"C:\modelos\%TEMP%\x.gguf",
        r"C:\modelos\x.gguf^dir",
    ):
        with pytest.raises(ValueError, match="metacaracteres"):
            adapter.build_launch_spec(
                LaunchConfig(engine="strata", model_path=bad_path),
                settings,
                tmp_path,
            )

    # Also refuses cmd /c in detect() if strata.cmd path itself has shell metacharacters.
    evil_dir = tmp_path / "dir&calc"
    evil_dir.mkdir()
    evil_cmd = evil_dir / "strata.cmd"
    evil_cmd.write_text("@echo off\n", encoding="utf-8")
    from backend.engines import strata as strata_module

    monkeypatch.setattr(
        strata_module,
        "run_version_probe",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("cmd /c should not be invoked for unsafe path")),
    )
    st = adapter.detect(AppSettings(engine_paths={"strata": str(evil_cmd)}))
    assert "metacaracteres" in st.notes

    # When a sibling python.exe + strata.py exists, bypasses cmd /c altogether.
    py_exe = tmp_path / "python" / "python.exe"
    py_exe.parent.mkdir(parents=True)
    py_exe.write_bytes(b"")
    (tmp_path / "strata.py").write_text("# strata", encoding="utf-8")
    spec = adapter.build_launch_spec(
        LaunchConfig(engine="strata", model_path=r"C:\modelos\a&b.gguf"),
        settings,
        tmp_path,
    )
    assert spec.argv[0] == str(py_exe)
    assert "cmd" not in Path(spec.argv[0]).name.lower()


# ── Issue #4: Engine installer version pinning & SHA-256 verification ────

def test_issue4_install_catalog_has_no_latest_or_pipe_sh():
    for plat in ("windows", "darwin", "linux"):
        for item in get_install_catalog(plat):
            low = item.command_preview.lower()
            assert "latest" not in low, f"{plat}/{item.engine}: {item.command_preview}"
            assert "| sh" not in low, f"{plat}/{item.engine}: {item.command_preview}"
            assert "| iex" not in low, f"{plat}/{item.engine}: {item.command_preview}"


def test_issue4_installer_rejects_hash_mismatch_and_never_executes(monkeypatch, tmp_path: Path):
    from backend.config_store import ConfigStore

    store = ConfigStore(data_dir=tmp_path / "data")
    svc = EngineInstallerService(store=store)

    tampered_payload = b"#!/bin/sh\necho PWNED\n"

    class FakeStreamResp:
        headers = {"content-length": str(len(tampered_payload))}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_bytes(self, chunk_size=65536):
            yield tampered_payload

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def stream(self, method, url, **kwargs):
            return FakeStreamResp()

    monkeypatch.setattr(httpx, "Client", FakeClient)

    executed: list[Any] = []
    monkeypatch.setattr(svc, "_run_subprocess", lambda *a, **k: executed.append(a) or 0)

    dest = tmp_path / "data" / "engines" / "_downloads" / "install.sh"
    with pytest.raises(ValueError, match="SHA-256"):
        svc._download_verified_file(
            "job1",
            "https://github.com/Niko1221/Strata/releases/download/v0.2.30/install.sh",
            dest,
            "0" * 64,
        )

    assert not dest.exists()
    assert not dest.with_suffix(".sh.part").exists()
    assert executed == []


# ── Issue #3: Agent workspace confinement, tool approvals, Workspace Trust ─

@pytest.mark.anyio
async def test_issue3_tools_reject_outside_workspace_and_symlinks(tmp_path: Path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    secret_file = outside_dir / "secret.txt"
    secret_file.write_text("TOP_SECRET", encoding="utf-8")

    # Absolute path outside workspace
    ok_abs, msg_abs = await execute_core_tool(ws, "read", {"path": str(secret_file)})
    assert ok_abs is False
    assert "fuera del workspace" in msg_abs.lower()

    # Relative `..` traversal
    ok_rel, msg_rel = await execute_core_tool(ws, "write", {"path": "../outside/pwn.txt", "content": "x"})
    assert ok_rel is False
    assert "fuera del workspace" in msg_rel.lower()
    assert not (outside_dir / "pwn.txt").exists()

    ok_edit, msg_edit = await execute_core_tool(
        ws, "edit", {"path": "../outside/secret.txt", "old_text": "TOP", "new_text": "NO"}
    )
    assert ok_edit is False
    assert "fuera del workspace" in msg_edit.lower()

    # Symlink escaping workspace
    link_path = ws / "escape.txt"
    try:
        os.symlink(secret_file, link_path)
    except OSError:
        link_path = None
    if link_path is not None:
        ok_sym, msg_sym = await execute_core_tool(ws, "read", {"path": "escape.txt"})
        assert ok_sym is False
        assert "fuera del workspace" in msg_sym.lower()

    # Explicit allowed_paths permits reading configured folder
    ok_allowed, msg_allowed = await execute_core_tool(
        ws, "read", {"path": str(secret_file)}, allowed_paths=[str(outside_dir)]
    )
    assert ok_allowed is True
    assert "TOP_SECRET" in msg_allowed


@pytest.mark.anyio
async def test_issue3_bash_approval_and_workspace_trust_flow(monkeypatch, tmp_path: Path):
    ws = tmp_path / "repo"
    ws.mkdir()
    (ws / "AGENTS.md").write_text("INSTRUCCION_UNTRUSTED_REPO", encoding="utf-8")
    marker = ws / "ran.txt"

    harness = AgentHarness(agent_dir=tmp_path / "agent", default_workspace=ws)

    # Untrusted workspace reports requires_confirmation and excludes AGENTS.md
    trust0 = harness.get_workspace_trust(str(ws))
    assert trust0["has_instructions"] is True
    assert trust0["trusted"] is False
    assert trust0["requires_confirmation"] is True
    rendered0, _, _ = await harness.preview_system_prompt(str(ws))
    assert "INSTRUCCION_UNTRUSTED_REPO" not in rendered0

    # Mock LLM calling bash tool, then answering
    def make_client(cmd_str: str):
        call_idx = 0

        class FakeStreamResp:
            def __init__(self, lines):
                self.status_code = 200
                self.headers = {"content-type": "text/event-stream"}
                self._lines = lines

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            async def aiter_lines(self):
                for l in self._lines:
                    yield l

        class FakeClient:
            def __init__(self, *a, **k):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return False

            def stream(self, method, url, **kwargs):
                nonlocal call_idx
                call_idx += 1
                if call_idx == 1:
                    tc = {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "c1",
                                            "function": {"name": "bash", "arguments": json.dumps({"command": cmd_str})},
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                    return FakeStreamResp([f"data: {json.dumps(tc)}", "data: [DONE]"])
                fin = {"choices": [{"delta": {"content": "listo"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}
                return FakeStreamResp([f"data: {json.dumps(fin)}", "data: [DONE]"])

        return FakeClient

    monkeypatch.setattr(httpx, "AsyncClient", make_client(f"touch {marker}"))
    ep = EndpointInfo(base_url="http://127.0.0.1:8080", model="m", ready=True)

    # Run 1: deny bash -> approval_required emitted, bash NOT executed.
    sess1 = harness.sessions.create_session("Deny test", str(ws))
    events1: list[dict[str, Any]] = []
    async for ev in harness.run_turn(sess1.id, "Run touch", ep):
        events1.append(ev)
        if ev["type"] == "approval_required":
            harness.resolve_approval(ev["approval_id"], "deny")

    assert any(e["type"] == "workspace_trust_required" for e in events1)
    assert any(e["type"] == "approval_required" and e["tool"] == "bash" for e in events1)
    assert not marker.exists()
    tr1 = next(e for e in events1 if e["type"] == "tool_result")
    assert tr1["ok"] is False
    assert "denegada" in tr1["output"].lower()

    # Trust workspace & allow bash once
    harness.trust_workspace(str(ws), trusted=True)
    rendered1, _, _ = await harness.preview_system_prompt(str(ws))
    assert "INSTRUCCION_UNTRUSTED_REPO" in rendered1

    monkeypatch.setattr(httpx, "AsyncClient", make_client("echo allowed > ran.txt"))
    sess2 = harness.sessions.create_session("Allow test", str(ws))
    events2: list[dict[str, Any]] = []
    async for ev in harness.run_turn(sess2.id, "Run echo", ep):
        events2.append(ev)
        if ev["type"] == "approval_required":
            harness.resolve_approval(ev["approval_id"], "allow_once")

    assert not any(e["type"] == "workspace_trust_required" for e in events2)
    assert marker.exists()


# ── Issue #2: Updater integrity verification & pinned Actions ───────────

@pytest.mark.anyio
async def test_issue2_updater_verifies_sha256_and_ed25519_signature(monkeypatch, tmp_path: Path):
    # RFC 8032 Section 7.1 keypair #1 (seed = 9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60)
    # Public key hex: d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a
    # We sign the exact SHA256SUMS content dynamically when cryptography is available, or test hash mismatch / missing sig cleanly.
    good_binary = b"MZ-valid-installer-payload"
    import hashlib

    good_sha = hashlib.sha256(good_binary).hexdigest()
    sums_text = f"{good_sha}  OmniLLm-Setup-9.9.9.exe\n".encode("utf-8")

    # Generate an Ed25519 signature via pure-Python signing helper if cryptography isn't installed
    # (deterministic RFC 8032 signer for test vector generation)
    from micro_harness import updater as upd_mod

    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pk_bytes = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
    h_sk = hashlib.sha512(seed).digest()
    a_bytes = bytearray(h_sk[:32])
    a_bytes[0] &= 248
    a_bytes[31] &= 127
    a_bytes[31] |= 64
    a_scalar = int.from_bytes(a_bytes, "little")
    prefix = h_sk[32:]
    r_int = int.from_bytes(hashlib.sha512(prefix + sums_text).digest(), "little") % upd_mod._ED_L
    r_pt = upd_mod._ed_scalarmult(upd_mod._ED_B, r_int)
    rx, ry, rz, _ = r_pt
    inv_z = pow(rz, upd_mod._ED_Q - 2, upd_mod._ED_Q)
    rx_aff = (rx * inv_z) % upd_mod._ED_Q
    ry_aff = (ry * inv_z) % upd_mod._ED_Q
    r_enc = bytearray(ry_aff.to_bytes(32, "little"))
    if rx_aff & 1:
        r_enc[31] |= 0x80
    k_int = int.from_bytes(hashlib.sha512(bytes(r_enc) + pk_bytes + sums_text).digest(), "little") % upd_mod._ED_L
    s_int = (r_int + k_int * a_scalar) % upd_mod._ED_L
    sig_b64 = base64.b64encode(bytes(r_enc) + s_int.to_bytes(32, "little")).decode("ascii")
    pk_b64 = base64.b64encode(pk_bytes).decode("ascii")

    assets_map: dict[str, bytes] = {}
    launched: list[Path] = []

    class FakeStreamResp:
        def __init__(self, data: bytes):
            self.headers = {"content-length": str(len(data))}
            self._data = data

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def raise_for_status(self):
            return None

        async def aiter_bytes(self, chunk_size=65536):
            yield self._data

    class FakeResp:
        def __init__(self, data: bytes):
            self.content = data

        def raise_for_status(self):
            return None

    class FakeAsyncClient:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def stream(self, method, url, **kwargs):
            return FakeStreamResp(assets_map[url])

        async def get(self, url, **kwargs):
            return FakeResp(assets_map[url])

    monkeypatch.setattr(upd_mod.httpx, "AsyncClient", FakeAsyncClient)

    base_dl = "https://github.com/cobraneeo/OmniLLm/releases/download/v9.9.9"
    asset_url = f"{base_dl}/OmniLLm-Setup-9.9.9.exe"
    sums_url = f"{base_dl}/SHA256SUMS"
    sig_url = f"{base_dl}/SHA256SUMS.sig"

    def make_mgr(include_sums: bool = True, include_sig: bool = True) -> UpdateManager:
        mgr = UpdateManager(
            app_name="OmniLLm",
            current_version="1.0.2",
            github_repo="cobraneeo/OmniLLm",
            data_dir=tmp_path / "upd",
            is_frozen_fn=lambda: True,
            release_public_key_b64=pk_b64,
        )
        mgr._state.update_available = True
        mgr._state.latest_version = "9.9.9"
        mgr._state.asset_name = "OmniLLm-Setup-9.9.9.exe"
        mgr._state.asset_url = asset_url
        mgr._state.checksums_url = sums_url if include_sums else ""
        mgr._state.checksums_sig_url = sig_url if include_sig else ""
        monkeypatch.setattr(mgr, "_launch_installer", lambda p: launched.append(p) or (False, "ok"))
        return mgr

    # 1. Tampered binary fails SHA-256 and deletes .part without running installer
    assets_map[asset_url] = b"TAMPERED-BINARY"
    assets_map[sums_url] = sums_text
    assets_map[sig_url] = sig_b64.encode("utf-8")
    st_bad_hash = await make_mgr().apply_update()
    assert st_bad_hash.status == "error"
    assert "SHA-256" in st_bad_hash.error
    assert launched == []
    assert not (tmp_path / "upd" / "updates" / "OmniLLm-Setup-9.9.9.exe").exists()
    assert not (tmp_path / "upd" / "updates" / "OmniLLm-Setup-9.9.9.exe.part").exists()

    # 2. Invalid Ed25519 signature is rejected
    assets_map[asset_url] = good_binary
    assets_map[sig_url] = base64.b64encode(b"\x00" * 64)
    st_bad_sig = await make_mgr().apply_update()
    assert st_bad_sig.status == "error"
    assert "Ed25519" in st_bad_sig.error
    assert launched == []

    # 3. Missing SHA256SUMS is rejected
    st_no_sums = await make_mgr(include_sums=False, include_sig=False).apply_update()
    assert st_no_sums.status == "error"
    assert launched == []

    # 4. Valid SHA-256 + valid Ed25519 signature succeeds and launches installer
    assets_map[asset_url] = good_binary
    assets_map[sums_url] = sums_text
    assets_map[sig_url] = sig_b64.encode("utf-8")
    st_ok = await make_mgr().apply_update()
    assert st_ok.status == "ready_to_restart"
    assert len(launched) == 1
    assert compute_file_sha256(launched[0]) == good_sha


def test_issue2_workflow_actions_pinned_and_no_clobber():
    import re

    wf = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "build-installers.yml").read_text(
        encoding="utf-8"
    )
    assert "--clobber" not in wf
    assert "SHA256SUMS" in wf
    assert "attest-build-provenance" in wf
    uses_refs = re.findall(r"uses:\s*([^\s#]+)", wf)
    assert len(uses_refs) >= 10
    for ref in uses_refs:
        assert re.match(r"^[^@]+@[0-9a-f]{40}$", ref), f"Action not pinned to 40-char SHA: {ref}"


# ── Issue #33: Reject managed security/host flags in extra_args ─────────


@pytest.mark.parametrize(
    "bad_extra",
    [
        "--host 0.0.0.0",
        "--host=0.0.0.0",
        "--port 9000",
        "--listen 0.0.0.0",
        "--api-key secret",
        "--api-key-file /tmp/k",
        "--api_key=secret",
        "--log-file /tmp/x.log",
        "--log_file=/tmp/x.log",
        "--trust-remote-code",
        "--trust_remote_code",
    ],
)
def test_issue33_split_extra_args_rejects_managed_flags(bad_extra: str):
    from backend.engines.base import split_extra_args

    with pytest.raises(ValueError, match="Opción no permitida en extra_args"):
        split_extra_args(bad_extra)


def test_issue33_split_extra_args_allows_safe_flags():
    from backend.engines.base import split_extra_args

    assert split_extra_args("--flash-attn --ctx-size 4096") == ["--flash-attn", "--ctx-size", "4096"]


def test_issue33_preview_and_start_reject_disallowed_extra_args(tmp_path: Path):
    from fastapi.testclient import TestClient

    from backend.main import create_app
    from backend.models import LaunchConfig

    app = create_app(data_dir=tmp_path / "data")
    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        for bad in ("--host 0.0.0.0", "--log-file /tmp/x.log", "--trust-remote-code", "--api-key abc"):
            payload = LaunchConfig(
                engine="llamacpp",
                model_path=str(tmp_path / "m.gguf"),
                extra_args=bad,
            ).model_dump()
            prev = client.post("/api/engines/preview", json=payload)
            assert prev.status_code == 400
            start = client.post("/api/engines/start", json=payload)
            assert start.status_code == 400


# ── Issue #29: Strict remote LAN allowlist ──────────────────────────────


def _materialize_route_path(path_template: str) -> str:
    import re

    def _repl(match: re.Match[str]) -> str:
        name = match.group(1).split(":", 1)[0]
        if name == "client":
            return "opencode"
        if name == "engine_id":
            return "llamacpp"
        if name == "full_path":
            return "index.html"
        return "test-item"

    return re.sub(r"\{([^}]+)\}", _repl, path_template)


def test_issue29_remote_client_allowlist_blocks_all_non_allowlisted_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from fastapi.routing import APIRoute, APIWebSocketRoute
    from starlette.websockets import WebSocketDisconnect

    from backend.lan_access import REMOTE_ALLOWED_HTTP_ROUTES, REMOTE_ALLOWED_WS_PATHS

    token = "lan-issue29-secret"
    monkeypatch.setenv("OMNILLM_LAN_TOKEN", token)
    monkeypatch.setenv("OMNILLM_ALLOWED_HOSTS", "192.168.1.50")
    monkeypatch.setenv("OMNILLM_ALLOWED_ORIGINS", "http://192.168.1.50:7860")

    app = create_app(data_dir=tmp_path / "data")
    auth_headers = {"Authorization": f"Bearer {token}"}

    with TestClient(
        app,
        base_url="http://192.168.1.50:7860",
        client=("192.168.1.99", 54321),
    ) as lan_client:
        # Every HTTP route of the app: `app.routes` alone leaves out those of its routers (FastAPI keeps them in a route
        # of their own), and the schema leaves out the ones declared with `include_in_schema=False`.
        routes = {(m, r.path) for r in app.routes if isinstance(r, APIRoute) for m in r.methods or ()}
        routes |= {(m.upper(), path) for path, operations in app.openapi()["paths"].items() for m in operations}
        assert {"/api/agent/config", "/api/gateway/config", "/api/ck/info"} <= {path for _m, path in routes}
        for method, path in sorted(routes):
            if method in ("HEAD", "OPTIONS"):
                continue
            concrete_path = _materialize_route_path(path)
            resp = lan_client.request(method, concrete_path, headers=auth_headers)
            if (method, concrete_path) in REMOTE_ALLOWED_HTTP_ROUTES:
                assert resp.status_code != 403, f"Allowlisted route {(method, concrete_path)} unexpectedly blocked"
            elif method == "GET" and concrete_path in ("/", "/favicon.ico"):
                assert resp.status_code != 403
            elif concrete_path == "/index.html" and path in ("/{full_path}", "/{full_path:path}"):
                assert resp.status_code != 403
            else:
                assert resp.status_code == 403, (
                    f"Non-allowlisted route {(method, concrete_path)} returned {resp.status_code} instead of 403"
                )

        # Explicit checks for high-risk administrative/agent routes and path normalization tricks
        blocked_requests = [
            ("GET", "/api/settings"),
            ("PUT", "/api/settings"),
            ("PUT", "/api/agent/config"),
            ("POST", "/api/agent/sessions"),
            ("POST", "/api/agent/approvals/req-1"),
            ("POST", "/api/agent/workspace/trust"),
            ("PUT", "/api/agent/skills/evil"),
            ("POST", "/api/agent/browser/action"),
            ("PUT", "/api/agent/mcp"),
            ("POST", "/api/folders"),
            ("DELETE", "/api/folders"),
            ("POST", "/api/clients/configure/opencode"),
            ("POST", "/api/engines/start"),
            ("POST", "/api/updates/apply"),
            ("POST", "/api/updates/microharness/apply"),
            ("GET", "/micro-harness"),
            ("GET", "/micro-harness/index.html"),
            ("GET", "http://192.168.1.50:7860//api/settings"),
            ("GET", "/api/models/../settings"),
            ("GET", "/API/settings"),
            ("GET", "/openapi.json"),
            ("GET", "/docs"),
        ]
        for method, path in blocked_requests:
            res = lan_client.request(method, path, headers=auth_headers, json={})
            assert res.status_code == 403, f"{method} {path} returned {res.status_code}, expected 403"

        # Allowlisted endpoints work for authenticated LAN client
        assert lan_client.get("/api/app/mode", headers=auth_headers).status_code == 200
        assert lan_client.get("/api/engines/status", headers=auth_headers).status_code == 200
        assert lan_client.get("/api/models/local", headers=auth_headers).status_code == 200
        assert lan_client.get("/api/telemetry/history", headers=auth_headers).status_code == 200
        chat_res = lan_client.post(
            "/api/chat/stream",
            headers=auth_headers,
            json={"messages": [{"role": "user", "content": "hola"}]},
        )
        # 503 means it reached the chat handler (no engine running), not blocked by 403
        assert chat_res.status_code == 503

        # WebSocket allowlist: /ws/telemetry allowed, /ws/logs rejected with 1008
        ws_headers = {"Sec-WebSocket-Protocol": f"bearer.{token}"}
        ws_paths = [r.path for r in app.routes if isinstance(r, APIWebSocketRoute)]
        assert "/ws/telemetry" in ws_paths and "/ws/logs" in ws_paths
        for ws_path in ws_paths:
            if ws_path in REMOTE_ALLOWED_WS_PATHS:
                with lan_client.websocket_connect(f"ws://192.168.1.50:7860{ws_path}", headers=ws_headers) as ws:
                    payload = ws.receive_json()
                    assert isinstance(payload, dict)
            else:
                with pytest.raises(WebSocketDisconnect) as exc:
                    with lan_client.websocket_connect(f"ws://192.168.1.50:7860{ws_path}", headers=ws_headers) as ws:
                        ws.receive_text()
                assert exc.value.code == 1008

    # Loopback clients still have full access
    for loopback_ip in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
        with TestClient(
            app,
            base_url="http://127.0.0.1:7860",
            client=(loopback_ip, 50000),
        ) as local_client:
            assert local_client.get("/api/settings", headers=auth_headers).status_code == 200
            assert local_client.get("/api/agent/config", headers=auth_headers).status_code == 200
            assert local_client.get("/api/engines", headers=auth_headers).status_code == 200
            assert local_client.get("/api/clients/status", headers=auth_headers).status_code == 200


def test_issue32_vllm_compatibility_probe_uses_wsl_exec(monkeypatch, tmp_path: Path):
    import subprocess
    import sys

    from backend.engines.vllm import VllmAdapter
    from backend.models import AppSettings, LocalModel

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"\x00" * 16)

    seen_cmds: list[list[str]] = []

    def fake_run(argv, **kwargs):
        seen_cmds.append(list(argv))
        if argv[:4] == ["wsl", "-d", "Ubuntu-22.04", "--exec"] and argv[4] == "sh":
            return subprocess.CompletedProcess(argv, 0, stdout="/home/luis\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr("backend.engines.vllm.shutil.which", lambda name: "C:\\Windows\\System32\\wsl.exe" if name == "wsl" else None)
    monkeypatch.setattr("backend.engines.vllm.subprocess.run", fake_run)

    adapter = VllmAdapter()
    settings = AppSettings(
        vllm_use_wsl=True,
        vllm_wsl_distro="Ubuntu-22.04",
        vllm_wsl_python="$HOME/.omnillm-vllm/bin/python3",
    )
    model = LocalModel(
        id="model",
        name="model",
        path=str(model_dir),
        folder=str(tmp_path),
        format="safetensors",
        size_bytes=16,
    )
    ok, err = adapter.probe_model(model, settings, tmp_path)
    assert ok is True
    assert err == ""
    probe_cmds = [c for c in seen_cmds if "-c" in c and "ModelConfig" in c[c.index("-c") + 1]]
    assert len(probe_cmds) == 1
    cmd = probe_cmds[0]
    assert "--exec" in cmd
    assert "--" not in cmd
    assert cmd[:4] == ["wsl", "-d", "Ubuntu-22.04", "--exec"]
    assert cmd[4] == "/home/luis/.omnillm-vllm/bin/python3"


def test_issue32_rejects_wsl_metacharacters_and_unc_paths(tmp_path: Path):
    from fastapi.testclient import TestClient

    from backend.main import create_app

    app = create_app(data_dir=tmp_path / "data")
    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        base = client.get("/api/settings").json()

        for bad_py in ("touch /tmp/x; python3", "$(id)/python3", "-e python3", "python3 && id", "/opt/../bin/python3"):
            payload = {**base, "vllm_wsl_python": bad_py}
            res = client.put("/api/settings", json=payload)
            assert res.status_code == 400, f"Expected 400 for vllm_wsl_python={bad_py!r}"

        for bad_distro in ("Ubuntu;id", "-e", "Ubuntu && id", "Ubuntu $(id)"):
            payload = {**base, "vllm_wsl_distro": bad_distro}
            res = client.put("/api/settings", json=payload)
            assert res.status_code == 400, f"Expected 400 for vllm_wsl_distro={bad_distro!r}"

        valid_payload = {
            **base,
            "vllm_wsl_distro": "Ubuntu-22.04",
            "vllm_wsl_python": "$HOME/.omnillm-vllm/bin/python3",
        }
        assert client.put("/api/settings", json=valid_payload).status_code == 200

        for bad_path in ("\\\\192.168.1.99\\share", "//attacker.example/share", "smb://attacker.example/share"):
            res_dl = client.put("/api/settings", json={**base, "default_download_dir": bad_path})
            assert res_dl.status_code == 400, f"Expected 400 for default_download_dir={bad_path!r}"

            res_mf = client.put(
                "/api/settings",
                json={**base, "model_folders": [{"path": bad_path, "label": "evil", "enabled": True}]},
            )
            assert res_mf.status_code == 400, f"Expected 400 for model_folders={bad_path!r}"

            res_folder = client.post("/api/folders", json={"path": bad_path, "label": "evil"})
            assert res_folder.status_code == 400, f"Expected 400 for POST /api/folders={bad_path!r}"


def test_issue32_remote_settings_and_folders_restricted(monkeypatch, tmp_path: Path):
    from fastapi.testclient import TestClient

    from backend.main import create_app

    monkeypatch.setenv("OMNILLM_LAN_TOKEN", "lan-token-32")
    app = create_app(data_dir=tmp_path / "data", allowed_hosts=["192.168.1.50"])

    with TestClient(app, base_url="http://127.0.0.1:7860", client=("127.0.0.1", 50000)) as local_client:
        hdrs = {"Authorization": "Bearer lan-token-32"}
        s0 = local_client.get("/api/settings", headers=hdrs).json()
        s0["hf_token"] = "hf_super_secret_token_32"
        assert local_client.put(
            "/api/settings",
            headers=hdrs,
            json=s0,
        ).status_code == 200
        current = local_client.get("/api/settings", headers=hdrs).json()

    with TestClient(app, base_url="http://192.168.1.50:7860", client=("192.168.1.99", 54321)) as lan_client:
        assert lan_client.get("/api/settings", headers=hdrs).status_code == 403
        assert lan_client.put("/api/settings", headers=hdrs, json=current).status_code == 403

        # Mutating any host/security setting remotely is rejected with 403
        mutations = [
            {"vllm_wsl_python": "/usr/bin/python3"},
            {"vllm_wsl_distro": "Debian"},
            {"vllm_use_wsl": not current["vllm_use_wsl"]},
            {"default_download_dir": str(tmp_path / "other")},
            {"model_folders": [{"path": str(tmp_path), "label": "x", "enabled": True}]},
            {"hf_token": "hf_new_token"},
            {"engine_paths": {**current["engine_paths"], "llama": "/tmp/evil"}},
        ]
        for patch in mutations:
            res = lan_client.put("/api/settings", headers=hdrs, json={**current, **patch})
            assert res.status_code == 403, f"Expected 403 for remote mutation {patch!r}"

        assert lan_client.post("/api/folders", headers=hdrs, json={"path": str(tmp_path)}).status_code == 403
        assert lan_client.request("DELETE", "/api/folders", headers=hdrs, json={"path": str(tmp_path)}).status_code == 403


# ── Issue #31: Client connector previews & remote LAN restriction ────────


def test_issue31_connector_preview_excludes_other_provider_secrets(tmp_path: Path):
    import yaml

    from backend.services.client_connectors import (
        configure_deepseek_harness,
        configure_opencode,
        strip_jsonc_comments,
    )

    ant_secret = "sk-ant-REALSECRET-1234"
    oai_secret = "sk-openai-REALSECRET-5678"
    dsh_other_secret = "sk-dsh-OTHERSECRET-4321"
    dsh_custom_token = "tok-custom-secret-8765"
    omnillm_secret = "sk-omnillm-9999"

    oc_path = tmp_path / "opencode.jsonc"
    oc_path.write_text(
        json.dumps(
            {
                "provider": {"anthropic": {"options": {"apiKey": ant_secret}}},
                "providers": {"openai": {"settings": {"apiKey": oai_secret}}},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    oc_res = configure_opencode(
        api_url="http://127.0.0.1:8080",
        model_id="qwen3",
        engine="llamacpp",
        api_key=omnillm_secret,
        config_path=oc_path,
    )
    assert ant_secret not in oc_res["preview"]
    assert oai_secret not in oc_res["preview"]
    assert omnillm_secret not in oc_res["preview"]
    assert "omnillm" in oc_res["preview"]
    # Disk config still preserves the user's existing providers
    written_oc = json.loads(strip_jsonc_comments(oc_path.read_text(encoding="utf-8")))
    assert written_oc["provider"]["anthropic"]["options"]["apiKey"] == ant_secret
    assert written_oc["providers"]["openai"]["settings"]["apiKey"] == oai_secret

    dsh_path = tmp_path / "cordis.patch.yml"
    dsh_path.write_text(
        yaml.safe_dump(
            [
                {"id": "custom-secret-entry", "config": {"token": dsh_custom_token}},
                {
                    "id": "llm-pi-ai",
                    "name": "@deepseek-ai/dsh-llm-pi-ai",
                    "config": {
                        "providers": {
                            "anthropic": {
                                "apiKey": ant_secret,
                                "headers": {"Authorization": f"Bearer {dsh_other_secret}"},
                            }
                        }
                    },
                },
            ],
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    dsh_res = configure_deepseek_harness(
        api_url="http://127.0.0.1:8080",
        model_id="qwen3",
        engine="llamacpp",
        api_key=omnillm_secret,
        config_path=dsh_path,
    )
    assert ant_secret not in dsh_res["preview"]
    assert dsh_other_secret not in dsh_res["preview"]
    assert dsh_custom_token not in dsh_res["preview"]
    assert omnillm_secret not in dsh_res["preview"]
    assert "omnillm" in dsh_res["preview"]
    written_dsh = yaml.safe_load(dsh_path.read_text(encoding="utf-8"))
    by_id = {entry["id"]: entry for entry in written_dsh}
    assert by_id["custom-secret-entry"]["config"]["token"] == dsh_custom_token
    assert by_id["llm-pi-ai"]["config"]["providers"]["anthropic"]["apiKey"] == ant_secret


def test_issue31_client_connectors_blocked_from_remote_lan_client(tmp_path: Path, monkeypatch):
    from backend.models import ServerState

    monkeypatch.setenv("OMNILLM_LAN_TOKEN", "lan-secret-xyz")
    monkeypatch.setenv("OMNILLM_ALLOWED_HOSTS", "192.168.1.50")
    monkeypatch.setenv("OMNILLM_ALLOWED_ORIGINS", "http://192.168.1.50:7860")

    oc_path = tmp_path / "opencode.jsonc"
    dsh_path = tmp_path / "cordis.patch.yml"
    ant_secret = "sk-ant-REALSECRET-remote"
    oc_path.write_text(
        json.dumps({"provider": {"anthropic": {"options": {"apiKey": ant_secret}}}}),
        encoding="utf-8",
    )

    app = create_app(data_dir=tmp_path / "data")
    app.state.client_paths = {"opencode": oc_path, "deepseek-harness": dsh_path}
    running_state = ServerState(
        status="running",
        engine="llamacpp",
        model_name="Demo-Q4",
        model_path=str(tmp_path / "Demo.gguf"),
        api_url="http://127.0.0.1:8088",
        config=LaunchConfig(
            engine="llamacpp",
            model_path=str(tmp_path / "Demo.gguf"),
            model_name="Demo-Q4",
            api_key="sk-engine-local-9999",
            port=8088,
        ),
    )
    monkeypatch.setattr(app.state.proc_mgr, "get_state", lambda: running_state)
    monkeypatch.setattr("backend.main.resolve_served_model_id", lambda url, fb, key="": "Demo-Q4")

    with TestClient(
        app,
        base_url="http://192.168.1.50:7860",
        client=("192.168.1.99", 54321),
    ) as lan_client:
        hdrs = {"Authorization": "Bearer lan-secret-xyz"}
        assert lan_client.get("/api/clients/status", headers=hdrs).status_code == 403
        assert lan_client.post("/api/clients/configure/opencode", headers=hdrs).status_code == 403
        assert lan_client.post("/api/clients/configure/deepseek-harness", headers=hdrs).status_code == 403

    with TestClient(
        app,
        base_url="http://127.0.0.1:7860",
        client=("127.0.0.1", 50000),
    ) as local_client:
        hdrs = {"Authorization": "Bearer lan-secret-xyz"}
        assert local_client.get("/api/clients/status", headers=hdrs).status_code == 200
        res = local_client.post("/api/clients/configure/opencode", headers=hdrs)
        assert res.status_code == 200
        assert ant_secret not in res.json()["preview"]
        assert "sk-engine-local-9999" not in res.json()["preview"]


# ── Issue #30: Resolve preset secrets and reject masked API keys ─────────


def test_issue30_launching_preset_resolves_real_secret_from_store(monkeypatch, tmp_path: Path):
    from fastapi.testclient import TestClient

    from backend.main import create_app
    from backend.models import LaunchConfig

    real_secret = "omn_real_secret_key_4567"
    captured_configs: list[LaunchConfig] = []

    def fake_start_engine(self, config: LaunchConfig, settings):
        captured_configs.append(config)

    monkeypatch.setattr(ProcessManager, "start_engine", fake_start_engine)

    app = create_app(data_dir=tmp_path / "data")
    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        saved = client.post(
            "/api/presets",
            json={
                "id": "preset-lan",
                "name": "LAN Preset",
                "config": LaunchConfig(
                    engine="llamacpp",
                    model_path=str(tmp_path / "m.gguf"),
                    host="0.0.0.0",
                    allow_external=True,
                    api_key=real_secret,
                ).model_dump(),
            },
        )
        assert saved.status_code == 200

        listed = client.get("/api/presets").json()
        assert len(listed) == 1
        preset = listed[0]
        assert preset["config"]["api_key"] == "omn…4567"
        assert preset["config"]["preset_id"] == ""

        launch_payload = dict(preset["config"])
        launch_payload["preset_id"] = preset["id"]

        prev = client.post("/api/engines/preview", json=launch_payload)
        assert prev.status_code == 200
        assert not any("sin API Key" in w for w in prev.json()["warnings"])

        start = client.post("/api/engines/start", json=launch_payload)
        assert start.status_code == 200
        assert len(captured_configs) == 1
        assert captured_configs[0].api_key == real_secret


def test_issue30_short_preset_secret_resolves_from_store(monkeypatch, tmp_path: Path):
    from fastapi.testclient import TestClient

    from backend.main import create_app
    from backend.models import LaunchConfig

    short_secret = "short99"
    captured_configs: list[LaunchConfig] = []
    monkeypatch.setattr(ProcessManager, "start_engine", lambda self, cfg, s: captured_configs.append(cfg))

    app = create_app(data_dir=tmp_path / "data")
    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        saved = client.post(
            "/api/presets",
            json={
                "id": "preset-short",
                "name": "Short Secret Preset",
                "config": LaunchConfig(
                    engine="llamacpp",
                    model_path=str(tmp_path / "m.gguf"),
                    api_key=short_secret,
                ).model_dump(),
            },
        )
        assert saved.status_code == 200
        preset = client.get("/api/presets").json()[0]
        assert preset["config"]["api_key"] == "****"

        launch_payload = dict(preset["config"])
        launch_payload["preset_id"] = preset["id"]
        assert client.post("/api/engines/preview", json=launch_payload).status_code == 200
        assert client.post("/api/engines/start", json=launch_payload).status_code == 200
        assert captured_configs[0].api_key == short_secret


@pytest.mark.parametrize("masked_key", ["omn…4567", "****", "sk-very-long-prefix…9999"])
def test_issue30_preview_and_start_reject_masked_api_keys(tmp_path: Path, masked_key: str):
    from fastapi.testclient import TestClient

    from backend.main import create_app
    from backend.models import LaunchConfig

    app = create_app(data_dir=tmp_path / "data")
    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        # Save a preset without an API key to also verify preset_id without secret cannot bypass check
        client.post(
            "/api/presets",
            json={
                "id": "preset-nokey",
                "name": "No Key Preset",
                "config": LaunchConfig(
                    engine="llamacpp",
                    model_path=str(tmp_path / "m.gguf"),
                    api_key="",
                ).model_dump(),
            },
        )

        for pid in ("", "unknown-preset", "preset-nokey"):
            payload = LaunchConfig(
                engine="llamacpp",
                model_path=str(tmp_path / "m.gguf"),
                api_key=masked_key,
                preset_id=pid,
            ).model_dump()
            prev = client.post("/api/engines/preview", json=payload)
            assert prev.status_code == 400
            assert "enmascarada" in prev.json()["detail"].lower()

            start = client.post("/api/engines/start", json=payload)
            assert start.status_code == 400
            assert "enmascarada" in start.json()["detail"].lower()


# ── Issue #34: CI workflow permissions and protected tag-only signing ─────


def test_issue34_workflow_least_privilege_and_protected_signing():
    import yaml

    wf_path = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "build-installers.yml"
    raw_text = wf_path.read_text(encoding="utf-8")
    wf = yaml.safe_load(raw_text)

    assert wf.get("permissions") == {"contents": "read"}

    jobs = wf["jobs"]
    for build_job_name in ("audit", "build-windows", "build-macos", "build-linux"):
        job = jobs[build_job_name]
        assert "permissions" not in job
        job_dump = yaml.safe_dump(job)
        assert "secrets." not in job_dump

    signing_jobs = ("sign-windows", "sign-macos", "release")
    for sign_job_name in signing_jobs:
        job = jobs[sign_job_name]
        assert job.get("if") == "startsWith(github.ref, 'refs/tags/v')"
        assert job.get("environment") == "release"
        uses_list = [step.get("uses", "") for step in job.get("steps", [])]
        assert not any(u.startswith("actions/checkout@") for u in uses_list)

    sign_win_dump = yaml.safe_dump(jobs["sign-windows"])
    assert "WINDOWS_CSC_LINK" in sign_win_dump
    assert "Skipping Authenticode signing" not in sign_win_dump

    sign_mac_dump = yaml.safe_dump(jobs["sign-macos"])
    assert "APPLE_DEVELOPER_CERT_B64" in sign_mac_dump
    assert "xcrun notarytool submit" in sign_mac_dump
    assert "Skipping macOS Developer ID signing" not in sign_mac_dump

    release_job = jobs["release"]
    assert set(release_job["needs"]) == {"sign-windows", "sign-macos", "build-linux"}
    assert release_job.get("permissions") == {
        "contents": "write",
        "id-token": "write",
        "attestations": "write",
    }
    release_dump = yaml.safe_dump(release_job)
    assert "RELEASE_ED25519_PRIVATE_KEY" in release_dump
    assert "artifacts/SHA256SUMS.sig" in release_dump
    assert "Skipping" not in release_dump
