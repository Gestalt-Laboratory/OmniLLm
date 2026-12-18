"""Integration tests for Phase 1: ContextKernelManager, /api/context-kernel/*, and NDA isolation."""
from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.ck_router import create_ck_router
from backend.gateway.store import GatewayStore
from backend.main import create_app
from backend.services.ck_manager import ContextKernelConfig, ContextKernelManager, ServiceId
from micro_harness.secrets import SecretStore

LOCAL = "http://127.0.0.1:7860"
EVIL = "https://attacker.example"


class FakePopen:
    _next_pid = 41000

    def __init__(self, argv: list[str], *, cwd: str, env: dict[str, str], stdout_lines: list[str] | None = None) -> None:
        FakePopen._next_pid += 1
        self.pid = FakePopen._next_pid
        self.argv = list(argv)
        self.cwd = cwd
        self.env = dict(env)
        self.returncode: int | None = None
        text = "\n".join(stdout_lines or [f"started {argv[0]}"]) + "\n"
        self.stdout = io.StringIO(text)

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.returncode = 0

    def kill(self) -> None:
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


def _make_fake_ck_repo(root: Path) -> Path:
    repo = root / "fake-ck"
    for pkg, binary in (("hub", "ck-hub"), ("engine", "context-kernel"), ("ingest", "ck-ingest")):
        (repo / pkg).mkdir(parents=True, exist_ok=True)
        (repo / pkg / "pyproject.toml").write_text(f"[project]\nname = '{pkg}'\n", encoding="utf-8")
        bin_dir = repo / pkg / ".venv" / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        exe = bin_dir / binary
        exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        exe.chmod(0o755)
    return repo


def _secret_store(data_dir: Path) -> SecretStore:
    return SecretStore("omnillm-test", data_dir / ".secrets.json", use_os_keyring=False)


def test_config_rejects_non_loopback_and_duplicate_ports() -> None:
    with pytest.raises(ValueError, match="loopback"):
        ContextKernelConfig(host="0.0.0.0")
    with pytest.raises(ValueError, match="distintos"):
        ContextKernelConfig(hub_port=8766, normal_port=8766, confidential_port=8767)


def test_lifecycle_env_scrubbing_keyring_sync_and_token_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_repo = _make_fake_ck_repo(tmp_path)
    data_dir = tmp_path / "data"
    secrets_store = _secret_store(data_dir)
    gw_store = GatewayStore(data_dir, secrets_store)

    # Simulate polluted parent shell variables that must be scrubbed properly.
    monkeypatch.setenv("CK_CONFIDENTIAL", "1")
    monkeypatch.setenv("CK_PROJECT", "leaked")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-cloud-should-not-reach-nda")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-cloud-should-not-reach-nda")

    spawned: list[FakePopen] = []

    def fake_spawner(cmd: list[str], **kwargs: Any) -> FakePopen:
        tok = kwargs["env"].get("CK_HTTP_TOKEN", "")
        proc = FakePopen(
            cmd,
            cwd=kwargs["cwd"],
            env=kwargs["env"],
            stdout_lines=[f"booting token={tok}" if tok else "hub ready"],
        )
        spawned.append(proc)
        return proc

    probed_order: list[ServiceId] = []

    async def fake_probe(sid: ServiceId, _url: str, _token: str) -> bool:
        probed_order.append(sid)
        return True

    mgr = ContextKernelManager(
        data_dir,
        gw_store,
        local_llm_url_provider=lambda: "http://127.0.0.1:8080/v1",
        spawner=fake_spawner,
        probe_fn=fake_probe,
    )
    mgr.set_config(ContextKernelConfig(repo_path=str(fake_repo), hub_port=18765, normal_port=18766, confidential_port=18767))

    st = asyncio.run(mgr.start())
    assert st["running"] is True
    assert probed_order[0] == "hub"
    assert len(spawned) == 3

    hub_proc, normal_proc, conf_proc = spawned[0], spawned[1], spawned[2]

    # 1. Hub never inherits CK_CONFIDENTIAL or CK_PROJECT, and receives local loopback LLM URL.
    assert "CK_CONFIDENTIAL" not in hub_proc.env
    assert "CK_PROJECT" not in hub_proc.env
    assert hub_proc.env["CK_LLM_BASE_URL"] == "http://127.0.0.1:8080/v1"

    # 2. Normal engine has its token, no CK_CONFIDENTIAL, and keeps cloud keys if needed for cloud embeddings.
    normal_tok = gw_store.context_token("normal")
    conf_tok = gw_store.context_token("confidencial")
    assert normal_tok.startswith("ck_") and conf_tok.startswith("ck_") and normal_tok != conf_tok
    assert normal_proc.env["CK_HTTP_TOKEN"] == normal_tok
    assert "CK_CONFIDENTIAL" not in normal_proc.env

    # 3. Confidential NDA engine enforces CK_CONFIDENTIAL=1, allowlist clients, and strips cloud API keys.
    assert conf_proc.env["CK_CONFIDENTIAL"] == "1"
    assert "omnillm-router" in conf_proc.env["CK_CONFIDENTIAL_CLIENTS"]
    assert conf_proc.env["CK_HTTP_TOKEN"] == conf_tok
    assert "OPENAI_API_KEY" not in conf_proc.env
    assert "OPENROUTER_API_KEY" not in conf_proc.env

    # 4. Secrets never touch JSON files on disk, and GatewayStore URLs are synced automatically.
    on_disk_ck = (data_dir / "context_kernel.json").read_text(encoding="utf-8")
    on_disk_gw = (data_dir / "gateway.json").read_text(encoding="utf-8")
    assert normal_tok not in on_disk_ck and conf_tok not in on_disk_ck
    assert normal_tok not in on_disk_gw and conf_tok not in on_disk_gw
    assert st["gateway_sync"]["synced"] is True
    assert gw_store.get_context_settings().normal_url == "http://127.0.0.1:18766/mcp"
    assert gw_store.get_context_settings().confidential_url == "http://127.0.0.1:18767/mcp"

    # 5. Logs redact raw tokens.
    logs = mgr.get_logs()
    assert all(normal_tok not in line for line in logs["normal_engine"])
    assert all(conf_tok not in line for line in logs["confidential_engine"])

    # 6. Token rotation updates keyring and restarts services.
    rotated = asyncio.run(mgr.rotate_tokens())
    assert rotated["running"] is True
    assert gw_store.context_token("normal") != normal_tok
    assert gw_store.context_token("confidencial") != conf_tok

    # 7. Clean stop terminates all processes.
    stopped = asyncio.run(mgr.stop())
    assert stopped["running"] is False
    assert stopped["any_running"] is False


def test_engine_startup_failure_tears_down_hub(tmp_path: Path) -> None:
    fake_repo = _make_fake_ck_repo(tmp_path)
    data_dir = tmp_path / "data"
    gw_store = GatewayStore(data_dir, _secret_store(data_dir))
    spawned: list[FakePopen] = []

    def fake_spawner(cmd: list[str], **kwargs: Any) -> FakePopen:
        proc = FakePopen(cmd, cwd=kwargs["cwd"], env=kwargs["env"])
        if "--confidential" in cmd:
            proc.returncode = 2  # simulate confidential engine failing on startup
        spawned.append(proc)
        return proc

    async def fake_probe(sid: ServiceId, _url: str, _token: str) -> bool:
        return sid != "confidential_engine"

    mgr = ContextKernelManager(data_dir, gw_store, spawner=fake_spawner, probe_fn=fake_probe, startup_timeout_s=1.0)
    mgr.set_config(ContextKernelConfig(repo_path=str(fake_repo)))

    with pytest.raises(RuntimeError, match="terminó prematuramente"):
        asyncio.run(mgr.start())
    # Hub must not be left orphaned when an engine fails startup.
    assert mgr.any_running() is False


def test_router_proxy_allowlist_and_local_only_protection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. LocalOnlyMiddleware blocks cross-origin and LAN requests to /api/context-kernel/*.
    full_app = create_app(data_dir=tmp_path / "app_data")
    with TestClient(full_app, base_url=LOCAL) as local_client:
        assert local_client.get("/api/context-kernel/status", headers={"Origin": LOCAL}).status_code == 200
        assert local_client.get("/api/context-kernel/status", headers={"Origin": EVIL}).status_code == 403
        assert local_client.post("/api/context-kernel/start", headers={"Origin": EVIL}).status_code == 403

    monkeypatch.setenv("OMNILLM_ALLOWED_HOSTS", "lan-box.local")
    monkeypatch.setenv("OMNILLM_LAN_TOKEN", "lan-secret-token")
    with TestClient(full_app, base_url="http://lan-box.local:7860") as lan_client:
        # Even authenticated LAN clients cannot touch /api/context-kernel (lan_restricted_prefixes).
        resp = lan_client.get(
            "/api/context-kernel/status",
            headers={"Origin": "http://lan-box.local:7860", "Authorization": "Bearer lan-secret-token"},
        )
        assert resp.status_code == 403

    # 2. Hub proxy enforces strict path allowlist and forwards JSON cleanly.
    seen_requests: list[tuple[str, str, str]] = []

    def fake_hub(req: httpx.Request) -> httpx.Response:
        seen_requests.append((req.method, req.url.path, req.headers.get("host", "")))
        if req.url.path == "/api/projects" and req.method == "GET":
            return httpx.Response(200, json={"items": [{"project_id": "pagos", "confidential": True}], "count": 1})
        if req.url.path == "/api/projects" and req.method == "POST":
            body = json.loads(req.content.decode("utf-8"))
            return httpx.Response(200, json={"project_id": "nuevo", "name": body["name"], "confidential": True})
        return httpx.Response(404, json={"error": "no encontrado"})

    data_dir = tmp_path / "proxy_data"
    mgr = ContextKernelManager(data_dir, GatewayStore(data_dir, _secret_store(data_dir)))
    mini = FastAPI()
    mini.include_router(create_ck_router(mgr, hub_transport=httpx.MockTransport(fake_hub)), prefix="/api/context-kernel")

    with TestClient(mini) as client:
        assert client.get("/api/context-kernel/hub/secret-internal").status_code == 400
        assert client.get("/api/context-kernel/hub/projects/../../etc/passwd").status_code in (400, 404)
        assert (
            client.post(
                "/api/context-kernel/hub/projects",
                content=b"{not-json",
                headers={"Content-Type": "application/json"},
            ).status_code
            == 400
        )

        ok_list = client.get("/api/context-kernel/hub/projects")
        assert ok_list.status_code == 200
        assert ok_list.json()["items"][0]["project_id"] == "pagos"

        ok_create = client.post("/api/context-kernel/hub/projects", json={"name": "NDA Core", "repo_path": "/tmp/r"})
        assert ok_create.status_code == 200
        assert ok_create.json()["project_id"] == "nuevo"
        assert seen_requests[0] == ("GET", "/api/projects", "127.0.0.1:8765")


def _free_ports(count: int = 3) -> list[int]:
    import socket

    sockets = []
    ports = []
    for _ in range(count):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        ports.append(s.getsockname()[1])
        sockets.append(s)
    for s in sockets:
        s.close()
    return ports


def test_live_end_to_end_ck_services_and_gateway_nda_enforcement(tmp_path: Path) -> None:
    """Starts real ck-hub and both real MCP engines from OmniLLm, registers normal + NDA projects, and verifies E2E."""
    from backend.services.ck_manager import detect_ck_installation

    inst = detect_ck_installation()
    if not inst.installed:
        pytest.skip("Context Kernel sibling installation not available")

    # Prepare two tiny valid repos + vaults (one normal, one NDA)
    normal_repo = tmp_path / "repo_normal"
    nda_repo = tmp_path / "repo_nda"
    for repo, nid in ((normal_repo, "nota-abierta"), (nda_repo, "nota-secreta")):
        (repo / "vault" / "docs").mkdir(parents=True)
        (repo / "vault" / "docs" / f"{nid}.md").write_text(
            f"---\nid: {nid}\ntitle: Resumen {nid}\ntype: doc-tecnica\ndomain: core\n"
            "provenance: human\nvolatility: stable\nstatus: vigente\n"
            f"summary: Resumen verificado de {nid}.\n---\n\n# Resumen\n\nContenido de {nid}.\n",
            encoding="utf-8",
        )
        spec_dir = repo / "openspec" / "specs" / "core"
        spec_dir.mkdir(parents=True)
        (spec_dir / "spec.md").write_text(
            "# Core\n\n## Purpose\nBase.\n\n## Requirements\n\n"
            "### Requirement: Arranque limpio\nEl sistema DEBE arrancar limpio.\n\n"
            "#### Scenario: Inicio\n- **WHEN** inicia\n- **THEN** responde OK\n",
            encoding="utf-8",
        )

    hub_port, normal_port, conf_port = _free_ports(3)
    app = create_app(data_dir=tmp_path / "omnillm_data")
    with TestClient(app, base_url=LOCAL) as client:
        try:
            cfg_res = client.put(
                "/api/context-kernel/config",
                json={
                    "enabled": False,
                    "repo_path": "",
                    "hub_db_path": "",
                    "host": "127.0.0.1",
                    "hub_port": hub_port,
                    "normal_port": normal_port,
                    "confidential_port": conf_port,
                    "sync_gateway": True,
                    "confidential_clients": "omnillm-router,micro-harness,opencode",
                    "sync_interval": 0,
                },
            )
            assert cfg_res.status_code == 200

            started = client.post("/api/context-kernel/start")
            assert started.status_code == 200, started.text
            assert started.json()["running"] is True
            assert started.json()["gateway_sync"]["synced"] is True

            # Register normal and confidential projects through OmniLLm's ck-hub proxy
            p_norm = client.post(
                "/api/context-kernel/hub/projects",
                json={
                    "name": "Proyecto Abierto",
                    "repo_path": str(normal_repo),
                    "vault_path": str(normal_repo / "vault"),
                    "embeddings": "hash",
                    "confidential": False,
                },
            )
            assert p_norm.status_code == 200, p_norm.text
            norm_id = p_norm.json()["project_id"]

            p_nda = client.post(
                "/api/context-kernel/hub/projects",
                json={
                    "name": "Proyecto NDA",
                    "repo_path": str(nda_repo),
                    "vault_path": str(nda_repo / "vault"),
                    "embeddings": "hash",
                    "confidential": True,
                },
            )
            assert p_nda.status_code == 200, p_nda.text
            nda_id = p_nda.json()["project_id"]

            # Gateway /api/gateway/context/test exercises real MCP initialize + read_requirements + get_context!
            t_norm = client.post("/api/gateway/context/test", json={"engine": "normal", "project": norm_id})
            assert t_norm.status_code == 200
            assert t_norm.json()["ok"] is True
            assert t_norm.json()["requirements_status"] == "vigente"
            assert t_norm.json()["notes"] >= 1

            # Normal engine refuses NDA project with confidential=True
            t_leak = client.post("/api/gateway/context/test", json={"engine": "normal", "project": nda_id})
            assert t_leak.status_code == 200
            assert t_leak.json()["ok"] is False
            assert t_leak.json()["confidential"] is True

            # Confidential engine serves NDA project to omnillm-router
            t_nda = client.post("/api/gateway/context/test", json={"engine": "confidencial", "project": nda_id})
            assert t_nda.status_code == 200
            assert t_nda.json()["ok"] is True
            assert t_nda.json()["requirements_status"] == "vigente"
            assert t_nda.json()["notes"] >= 1
        finally:
            stop_res = client.post("/api/context-kernel/stop")
            assert stop_res.status_code == 200
            assert stop_res.json()["any_running"] is False
