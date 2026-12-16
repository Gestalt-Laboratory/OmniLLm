from __future__ import annotations

import base64
import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.harness_loader import install_runtime_bundle, resolve_harness_runtime
from backend.main import create_app
from backend.version import APP_VERSION as OMNILLM_VERSION
from micro_harness import updater as upd_mod
from micro_harness.version import APP_VERSION as MICROHARNESS_VERSION
from micro_harness.updater import (
    UpdateManager,
    is_newer_version,
    parse_semver,
    safe_download_target,
    select_release_asset,
    select_runtime_bundle_asset,
    validate_release_asset_url,
)


def test_semver_comparison():
    assert parse_semver("v1.0.2") == (1, 0, 2)
    assert parse_semver("1.10.0-beta.1") == (1, 10, 0)
    assert is_newer_version("v1.0.2", "1.0.1") is True
    assert is_newer_version("v1.10.0", "1.2.9") is True
    assert is_newer_version("v1.0.2", "1.0.2") is False
    assert is_newer_version("v1.0.1", "1.0.2") is False


def test_select_release_asset_across_platforms():
    assets = [
        {"name": "OmniLLm-Setup-1.0.2.exe", "browser_download_url": "https://github.com/cobraneeo/OmniLLm/releases/download/v1.0.2/OmniLLm-Setup-1.0.2.exe", "size": 100},
        {"name": "MicroHarness-Setup-1.0.2.exe", "browser_download_url": "https://github.com/cobraneeo/OmniLLm/releases/download/v1.0.2/MicroHarness-Setup-1.0.2.exe", "size": 50},
        {"name": "OmniLLm-1.0.2-macos-arm64.dmg", "browser_download_url": "https://github.com/cobraneeo/OmniLLm/releases/download/v1.0.2/OmniLLm-1.0.2-macos-arm64.dmg", "size": 120},
        {"name": "OmniLLm-1.0.2-macos-x86_64.dmg", "browser_download_url": "https://github.com/cobraneeo/OmniLLm/releases/download/v1.0.2/OmniLLm-1.0.2-macos-x86_64.dmg", "size": 120},
        {"name": "OmniLLm-1.0.2-linux-x86_64.AppImage", "browser_download_url": "https://github.com/cobraneeo/OmniLLm/releases/download/v1.0.2/OmniLLm-1.0.2-linux-x86_64.AppImage", "size": 130},
        {"name": "omnillm_1.0.2_amd64.deb", "browser_download_url": "https://github.com/cobraneeo/OmniLLm/releases/download/v1.0.2/omnillm_1.0.2_amd64.deb", "size": 110},
    ]

    assert select_release_asset(assets, "OmniLLm", plat="win32", arch="AMD64")["name"] == "OmniLLm-Setup-1.0.2.exe"
    assert select_release_asset(assets, "MicroHarness", plat="win32", arch="AMD64")["name"] == "MicroHarness-Setup-1.0.2.exe"
    assert select_release_asset(assets, "OmniLLm", plat="darwin", arch="arm64")["name"] == "OmniLLm-1.0.2-macos-arm64.dmg"
    assert select_release_asset(assets, "OmniLLm", plat="darwin", arch="x86_64")["name"] == "OmniLLm-1.0.2-macos-x86_64.dmg"
    assert select_release_asset(assets, "OmniLLm", plat="linux", arch="x86_64")["name"] == "OmniLLm-1.0.2-linux-x86_64.AppImage"


def test_release_asset_url_and_path_validation(tmp_path: Path):
    valid = "https://github.com/cobraneeo/OmniLLm/releases/download/v1.0.2/OmniLLm-Setup-1.0.2.exe"
    assert validate_release_asset_url(valid, "cobraneeo/OmniLLm") == valid

    with pytest.raises(ValueError):
        validate_release_asset_url("https://evil.example/OmniLLm-Setup-1.0.2.exe", "cobraneeo/OmniLLm")

    with pytest.raises(ValueError):
        validate_release_asset_url("https://github.com/other/repo/releases/download/v1.0.2/app.exe", "cobraneeo/OmniLLm")

    target = safe_download_target(tmp_path / "updates", "OmniLLm-Setup-1.0.2.exe")
    assert target.parent == (tmp_path / "updates").resolve()

    with pytest.raises(ValueError):
        safe_download_target(tmp_path / "updates", "..")


def test_omnillm_updates_endpoints_and_security(tmp_path: Path, monkeypatch):
    app = create_app(data_dir=tmp_path / "data")
    updater: UpdateManager = app.state.updater

    async def fake_fetch():
        return {
            "tag_name": "v9.9.9",
            "name": "OmniLLm v9.9.9",
            "html_url": "https://github.com/cobraneeo/OmniLLm/releases/tag/v9.9.9",
            "body": "- Mejora de prueba",
            "published_at": "2026-12-13T10:00:00Z",
            "assets": [
                {
                    "name": "OmniLLm-Setup-9.9.9.exe",
                    "browser_download_url": "https://github.com/cobraneeo/OmniLLm/releases/download/v9.9.9/OmniLLm-Setup-9.9.9.exe",
                    "size": 123456,
                }
            ],
        }

    monkeypatch.setattr(updater, "_fetch_latest_release", fake_fetch)

    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        assert client.get("/api/app/mode").json()["version"] == OMNILLM_VERSION

        st0 = client.get("/api/updates/status").json()
        assert st0["current_version"] == OMNILLM_VERSION
        assert st0["auto_check_updates"] is True

        st1 = client.post("/api/updates/check").json()
        assert st1["update_available"] is True
        assert st1["latest_version"] == "9.9.9"
        assert st1["status"] == "available"
        assert st1["dismissed"] is False

        st2 = client.post("/api/updates/dismiss").json()
        assert st2["dismissed"] is True

        st3 = client.put("/api/updates/preferences", json={"auto_install_updates": True}).json()
        assert st3["auto_install_updates"] is True

        # Cross-origin blocked by LocalOnlyMiddleware
        evil = client.post("/api/updates/apply", headers={"Origin": "https://attacker.example"})
        assert evil.status_code == 403


@pytest.mark.anyio
async def test_omnillm_embedded_microharness_updater_and_overlay(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "data"
    app = create_app(data_dir=data_dir)
    mh_updater: UpdateManager = app.state.mh_updater

    # Build a synthetic compatible v1.0.99 MicroHarness runtime bundle archive
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        entries = {
            "manifest.json": json.dumps({"app": "MicroHarness", "version": "1.0.99"}).encode("utf-8"),
            "micro_harness/__init__.py": b'AgentHarness = object\nEndpointInfo = object\n',
            "micro_harness/local_only.py": b'LocalOnlyMiddleware = object\n',
            "micro_harness/router.py": b'create_agent_router = lambda *a, **k: None\n',
            "micro_harness/updater.py": (
                b'UpdateManager = object\n'
                b'create_updates_router = lambda *a, **k: None\n'
                b'select_runtime_bundle_asset = lambda *a, **k: None\n'
            ),
            "micro_harness/version.py": (
                'APP_NAME = "MicroHarness"\n'
                'APP_VERSION = "1.0.99"\n'
                'GITHUB_REPO = "cobraneeo/MicroHarness"\n'
            ).encode("utf-8"),
            "frontend/dist/index.html": b"<!doctype html><html><body>OVERLAY-1.0.99</body></html>",
        }
        for name, content in entries.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    bundle_bytes = buf.getvalue()
    bundle_sha = hashlib.sha256(bundle_bytes).hexdigest()
    sums_bytes = f"{bundle_sha}  MicroHarness-runtime-1.0.99.tar.gz\n".encode("utf-8")

    # Sign SHA256SUMS using pure-Python Ed25519 helpers from micro_harness.updater
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    pk_bytes = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
    h_sk = hashlib.sha512(seed).digest()
    a_bytes = bytearray(h_sk[:32])
    a_bytes[0] &= 248
    a_bytes[31] &= 127
    a_bytes[31] |= 64
    a_scalar = int.from_bytes(a_bytes, "little")
    prefix = h_sk[32:]
    r_int = int.from_bytes(hashlib.sha512(prefix + sums_bytes).digest(), "little") % upd_mod._ED_L
    rx, ry, rz, _ = upd_mod._ed_scalarmult(upd_mod._ED_B, r_int)
    inv_z = pow(rz, upd_mod._ED_Q - 2, upd_mod._ED_Q)
    r_enc = bytearray(((ry * inv_z) % upd_mod._ED_Q).to_bytes(32, "little"))
    if ((rx * inv_z) % upd_mod._ED_Q) & 1:
        r_enc[31] |= 0x80
    k_int = int.from_bytes(hashlib.sha512(bytes(r_enc) + pk_bytes + sums_bytes).digest(), "little") % upd_mod._ED_L
    s_int = (r_int + k_int * a_scalar) % upd_mod._ED_L
    pub_b64 = base64.b64encode(pk_bytes).decode("ascii")
    sig_bytes = (base64.b64encode(bytes(r_enc) + s_int.to_bytes(32, "little")).decode("ascii") + "\n").encode("utf-8")
    monkeypatch.setattr(upd_mod, "RELEASE_SIGNING_PUBLIC_KEY_B64", pub_b64)
    monkeypatch.setattr("backend.harness_loader.RELEASE_SIGNING_PUBLIC_KEY_B64", pub_b64)
    monkeypatch.setattr(mh_updater, "release_public_key_b64", pub_b64)
    base_url = "https://github.com/cobraneeo/MicroHarness/releases/download/v1.0.99"
    remote_files = {
        f"{base_url}/MicroHarness-runtime-1.0.99.tar.gz": bundle_bytes,
        f"{base_url}/SHA256SUMS": sums_bytes,
        f"{base_url}/SHA256SUMS.sig": sig_bytes,
    }

    async def fake_fetch():
        return {
            "tag_name": "v1.0.99",
            "name": "MicroHarness v1.0.99",
            "html_url": "https://github.com/cobraneeo/MicroHarness/releases/tag/v1.0.99",
            "body": "- Mejoras en MicroHarness",
            "assets": [
                {
                    "name": "MicroHarness-Setup-1.0.99.exe",
                    "browser_download_url": f"{base_url}/MicroHarness-Setup-1.0.99.exe",
                    "size": 100,
                },
                {
                    "name": "MicroHarness-runtime-1.0.99.tar.gz",
                    "browser_download_url": f"{base_url}/MicroHarness-runtime-1.0.99.tar.gz",
                    "size": len(bundle_bytes),
                },
                {
                    "name": "SHA256SUMS",
                    "browser_download_url": f"{base_url}/SHA256SUMS",
                    "size": len(sums_bytes),
                },
                {
                    "name": "SHA256SUMS.sig",
                    "browser_download_url": f"{base_url}/SHA256SUMS.sig",
                    "size": len(sig_bytes),
                },
            ],
        }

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
            return FakeStreamResp(remote_files[url])

        async def get(self, url, **kwargs):
            return FakeResp(remote_files[url])

    monkeypatch.setattr(mh_updater, "_fetch_latest_release", fake_fetch)
    monkeypatch.setattr(upd_mod.httpx, "AsyncClient", FakeAsyncClient)

    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        mode = client.get("/api/app/mode").json()
        assert mode["mode"] == "omnillm"
        assert mode["micro_harness_version"] == MICROHARNESS_VERSION

        # Submodule UI serves cleanly and blocks traversal
        assert client.get("/micro-harness/").status_code == 200
        assert client.get("/micro-harness/..%2f..%2fetc/passwd").status_code == 404

        chk = client.post("/api/updates/microharness/check").json()
        assert chk["update_available"] is True
        assert chk["latest_version"] == "1.0.99"
        assert chk["asset_name"] == "MicroHarness-runtime-1.0.99.tar.gz"
        assert chk["can_self_update"] is True

        # Tampered archive fails SHA-256 and never creates active.json
        remote_files[f"{base_url}/MicroHarness-runtime-1.0.99.tar.gz"] = b"CORRUPT"
        bad_apply = client.post("/api/updates/microharness/apply").json()
        assert bad_apply["status"] == "error"
        assert "SHA-256" in bad_apply["error"]
        assert not (data_dir / "micro_harness_runtime" / "active.json").exists()

        # Valid archive installs overlay and updates UI served under /micro-harness/
        remote_files[f"{base_url}/MicroHarness-runtime-1.0.99.tar.gz"] = bundle_bytes
        ok_apply = client.post("/api/updates/microharness/apply").json()
        assert ok_apply["status"] == "ready_to_restart"
        assert "1.0.99" in ok_apply["message"]

        resolved = resolve_harness_runtime(data_dir)
        assert resolved.source == "overlay"
        assert resolved.version == "1.0.99"
        assert "OVERLAY-1.0.99" in client.get("/micro-harness/").text

        # Lower/incompatible version overlay is rejected (#26) and equal version stays on submodule
        old_tar = tmp_path / "old.tar.gz"
        with tarfile.open(old_tar, "w:gz") as tar:
            for name, content in {
                "manifest.json": b'{"version": "0.1.0"}',
                "micro_harness/__init__.py": b"",
                "micro_harness/version.py": b'APP_VERSION = "0.1.0"\n',
                "frontend/dist/index.html": b"OLD",
            }.items():
                info = tarfile.TarInfo(name=name)
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
        with pytest.raises(ValueError, match="incompatible"):
            install_runtime_bundle(old_tar, "0.1.0", data_dir)

        eq_tar = tmp_path / "eq.tar.gz"
        with tarfile.open(eq_tar, "w:gz") as tar:
            for name, content in {
                "manifest.json": json.dumps({"version": MICROHARNESS_VERSION}).encode("utf-8"),
                "micro_harness/__init__.py": b'AgentHarness = object\nEndpointInfo = object\n',
                "micro_harness/local_only.py": b'LocalOnlyMiddleware = object\n',
                "micro_harness/router.py": b'create_agent_router = lambda *a, **k: None\n',
                "micro_harness/updater.py": (
                    b'UpdateManager = object\n'
                    b'create_updates_router = lambda *a, **k: None\n'
                    b'select_runtime_bundle_asset = lambda *a, **k: None\n'
                ),
                "micro_harness/version.py": (
                    f'APP_NAME = "MicroHarness"\n'
                    f'APP_VERSION = "{MICROHARNESS_VERSION}"\n'
                    f'GITHUB_REPO = "cobraneeo/MicroHarness"\n'
                ).encode("utf-8"),
                "frontend/dist/index.html": b"OLD",
            }.items():
                info = tarfile.TarInfo(name=name)
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
        eq_sha = hashlib.sha256(eq_tar.read_bytes()).hexdigest().lower()
        eq_sums = f"{eq_sha}  MicroHarness-runtime-{MICROHARNESS_VERSION}.tar.gz\n".encode("utf-8")
        eq_r_int = int.from_bytes(hashlib.sha512(prefix + eq_sums).digest(), "little") % upd_mod._ED_L
        eq_rx, eq_ry, eq_rz, _ = upd_mod._ed_scalarmult(upd_mod._ED_B, eq_r_int)
        eq_inv_z = pow(eq_rz, upd_mod._ED_Q - 2, upd_mod._ED_Q)
        eq_r_enc = bytearray(((eq_ry * eq_inv_z) % upd_mod._ED_Q).to_bytes(32, "little"))
        if ((eq_rx * eq_inv_z) % upd_mod._ED_Q) & 1:
            eq_r_enc[31] |= 0x80
        eq_k_int = int.from_bytes(hashlib.sha512(bytes(eq_r_enc) + pk_bytes + eq_sums).digest(), "little") % upd_mod._ED_L
        eq_s_int = (eq_r_int + eq_k_int * a_scalar) % upd_mod._ED_L
        eq_sig = (base64.b64encode(bytes(eq_r_enc) + eq_s_int.to_bytes(32, "little")).decode("ascii") + "\n").encode("utf-8")
        install_runtime_bundle(
            eq_tar,
            MICROHARNESS_VERSION,
            data_dir,
            checksums_bytes=eq_sums,
            checksums_sig_bytes=eq_sig,
        )
        assert resolve_harness_runtime(data_dir).source == "submodule"

        # Path traversal inside runtime tar archive is rejected
        evil_tar = tmp_path / "evil.tar.gz"
        with tarfile.open(evil_tar, "w:gz") as tar:
            info = tarfile.TarInfo(name="../escape.txt")
            info.size = 3
            tar.addfile(info, io.BytesIO(b"pwn"))
        with pytest.raises(ValueError, match="Ruta inválida"):
            install_runtime_bundle(evil_tar, "1.0.99", data_dir)
