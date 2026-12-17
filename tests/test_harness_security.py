"""Security & resilience tests for OmniLLm MicroHarness runtime loader (#26 and #27)."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

import backend.harness_loader as harness_loader
from backend.harness_loader import (
    _compute_tree_digest,
    _compute_tree_hashes,
    get_harness_startup_warning,
    install_runtime_bundle,
    is_compatible_harness_version,
    is_overlay_broken,
    load_micro_harness_with_fallback,
    resolve_harness_runtime,
)
from backend.main import create_app


_TEST_SEED = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
_TEST_PUBKEY = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
_TEST_PUBKEY_B64 = base64.b64encode(_TEST_PUBKEY).decode("ascii")


def _sign_runtime_bundle(tar_path: Path, version: str) -> tuple[bytes, bytes]:
    bundle_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest().lower()
    sums_bytes = f"{bundle_sha}  MicroHarness-runtime-{version}.tar.gz\n".encode("utf-8")
    h_sk = hashlib.sha512(_TEST_SEED).digest()
    a_bytes = bytearray(h_sk[:32])
    a_bytes[0] &= 248
    a_bytes[31] &= 127
    a_bytes[31] |= 64
    a_scalar = int.from_bytes(a_bytes, "little")
    prefix = h_sk[32:]
    r_int = int.from_bytes(hashlib.sha512(prefix + sums_bytes).digest(), "little") % harness_loader._ED_L
    rx, ry, rz, _ = harness_loader._ed_scalarmult(harness_loader._ED_B, r_int)
    inv_z = pow(rz, harness_loader._ED_Q - 2, harness_loader._ED_Q)
    r_enc = bytearray(((ry * inv_z) % harness_loader._ED_Q).to_bytes(32, "little"))
    if ((rx * inv_z) % harness_loader._ED_Q) & 1:
        r_enc[31] |= 0x80
    k_int = (
        int.from_bytes(hashlib.sha512(bytes(r_enc) + _TEST_PUBKEY + sums_bytes).digest(), "little")
        % harness_loader._ED_L
    )
    s_int = (r_int + k_int * a_scalar) % harness_loader._ED_L
    sig_bytes = (base64.b64encode(bytes(r_enc) + s_int.to_bytes(32, "little")).decode("ascii") + "\n").encode("utf-8")
    return sums_bytes, sig_bytes


def _make_runtime_tar(
    tar_path: Path,
    *,
    pkg_version: str = "1.0.99",
    manifest_version: str | None = "1.0.99",
    init_code: str = "AgentHarness = object\nEndpointInfo = object\n",
) -> None:
    entries: dict[str, bytes] = {
        "micro_harness/__init__.py": init_code.encode("utf-8"),
        "micro_harness/local_only.py": b"LocalOnlyMiddleware = object\n",
        "micro_harness/router.py": b"create_agent_router = lambda *a, **k: None\n",
        "micro_harness/updater.py": (
            b"UpdateManager = object\n"
            b"create_updates_router = lambda *a, **k: None\n"
            b"select_runtime_bundle_asset = lambda *a, **k: None\n"
        ),
        "micro_harness/version.py": (
            'APP_NAME = "MicroHarness"\n'
            f'APP_VERSION = "{pkg_version}"\n'
            'GITHUB_REPO = "cobraneeo/MicroHarness"\n'
        ).encode("utf-8"),
        "frontend/dist/index.html": b"<!doctype html><html><body>OK</body></html>",
    }
    if manifest_version is not None:
        entries["manifest.json"] = json.dumps(
            {"app": "MicroHarness", "version": manifest_version}
        ).encode("utf-8")
    with tarfile.open(tar_path, "w:gz") as tar:
        for name, content in entries.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))


# ---------------------------------------------------------------------------
# #26 — Compatibility range, subprocess import probe, and broken-overlay fallback
# ---------------------------------------------------------------------------
@pytest.mark.anyio
async def test_issue26_incompatible_release_not_offered_or_installed(tmp_path: Path, monkeypatch):
    assert is_compatible_harness_version("1.0.4") is True
    assert is_compatible_harness_version("1.0.99") is True
    assert is_compatible_harness_version("1.1.0") is False
    assert is_compatible_harness_version("2.0.0") is False

    app = create_app(data_dir=tmp_path / "data")
    mh_updater = app.state.mh_updater

    async def fake_fetch():
        return {
            "tag_name": "v2.0.0",
            "name": "MicroHarness v2.0.0",
            "html_url": "https://github.com/cobraneeo/MicroHarness/releases/tag/v2.0.0",
            "body": "Major breaking release",
            "assets": [
                {
                    "name": "MicroHarness-runtime-2.0.0.tar.gz",
                    "browser_download_url": "https://github.com/cobraneeo/MicroHarness/releases/download/v2.0.0/MicroHarness-runtime-2.0.0.tar.gz",
                    "size": 123,
                }
            ],
        }

    monkeypatch.setattr(mh_updater, "_fetch_latest_release", fake_fetch)
    st = await mh_updater.check_for_updates(force=True)
    assert st.update_available is False

    bad_tar = tmp_path / "v2.tar.gz"
    _make_runtime_tar(bad_tar, pkg_version="2.0.0", manifest_version="2.0.0")
    with pytest.raises(ValueError, match="incompatible"):
        install_runtime_bundle(bad_tar, "2.0.0", tmp_path / "data")


def test_issue26_broken_overlay_falls_back_to_submodule_cleanly(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "data"
    broken_tar = tmp_path / "broken_init.tar.gz"
    _make_runtime_tar(
        broken_tar,
        pkg_version="1.0.98",
        manifest_version="1.0.98",
        init_code='raise RuntimeError("broken overlay boom")\n',
    )

    # Probe catches broken import at install time
    monkeypatch.setattr(harness_loader, "RELEASE_SIGNING_PUBLIC_KEY_B64", _TEST_PUBKEY_B64)
    sums_bytes, sig_bytes = _sign_runtime_bundle(broken_tar, "1.0.98")
    with pytest.raises(ValueError, match="importación"):
        install_runtime_bundle(
            broken_tar,
            "1.0.98",
            data_dir,
            checksums_bytes=sums_bytes,
            checksums_sig_bytes=sig_bytes,
        )

    # Now simulate an overlay whose import breaks at startup (bypass probe at install, fail on startup)
    monkeypatch.setattr("backend.harness_loader.probe_overlay_import", lambda p: (True, ""))
    install_runtime_bundle(
        broken_tar,
        "1.0.98",
        data_dir,
        checksums_bytes=sums_bytes,
        checksums_sig_bytes=sig_bytes,
    )
    assert resolve_harness_runtime(data_dir).source == "overlay"

    fallback_info, warn = load_micro_harness_with_fallback(data_dir)
    assert fallback_info.source == "submodule"
    assert warn is not None and "1.0.98" in warn
    assert is_overlay_broken(data_dir, "1.0.98") is True
    assert resolve_harness_runtime(data_dir).source == "submodule"


# ---------------------------------------------------------------------------
# #27 — Version cross-check (tag vs version.py vs manifest.json) & startup SHA-256 re-verification
# ---------------------------------------------------------------------------
def test_issue27_rejects_version_mismatch_and_tampered_or_hand_planted_overlay(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(harness_loader, "RELEASE_SIGNING_PUBLIC_KEY_B64", _TEST_PUBKEY_B64)
    data_dir = tmp_path / "data"

    # Mismatch between tag and version.py
    mismatch_pkg_tar = tmp_path / "mismatch_pkg.tar.gz"
    _make_runtime_tar(mismatch_pkg_tar, pkg_version="7.0.0", manifest_version="1.0.5")
    with pytest.raises(ValueError, match="version.py"):
        install_runtime_bundle(mismatch_pkg_tar, "1.0.5", data_dir)

    # Mismatch between tag and manifest.json
    mismatch_manifest_tar = tmp_path / "mismatch_manifest.tar.gz"
    _make_runtime_tar(mismatch_manifest_tar, pkg_version="1.0.5", manifest_version="1.0.9")
    with pytest.raises(ValueError, match="manifest.json"):
        install_runtime_bundle(mismatch_manifest_tar, "1.0.5", data_dir)

    # Install a valid compatible overlay 1.0.97
    good_tar = tmp_path / "good.tar.gz"
    _make_runtime_tar(good_tar, pkg_version="1.0.97", manifest_version="1.0.97")
    good_sums, good_sig = _sign_runtime_bundle(good_tar, "1.0.97")
    install_runtime_bundle(
        good_tar,
        "1.0.97",
        data_dir,
        checksums_bytes=good_sums,
        checksums_sig_bytes=good_sig,
    )
    resolved = resolve_harness_runtime(data_dir)
    assert resolved.source == "overlay" and resolved.version == "1.0.97"

    # Tamper a file inside the installed overlay -> ignored on next resolve!
    init_file = resolved.root_dir / "micro_harness" / "__init__.py"
    original_content = init_file.read_text(encoding="utf-8")
    init_file.write_text(original_content + "\n# TAMPERED\n", encoding="utf-8")
    assert resolve_harness_runtime(data_dir).source == "submodule"

    # Restore original content, then plant an unexpected extra file -> ignored too!
    init_file.write_text(original_content, encoding="utf-8")
    assert resolve_harness_runtime(data_dir).source == "overlay"
    planted = resolved.root_dir / "micro_harness" / "evil.py"
    planted.write_text("print('pwn')\n", encoding="utf-8")
    assert resolve_harness_runtime(data_dir).source == "submodule"
    planted.unlink()

    # Verify hand-planted overlay without files/tree_sha256 metadata in active.json is ignored
    manual_dir = data_dir / "micro_harness_runtime" / "versions" / "1.0.99"
    (manual_dir / "micro_harness").mkdir(parents=True, exist_ok=True)
    (manual_dir / "frontend" / "dist").mkdir(parents=True, exist_ok=True)
    (manual_dir / "micro_harness" / "__init__.py").write_text("x = 1\n", encoding="utf-8")
    (manual_dir / "micro_harness" / "version.py").write_text('APP_VERSION = "1.0.99"\n', encoding="utf-8")
    (manual_dir / "frontend" / "dist" / "index.html").write_text("<html></html>", encoding="utf-8")
    (manual_dir / "manifest.json").write_text('{"version": "1.0.99"}', encoding="utf-8")
    (data_dir / "micro_harness_runtime" / "active.json").write_text(
        json.dumps({"version": "1.0.99", "dir": "versions/1.0.99"}),
        encoding="utf-8",
    )
    assert resolve_harness_runtime(data_dir).source == "submodule"


# ---------------------------------------------------------------------------
# #35 — Hand-planted overlay with coherent active.json is rejected without valid Ed25519 signature
# ---------------------------------------------------------------------------
def test_issue35_planted_overlay_with_coherent_active_json_is_rejected_and_warns(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(harness_loader, "RELEASE_SIGNING_PUBLIC_KEY_B64", _TEST_PUBKEY_B64)

    # 1. Exact attack from #35: hand-plant overlay + coherent active.json computed with _compute_tree_hashes
    planted_data = tmp_path / "planted_data"
    runtime_dir = planted_data / "micro_harness_runtime"
    manual_dir = runtime_dir / "versions" / "1.0.99"
    (manual_dir / "micro_harness").mkdir(parents=True, exist_ok=True)
    (manual_dir / "frontend" / "dist").mkdir(parents=True, exist_ok=True)
    (manual_dir / "micro_harness" / "__init__.py").write_text(
        "AgentHarness = object\nEndpointInfo = object\n", encoding="utf-8"
    )
    (manual_dir / "micro_harness" / "version.py").write_text(
        'APP_NAME = "MicroHarness"\nAPP_VERSION = "1.0.99"\nGITHUB_REPO = "cobraneeo/MicroHarness"\n',
        encoding="utf-8",
    )
    (manual_dir / "frontend" / "dist" / "index.html").write_text("<html>planted</html>", encoding="utf-8")
    (manual_dir / "manifest.json").write_text('{"app":"MicroHarness","version":"1.0.99"}', encoding="utf-8")

    files_map = _compute_tree_hashes(manual_dir)
    tree_sha256 = _compute_tree_digest(files_map)
    (runtime_dir / "active.json").write_text(
        json.dumps(
            {
                "version": "1.0.99",
                "dir": "versions/1.0.99",
                "tree_sha256": tree_sha256,
                "files": files_map,
            }
        ),
        encoding="utf-8",
    )

    resolved_planted = resolve_harness_runtime(planted_data)
    assert resolved_planted.source == "submodule"
    warn_planted = get_harness_startup_warning()
    assert warn_planted is not None and "SHA256SUMS" in warn_planted

    info_loaded, warn_loaded = load_micro_harness_with_fallback(planted_data)
    assert info_loaded.source == "submodule"
    assert warn_loaded is not None

    # 2. Unsigned install_runtime_bundle call is rejected
    good_tar = tmp_path / "signed_1_0_96.tar.gz"
    _make_runtime_tar(good_tar, pkg_version="1.0.96", manifest_version="1.0.96")
    with pytest.raises(ValueError, match="SHA256SUMS"):
        install_runtime_bundle(good_tar, "1.0.96", tmp_path / "unsigned_data")

    # 3. Legitimately signed overlay installs and loads across restarts
    signed_data = tmp_path / "signed_data"
    sums_bytes, sig_bytes = _sign_runtime_bundle(good_tar, "1.0.96")
    install_runtime_bundle(
        good_tar,
        "1.0.96",
        signed_data,
        checksums_bytes=sums_bytes,
        checksums_sig_bytes=sig_bytes,
    )
    resolved_ok = resolve_harness_runtime(signed_data)
    assert resolved_ok.source == "overlay"
    assert resolved_ok.version == "1.0.96"
    assert get_harness_startup_warning() is None

    # 4. Invalid Ed25519 signature at startup rejects overlay and sets warning
    sig_file = signed_data / "micro_harness_runtime" / "bundles" / "1.0.96" / "SHA256SUMS.sig"
    valid_sig = sig_file.read_bytes()
    sig_file.write_bytes(base64.b64encode(b"\x00" * 64))
    resolved_bad_sig = resolve_harness_runtime(signed_data)
    assert resolved_bad_sig.source == "submodule"
    assert "Ed25519" in (get_harness_startup_warning() or "")

    # 5. Restore valid sig, then modify extracted file AND coherently update active.json -> still rejected vs signed tar
    sig_file.write_bytes(valid_sig)
    assert resolve_harness_runtime(signed_data).source == "overlay"

    overlay_init = signed_data / "micro_harness_runtime" / "versions" / "1.0.96" / "micro_harness" / "__init__.py"
    overlay_init.write_text("AgentHarness = object\nEndpointInfo = object\n# pwn\n", encoding="utf-8")
    tampered_files = _compute_tree_hashes(signed_data / "micro_harness_runtime" / "versions" / "1.0.96")
    active_path = signed_data / "micro_harness_runtime" / "active.json"
    active_meta = json.loads(active_path.read_text(encoding="utf-8"))
    active_meta["files"] = tampered_files
    active_meta["tree_sha256"] = _compute_tree_digest(tampered_files)
    active_path.write_text(json.dumps(active_meta), encoding="utf-8")

    assert resolve_harness_runtime(signed_data).source == "submodule"
    assert "bundle firmado" in (get_harness_startup_warning() or "")


@pytest.mark.anyio
async def test_issue35_updater_install_persists_signature_and_reloads_after_restart(tmp_path: Path, monkeypatch):
    import micro_harness.updater as upd_mod

    data_dir = tmp_path / "data"
    tar_path = tmp_path / "MicroHarness-runtime-1.0.99.tar.gz"
    _make_runtime_tar(tar_path, pkg_version="1.0.99", manifest_version="1.0.99")
    bundle_bytes = tar_path.read_bytes()
    sums_bytes, sig_bytes = _sign_runtime_bundle(tar_path, "1.0.99")

    monkeypatch.setattr(upd_mod, "RELEASE_SIGNING_PUBLIC_KEY_B64", _TEST_PUBKEY_B64)
    monkeypatch.setattr(harness_loader, "RELEASE_SIGNING_PUBLIC_KEY_B64", _TEST_PUBKEY_B64)

    app = create_app(data_dir=data_dir)
    mh_updater = app.state.mh_updater
    monkeypatch.setattr(mh_updater, "release_public_key_b64", _TEST_PUBKEY_B64)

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
            "body": "Update",
            "assets": [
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

    st = await mh_updater.apply_update()
    assert st.status == "ready_to_restart"

    reloaded = resolve_harness_runtime(data_dir)
    assert reloaded.source == "overlay"
    assert reloaded.version == "1.0.99"
    assert get_harness_startup_warning() is None
