"""Security & resilience tests for OmniLLm MicroHarness runtime loader (#26 and #27)."""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from backend.harness_loader import (
    _compute_tree_digest,
    _compute_tree_hashes,
    install_runtime_bundle,
    is_compatible_harness_version,
    is_overlay_broken,
    load_micro_harness_with_fallback,
    resolve_harness_runtime,
)
from backend.main import create_app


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
    with pytest.raises(ValueError, match="importación"):
        install_runtime_bundle(broken_tar, "1.0.98", data_dir)

    # Now simulate an overlay whose import breaks at startup (bypass probe at install, fail on startup)
    monkeypatch.setattr("backend.harness_loader.probe_overlay_import", lambda p: (True, ""))
    install_runtime_bundle(broken_tar, "1.0.98", data_dir)
    assert resolve_harness_runtime(data_dir).source == "overlay"

    fallback_info, warn = load_micro_harness_with_fallback(data_dir)
    assert fallback_info.source == "submodule"
    assert warn is not None and "1.0.98" in warn
    assert is_overlay_broken(data_dir, "1.0.98") is True
    assert resolve_harness_runtime(data_dir).source == "submodule"


# ---------------------------------------------------------------------------
# #27 — Version cross-check (tag vs version.py vs manifest.json) & startup SHA-256 re-verification
# ---------------------------------------------------------------------------
def test_issue27_rejects_version_mismatch_and_tampered_or_hand_planted_overlay(tmp_path: Path):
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
    install_runtime_bundle(good_tar, "1.0.97", data_dir)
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
