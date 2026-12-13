from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.version import APP_VERSION as OMNILLM_VERSION
from micro_harness.__main__ import build_standalone_app
from micro_harness.version import APP_VERSION as MICROHARNESS_VERSION
from micro_harness.updater import (
    UpdateManager,
    is_newer_version,
    parse_semver,
    safe_download_target,
    select_release_asset,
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


def test_microharness_standalone_updates_endpoints(tmp_path: Path, monkeypatch):
    app = build_standalone_app(agent_dir=tmp_path / "agent", workspace=tmp_path)
    updater: UpdateManager = app.state.updater

    async def fake_fetch():
        return {
            "tag_name": "v2.0.0",
            "name": "MicroHarness v2.0.0",
            "html_url": "https://github.com/cobraneeo/MicroHarness/releases/tag/v2.0.0",
            "body": "Notas",
            "assets": [],
        }

    monkeypatch.setattr(updater, "_fetch_latest_release", fake_fetch)

    with TestClient(app, base_url="http://127.0.0.1:8787") as client:
        mode = client.get("/api/app/mode").json()
        assert mode["mode"] == "microharness"
        assert mode["version"] == MICROHARNESS_VERSION

        res = client.post("/api/updates/check").json()
        assert res["update_available"] is True
        assert res["latest_version"] == "2.0.0"
