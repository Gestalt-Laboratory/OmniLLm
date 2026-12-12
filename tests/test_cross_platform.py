import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

import launch
from backend import config_store
from backend.engines import get_adapter
from backend.main import create_app
from backend.models import AppSettings, LaunchConfig
from backend.services.client_connectors import default_opencode_path
from backend.services.telemetry import parse_macos_displays_json, parse_rocm_smi_json


def test_frozen_data_and_models_dirs_across_platforms(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))

    # Windows
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "LocalApp"))
    assert config_store.platform_key() == "windows"
    assert config_store.default_data_dir() == tmp_path / "LocalApp" / "OmniLLm" / "data"
    assert config_store.default_models_dir() == tmp_path / "home" / "Documents" / "OmniLLm" / "models"

    # macOS
    monkeypatch.setattr(sys, "platform", "darwin")
    assert config_store.platform_key() == "darwin"
    assert (
        config_store.default_data_dir()
        == tmp_path / "home" / "Library" / "Application Support" / "OmniLLm" / "data"
    )
    assert config_store.default_models_dir() == tmp_path / "home" / "Documents" / "OmniLLm" / "models"

    # Linux (XDG_DATA_HOME)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg_data"))
    assert config_store.platform_key() == "linux"
    assert config_store.default_data_dir() == tmp_path / "xdg_data" / "omnillm" / "data"
    assert config_store.default_models_dir() == tmp_path / "home" / "OmniLLm" / "models"


def test_detect_engine_paths_and_folders_macos_and_linux(monkeypatch, tmp_path: Path):
    home = tmp_path / "home"
    (home / ".local" / "bin").mkdir(parents=True, exist_ok=True)
    (home / "models").mkdir(parents=True, exist_ok=True)
    strata_bin = home / ".local" / "share" / "strata" / "terminal" / "current" / "bin"
    strata_bin.mkdir(parents=True, exist_ok=True)
    (strata_bin / "strata").write_text("#!/bin/sh\n", encoding="utf-8")
    (home / ".local" / "bin" / "llama-server").write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(config_store.shutil, "which", lambda name: None)

    monkeypatch.setattr(sys, "platform", "linux")
    detected_linux = config_store.detect_default_engine_paths()
    assert detected_linux["strata"] == str(strata_bin / "strata")
    assert detected_linux["llamacpp"] == str(home / ".local" / "bin" / "llama-server")
    folders_linux = config_store.detect_default_folders()
    folder_paths_linux = {f.path for f in folders_linux}
    assert str(home / "models") in folder_paths_linux

    home_mac = tmp_path / "home_mac"
    (home_mac / "Models").mkdir(parents=True, exist_ok=True)
    strata_mac = home_mac / ".local" / "share" / "strata" / "terminal" / "current" / "bin"
    strata_mac.mkdir(parents=True, exist_ok=True)
    (strata_mac / "strata").write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home_mac))
    monkeypatch.setattr(sys, "platform", "darwin")
    detected_mac = config_store.detect_default_engine_paths()
    assert detected_mac["strata"] == str(strata_mac / "strata")
    folders_mac = config_store.detect_default_folders()
    assert any(f.path == str(home_mac / "Models") for f in folders_mac)


def test_posix_engines_never_use_exe_or_wsl_or_cmd(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(sys, "platform", "linux")

    settings = AppSettings(
        engine_paths={
            "basalt": "",
            "strata": "",
            "llamacpp": "",
            "vllm": "/usr/local/bin/vllm",
            "ollama": "",
        },
        vllm_use_wsl=True,  # Even if True, POSIX must ignore WSL2
    )

    basalt_spec = get_adapter("basalt").build_launch_spec(
        LaunchConfig(engine="basalt", model_path="/models/test.basalt"), settings, tmp_path
    )
    assert basalt_spec.argv[0] == "basalt"

    strata_spec = get_adapter("strata").build_launch_spec(
        LaunchConfig(engine="strata", model_path="/models/test.gguf"), settings, tmp_path
    )
    assert strata_spec.argv[0] == "strata"
    assert "cmd" not in strata_spec.argv

    llama_spec = get_adapter("llamacpp").build_launch_spec(
        LaunchConfig(engine="llamacpp", model_path="/models/test.gguf"), settings, tmp_path
    )
    assert llama_spec.argv[0] == "llama-server"

    ollama_spec = get_adapter("ollama").build_launch_spec(
        LaunchConfig(engine="ollama", model_path="/models/test.gguf"), settings, tmp_path
    )
    assert ollama_spec.argv[0] == "ollama"

    vllm_status = get_adapter("vllm").detect(settings)
    assert vllm_status.wsl_enabled is False
    vllm_spec = get_adapter("vllm").build_launch_spec(
        LaunchConfig(engine="vllm", model_path="/models/Qwen3-30B"), settings, tmp_path
    )
    assert vllm_spec.argv[0] == "/usr/local/bin/vllm"
    assert "/models/Qwen3-30B" in vllm_spec.argv


def test_parse_macos_displays_apple_silicon_and_discrete():
    payload = json.dumps(
        {
            "SPDisplaysDataType": [
                {
                    "sppci_model": "Apple M3 Max",
                    "sppci_cores": "40",
                    "spdisplays_vendor": "sppci_vendor_Apple",
                    "sppci_bus": "spdisplays_builtin",
                },
                {
                    "sppci_model": "External GPU",
                    "spdisplays_vram": "16 GB",
                },
            ]
        }
    )
    ram_total = 64 * 1024 * 1024 * 1024
    ram_used = 16 * 1024 * 1024 * 1024
    gpus = parse_macos_displays_json(payload, ram_used_bytes=ram_used, ram_total_bytes=ram_total)
    assert len(gpus) == 2
    assert "Apple M3 Max" in gpus[0].name
    assert "40-core Metal" in gpus[0].name
    assert gpus[0].vram_total_mib == 49152.0
    assert gpus[0].vram_used_mib == 12288.0
    assert gpus[1].vram_total_mib == 16384.0


def test_parse_rocm_smi_json():
    payload = json.dumps(
        {
            "card0": {
                "Card Series": "AMD Radeon RX 7900 XTX",
                "GPU use (%)": "62",
                "GPU Memory Allocated (VRAM%)": "40",
                "VRAM Total Memory (B)": str(24 * 1024 * 1024 * 1024),
                "VRAM Total Used Memory (B)": str(8 * 1024 * 1024 * 1024),
                "Temperature (Sensor edge) (C)": "58.0",
                "Average Graphics Package Power (W)": "210.5",
            }
        }
    )
    gpus = parse_rocm_smi_json(payload)
    assert len(gpus) == 1
    assert gpus[0].name == "AMD Radeon RX 7900 XTX"
    assert gpus[0].util_gpu == 62.0
    assert gpus[0].vram_total_mib == 24576.0
    assert gpus[0].vram_used_mib == 8192.0
    assert gpus[0].temp_c == 58.0
    assert gpus[0].power_w == 210.5


def test_opencode_xdg_config_home(monkeypatch, tmp_path: Path):
    xdg = tmp_path / "xdg_cfg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    assert default_opencode_path() == xdg / "opencode" / "opencode.jsonc"


def test_select_webview_gui():
    assert launch.select_webview_gui("win32") == "edgechromium"
    assert launch.select_webview_gui("darwin") == "cocoa"
    assert launch.select_webview_gui("linux") is None


def test_api_system_info_includes_platform_system(tmp_path: Path):
    app = create_app(data_dir=tmp_path / "data")
    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        r = client.get("/api/system/info")
        assert r.status_code == 200
        body = r.json()
        assert body["platform_system"] in ("windows", "darwin", "linux")
