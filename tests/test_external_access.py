from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.engines import get_adapter
from backend.engines.base import resolve_bind_host
from backend.main import create_app
from backend.models import AppSettings, LaunchConfig


def _settings(tmp_path: Path) -> AppSettings:
    return AppSettings(
        engine_paths={
            "basalt": str(tmp_path / "basalt.exe"),
            "strata": str(tmp_path / "strata.cmd"),
            "llamacpp": str(tmp_path / "llama-server.exe"),
            "vllm": str(tmp_path / "vllm"),
            "ollama": str(tmp_path / "ollama.exe"),
        },
        vllm_use_wsl=False,
    )


def test_resolve_bind_host_variants():
    assert resolve_bind_host(LaunchConfig()) == ("127.0.0.1", False)
    assert resolve_bind_host(LaunchConfig(host="localhost", allow_external=False)) == ("127.0.0.1", False)
    assert resolve_bind_host(LaunchConfig(host="127.0.0.1", allow_external=True)) == ("0.0.0.0", True)
    assert resolve_bind_host(LaunchConfig(host="0.0.0.0", allow_external=False)) == ("0.0.0.0", True)
    assert resolve_bind_host(LaunchConfig(host="192.168.1.50", allow_external=True)) == ("192.168.1.50", True)


def test_all_engines_support_local_and_external_access(monkeypatch, tmp_path: Path):
    monkeypatch.setattr("backend.engines.base.get_lan_ipv4_addresses", lambda: ["192.168.1.42"])
    settings = _settings(tmp_path)

    # 1. Basalt
    spec_local = get_adapter("basalt").build_launch_spec(
        LaunchConfig(engine="basalt", model_path="m.basalt", allow_external=False), settings, tmp_path
    )
    assert spec_local.bind_host == "127.0.0.1"
    assert spec_local.external_access is False
    assert spec_local.external_urls == []

    spec_ext = get_adapter("basalt").build_launch_spec(
        LaunchConfig(engine="basalt", model_path="m.basalt", allow_external=True, port=8090), settings, tmp_path
    )
    cfg_file = tmp_path / "basalt_active_config.json"
    assert spec_ext.generated_files[str(cfg_file)]["server"]["host"] == "0.0.0.0"
    assert spec_ext.bind_host == "0.0.0.0"
    assert spec_ext.external_access is True
    assert spec_ext.api_base_url == "http://127.0.0.1:8090"
    assert spec_ext.external_urls == ["http://192.168.1.42:8090"]
    assert any("API Key" in w for w in spec_ext.warnings)

    # 2. Strata: local vs lan vs specific address
    s_local = get_adapter("strata").build_launch_spec(
        LaunchConfig(engine="strata", model_path="m.gguf", allow_external=False), settings, tmp_path
    )
    assert "--access" in s_local.argv and "local" in s_local.argv
    assert s_local.external_access is False

    s_lan = get_adapter("strata").build_launch_spec(
        LaunchConfig(engine="strata", model_path="m.gguf", allow_external=True, api_key="k1"), settings, tmp_path
    )
    assert "--access" in s_lan.argv and "lan" in s_lan.argv
    assert s_lan.external_access is True
    assert s_lan.external_urls == ["http://192.168.1.42:8080"]
    assert not any("API Key" in w for w in s_lan.warnings)

    s_addr = get_adapter("strata").build_launch_spec(
        LaunchConfig(engine="strata", model_path="m.gguf", host="192.168.1.77", allow_external=True, port=8081),
        settings,
        tmp_path,
    )
    assert "--access" in s_addr.argv and "address" in s_addr.argv
    assert "--listen" in s_addr.argv and "192.168.1.77" in s_addr.argv
    assert s_addr.external_urls == ["http://192.168.1.77:8081"]

    # 3. llama.cpp
    l_ext = get_adapter("llamacpp").build_launch_spec(
        LaunchConfig(engine="llamacpp", model_path="m.gguf", allow_external=True, port=8082), settings, tmp_path
    )
    host_idx = l_ext.argv.index("--host")
    assert l_ext.argv[host_idx + 1] == "0.0.0.0"
    assert l_ext.external_urls == ["http://192.168.1.42:8082"]

    # 4. vLLM
    v_ext = get_adapter("vllm").build_launch_spec(
        LaunchConfig(engine="vllm", model_path="Qwen/Qwen3-8B", allow_external=True, port=8000), settings, tmp_path
    )
    v_idx = v_ext.argv.index("--host")
    assert v_ext.argv[v_idx + 1] == "0.0.0.0"
    assert v_ext.external_urls == ["http://192.168.1.42:8000"]

    # 5. Ollama
    o_ext = get_adapter("ollama").build_launch_spec(
        LaunchConfig(engine="ollama", model_path="qwen3:32b", allow_external=True, port=11434), settings, tmp_path
    )
    assert o_ext.env["OLLAMA_HOST"] == "0.0.0.0:11434"
    assert o_ext.external_access is True
    assert o_ext.external_urls == ["http://192.168.1.42:11434"]
    assert any("firewall" in w.lower() for w in o_ext.warnings)


def test_api_system_info_and_preview_external_access(monkeypatch, tmp_path: Path):
    monkeypatch.setattr("backend.main.get_lan_ipv4_addresses", lambda: ["192.168.1.99"])
    monkeypatch.setattr("backend.engines.base.get_lan_ipv4_addresses", lambda: ["192.168.1.99"])
    app = create_app(data_dir=tmp_path / "data")

    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        info = client.get("/api/system/info").json()
        assert info["lan_ips"] == ["192.168.1.99"]

        prev_local = client.post(
            "/api/engines/preview",
            json={"engine": "llamacpp", "model_path": "m.gguf", "allow_external": False, "port": 8080},
        ).json()
        assert prev_local["bind_host"] == "127.0.0.1"
        assert prev_local["external_access"] is False
        assert prev_local["external_urls"] == []

        prev_ext = client.post(
            "/api/engines/preview",
            json={"engine": "llamacpp", "model_path": "m.gguf", "allow_external": True, "port": 8080},
        ).json()
        assert prev_ext["bind_host"] == "0.0.0.0"
        assert prev_ext["external_access"] is True
        assert prev_ext["external_urls"] == ["http://192.168.1.99:8080"]
        assert prev_ext["api_url"] == "http://127.0.0.1:8080"
