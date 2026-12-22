import pytest
import sys
from pathlib import Path

from backend.engines import get_adapter
from backend.engines.vllm import windows_to_wsl_path
from backend.models import AppSettings, LaunchConfig


def _settings(tmp_path: Path) -> AppSettings:
    return AppSettings(
        engine_paths={
            "basalt": str(tmp_path / "basalt.exe"),
            "strata": str(tmp_path / "strata.cmd"),
            "llamacpp": str(tmp_path / "llama-server.exe"),
            "vllm": "",
            "ollama": str(tmp_path / "ollama.exe"),
        },
        vllm_use_wsl=True,
        vllm_wsl_python="vllm",
    )


def test_basalt_build_launch_spec(tmp_path: Path):
    cfg = LaunchConfig(
        engine="basalt",
        model_path="C:/models/Qwen4-35B-A3B-NVFP4.basalt",
        max_context=65536,
        kv_cache_type="int8",
        vision="dynamic",
        vram_reserve_mib=700,
        resident_experts=True,
        ple_io="ram",
        port=8085,
    )
    spec = get_adapter("basalt").build_launch_spec(cfg, _settings(tmp_path), tmp_path)
    assert "serve" in spec.argv
    assert "--config" in spec.argv
    cfg_file = tmp_path / "basalt_active_config.json"
    assert cfg_file.exists()
    generated = spec.generated_files[str(cfg_file)]
    assert generated["models"][0]["max-context"] == 65536
    assert generated["models"][0]["kv"] == "int8"
    assert generated["models"][0]["vision"] == "dynamic"
    assert generated["engine"]["ple-io"] == "ram"
    assert generated["server"]["port"] == 8085
    assert any("ple-io=ram" in w for w in spec.warnings)

    cfg_direct = cfg.model_copy(update={"ple_io": "direct"})
    spec_direct = get_adapter("basalt").build_launch_spec(cfg_direct, _settings(tmp_path), tmp_path)
    assert not any("ple-io=ram" in w for w in spec_direct.warnings)


def test_strata_build_launch_spec(tmp_path: Path):
    cfg = LaunchConfig(
        engine="strata",
        model_path="D:/strata/models/qwen4/model.gguf",
        max_context=131072,
        kv_cache_type="k8v4",
        parallel=2,
        vram_budget_gib=10.5,
        ram_budget_gib=24.0,
        resident_experts=False,
    )
    spec = get_adapter("strata").build_launch_spec(cfg, _settings(tmp_path), tmp_path)
    assert "--context" in spec.argv and "131072" in spec.argv
    assert "--kv" in spec.argv and "k8v4" in spec.argv
    assert "--resident-experts" not in spec.argv and "--no-resident-experts" not in spec.argv
    assert "--vram-budget-gib" in spec.argv and "10.5" in spec.argv
    assert "--ram-budget-gib" in spec.argv and "24.0" in spec.argv


def test_strata_resident_experts_only_for_hy4_flash(tmp_path: Path):
    adapter = get_adapter("strata")
    hy4 = LaunchConfig(engine="strata", model_path="D:/strata/models/hy4-flash/model.gguf", resident_experts=False)
    assert "--no-resident-experts" in adapter.build_launch_spec(hy4, _settings(tmp_path), tmp_path).argv
    qwen = LaunchConfig(engine="strata", model_path="D:/strata/models/qwen4/model.gguf", resident_experts=True)
    assert "--resident-experts" not in adapter.build_launch_spec(qwen, _settings(tmp_path), tmp_path).argv


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", ["--access", "local"]),
        ("", ["--access", "local"]),
        ("0.0.0.0", ["--access", "lan"]),
        ("192.168.50.130", ["--access", "address", "--listen", "192.168.50.130"]),
    ],
)
def test_strata_access_from_host(tmp_path: Path, host: str, expected: list[str]):
    cfg = LaunchConfig(engine="strata", model_path="D:/m/model.gguf", host=host)
    argv = get_adapter("strata").build_launch_spec(cfg, _settings(tmp_path), tmp_path).argv
    i = argv.index("--access")
    assert argv[i : i + len(expected)] == expected
    if host in ("127.0.0.1", ""):
        assert "--listen" not in argv


def test_strata_version_drops_python_path():
    from backend.engines.strata import _clean_version

    raw = "strata 0.2.28 (build 0.1.75.0; python 3.12.15 at /home/u/.local/share/strata/components/control/0.1.75.0/python/"
    assert _clean_version(raw) == "strata 0.2.28 (build 0.1.75.0)"
    assert _clean_version("strata 0.2.28") == "strata 0.2.28"


def test_llamacpp_build_launch_spec(tmp_path: Path):
    cfg = LaunchConfig(
        engine="llamacpp",
        model_path="D:/models/model-Q4_K_M.gguf",
        mmproj_path="D:/models/mmproj-F16.gguf",
        vision="gpu",
        max_context=32768,
        max_output_tokens=8192,
        kv_cache_type="q8_0",
        kv_cache_type_v="q4_0",
        gpu_layers=40,
        flash_attention="on",
        mlock=True,
        mmap=False,
    )
    spec = get_adapter("llamacpp").build_launch_spec(cfg, _settings(tmp_path), tmp_path)
    assert "-c" in spec.argv and "32768" in spec.argv
    assert "-n" in spec.argv and "8192" in spec.argv
    assert "--cache-type-k" in spec.argv and "q8_0" in spec.argv
    assert "--cache-type-v" in spec.argv and "q4_0" in spec.argv
    assert "--mmproj" in spec.argv and "D:/models/mmproj-F16.gguf" in spec.argv
    assert "--flash-attn" in spec.argv and "on" in spec.argv
    assert "--mlock" in spec.argv
    assert "--no-mmap" in spec.argv


def test_vllm_wsl_path_translation(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(sys, "platform", "win32")
    assert windows_to_wsl_path(r"D:\models\Qwen3-8B-FP8") == "/mnt/d/models/Qwen3-8B-FP8"
    cfg = LaunchConfig(
        engine="vllm",
        model_path=r"D:\models\Qwen3-8B-FP8",
        max_context=65536,
        gpu_memory_utilization=0.9,
        kv_cache_type="fp8",
        port=8000,
    )
    spec = get_adapter("vllm").build_launch_spec(cfg, _settings(tmp_path), tmp_path)
    assert spec.argv[0] == "wsl"
    assert "/mnt/d/models/Qwen3-8B-FP8" in spec.argv
    assert "--kv-cache-dtype" in spec.argv and "fp8" in spec.argv


def test_ollama_gguf_modelfile(tmp_path: Path):
    cfg = LaunchConfig(
        engine="ollama",
        model_path=r"D:\models\qwen3-Q4_K_M.gguf",
        model_name="qwen3",
        max_context=16384,
        max_output_tokens=2048,
        kv_cache_type="q8_0",
        port=11434,
    )
    spec = get_adapter("ollama").build_launch_spec(cfg, _settings(tmp_path), tmp_path)
    assert spec.env["OLLAMA_HOST"] == "127.0.0.1:11434"
    assert spec.env["OLLAMA_KV_CACHE_TYPE"] == "q8_0"
    modelfiles = [k for k in spec.generated_files if "Modelfile." in k]
    assert len(modelfiles) == 1
    assert "PARAMETER num_ctx 16384" in spec.generated_files[modelfiles[0]]
