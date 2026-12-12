from pathlib import Path

from backend.models import AppSettings, ModelFolder
from backend.services.model_scanner import extract_quantization, scan_local_models


def test_extract_quantization():
    assert extract_quantization("Qwen3-30B-A3B-UD-Q4_K_XL-00001-of-00002.gguf") == "UD-Q4_K_XL"
    assert extract_quantization("Qwen4-35B-A3B-NVFP4.basalt") == "NVFP4"
    assert extract_quantization("Llama-3-8B-Instruct.Q6_K.gguf") == "Q6_K"


def test_multi_folder_scan_and_shard_grouping(tmp_path: Path):
    f1 = tmp_path / "dir_a"
    f2 = tmp_path / "dir_b"
    f3 = tmp_path / "dir_c" / "Qwen3-8B-FP8"
    f1.mkdir(parents=True)
    f2.mkdir(parents=True)
    f3.mkdir(parents=True)

    # Basalt pack
    (f1 / "Qwen4-NVFP4.basalt").write_bytes(b"1234")

    # Sharded GGUF + mmproj
    (f2 / "ModelX-UD-Q4_K_XL-00001-of-00002.gguf").write_bytes(b"aaaa")
    (f2 / "ModelX-UD-Q4_K_XL-00002-of-00002.gguf").write_bytes(b"bbbbbb")
    (f2 / "mmproj-BF16.gguf").write_bytes(b"mm")

    # Safetensors folder
    (f3 / "config.json").write_text("{}", encoding="utf-8")
    (f3 / "model.safetensors").write_bytes(b"st")

    settings = AppSettings(
        model_folders=[
            ModelFolder(path=str(f1), label="Carpeta A", enabled=True),
            ModelFolder(path=str(f2), label="Carpeta B", enabled=True),
            ModelFolder(path=str(tmp_path / "dir_c"), label="Carpeta C", enabled=True),
        ]
    )

    models = scan_local_models(settings, include_ollama=False)
    assert len(models) == 3

    by_fmt = {m.format: m for m in models}
    assert "basalt" in by_fmt
    assert by_fmt["basalt"].compatible_engines == ["basalt"]

    assert "gguf" in by_fmt
    gg = by_fmt["gguf"]
    assert gg.shard_count == 2
    assert gg.size_bytes == 10
    assert gg.quantization == "UD-Q4_K_XL"
    assert gg.mmproj_path.endswith("mmproj-BF16.gguf")
    assert "llamacpp" in gg.compatible_engines

    assert "safetensors" in by_fmt
    assert by_fmt["safetensors"].compatible_engines == ["vllm"]
