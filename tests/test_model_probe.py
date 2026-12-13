import json
import os
import struct
import time
from pathlib import Path
from typing import Optional

from backend.engines.llamacpp import LlamaCppAdapter
from backend.engines.ollama import OllamaAdapter
from backend.engines.strata import StrataAdapter
from backend.engines.vllm import VllmAdapter
from backend.models import AppSettings, LocalModel, ModelFolder
from backend.services.model_probe import ModelProbeService


def write_test_gguf(
    path: Path,
    *,
    architecture: str = "llama",
    general_type: str = "model",
    has_tokenizer: bool = True,
    block_count: Optional[int] = 16,
    tensor_count: int = 10,
) -> None:
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs: list[tuple[str, int, bytes]] = []
    if architecture:
        kvs.append(("general.architecture", 8, pack_str(architecture)))
    if general_type:
        kvs.append(("general.type", 8, pack_str(general_type)))
    if has_tokenizer:
        kvs.append(("tokenizer.ggml.model", 8, pack_str("llama")))
    if block_count is not None and architecture:
        kvs.append((f"{architecture}.block_count", 4, struct.pack("<I", block_count)))

    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, tensor_count, len(kvs)))
        for k, vtype, raw in kvs:
            f.write(pack_str(k))
            f.write(struct.pack("<I", vtype))
            f.write(raw)


def _touch_exe(path: Path) -> Path:
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(path, 0o755)
    return path


class _SubprocessRes:
    def __init__(self, returncode: int, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout.encode("utf-8")
        self.stderr = stderr.encode("utf-8")


def _local_gguf(path: Path) -> LocalModel:
    return LocalModel(
        id=path.stem,
        name=path.stem,
        path=str(path),
        folder="Test",
        size_bytes=path.stat().st_size,
        format="gguf",
        compatible_engines=["llamacpp", "strata", "ollama", "vllm"],
    )


def test_strata_probe_filters_incompatible_and_caches(monkeypatch, tmp_path: Path):
    strata_bin = _touch_exe(tmp_path / "strata")
    good_gguf = tmp_path / "good-qwen.gguf"
    bad_gguf = tmp_path / "bad-qwen4.gguf"
    write_test_gguf(good_gguf)
    write_test_gguf(bad_gguf)

    settings = AppSettings(
        model_folders=[ModelFolder(path=str(tmp_path), label="Test", enabled=True)],
        engine_paths={"strata": str(strata_bin)},
    )

    from backend.engines import strata as strata_module

    monkeypatch.setattr(strata_module, "run_version_probe", lambda argv, timeout=3.0: "strata 0.2.28")

    calls: list[str] = []

    def fake_run(argv, **kwargs):
        if "--plan" in argv:
            idx = argv.index("--model-path") + 1
            target = argv[idx]
            calls.append(target)
            if "good-qwen" in target:
                return _SubprocessRes(0, stdout="Plan OK")
            return _SubprocessRes(
                5,
                stderr="strata: These files cannot be used as they are (this is not a model size Strata knows).\n",
            )
        return _SubprocessRes(0)

    monkeypatch.setattr(strata_module.subprocess, "run", fake_run)

    svc = ModelProbeService(cache_path=tmp_path / "probe_cache.json")
    resp1 = svc.get_compatible_models("strata", settings, tmp_path / "rt")
    assert resp1.engine_installed is True
    assert [m.name for m in resp1.compatible_models] == ["good-qwen"]
    assert len(resp1.rejected_models) == 1
    assert resp1.rejected_models[0].model_name == "bad-qwen4"
    assert "not a model size Strata knows" in resp1.rejected_models[0].reason
    assert len(calls) == 2

    # Second call must hit cache without spawning subprocesses again.
    resp2 = svc.get_compatible_models("strata", settings, tmp_path / "rt")
    assert [m.name for m in resp2.compatible_models] == ["good-qwen"]
    assert len(calls) == 2

    # Modifying file mtime/size invalidates that model's cache entry.
    time.sleep(0.02)
    with open(bad_gguf, "ab") as f:
        f.write(b"\x00")
    svc.get_compatible_models("strata", settings, tmp_path / "rt")
    assert len(calls) == 3

    # force_refresh invalidates all entries for the engine.
    svc.get_compatible_models("strata", settings, tmp_path / "rt", force_refresh=True)
    assert len(calls) == 5


def test_llamacpp_probe_fit_params_success_and_error(monkeypatch, tmp_path: Path):
    llama_bin = _touch_exe(tmp_path / "llama-server")
    fit_bin = _touch_exe(tmp_path / "llama-fit-params")
    good = tmp_path / "good.gguf"
    bad = tmp_path / "qwen4-bad.gguf"
    write_test_gguf(good)
    write_test_gguf(bad)

    settings = AppSettings(engine_paths={"llamacpp": str(llama_bin)})
    from backend.engines import llamacpp as llama_module

    def fake_run(argv, **kwargs):
        assert argv[0] == str(fit_bin)
        assert kwargs.get("stdin") == llama_module.subprocess.DEVNULL
        target = argv[argv.index("-m") + 1]
        if target.endswith("good.gguf"):
            return _SubprocessRes(0, stdout="fit ok")
        return _SubprocessRes(
            1,
            stderr="0.00.210.471 E llama_model_load: error loading model: error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'\n",
        )

    monkeypatch.setattr(llama_module.subprocess, "run", fake_run)

    adapter = LlamaCppAdapter()
    ok1, reason1 = adapter.probe_model(_local_gguf(good), settings, tmp_path)
    assert ok1 is True and reason1 == ""

    ok2, reason2 = adapter.probe_model(_local_gguf(bad), settings, tmp_path)
    assert ok2 is False
    assert "unknown pre-tokenizer type: 'qwen4'" in reason2


def test_llamacpp_probe_server_fallback_and_cleanup(monkeypatch, tmp_path: Path):
    # Only llama-server exists (no llama-fit-params sibling).
    llama_bin = _touch_exe(tmp_path / "llama-server")
    good = tmp_path / "good.gguf"
    bad = tmp_path / "bad.gguf"
    write_test_gguf(good)
    write_test_gguf(bad)
    settings = AppSettings(engine_paths={"llamacpp": str(llama_bin)})

    from backend.engines import llamacpp as llama_module

    terminated_pids: list[int] = []

    class FakeStdout:
        def __init__(self, lines: list[str]) -> None:
            self._lines = iter(lines)

        def readline(self) -> str:
            return next(self._lines, "")

    class FakePopen:
        def __init__(self, argv, **kwargs) -> None:
            target = argv[argv.index("-m") + 1]
            self.pid = 42424
            self._rc: Optional[int] = None
            if target.endswith("good.gguf"):
                self.stdout = FakeStdout(["main: server is listening on http://127.0.0.1:12345\n"])
            else:
                self.stdout = FakeStdout(
                    [
                        "llama_model_load: error loading model: unsupported architecture 'qwen4'\n",
                        "srv: exiting due to model loading error\n",
                    ]
                )
                self._rc = 1

        def poll(self):
            return self._rc

        def terminate(self):
            terminated_pids.append(self.pid)
            self._rc = 0

        def wait(self, timeout=None):
            return 0 if self._rc is None else self._rc

        def kill(self):
            self._rc = -9

    monkeypatch.setattr(llama_module.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(llama_module, "_terminate_probe_process", lambda proc: proc.terminate())

    adapter = LlamaCppAdapter()
    ok1, _ = adapter.probe_model(_local_gguf(good), settings, tmp_path)
    assert ok1 is True
    ok2, reason2 = adapter.probe_model(_local_gguf(bad), settings, tmp_path)
    assert ok2 is False
    assert "unsupported architecture 'qwen4'" in reason2
    assert len(terminated_pids) == 2


def test_ollama_probe_without_create_and_tag_show(monkeypatch, tmp_path: Path):
    ollama_bin = _touch_exe(tmp_path / "ollama")
    settings = AppSettings(engine_paths={"ollama": str(ollama_bin)})
    adapter = OllamaAdapter()

    # Strata packed .experts model must be rejected.
    strata_gguf = tmp_path / "qwen4-main.gguf"
    write_test_gguf(strata_gguf)
    (tmp_path / "qwen4-main.gguf.experts").write_bytes(b"experts")
    ok_st, reason_st = adapter.probe_model(_local_gguf(strata_gguf), settings, tmp_path)
    assert ok_st is False
    assert ".experts" in reason_st

    # GGUF without tokenizer must be rejected.
    no_tok = tmp_path / "no-tok.gguf"
    write_test_gguf(no_tok, has_tokenizer=False)
    ok_nt, _ = adapter.probe_model(_local_gguf(no_tok), settings, tmp_path)
    assert ok_nt is False

    # Valid standalone GGUF succeeds without invoking `ollama create`.
    valid_gguf = tmp_path / "valid.gguf"
    write_test_gguf(valid_gguf)
    from backend.engines import ollama as ollama_module

    def fail_if_called(*a, **k):
        raise AssertionError("ollama CLI should not be called for GGUF probing")

    monkeypatch.setattr(ollama_module.subprocess, "run", fail_if_called)
    ok_val, _ = adapter.probe_model(_local_gguf(valid_gguf), settings, tmp_path)
    assert ok_val is True

    # Ollama registry tag invokes `ollama show`.
    seen_cmds: list[list[str]] = []

    def fake_show(argv, **kwargs):
        seen_cmds.append(list(argv))
        return _SubprocessRes(0 if argv[2] == "qwen3:8b" else 1, stderr="Error: model not found")

    monkeypatch.setattr(ollama_module.subprocess, "run", fake_show)
    tag_ok = LocalModel(id="o1", name="qwen3:8b", path="qwen3:8b", folder="Ollama", format="ollama", compatible_engines=["ollama"])
    tag_bad = LocalModel(id="o2", name="missing:1b", path="missing:1b", folder="Ollama", format="ollama", compatible_engines=["ollama"])
    assert adapter.probe_model(tag_ok, settings, tmp_path) == (True, "")
    ok_b, err_b = adapter.probe_model(tag_bad, settings, tmp_path)
    assert ok_b is False and "not found" in err_b
    assert seen_cmds[0][1] == "show"


def test_vllm_probe_rejects_mlx_and_missing_shards(tmp_path: Path):
    vllm_bin = _touch_exe(tmp_path / "vllm")
    settings = AppSettings(engine_paths={"vllm": str(vllm_bin)})
    adapter = VllmAdapter()

    mlx_dir = tmp_path / "LFM3-1.7B-MLX-8bit"
    mlx_dir.mkdir()
    (mlx_dir / "config.json").write_text(
        json.dumps({"model_type": "lfm3", "quantization_config": {"mode": "affine", "bits": 8}}),
        encoding="utf-8",
    )
    (mlx_dir / "model.safetensors").write_bytes(b"st")
    mlx_model = LocalModel(id="m1", name=mlx_dir.name, path=str(mlx_dir), folder="Test", format="safetensors", compatible_engines=["vllm"])
    ok_mlx, reason_mlx = adapter.probe_model(mlx_model, settings, tmp_path)
    assert ok_mlx is False
    assert "MLX" in reason_mlx

    sharded_dir = tmp_path / "Broken-Safetensors"
    sharded_dir.mkdir()
    (sharded_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (sharded_dir / "model-00001-of-00002.safetensors").write_bytes(b"st1")
    (sharded_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    sharded_model = LocalModel(id="m2", name=sharded_dir.name, path=str(sharded_dir), folder="Test", format="safetensors", compatible_engines=["vllm"])
    ok_sh, reason_sh = adapter.probe_model(sharded_model, settings, tmp_path)
    assert ok_sh is False
    assert "model-00002-of-00002.safetensors" in reason_sh


def test_probe_service_cloud_offloaded_incomplete_shards_and_not_installed(monkeypatch, tmp_path: Path):
    llama_bin = _touch_exe(tmp_path / "llama-server")
    offloaded = tmp_path / "cloud-model.gguf"
    shard1 = tmp_path / "Multi-00001-of-00003.gguf"
    write_test_gguf(offloaded)
    write_test_gguf(shard1)

    settings = AppSettings(
        model_folders=[ModelFolder(path=str(tmp_path), label="Test", enabled=True)],
        engine_paths={"llamacpp": str(llama_bin)},
    )

    from backend.services import model_probe as probe_module

    monkeypatch.setattr(probe_module, "is_cloud_offloaded", lambda p: Path(p).name == "cloud-model.gguf")
    monkeypatch.setattr(
        LlamaCppAdapter,
        "probe_model",
        lambda self, m, s, rd: (_ for _ in ()).throw(AssertionError("probe_model must not run for cloud/incomplete files")),
    )

    svc = ModelProbeService(cache_path=tmp_path / "cache.json")
    models = [_local_gguf(offloaded), _local_gguf(shard1)]
    resp = svc.get_compatible_models("llamacpp", settings, tmp_path, models=models)
    assert resp.compatible_models == []
    by_name = {r.model_name: r for r in resp.rejected_models}
    assert by_name["cloud-model"].status == "cloud_offloaded"
    assert by_name["Multi-00001-of-00003"].status == "incompatible"
    assert "shards" in by_name["Multi-00001-of-00003"].reason.lower()

    # Engine not installed returns empty compatible list.
    no_eng_settings = AppSettings(engine_paths={"llamacpp": ""})
    resp_uninstalled = svc.get_compatible_models("llamacpp", no_eng_settings, tmp_path, models=models)
    assert resp_uninstalled.engine_installed is False
    assert resp_uninstalled.compatible_models == []
    assert all(r.status == "engine_not_installed" for r in resp_uninstalled.rejected_models)
