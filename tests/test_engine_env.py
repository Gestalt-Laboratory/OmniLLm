"""An engine never inherits the Plataforma's internal tokens nor the user's cloud keys (`services.engine_env`)."""
from __future__ import annotations

import os
import stat
import sys
import time
from pathlib import Path

import pytest

from backend.engines import get_adapter
from backend.models import AppSettings, LaunchConfig
from backend.services.engine_env import clean_engine_env
from backend.services.process_manager import ProcessManager

REMOVED = (
    "OMNILLM_INTERNAL_TOKEN", "OMNILLM_ROUTER_TOKEN", "OMNILLM_SERVICE", "OMNILLM_CK_HUB_TOKEN",
    "MICROHARNESS_INTERNAL_TOKEN", "MICROHARNESS_CK_ENGINE_TOKEN", "CK_HUB_TOKEN", "CK_HTTP_TOKEN", "CK_PROJECT",
    "ASESOR_INTERNAL_TOKEN", "PLATAFORMA_API_KEY", "OTRO_SERVICIO_INTERNAL_TOKEN",
    "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "DEEPSEEK_API_KEY",
    "AZURE_OPENAI_API_KEY", "MISTRAL_API_KEY", "CK_LLM_API_KEY", "GITHUB_TOKEN", "GH_TOKEN",
    "omnillm_internal_token",  # Windows names are case-insensitive
)
KEPT = (
    "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "OPENAI_BASE_URL", "AZURE_OPENAI_ENDPOINT",
    "STRATA_API_KEY", "LLAMA_API_KEY", "VLLM_API_KEY", "BASALT_API_KEY",
    "PATH", "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION",
    "WSLENV", "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR", "HOME", "LD_LIBRARY_PATH", "HTTPS_PROXY",
    "OLLAMA_MODELS",
)


def test_clean_engine_env_is_a_black_list() -> None:
    env = {name: f"valor-{i}" for i, name in enumerate(REMOVED + KEPT)}
    clean = clean_engine_env(env)
    assert sorted(clean) == sorted(KEPT)
    assert all(clean[k] == env[k] for k in KEPT)
    assert env["OMNILLM_INTERNAL_TOKEN"]  # the input is left as it was


@pytest.fixture
def platform_env(monkeypatch):
    names = ("OMNILLM_INTERNAL_TOKEN", "OMNILLM_ROUTER_TOKEN", "CK_HUB_TOKEN", "OPENAI_API_KEY", "PLATAFORMA_API_KEY")
    for name in names:
        monkeypatch.setenv(name, "secreto-de-la-plataforma")
    monkeypatch.setenv("HF_TOKEN", "hf-del-usuario")


def _settings(tmp_path: Path) -> AppSettings:
    return AppSettings(engine_paths={e: str(tmp_path / e) for e in ("basalt", "strata", "llamacpp", "vllm", "ollama")},
                       vllm_use_wsl=False)


@pytest.mark.parametrize(
    "engine, key_var",
    [("basalt", "BASALT_API_KEY"), ("strata", "STRATA_API_KEY"), ("llamacpp", "LLAMA_API_KEY"),
     ("vllm", "VLLM_API_KEY")],
)
def test_every_adapter_cleans_the_environment_it_copies(platform_env, tmp_path: Path, engine: str, key_var: str):
    cfg = LaunchConfig(engine=engine, model_path=str(tmp_path / "m.gguf"), api_key="clave-del-motor")
    env = get_adapter(engine).build_launch_spec(cfg, _settings(tmp_path), tmp_path).env
    assert env[key_var] == "clave-del-motor" and env["HF_TOKEN"] == "hf-del-usuario" and "PATH" in env
    assert "secreto-de-la-plataforma" not in env.values()


def test_ollama_cleans_its_environment_too(platform_env, tmp_path: Path) -> None:
    cfg = LaunchConfig(engine="ollama", model_path="llama3")
    env = get_adapter("ollama").build_launch_spec(cfg, _settings(tmp_path), tmp_path).env
    assert env["OLLAMA_HOST"] == "127.0.0.1:8080" and "secreto-de-la-plataforma" not in env.values()


@pytest.mark.skipif(sys.platform == "win32", reason="a POSIX script stands in for the engine")
def test_the_engine_process_never_sees_the_platform_tokens(platform_env, tmp_path: Path) -> None:
    """A launch without a key (the adapter copies nothing): ProcessManager cleans OmniLLm's own environment."""
    fake = tmp_path / "llama-server"
    fake.write_text(
        f"#!{sys.executable}\nimport os, sys, time\n"
        "print('ENV ' + ' '.join(sorted(os.environ)), flush=True)\ntime.sleep(30)\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    pm = ProcessManager(tmp_path / "runtime")
    (tmp_path / "runtime").mkdir()
    settings = AppSettings(engine_paths={"llamacpp": str(fake)})
    try:
        pm.start_engine(LaunchConfig(engine="llamacpp", model_path=str(tmp_path / "m.gguf"), port=18093), settings)
        names: list[str] = []
        for _ in range(100):
            line = next((ln for ln in pm.get_logs() if " ENV " in ln), "")
            if line:
                names = line.split(" ENV ", 1)[1].split()
                break
            time.sleep(0.05)
        assert "PATH" in names and "HF_TOKEN" in names
        assert not {"OMNILLM_INTERNAL_TOKEN", "OMNILLM_ROUTER_TOKEN", "CK_HUB_TOKEN", "OPENAI_API_KEY",
                    "PLATAFORMA_API_KEY"} & set(names)
    finally:
        pm.stop_engine(settings)
    assert "OMNILLM_INTERNAL_TOKEN" in os.environ  # OmniLLm's own environment is untouched


def test_every_engine_program_runs_without_the_tokens() -> None:
    """Static: in the modules that run engines, `subprocess.run` is only `run_engine`'s (or kills a process tree) and
    a `Popen` carries its own `env`."""
    import ast

    backend = Path(__file__).resolve().parents[1] / "backend"
    files = [*sorted((backend / "engines").glob("*.py")), backend / "services/model_scanner.py", backend / "services/engine_installer.py"]
    loose = []
    for f in files:
        text = f.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Call) and ast.unparse(node.func) in ("subprocess.run", "subprocess.Popen", "subprocess.check_output"):
                piece = ast.get_source_segment(text, node) or ""
                if "taskkill" not in piece and "env" not in piece and not ("**popen_kwargs" in piece and '"env": clean_engine_env' in text):
                    loose.append(f"{f.name}:{node.lineno}")
    assert loose == []
