import json
import subprocess
from pathlib import Path

import pytest

from backend.engines import get_adapter
from backend.engines import strata
from backend.models import AppSettings, LaunchConfig

PRESETS_JSON = json.dumps(
    {
        "schema_version": 1,
        "ok": True,
        "presets": [
            {
                "name": "Qwen4-LAN",
                "family": "qwen4-35b-a3b",
                "model": "UD-Q4_K_XL",
                "model_path": None,
                "context": 262144,
                "vision": "on",
                "access": "lan",
                "port": 8080,
                "api_key": "set",
                "no_key": False,
                "last_used": "2026-12-13 16:50:22",
            },
            {"name": "Local", "family": "unsloth", "model": "UD-IQ4_XS", "port": 8081, "api_key": None},
            {"family": "sin-nombre"},
        ],
    }
)


def _settings() -> AppSettings:
    s = AppSettings()
    s.engine_paths["strata"] = "/opt/strata/bin/strata"
    return s


def test_parse_presets():
    presets = strata.parse_presets(PRESETS_JSON)
    assert [p.name for p in presets] == ["Qwen4-LAN", "Local"]
    q = presets[0]
    assert (q.family, q.model, q.context, q.port, q.access, q.has_api_key) == (
        "qwen4-35b-a3b", "UD-Q4_K_XL", 262144, 8080, "lan", True,
    )
    assert presets[1].has_api_key is False and presets[1].context is None


def test_preset_launch_uses_only_port_and_unattended_flags(tmp_path: Path):
    cfg = LaunchConfig(
        engine="strata", strata_preset="Qwen4-LAN", port=8080, max_context=4096, vision="off",
        model_path="/ignored.gguf", extra_args="--thinking off",
    )
    argv = get_adapter("strata").build_launch_spec(cfg, _settings(), tmp_path).argv
    assert argv[1:] == [
        "launch", "--preset", "Qwen4-LAN", "--port", "8080", "--yes", "--no-tui", "--restart", "--thinking", "off",
    ]


@pytest.mark.parametrize("name", ["a&calc", "x|y", '"q"', "-flag", "a" * 90])
def test_preset_with_unsafe_name_is_not_passed(tmp_path: Path, name: str):
    spec = get_adapter("strata").build_launch_spec(
        LaunchConfig(engine="strata", strata_preset=name), _settings(), tmp_path
    )
    assert name not in spec.argv and "--preset" not in spec.argv
    assert spec.warnings


def _fake_run(stdout: str, rc: int = 0):
    calls: list[list[str]] = []

    def run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, rc, stdout=stdout, stderr="")

    return run, calls


def test_resolve_api_key_asks_strata_for_the_preset_key(monkeypatch):
    run, calls = _fake_run("clave-del-preset\n")
    monkeypatch.setattr(strata.subprocess, "run", run)
    key = get_adapter("strata").resolve_api_key(LaunchConfig(engine="strata", strata_preset="Qwen4-LAN"), _settings())
    assert key == "clave-del-preset"
    assert calls[0][1:] == ["launch", "--show-key", "--preset", "Qwen4-LAN"]


@pytest.mark.parametrize(
    "cfg",
    [
        LaunchConfig(engine="strata", model_path="/m.gguf"),
        LaunchConfig(engine="strata", strata_preset="Qwen4-LAN", api_key="ya-puesta"),
    ],
)
def test_resolve_api_key_not_needed(monkeypatch, cfg):
    run, calls = _fake_run("x\n")
    monkeypatch.setattr(strata.subprocess, "run", run)
    assert get_adapter("strata").resolve_api_key(cfg, _settings()) == ""
    assert calls == []


def test_resolve_api_key_ignores_unexpected_output(monkeypatch):
    run, _ = _fake_run("aviso\nclave\n")
    monkeypatch.setattr(strata.subprocess, "run", run)
    assert get_adapter("strata").resolve_api_key(LaunchConfig(engine="strata", strata_preset="P"), _settings()) == ""


def test_list_presets_reports_strata_errors(monkeypatch):
    run, _ = _fake_run("", rc=3)
    monkeypatch.setattr(strata.subprocess, "run", run)
    with pytest.raises(RuntimeError):
        strata.list_presets(_settings())
