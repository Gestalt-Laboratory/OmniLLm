"""A restarted OmniLLm adopts the engine it left running instead of reporting it stopped."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from backend.models import AppSettings, LaunchConfig, ServerState
from backend.services import process_manager as pm_mod
from backend.services.process_manager import ACTIVE_KEY_SECRET, ProcessManager
from micro_harness.secrets import SecretStore


def _manager(tmp_path: Path) -> tuple[ProcessManager, SecretStore]:
    secrets = SecretStore("omnillm-test", tmp_path / ".secrets.json", use_os_keyring=False)
    return ProcessManager(tmp_path / "runtime", state_file=tmp_path / "active_engine.json", secrets=secrets), secrets


def _running(pid: int | None = None, preset: str = "", key: str = "k-secreta") -> ServerState:
    return ServerState(
        status="running", engine="strata", model_name="Qwen4", pid=pid,
        api_url="http://127.0.0.1:8080", health_url="http://127.0.0.1:8080/health",
        config=LaunchConfig(engine="strata", model_path="/m/qwen4.gguf", api_key=key, strata_preset=preset),
    )


def _health(monkeypatch, status: int = 200, body: dict | None = None) -> list[str]:
    calls: list[str] = []

    def fake_get(url, timeout=None, **kw):
        calls.append(url)
        if status == 0:
            raise httpx.ConnectError("caído")
        return httpx.Response(status, json=body or {"status": "ok", "loaded": True}, request=httpx.Request("GET", url))

    monkeypatch.setattr(pm_mod.httpx, "get", fake_get)
    return calls


def test_remember_keeps_the_key_out_of_the_file(tmp_path: Path) -> None:
    mgr, secrets = _manager(tmp_path)
    mgr._state = _running()
    mgr._remember()
    saved = json.loads((tmp_path / "active_engine.json").read_text())
    assert saved["config"]["api_key"] == "" and "k-secreta" not in (tmp_path / "active_engine.json").read_text()
    assert secrets.get_secret(ACTIVE_KEY_SECRET) == "k-secreta"


def test_a_restarted_manager_adopts_the_engine_that_still_answers(tmp_path: Path, monkeypatch) -> None:
    first, _ = _manager(tmp_path)
    first._state = _running()
    first._remember()
    calls = _health(monkeypatch)
    again, _ = _manager(tmp_path)
    assert again.adopt(AppSettings()) is True
    st = again.get_state()
    assert (st.status, st.engine, st.api_url, st.config.api_key) == ("running", "strata", "http://127.0.0.1:8080", "k-secreta")
    assert calls == ["http://127.0.0.1:8080/health"] and again._detached
    assert again.get_state(mask_secrets=True).config.api_key != "k-secreta"


def test_a_loading_engine_is_adopted_as_loading(tmp_path: Path, monkeypatch) -> None:
    first, _ = _manager(tmp_path)
    first._state = _running()
    first._remember()
    _health(monkeypatch, body={"loading": True, "loaded": False})
    again, _ = _manager(tmp_path)
    assert again.adopt(AppSettings()) and again.get_state().status == "loading"


@pytest.mark.parametrize("status", [0, 503])
def test_an_engine_that_doesnt_answer_is_forgotten(tmp_path: Path, monkeypatch, status: int) -> None:
    first, secrets = _manager(tmp_path)
    first._state = _running()
    first._remember()
    _health(monkeypatch, status=status)
    again, _ = _manager(tmp_path)
    assert again.adopt(AppSettings()) is False and again.get_state().status == "stopped"
    assert not (tmp_path / "active_engine.json").exists() and secrets.get_secret(ACTIVE_KEY_SECRET) == ""


def test_a_strata_preset_key_is_asked_again(tmp_path: Path, monkeypatch) -> None:
    first, secrets = _manager(tmp_path)
    first._state = _running(preset="qwen4-lan", key="")
    first._remember()
    _health(monkeypatch)

    class Adapter:
        def resolve_api_key(self, config, settings):
            assert config.strata_preset == "qwen4-lan"
            return "clave-del-preset"

    monkeypatch.setattr(pm_mod, "get_adapter", lambda engine: Adapter())
    again, _ = _manager(tmp_path)
    assert again.adopt(AppSettings()) and again.get_state().config.api_key == "clave-del-preset"


def test_nothing_to_adopt_and_a_damaged_file(tmp_path: Path) -> None:
    mgr, _ = _manager(tmp_path)
    assert mgr.adopt(AppSettings()) is False
    (tmp_path / "active_engine.json").write_text("{roto")
    assert mgr.adopt(AppSettings()) is False and not (tmp_path / "active_engine.json").exists()


def test_stopping_an_adopted_engine_ends_its_process(tmp_path: Path, monkeypatch) -> None:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        first, _ = _manager(tmp_path)
        first._state = _running(pid=proc.pid)
        first._remember()
        _health(monkeypatch)
        monkeypatch.setattr(pm_mod, "get_adapter", lambda engine: type("A", (), {
            "resolve_api_key": lambda self, c, s: "", "stop_extra": lambda self, c, s: None})())
        again, _ = _manager(tmp_path)
        assert again.adopt(AppSettings()) and again._adopted_pid == proc.pid
        again.stop_engine(AppSettings())
        proc.wait(timeout=5)
        assert again.get_state().status == "stopped" and not (tmp_path / "active_engine.json").exists()
    finally:
        if proc.poll() is None:
            proc.kill()
