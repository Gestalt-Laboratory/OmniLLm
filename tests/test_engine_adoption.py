"""A restarted OmniLLm adopts the engine it left running instead of reporting it stopped."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from backend.models import AppSettings, LaunchConfig, ServerState
from backend.services import process_manager as pm_mod
from backend.services.process_manager import (
    ACTIVE_KEY_SECRET,
    RELAUNCH_FOR_INTERNAL_KEY,
    STOPPED_NETWORK_ENGINE,
    ProcessManager,
)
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
            "resolve_api_key": lambda self, c, s: "", "stop_extra": lambda self, c, s: None, "detaches_server": True})())
        again, _ = _manager(tmp_path)
        assert again.adopt(AppSettings()) and again._adopted_pid == proc.pid
        again.stop_engine(AppSettings())
        proc.wait(timeout=5)
        assert again.get_state().status == "stopped" and not (tmp_path / "active_engine.json").exists()
    finally:
        if proc.poll() is None:
            proc.kill()


# ── service mode (the Plataforma): engines on this machine only ─────────────
def _service_manager(tmp_path: Path) -> tuple[ProcessManager, SecretStore]:
    secrets = SecretStore("omnillm-test", tmp_path / ".secrets.json", use_os_keyring=False)
    pm = ProcessManager(tmp_path / "runtime", state_file=tmp_path / "active_engine.json", secrets=secrets, service=True)
    return pm, secrets


class _Adapter:
    """Records `stop_extra`; asking for a key means the engine was adopted when it should not be."""

    detaches_server = True  # as Strata, the engine of these tests

    def __init__(self) -> None:
        self.stops: list[str] = []

    def resolve_api_key(self, config, settings):
        raise AssertionError("no key is asked for")

    def stop_extra(self, config, settings):
        self.stops.append(config.engine if config else "")


@pytest.mark.parametrize(
    "network",
    [
        {"bind_host": "0.0.0.0", "external_access": True},
        {"bind_host": "192.168.1.20", "external_access": True},
        {"external_access": True},  # a Strata preset shared through cloudflare/tailscale
        {"config": LaunchConfig(engine="strata", model_path="/m/qwen4.gguf", allow_external=True)},
        {"config": LaunchConfig(engine="strata", strata_preset="qwen4-lan", strata_preset_access="lan")},
    ],
)
def test_service_mode_stops_an_engine_left_listening_on_the_network(tmp_path: Path, monkeypatch, network: dict) -> None:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        first, secrets = _manager(tmp_path)
        first._state = _running(pid=proc.pid).model_copy(update={"started_at": time.time(), **network})
        first._remember()
        _health(monkeypatch)
        adapter = _Adapter()
        monkeypatch.setattr(pm_mod, "get_adapter", lambda engine: adapter)
        again, _ = _service_manager(tmp_path)
        assert again.adopt(AppSettings()) is False
        proc.wait(timeout=5)
        st = again.get_state()
        assert (st.status, st.error, st.pid) == ("stopped", STOPPED_NETWORK_ENGINE, None)
        assert adapter.stops == ["strata"]
        assert not (tmp_path / "active_engine.json").exists() and secrets.get_secret(ACTIVE_KEY_SECRET) == ""
    finally:
        if proc.poll() is None:
            proc.kill()


def test_standalone_still_adopts_an_engine_on_the_network(tmp_path: Path, monkeypatch) -> None:
    first, _ = _manager(tmp_path)
    first._state = _running().model_copy(update={"bind_host": "0.0.0.0", "external_access": True})
    first._remember()
    _health(monkeypatch)
    again, _ = _manager(tmp_path)
    assert again.adopt(AppSettings()) is True and again.get_state().error == ""


def test_service_mode_adopts_a_loopback_engine_but_asks_to_relaunch_it(tmp_path: Path, monkeypatch) -> None:
    first, _ = _manager(tmp_path)  # launched by a standalone OmniLLm: its key is the user's
    first._state = _running()
    first._remember()
    _health(monkeypatch)
    again, _ = _service_manager(tmp_path)
    assert again.adopt(AppSettings()) is True
    st = again.get_state()
    assert (st.status, st.error, st.key_managed) == ("running", RELAUNCH_FOR_INTERNAL_KEY, False)
    assert st.config.api_key == "k-secreta"  # the router can still reach it
    assert again.get_state(mask_secrets=True).config.api_key == ""


def test_service_mode_adopts_its_own_engine_quietly(tmp_path: Path, monkeypatch) -> None:
    first, _ = _service_manager(tmp_path)
    first._state = _running(key="clave-interna").model_copy(update={"key_managed": True})
    first._remember()
    _health(monkeypatch)
    monkeypatch.setattr(pm_mod, "get_adapter", lambda engine: _Adapter())
    again, _ = _service_manager(tmp_path)
    assert again.adopt(AppSettings()) is True
    st = again.get_state()
    assert (st.error, st.key_managed, st.config.api_key) == ("", True, "clave-interna")
    assert json.loads((tmp_path / "active_engine.json").read_text())["key_managed"] is True


def test_service_mode_never_asks_strata_for_a_preset_key_it_did_not_use(tmp_path: Path, monkeypatch) -> None:
    """An internal key lost from the secret store: the preset's own key would be the wrong one."""
    first, secrets = _service_manager(tmp_path)
    first._state = _running(preset="qwen4-lan", key="clave-interna").model_copy(update={"key_managed": True})
    first._remember()
    secrets.delete_secret(ACTIVE_KEY_SECRET)
    _health(monkeypatch)
    monkeypatch.setattr(pm_mod, "get_adapter", lambda engine: _Adapter())
    again, _ = _service_manager(tmp_path)
    assert again.adopt(AppSettings()) is True
    assert again.get_state().error == RELAUNCH_FOR_INTERNAL_KEY and again.get_state().config.api_key == ""


def test_service_mode_adopts_ollama_without_a_notice(tmp_path: Path, monkeypatch) -> None:
    first, _ = _manager(tmp_path)
    first._state = ServerState(
        status="running", engine="ollama", model_name="llama3", api_url="http://127.0.0.1:11434",
        health_url="http://127.0.0.1:11434/api/tags", config=LaunchConfig(engine="ollama", model_path="llama3"),
    )
    first._remember()
    _health(monkeypatch)
    again, _ = _service_manager(tmp_path)
    assert again.adopt(AppSettings()) is True and again.get_state().error == ""


def test_a_pid_taken_by_a_later_program_is_not_stopped() -> None:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        ProcessManager._terminate_tree(proc.pid, started_at=time.time() - 3600)
        time.sleep(0.3)
        assert proc.poll() is None
        ProcessManager._terminate_tree(proc.pid, started_at=time.time())
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()


def test_service_mode_stops_a_network_engine_that_is_still_loading(tmp_path: Path, monkeypatch) -> None:
    """llama.cpp answers 503 on /health while it loads: its process is there, listening on the network."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        first, _ = _manager(tmp_path)
        first._state = _running(pid=proc.pid).model_copy(
            update={"started_at": time.time(), "bind_host": "0.0.0.0", "external_access": True}
        )
        first._remember()
        _health(monkeypatch, status=503)
        monkeypatch.setattr(pm_mod, "get_adapter", lambda engine: _Adapter())
        again, _ = _service_manager(tmp_path)
        assert again.adopt(AppSettings()) is False
        proc.wait(timeout=5)
        assert again.get_state().error == STOPPED_NETWORK_ENGINE
    finally:
        if proc.poll() is None:
            proc.kill()


def _saved_launch(tmp_path: Path, extra_args: str = "", preset: str = "", key_managed: bool = False) -> None:
    """What a standalone OmniLLm saved for a Strata it launched: its own idea of the address (127.0.0.1, no
    external access), whatever the extra arguments or the preset then did."""
    first, _ = _manager(tmp_path)
    cfg = LaunchConfig(engine="strata", model_path="" if preset else "/m/qwen4.gguf", strata_preset=preset,
                       port=8080, api_key="k-secreta", extra_args=extra_args)
    first._state = _running().model_copy(update={"config": cfg, "key_managed": key_managed})
    first._remember()


@pytest.mark.parametrize(
    "extra", ["--access lan", "--ac lan", "--li 0.0.0.0", "--set host=0.0.0.0", "--hos 192.168.1.20", "--a cloudflare"]
)
def test_service_mode_stops_an_engine_whose_extra_args_opened_the_network(tmp_path: Path, monkeypatch, extra: str) -> None:
    """Before the filter refused them, `--access lan` in the extra arguments came after OmniLLm's `--access local`
    and won (argparse keeps the last one): the engine listened on the network while its state said 127.0.0.1."""
    _saved_launch(tmp_path, extra_args=extra)
    _health(monkeypatch)
    adapter = _Adapter()
    monkeypatch.setattr(pm_mod, "get_adapter", lambda engine: adapter)
    again, secrets = _service_manager(tmp_path)
    assert again.adopt(AppSettings()) is False
    st = again.get_state()
    assert (st.status, st.error) == ("stopped", STOPPED_NETWORK_ENGINE) and adapter.stops == ["strata"]
    assert not (tmp_path / "active_engine.json").exists() and secrets.get_secret(ACTIVE_KEY_SECRET) == ""
    assert ProcessManager.listens_beyond_loopback(_running().model_copy(update={"config": LaunchConfig(extra_args=extra)}))


@pytest.mark.parametrize("extra", ["", "--thinking off", "--access local", "--set temperature=0.2"])
def test_service_mode_adopts_an_engine_whose_extra_args_keep_it_here(tmp_path: Path, monkeypatch, extra: str) -> None:
    _saved_launch(tmp_path, extra_args=extra)
    _health(monkeypatch)
    again, _ = _service_manager(tmp_path)
    assert again.adopt(AppSettings()) is True and again.get_state().error == RELAUNCH_FOR_INTERNAL_KEY


def test_a_service_mode_launch_is_not_judged_by_its_extra_args(tmp_path: Path, monkeypatch) -> None:
    """`local_only` ends the argv with this machine's address: what came before it (an abbreviation the filter lets
    through) can't move the engine, so it is adopted quietly."""
    _saved_launch(tmp_path, extra_args="--ho 0.0.0.0", key_managed=True)
    _health(monkeypatch)
    monkeypatch.setattr(pm_mod, "get_adapter", lambda engine: _Adapter())
    again, _ = _service_manager(tmp_path)
    assert again.adopt(AppSettings()) is True and again.get_state().error == ""


@pytest.mark.parametrize("address", ["0.0.0.0", "::", "192.168.1.20"])
def test_service_mode_stops_an_engine_its_sockets_show_on_the_network(tmp_path: Path, monkeypatch, address: str) -> None:
    """A Strata preset whose access OmniLLm did not know (Strata didn't list its presets at launch): saved as
    127.0.0.1, but this machine's sockets say where it listens."""
    _saved_launch(tmp_path, preset="qwen4-lan")
    _health(monkeypatch)
    asked: list[int] = []
    monkeypatch.setattr(pm_mod, "listen_addresses", lambda port: asked.append(port) or {"127.0.0.1", address})
    adapter = _Adapter()
    monkeypatch.setattr(pm_mod, "get_adapter", lambda engine: adapter)
    again, _ = _service_manager(tmp_path)
    assert again.adopt(AppSettings()) is False
    assert (again.get_state().error, adapter.stops, asked) == (STOPPED_NETWORK_ENGINE, ["strata"], [8080])


@pytest.mark.parametrize("sockets", [{"127.0.0.1"}, {"127.0.0.1", "::1"}, set(), None])
def test_service_mode_adopts_an_engine_its_sockets_show_on_this_machine(tmp_path: Path, monkeypatch, sockets) -> None:
    """Only loopback on its port, or nothing to read (macOS asks for root: then the saved state decides)."""
    _saved_launch(tmp_path, preset="qwen4-local")
    _health(monkeypatch)
    monkeypatch.setattr(pm_mod, "listen_addresses", lambda port: sockets)
    again, _ = _service_manager(tmp_path)
    assert again.adopt(AppSettings()) is True and again.get_state().status == "running"


def test_standalone_reads_no_sockets_and_keeps_adopting(tmp_path: Path, monkeypatch) -> None:
    def no_sockets(port):
        raise AssertionError("standalone OmniLLm adopts as before")

    _saved_launch(tmp_path, extra_args="--access lan")
    _health(monkeypatch)
    monkeypatch.setattr(pm_mod, "listen_addresses", no_sockets)
    again, _ = _manager(tmp_path)
    assert again.adopt(AppSettings()) is True and again.get_state().error == ""


def test_listen_addresses_reads_this_machines_sockets(monkeypatch) -> None:
    import socket

    monkeypatch.undo()  # the real one, not conftest's stand-in
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        port = sock.getsockname()[1]
        found = pm_mod.listen_addresses(port)
        if found is None:
            pytest.skip("this system does not let a normal user read its sockets")
        assert found == {"127.0.0.1"}


def test_service_mode_forgets_a_network_engine_that_is_gone(tmp_path: Path, monkeypatch) -> None:
    first, _ = _manager(tmp_path)
    first._state = _running().model_copy(update={"bind_host": "0.0.0.0", "external_access": True})
    first._remember()
    _health(monkeypatch, status=0)
    adapter = _Adapter()
    monkeypatch.setattr(pm_mod, "get_adapter", lambda engine: adapter)
    again, _ = _service_manager(tmp_path)
    assert again.adopt(AppSettings()) is False
    assert (again.get_state().status, again.get_state().error, adapter.stops) == ("stopped", "", [])
    assert not (tmp_path / "active_engine.json").exists()
