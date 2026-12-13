import subprocess
import sys
import time
from pathlib import Path

from backend.models import ServerState
from backend.services.process_manager import ProcessManager


def _run_launcher(pm: ProcessManager, engine: str, code: str) -> ServerState:
    proc = subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    pm._proc = proc
    pm._state = ServerState(status="starting", engine=engine, pid=proc.pid, health_url="http://127.0.0.1:9/health")
    pm._read_output(proc)
    return pm.get_state()


def test_strata_launcher_exit_keeps_following_the_server(tmp_path: Path):
    pm = ProcessManager(tmp_path)
    state = _run_launcher(pm, "strata", "print('ready at http://127.0.0.1:8080')")
    assert state.status == "loading"
    assert state.pid is None
    assert pm._detached


def test_strata_launcher_failure_is_an_error(tmp_path: Path):
    pm = ProcessManager(tmp_path)
    state = _run_launcher(pm, "strata", "import sys; sys.exit(2)")
    assert state.status == "error"
    assert not pm._detached


def test_foreground_engine_exit_still_stops(tmp_path: Path):
    pm = ProcessManager(tmp_path)
    state = _run_launcher(pm, "llamacpp", "print('bye')")
    assert state.status == "stopped"
    assert not pm._detached


def test_detached_server_that_stops_answering_is_stopped(tmp_path: Path):
    pm = ProcessManager(tmp_path)
    pm._detached = True
    pm._state = ServerState(status="running", engine="strata")
    for _ in range(3):
        pm._detached_health_missed()
    assert pm.get_state().status == "stopped"
    assert not pm._detached
