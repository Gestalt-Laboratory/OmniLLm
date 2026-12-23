"""Engines in a systemd scope of their own (backend.services.engine_scope), so the memory killer takes the engine
and not OmniLLm with it."""
from __future__ import annotations

import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Callable

import pytest

from backend.engines.base import LaunchSpec
from backend.models import AppSettings, LaunchConfig
from backend.services import engine_scope
from backend.services import process_manager as pm_module
from backend.services.process_manager import ProcessManager

TERM = ("0::/user.slice/user-1000.slice/user@1000.service/app.slice/app-app\\x2dcom.system76.CosmicTerm.slice/"
        "app-com.system76.CosmicTerm@7EqJ0hpD.service\n")
PREFIX = ["/usr/bin/systemd-run", "--user", "--scope", "--quiet", "--collect", "--expand-environment=no", "--slice-inherit"]
ENGINE = sys.executable  # any program that exists and can run
OWNER = "app-term@1.service"
# What only applies where isolation exists (POSIX exec semantics, systemd).
linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="el aislamiento solo existe en Linux")


@pytest.fixture(autouse=True)
def scope_on(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(engine_scope.ENV_SWITCH, raising=False)
    engine_scope.reset_cache()
    yield
    engine_scope.reset_cache()


@pytest.mark.parametrize("text,unit", [
    (TERM, "app-com.system76.CosmicTerm@7EqJ0hpD.service"),
    ("0::/user.slice/user-1000.slice/user@1000.service/app.slice/app-com.anthropic.Claude-4151379.scope\n",
     "app-com.anthropic.Claude-4151379.scope"),
    ("0::/user.slice/user-1000.slice/user@1000.service/app.slice/app-gnome-code\\x2dinsiders-42.scope\n",
     "app-gnome-code\\x2dinsiders-42.scope"),
    # A delegated sub-group of a unit: the unit.
    ("0::/user.slice/user-1000.slice/user@1000.service/app.slice/app-x.service/worker\n", "app-x.service"),
    # Not under a user manager (a login session, a system service), its init.scope, cgroup v1: nothing to tie to.
    ("0::/user.slice/user-1000.slice/session-2.scope\n", ""),
    ("0::/system.slice/omnillm.service\n", ""),
    ("0::/user.slice/user-1000.slice/user@1000.service/init.scope\n", ""),
    ("12:pids:/user.slice\n1:name=systemd:/user.slice\n", ""),
])
def test_own_unit(text: str, unit: str) -> None:
    assert engine_scope.own_unit(text) == unit


def test_wrap_ties_the_engine_to_a_service_owner_with_bindsto() -> None:
    argv, unit = engine_scope.wrap([ENGINE, "launch", "--api-key", "a$b"], "strata", prefix=PREFIX, owner="app-term@1.service")
    assert unit.startswith("omnillm-strata-") and unit.endswith(".scope")
    assert argv[:len(PREFIX)] == PREFIX
    assert f"--unit={unit}" in argv
    assert "--property=BindsTo=app-term@1.service" in argv and "--property=After=app-term@1.service" in argv
    assert not any(a.startswith("--property=PartOf") for a in argv)
    assert argv[-4:] == [ENGINE, "launch", "--api-key", "a$b"]  # the engine's own command, untouched


def test_wrap_ties_the_engine_to_a_scope_owner_with_partof_and_escapes_its_name() -> None:
    owner = "app-gnome-code\\x2dinsiders-42.scope"
    argv, _unit = engine_scope.wrap([ENGINE], "llamacpp", prefix=PREFIX, owner=owner)
    # systemd-run unquotes property values: the backslash must be doubled to survive.
    assert "--property=PartOf=app-gnome-code\\\\x2dinsiders-42.scope" in argv
    assert "--property=After=app-gnome-code\\\\x2dinsiders-42.scope" in argv
    assert not any(a.startswith("--property=BindsTo") for a in argv)


def test_wrap_without_an_owner_leaves_the_engine_where_it_was() -> None:
    """An SSH or TTY login, a system service: a scope would cut the engine loose from OmniLLm's unit."""
    assert engine_scope.wrap([ENGINE], "vllm", prefix=PREFIX, owner="") == ([ENGINE], "")


@linux_only
def test_wrap_leaves_the_command_alone_when_off_unavailable_or_not_runnable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(engine_scope.ENV_SWITCH, "0")
    assert engine_scope.wrap([ENGINE, "-p"], "vllm", prefix=PREFIX, owner=OWNER) == ([ENGINE, "-p"], "")
    monkeypatch.delenv(engine_scope.ENV_SWITCH)
    # A missing or non-executable engine: Popen must report it as before (systemd-run would only exit with 1).
    assert engine_scope.wrap(["/nonexistent/llama-server"], "llamacpp", prefix=PREFIX, owner=OWNER)[1] == ""
    noexec = tmp_path / "engine"
    noexec.write_text("#!/bin/sh\n")
    assert engine_scope.wrap([str(noexec)], "llamacpp", prefix=PREFIX, owner=OWNER)[1] == ""
    assert engine_scope.wrap(["no-such-engine-xyz"], "llamacpp", prefix=PREFIX, owner=OWNER)[1] == ""
    monkeypatch.setattr(engine_scope, "systemd_run_prefix", lambda: None)
    assert engine_scope.wrap([ENGINE], "vllm") == ([ENGINE], "")


@linux_only
def test_launchable(tmp_path: Path) -> None:
    exe = tmp_path / "bin" / "engine"
    exe.parent.mkdir()
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    assert engine_scope.launchable(str(exe))
    assert engine_scope.launchable("bin/engine", cwd=str(tmp_path))  # relative paths resolve against the cwd
    assert engine_scope.launchable("engine", env={"PATH": str(exe.parent)})  # bare names: the child's PATH
    assert not engine_scope.launchable("engine", env={"PATH": "/nonexistent"})
    assert not engine_scope.launchable("")
    assert engine_scope.launchable(ENGINE)  # an ELF binary


@linux_only
@pytest.mark.parametrize("content", [
    b"\x00\x01garbage",               # another format (an arm64 or macOS build): Popen says "Exec format error"
    b"echo sin shebang\n",             # a script without #!: Popen fails, systemd-run would run it with /bin/sh
    b"#!/nonexistent/python3\nprint()",  # an interpreter that isn't there: Popen names the file
    b"#!\n",
])
def test_launchable_refuses_what_execve_would_not_run(tmp_path: Path, content: bytes) -> None:
    exe = tmp_path / "engine"
    exe.write_bytes(content)
    exe.chmod(0o755)
    assert not engine_scope.launchable(str(exe))


@linux_only
def test_launchable_never_raises(tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "engine").write_bytes(b"#!/bin/sh\n")
    locked.chmod(0o000)
    try:
        assert not engine_scope.launchable(str(locked / "engine"))  # Popen reports "Permission denied"
    finally:
        locked.chmod(0o755)
    assert not engine_scope.launchable("/tmp/" + "a" * 300)  # ENAMETOOLONG


def test_scope_names_are_valid_and_unique() -> None:
    a, b = engine_scope.scope_name("strata"), engine_scope.scope_name("strata")
    assert a != b
    assert engine_scope.scope_name("Raro / motor$1").startswith("omnillm-Raro-motor-1-")
    assert engine_scope.scope_name("").startswith("omnillm-motor-")


@pytest.mark.parametrize("line,scope,exec_", [
    ("Failed to start transient scope unit: Unit app-x.scope not found.", True, False),
    ("Failed to connect to user scope bus via local transport: No such file or directory", True, False),
    ("Failed to connect to bus: No such file or directory", True, False),
    ("Failed to create bus connection: Permission denied", True, False),
    ("Failed to find executable /nonexistent/engine: No such file or directory", False, True),
    ("Failed to execute: Permission denied", False, True),
    ("[strata] loading weights ... failed to connect to user? no", False, False),
    ("strata serve: prompt 53 tokens", False, False),
    ("Failed to connect to GPU 0: Device or resource busy", False, False),
    ("failed to connect to rpc server 192.168.1.5:50052 (busy)", False, False),
    ("Failed to execute graph, aborting", False, False),
    ("Failed to execute request: context size exceeded", False, False),
])
def test_systemd_run_messages(line: str, scope: bool, exec_: bool) -> None:
    assert engine_scope.is_scope_failure(line) is scope
    assert engine_scope.is_exec_failure(line) is exec_


class FakeRun:
    """systemd-run as the probe sees it: which options it knows, whether it expands `$`, whether it works."""

    def __init__(self, knows_expand: bool, knows_slice: bool, expands: bool, rc: int = 0) -> None:
        self.knows_expand, self.knows_slice, self.expands, self.rc = knows_expand, knows_slice, expands, rc
        self.calls: list[list[str]] = []

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        if ("--expand-environment=no" in cmd and not self.knows_expand) or ("--slice-inherit" in cmd and not self.knows_slice):
            return subprocess.CompletedProcess(cmd, 1, "", "unrecognized option")
        text = cmd[-1]
        if self.expands and "--expand-environment=no" not in cmd:
            text = text.replace("$$", "\0").replace("$probe", "").replace("$ok", "").replace("\0", "$")
        return subprocess.CompletedProcess(cmd, self.rc, text if self.rc == 0 else "", "")


@pytest.mark.parametrize("knows_expand,knows_slice,expands,rc,options", [
    (True, True, True, 0, ["--expand-environment=no", "--slice-inherit"]),  # systemd >= 254
    (False, True, False, 0, ["--slice-inherit"]),                           # 246..253: no expansion to turn off
    (False, False, False, 0, []),                                           # older still
    (True, False, True, 0, ["--expand-environment=no"]),
    (False, True, True, 0, None),   # expands and can't be told not to: never used (a `$` would be lost)
    (True, True, True, 1, None),    # no user manager reachable
])
def test_probe(monkeypatch: pytest.MonkeyPatch, knows_expand, knows_slice, expands, rc, options) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    run = FakeRun(knows_expand, knows_slice, expands, rc)
    prefix = engine_scope.probe(run=run, which=lambda _n: "/usr/bin/systemd-run", unified=True)
    if options is None:
        assert prefix is None
    else:
        assert prefix == ["/usr/bin/systemd-run", "--user", "--scope", "--quiet", "--collect", *options]


def test_probe_elsewhere(monkeypatch: pytest.MonkeyPatch) -> None:
    run = FakeRun(True, True, True)
    monkeypatch.setattr(sys, "platform", "win32")
    assert engine_scope.probe(run=run, which=lambda _n: "x", unified=True) is None
    monkeypatch.setattr(sys, "platform", "linux")
    assert engine_scope.probe(run=run, which=lambda _n: None, unified=True) is None
    # cgroup v1: no systemd-oomd there, and a scope would only cut the engine loose from its owner.
    assert engine_scope.probe(run=run, which=lambda _n: "/usr/bin/systemd-run", unified=False) is None
    assert run.calls == []


def test_a_failed_probe_is_retried_later(monkeypatch: pytest.MonkeyPatch) -> None:
    results = [None, ["/usr/bin/systemd-run", "--user", "--scope"]]
    monkeypatch.setattr(engine_scope, "probe", lambda: results.pop(0))
    assert engine_scope.systemd_run_prefix() is None
    assert engine_scope.systemd_run_prefix() is None  # within the wait: not probed again
    monkeypatch.setattr(engine_scope, "_failed_at", time.monotonic() - engine_scope._RETRY_AFTER_S - 1)
    assert engine_scope.systemd_run_prefix() == ["/usr/bin/systemd-run", "--user", "--scope"]
    assert engine_scope.systemd_run_prefix() == ["/usr/bin/systemd-run", "--user", "--scope"]  # cached


def test_a_scope_that_fails_to_start_turns_isolation_off_for_a_while(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine_scope, "probe", lambda: list(PREFIX))
    assert engine_scope.systemd_run_prefix() == PREFIX
    assert engine_scope.wrap([ENGINE], "strata", owner=OWNER)[1]
    engine_scope.mark_failed()
    assert engine_scope.systemd_run_prefix() is None
    assert engine_scope.wrap([ENGINE], "strata", owner=OWNER)[1] == ""


# ── ProcessManager ────────────────────────────────────────────────────────
class FakeAdapter:
    detaches_server = False

    class capability:  # noqa: N801 - only its name is read
        name = "motor de prueba"

    def __init__(self, argv: list[str]) -> None:
        self.argv = argv

    def resolve_api_key(self, config, settings) -> str:
        return ""

    def build_launch_spec(self, config, settings, runtime_dir) -> LaunchSpec:
        return LaunchSpec(argv=self.argv, cwd=str(runtime_dir), preview_cmd="fake", health_url="http://127.0.0.1:9/health")

    def stop_extra(self, config, settings) -> None:
        return None


def wait_until(check: Callable[[], bool], timeout: float = 15.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if check():
            return True
        time.sleep(0.05)
    return check()


def test_a_scope_failure_says_so_and_the_next_launch_goes_without_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = "import sys; print('Failed to start transient scope unit: Unit x.scope not found.'); sys.exit(1)"
    monkeypatch.setattr(pm_module, "get_adapter", lambda _e: FakeAdapter([sys.executable, "-c", script]))
    monkeypatch.setattr(engine_scope, "wrap", lambda argv, engine, **kw: (list(argv), "omnillm-llamacpp-1234abcd.scope"))
    failed: list[bool] = []
    monkeypatch.setattr(engine_scope, "mark_failed", lambda: failed.append(True))
    pm = ProcessManager(tmp_path)
    st = pm.start_engine(LaunchConfig(engine="llamacpp", model_path="/m.gguf"), AppSettings())
    assert st.scope_unit == "omnillm-llamacpp-1234abcd.scope"
    assert wait_until(lambda: pm.get_state().status == "error")
    assert "Vuelve a lanzarlo" in pm.get_state().error and failed == [True]
    assert any("Motor aislado" in line for line in pm.get_logs())


def test_an_engine_that_vanished_before_the_exec_gets_a_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = "import sys; print('Failed to find executable /opt/x/llama-server: No such file or directory'); sys.exit(1)"
    monkeypatch.setattr(pm_module, "get_adapter", lambda _e: FakeAdapter([sys.executable, "-c", script]))
    monkeypatch.setattr(engine_scope, "wrap", lambda argv, engine, **kw: (list(argv), "omnillm-llamacpp-1234abcd.scope"))
    pm = ProcessManager(tmp_path)
    pm.start_engine(LaunchConfig(engine="llamacpp", model_path="/m.gguf"), AppSettings())
    assert wait_until(lambda: pm.get_state().status == "error")
    assert pm.get_state().error.startswith("No se pudo iniciar el motor: Failed to find executable /opt/x/llama-server")


def test_an_engine_line_that_looks_like_systemd_run_is_not_taken_for_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """systemd-run's own failure is its first and only line: the same words later in an engine's log are the
    engine's, and must neither turn isolation off nor be reported as a failed start."""
    script = ("import sys; print('llama-server listening'); print('Failed to connect to bus: oops'); "
              "print('Failed to execute: whatever'); sys.exit(3)")
    monkeypatch.setattr(pm_module, "get_adapter", lambda _e: FakeAdapter([sys.executable, "-c", script]))
    monkeypatch.setattr(engine_scope, "wrap", lambda argv, engine, **kw: (list(argv), "omnillm-llamacpp-1234abcd.scope"))
    failed: list[bool] = []
    monkeypatch.setattr(engine_scope, "mark_failed", lambda: failed.append(True))
    pm = ProcessManager(tmp_path)
    pm.start_engine(LaunchConfig(engine="llamacpp", model_path="/m.gguf"), AppSettings())
    assert wait_until(lambda: pm.get_state().status == "error")
    assert pm.get_state().error.startswith("El motor se detuvo inesperadamente (código 3)") and failed == []


def test_a_wrap_that_breaks_never_stops_a_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pm_module, "get_adapter", lambda _e: FakeAdapter([sys.executable, "-c", "print('hola')"]))

    def broken(*_a, **_kw):
        raise RuntimeError("roto")

    monkeypatch.setattr(engine_scope, "wrap", broken)
    pm = ProcessManager(tmp_path)
    st = pm.start_engine(LaunchConfig(engine="llamacpp", model_path="/m.gguf"), AppSettings())
    assert st.scope_unit == "" and st.status in ("starting", "stopped")
    assert any("se lanza sin él" in line for line in pm.get_logs())
    assert wait_until(lambda: pm.get_state().status == "stopped")


def test_process_manager_keeps_the_precise_error_for_a_missing_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pm_module, "get_adapter", lambda _e: FakeAdapter(["/nonexistent/llama-server-xyz", "--port", "1"]))
    pm = ProcessManager(tmp_path)
    st = pm.start_engine(LaunchConfig(engine="llamacpp", model_path="/m.gguf"), AppSettings())
    assert st.status == "error" and st.scope_unit == ""
    assert st.error.startswith("No se pudo iniciar el motor (/nonexistent/llama-server-xyz)")


@linux_only
def test_process_manager_keeps_the_precise_error_for_a_wrong_format_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exe = tmp_path / "llama-server"
    exe.write_bytes(b"\x00\x01 una build de otra arquitectura")
    exe.chmod(0o755)
    monkeypatch.setattr(pm_module, "get_adapter", lambda _e: FakeAdapter([str(exe)]))
    pm = ProcessManager(tmp_path)
    st = pm.start_engine(LaunchConfig(engine="llamacpp", model_path="/m.gguf"), AppSettings())
    assert st.status == "error" and st.scope_unit == ""
    assert "Exec format error" in st.error


# ── with the real systemd ─────────────────────────────────────────────────
real_scope = pytest.mark.skipif(engine_scope.probe() is None, reason="systemd-run --user --scope no disponible aquí")
# Tests that let wrap() find the unit to tie to (it isolates nothing without one: SSH/TTY logins, system services).
_OWN = engine_scope.own_unit()
with_owner = pytest.mark.skipif(not (_OWN and engine_scope.unit_active(_OWN)),
                                reason="este proceso no corre en una unidad del gestor de usuario")


def own_slice() -> str:
    """The slice of this process's unit: where --slice-inherit puts the engines it launches."""
    path = Path("/proc/self/cgroup").read_text().strip().split("::", 1)[1]
    parts = path.split("/")
    deepest = max(i for i, p in enumerate(parts) if p.endswith(".slice"))
    return "/".join(parts[: deepest + 1])


def service_prefix() -> list[str]:
    """systemd-run for a transient service, with the options this systemd knows (see probe())."""
    prefix = engine_scope.probe()
    assert prefix
    return [prefix[0], "--user", "--quiet", "--collect", *[o for o in prefix if o == "--expand-environment=no"]]


def active(unit: str) -> bool:
    return subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode == 0


def stop(*units: str) -> None:
    for unit in units:
        subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True)


@real_scope
@with_owner
def test_a_real_engine_lands_in_its_scope_with_the_same_pid_next_to_its_owner() -> None:
    code = ("import os, sys; print(open('/proc/self/cgroup').read().strip()); print('pid', os.getpid()); "
            "print('arg', sys.argv[1])")
    argv, unit = engine_scope.wrap([sys.executable, "-c", code, "clave$con$$dolares"], "test-pid")
    assert unit
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
    out, _ = proc.communicate(timeout=30)
    assert proc.returncode == 0, out
    assert f"pid {proc.pid}" in out and "arg clave$con$$dolares" in out
    cgroup = next(line for line in out.splitlines() if line.startswith("0::"))[3:]
    # --slice-inherit: in the slice of the unit that launched it (when the probe found the option).
    if "--slice-inherit" in (engine_scope.probe() or []):
        assert cgroup == f"{own_slice()}/{unit}"
    else:
        assert cgroup.endswith(f"/{unit}")


def child_cmd(owner: str) -> tuple[str, str]:
    argv, unit = engine_scope.wrap([subprocess.getoutput("command -v sleep") or "/usr/bin/sleep", "120"], "test-motor",
                                   prefix=engine_scope.probe(), owner=owner)
    assert unit
    return shlex.join(argv), unit


@real_scope
def test_engine_death_leaves_the_owner_and_an_explicit_owner_stop_takes_the_engines() -> None:
    owner = engine_scope.scope_name("test-dueno")
    first, a = child_cmd(owner)
    second, b = child_cmd(owner)
    prefix = engine_scope.probe()
    launcher = subprocess.Popen([*prefix, f"--unit={owner}", "sh", "-c", f"{first} & {second} & sleep 120"],
                                start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert wait_until(lambda: active(a) and active(b))
        subprocess.run(["systemctl", "--user", "kill", "--signal=SIGKILL", a], check=True)  # the memory killer, say
        assert wait_until(lambda: not active(a))
        assert active(owner) and active(b)  # its owner and the other engines live on
        stop(owner)  # closing the terminal, logging out…
        assert wait_until(lambda: not active(b))  # …takes its engines with it
    finally:
        stop(a, b, owner)
        launcher.wait(timeout=10)


@real_scope
def test_an_owner_scope_that_just_empties_leaves_the_engine_for_adopt() -> None:
    """OmniLLm crashing in a scope of its own: before, the engine kept that scope alive and the next OmniLLm adopted
    it. With PartOf= it still survives (BindsTo= would stop it)."""
    owner = engine_scope.scope_name("test-dueno")
    cmd, engine = child_cmd(owner)
    prefix = engine_scope.probe()
    launcher = subprocess.Popen([*prefix, f"--unit={owner}", "sh", "-c", f"{cmd} & sleep 1"],
                                start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert wait_until(lambda: active(engine))
        launcher.wait(timeout=15)
        assert wait_until(lambda: not active(owner))
        time.sleep(0.5)
        assert active(engine)
    finally:
        stop(engine, owner)


@real_scope
def test_a_service_owner_that_stops_takes_the_engine_with_bindsto() -> None:
    """The Plataforma's terminal is a service: when it goes, its engines go, as when they shared its cgroup."""
    owner = engine_scope.scope_name("test-dueno").replace(".scope", ".service")
    cmd, engine = child_cmd(owner)
    subprocess.run([*service_prefix(), f"--unit={owner}", "sh", "-c", f"{cmd} & sleep 120"], check=True,
                   capture_output=True)
    try:
        assert wait_until(lambda: active(engine))
        subprocess.run(["systemctl", "--user", "kill", "--signal=SIGKILL", owner], check=True)
        assert wait_until(lambda: not active(engine))
    finally:
        stop(engine, owner)


@real_scope
def test_an_owner_with_an_escaped_name_works() -> None:
    owner = f"omnillm-test-due\\x2dno-{uuid.uuid4().hex[:8]}.scope"  # as GNOME names app scopes
    cmd, engine = child_cmd(owner)
    prefix = engine_scope.probe()
    launcher = subprocess.Popen([*prefix, f"--unit={owner}", "sh", "-c", f"{cmd} & sleep 120"],
                                start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert wait_until(lambda: active(engine)), "the engine must start despite the backslash in its owner's name"
        shown = subprocess.run(["systemctl", "--user", "show", "-p", "PartOf", "--value", engine],
                               capture_output=True, text=True).stdout.strip()
        assert shlex.split(shown) == [owner]  # systemctl shows it quoted, with the backslash escaped
        stop(owner)  # and it is the right unit: stopping it stops the engine
        assert wait_until(lambda: not active(engine))
    finally:
        stop(engine, owner)
        launcher.wait(timeout=10)


@real_scope
@with_owner
def test_process_manager_starts_and_stops_a_real_scoped_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code = "import time\nprint('server is listening', flush=True)\nwhile True: time.sleep(1)"
    monkeypatch.setattr(pm_module, "get_adapter", lambda _e: FakeAdapter([sys.executable, "-c", code]))
    pm = ProcessManager(tmp_path)
    st = pm.start_engine(LaunchConfig(engine="llamacpp", model_path="/m.gguf"), AppSettings())
    unit = st.scope_unit
    try:
        assert unit.startswith("omnillm-llamacpp-") and st.pid
        # systemd-run moves itself into the scope just before it execs the engine.
        assert wait_until(lambda: f"/{unit}" in Path(f"/proc/{st.pid}/cgroup").read_text())
        assert wait_until(lambda: pm.get_state().status == "loading")  # "running" is the health loop's to say
        pm.stop_engine(AppSettings())
        assert wait_until(lambda: not active(unit))
        assert pm.get_state().status == "stopped"
    finally:
        pm.stop_engine(AppSettings())  # even when an assert above failed: no engine left behind
        if unit:
            stop(unit)
