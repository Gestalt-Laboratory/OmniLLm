"""Each inference engine in its own systemd scope (Linux), so running out of memory takes the engine, not OmniLLm.

Without it the engine lives in the cgroup of whatever started OmniLLm (the terminal running the Plataforma, a
desktop app). When memory runs out, ``systemd-oomd`` kills a whole unit: on 2026-12-22 it picked the terminal unit
that held the Plataforma, OmniLLm, its router and a 40 GB engine, and all of them went together
(``systemd-oomd killed 180 process(es) in this unit``).

With ``systemd-run --user --scope`` the engine gets a unit of its own (``omnillm-<engine>-<id>.scope``), so it is a
candidate on its own, and the one using the most memory. Everything else stays as it was:

* ``--scope`` execs the command in place: same PID, same session and process group (``start_new_session``), same
  stdout, same exit code, so starting, following and stopping the engine work as before. A server the launcher
  leaves in the background (``strata launch``) stays in the scope too.
* ``--slice-inherit``: the scope goes in the slice of the unit OmniLLm runs in (the terminal's per-app slice), so
  any slice whose memory pressure trips ``systemd-oomd`` above OmniLLm also has the engine among its candidates.
* Tied to that unit (escaped for ``systemd-run``'s property parser, which drops a lone ``\\``):
  ``BindsTo=`` a service, which used to kill the engine with its cgroup whenever it stopped; ``PartOf=`` a scope,
  which used to stay alive as long as the engine did, so an OmniLLm crash still leaves the engine for ``adopt()``
  while an explicit stop (closing the terminal, logging out) still stops it. The engine dying never stops OmniLLm.
* ``--expand-environment=no``: since systemd 254 ``systemd-run`` expands ``$VAR`` in the command line; an argument
  with a ``$`` must reach the engine as is. Older versions don't expand and don't know the option.

It is only a candidate, not a guarantee: ``systemd-oomd`` ranks by swap use or reclaim activity, and file pages an
OmniLLm thread cached (a model it just downloaded) stay charged to OmniLLm's unit, which is why the downloader drops
them (``hf_downloader``).

Used only when a probe shows it works here (Linux with the unified cgroup hierarchy, ``systemd-run`` present, the
user manager reachable, ``$`` kept), when OmniLLm itself runs in a unit of that user manager (a terminal, a desktop
app; not an SSH or TTY login, not a system service: there the engine would lose its tie to OmniLLm), and only for an
engine binary ``Popen`` could run (a missing, non-executable or wrong-format one keeps the precise error ``Popen``
gives). With ``OMNILLM_ENGINE_SCOPE=0``, or after a scope failed to start, engines start exactly as before.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Mapping, Optional

ENV_SWITCH = "OMNILLM_ENGINE_SCOPE"
#: Output of the probe command: the ``$`` must come back as is.
_PROBE_TEXT = "omnillm$probe$$ok"
#: A failed probe (or a scope that failed to start) is retried after this long.
_RETRY_AFTER_S = 300.0
_UNIT_RE = re.compile(r"\.(service|scope)$")
#: What ``systemd-run`` itself prints when it can't create the scope (systemd 262: "Failed to connect to user scope
#: bus via local transport: …", "Failed to start transient scope unit: …"). Only its first output line is checked.
_SCOPE_FAILURE_RE = re.compile(
    r"^\s*failed to (start transient scope unit|connect to [\w ]*\bbus\b|create bus connection)", re.IGNORECASE
)
#: What ``systemd-run`` prints when the engine can't be exec'd ("Failed to find executable X: …", "Failed to
#: execute: Permission denied"); an engine's own "Failed to execute graph" does not match.
_EXEC_FAILURE_RE = re.compile(r"^\s*failed to (find executable\b|execute:)", re.IGNORECASE)
#: A file ``execve`` runs itself; anything else fails with ENOEXEC under ``Popen``, while ``systemd-run`` (glibc
#: ``execvpe``) would run it with /bin/sh instead.
_EXEC_MAGIC = (b"\x7fELF", b"#!")
#: Probe variants, best first: systemd >= 254 with both options, then without the ones an older one lacks.
_PROBE_OPTIONS = (
    ["--expand-environment=no", "--slice-inherit"],
    ["--expand-environment=no"],
    ["--slice-inherit"],
    [],
)

Runner = Callable[..., subprocess.CompletedProcess]

_lock = threading.Lock()
_cached: Optional[list[str]] = None
_failed_at: Optional[float] = None


def disabled() -> bool:
    return os.environ.get(ENV_SWITCH, "").strip().lower() in ("0", "false", "no", "off")


def _unified_cgroups() -> bool:
    # systemd-oomd needs the unified hierarchy; on cgroup v1 a scope would only cut the engine loose.
    return os.path.exists("/sys/fs/cgroup/cgroup.controllers")


def probe(
    run: Runner = subprocess.run,
    which: Callable[[str], Optional[str]] = shutil.which,
    unified: Optional[bool] = None,
) -> Optional[list[str]]:
    """The ``systemd-run`` prefix that works on this machine, or None. Not cached: see ``systemd_run_prefix``."""
    if not sys.platform.startswith("linux"):
        return None
    if not (_unified_cgroups() if unified is None else unified):
        return None
    exe = which("systemd-run")
    if not exe:
        return None
    base = [exe, "--user", "--scope", "--quiet", "--collect"]
    for extra in _PROBE_OPTIONS:
        try:
            res = run([*base, *extra, "printf", "%s", _PROBE_TEXT], capture_output=True, text=True, timeout=10,
                      stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            return None
        if res.returncode == 0 and res.stdout == _PROBE_TEXT:
            return [*base, *extra]
    return None


def systemd_run_prefix() -> Optional[list[str]]:
    """``probe()`` once per process (a failure is retried after a while)."""
    global _cached, _failed_at
    with _lock:
        if _cached is not None:
            return list(_cached)
        if _failed_at is not None and time.monotonic() - _failed_at < _RETRY_AFTER_S:
            return None
        found = probe()
        if found is None:
            _failed_at = time.monotonic()
            return None
        _cached = found
        return list(found)


def mark_failed() -> None:
    """A scope failed to start after the probe passed (the user manager went away, say): the next launches start
    the engine without one, and the probe runs again later."""
    global _cached, _failed_at
    with _lock:
        _cached = None
        _failed_at = time.monotonic()


def is_scope_failure(line: str) -> bool:
    return bool(_SCOPE_FAILURE_RE.match(line or ""))


def is_exec_failure(line: str) -> bool:
    return bool(_EXEC_FAILURE_RE.match(line or ""))


def own_unit(cgroup_text: Optional[str] = None) -> str:
    """The unit of the user manager this process runs in (``app-…CosmicTerm@x.service``, ``app-…-123.scope``), or
    "" when there is none to tie the engine to (not under a user manager, its ``init.scope``)."""
    if cgroup_text is None:
        try:
            cgroup_text = Path("/proc/self/cgroup").read_text(encoding="utf-8")
        except OSError:
            return ""
    path = next((line[3:].strip() for line in cgroup_text.splitlines() if line.startswith("0::")), "")
    parts = [p for p in path.split("/") if p]
    managers = [i for i, p in enumerate(parts) if p.startswith("user@") and p.endswith(".service")]
    if not managers:
        return ""
    units = [p for p in parts[managers[-1] + 1:] if _UNIT_RE.search(p) and p != "init.scope"]
    return units[-1] if units else ""


def unit_active(unit: str, run: Runner = subprocess.run) -> bool:
    """Tying the engine to an inactive unit would stop it at once: only to one that is running."""
    exe = shutil.which("systemctl")
    if not unit or not exe:
        return False
    try:
        res = run([exe, "--user", "is-active", "--quiet", unit], capture_output=True, timeout=5, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return False
    return res.returncode == 0


def _runnable_file(path: Path) -> bool:
    """A file ``execve`` would run: executable, and an ELF binary or a script whose interpreter can run."""
    if not (path.is_file() and os.access(path, os.X_OK)):
        return False
    with open(path, "rb") as fh:
        head = fh.read(256)
    if head.startswith(b"\x7fELF"):
        return True
    if not head.startswith(b"#!"):
        return False
    words = head[2:].split(b"\n", 1)[0].split()
    if not words:
        return False
    interpreter = Path(os.fsdecode(words[0]))
    return interpreter.is_absolute() and interpreter.is_file() and os.access(interpreter, os.X_OK)


def launchable(program: str, cwd: Optional[str] = None, env: Optional[Mapping[str, str]] = None) -> bool:
    """Whether ``Popen`` would run ``program``: found (relative paths against ``cwd``, bare names on the child's
    PATH), executable, and in a format ``execve`` runs. Anything else is not wrapped, so it keeps ``Popen``'s precise
    error (``systemd-run`` would only exit with 1, or run the file with /bin/sh)."""
    if not program:
        return False
    try:
        if os.sep in program or (os.altsep and os.altsep in program):
            path = Path(program)
            if not path.is_absolute() and cwd:
                path = Path(cwd) / path
        else:
            search = (env if env is not None else os.environ).get("PATH", os.defpath)
            found = shutil.which(program, path=search)
            if found is None:
                return False
            path = Path(found)
        return _runnable_file(path)
    except (OSError, ValueError):  # a parent without permission, a name too long…: let Popen report it
        return False


def scope_name(engine: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "-", engine or "motor").strip("-.") or "motor"
    return f"omnillm-{clean[:40]}-{uuid.uuid4().hex[:8]}.scope"


def _property_value(unit: str) -> str:
    """``systemd-run`` unquotes ``--property=`` values: ``\\x2d`` in a unit name must arrive as ``\\\\x2d``."""
    return unit.replace("\\", "\\\\")


def wrap(
    argv: list[str],
    engine: str,
    *,
    prefix: Optional[list[str]] = None,
    owner: Optional[str] = None,
    cwd: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> tuple[list[str], str]:
    """``argv`` run in a scope of its own, and the scope's name; ``(argv, "")`` unchanged when isolation is off, not
    available here, when there is no unit to tie the engine to, or when the program can't run (``Popen`` then
    reports why). ``prefix`` and ``owner`` default to what this machine and this process have."""
    if disabled() or not argv:
        return list(argv), ""
    if prefix is None:
        prefix = systemd_run_prefix()
    if not prefix:
        return list(argv), ""
    if owner is None:
        owner = own_unit()
        if owner and not unit_active(owner):
            owner = ""
    if not owner or not launchable(argv[0], cwd, env):
        return list(argv), ""
    unit = scope_name(engine)
    tie = "BindsTo" if owner.endswith(".service") else "PartOf"
    value = _property_value(owner)
    out = [*prefix, f"--unit={unit}", f"--description=OmniLLm: motor {engine or ''}".rstrip(),
           f"--property={tie}={value}", f"--property=After={value}"]
    return [*out, *argv], unit


def reset_cache() -> None:
    """For tests."""
    global _cached, _failed_at
    with _lock:
        _cached = None
        _failed_at = None
