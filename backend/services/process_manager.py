"""Managed inference engine subprocess lifecycle and live log streaming."""
from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

import json

import httpx
import psutil

from backend.engines import get_adapter
from backend.models import AppSettings, LaunchConfig, ServerState
from micro_harness.secrets import SecretStore, mask_secret, redact_secrets_in_text, write_private_text

#: Secret-store entry with the key of the engine OmniLLm launched last (its state file never holds it).
ACTIVE_KEY_SECRET = "engine:active_api_key"


class ProcessManager:
    """Starts, monitors, and cleanly stops the active inference engine server."""

    def __init__(
        self, runtime_dir: Path, state_file: Optional[Path] = None, secrets: Optional[SecretStore] = None
    ) -> None:
        """``state_file`` remembers the engine OmniLLm launched (without its key, which goes to ``secrets``) so a
        restarted OmniLLm adopts it if it's still answering (``adopt``) instead of reporting it stopped."""
        self.runtime_dir = runtime_dir
        self.state_file = state_file
        self._secrets = secrets
        # An engine found running at startup (adopted): its process, if it's still there, to stop it.
        self._adopted_pid: Optional[int] = None
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._state = ServerState(status="stopped")
        self._logs: deque[str] = deque(maxlen=2000)
        self._log_subs: set[asyncio.Queue[str]] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._health_task: Optional[asyncio.Task[None]] = None
        self._current_settings: Optional[AppSettings] = None
        self._active_secrets: set[str] = set()
        # The launcher exited cleanly and left the server running in the background.
        self._detached = False
        self._detached_misses = 0

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        if self._health_task is None:
            self._health_task = loop.create_task(self._health_poll_loop())

    def get_state(self, *, mask_secrets: bool = False) -> ServerState:
        with self._lock:
            st = self._state.model_copy(deep=True)
        if mask_secrets and st.config and st.config.api_key:
            st.config.api_key = mask_secret(st.config.api_key)
        return st

    def get_logs(self) -> list[str]:
        with self._lock:
            return list(self._logs)

    def clear_logs(self) -> None:
        with self._lock:
            self._logs.clear()

    def subscribe_logs(self) -> asyncio.Queue[str]:
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=256)
        self._log_subs.add(q)
        return q

    def unsubscribe_logs(self, q: asyncio.Queue[str]) -> None:
        self._log_subs.discard(q)

    def _emit_log(self, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            secrets_snapshot = set(self._active_secrets)
        safe_line = redact_secrets_in_text(line.rstrip(), secrets_snapshot)
        formatted = f"[{ts}] {safe_line}"
        with self._lock:
            self._logs.append(formatted)
        if self._loop is not None:
            for q in list(self._log_subs):
                self._loop.call_soon_threadsafe(self._push_queue, q, formatted)

    @staticmethod
    def _push_queue(q: asyncio.Queue[str], item: str) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(item)
        except asyncio.QueueFull:
            pass

    def start_engine(self, config: LaunchConfig, settings: AppSettings) -> ServerState:
        self.stop_engine(settings)

        adapter = get_adapter(config.engine)
        key = adapter.resolve_api_key(config, settings)
        if key:
            # Chat, agents and connectors read the key from the running config.
            config = config.model_copy(update={"api_key": key})

        with self._lock:
            self._active_secrets = {s for s in (config.api_key, settings.hf_token) if s and s.strip()}

        spec = adapter.build_launch_spec(config, settings, self.runtime_dir)
        self._current_settings = settings

        for warn in spec.warnings:
            self._emit_log(f"[omnillm] AVISO: {warn}")
        self._emit_log(f"[omnillm] Iniciando {adapter.capability.name}: {spec.preview_cmd}")

        popen_kwargs: dict = {
            "cwd": spec.cwd,
            "env": spec.env or os.environ.copy(),
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
        else:
            popen_kwargs["start_new_session"] = True

        try:
            proc = subprocess.Popen(spec.argv, **popen_kwargs)
        except PermissionError as exc:
            if sys.platform == "win32":
                msg = (
                    "Windows bloqueó el ejecutable mediante Control de aplicaciones / permisos "
                    f"({exc}). Verifica la firma o desbloquea el binario en Propiedades."
                )
            elif sys.platform == "darwin":
                msg = (
                    f"macOS bloqueó o denegó la ejecución de {spec.argv[0]} ({exc}). "
                    f'Ejecuta `chmod +x "{spec.argv[0]}"` o revisa Gatekeeper (`xattr -dr com.apple.quarantine`).'
                )
            else:
                msg = (
                    f"Sin permisos para ejecutar {spec.argv[0]} ({exc}). "
                    f'Ejecuta `chmod +x "{spec.argv[0]}"`.'
                )
            self._emit_log(f"[omnillm] ERROR: {msg}")
            with self._lock:
                self._state = ServerState(
                    status="error",
                    engine=config.engine,
                    model_name=config.model_name or Path(config.model_path).name,
                    model_path=config.model_path,
                    api_url=spec.api_base_url,
                    health_url=spec.health_url,
                    bind_host=spec.bind_host,
                    external_access=spec.external_access,
                    external_urls=list(spec.external_urls),
                    preview_cmd=spec.preview_cmd,
                    error=msg,
                    config=config,
                )
            return self.get_state()
        except OSError as exc:
            winerr = getattr(exc, "winerror", None)
            if os.name == "nt" and winerr in (4551, 1260, 5):
                msg = (
                    "Windows Control de aplicaciones bloqueó el ejecutable "
                    f"(WinError {winerr}): {spec.argv[0]}"
                )
            else:
                msg = f"No se pudo iniciar el motor ({spec.argv[0]}): {exc}"
            self._emit_log(f"[omnillm] ERROR: {msg}")
            with self._lock:
                self._state = ServerState(
                    status="error",
                    engine=config.engine,
                    model_name=config.model_name or Path(config.model_path).name,
                    model_path=config.model_path,
                    api_url=spec.api_base_url,
                    health_url=spec.health_url,
                    bind_host=spec.bind_host,
                    external_access=spec.external_access,
                    external_urls=list(spec.external_urls),
                    preview_cmd=spec.preview_cmd,
                    error=msg,
                    config=config,
                )
            return self.get_state()

        with self._lock:
            self._proc = proc
            self._detached = False
            self._detached_misses = 0
            self._state = ServerState(
                status="starting",
                engine=config.engine,
                model_name=config.model_name or Path(config.model_path).name,
                model_path=config.model_path,
                pid=proc.pid,
                api_url=spec.api_base_url,
                health_url=spec.health_url,
                bind_host=spec.bind_host,
                external_access=spec.external_access,
                external_urls=list(spec.external_urls),
                preview_cmd=spec.preview_cmd,
                started_at=time.time(),
                error="",
                config=config,
            )

        self._remember()
        threading.Thread(target=self._read_output, args=(proc,), daemon=True).start()
        return self.get_state()

    # ── the engine across OmniLLm restarts ────────────────────────────────────
    def _remember(self) -> None:
        """Write what a restarted OmniLLm needs to adopt this engine; its key goes to the secret store."""
        if self.state_file is None:
            return
        with self._lock:
            st = self._state.model_copy(deep=True)
        key = st.config.api_key if st.config else ""
        if st.config:
            st.config.api_key = ""
        try:
            write_private_text(self.state_file, st.model_dump_json(indent=2) + "\n")
            if self._secrets is not None:
                if key:
                    self._secrets.set_secret(ACTIVE_KEY_SECRET, key)
                else:
                    self._secrets.delete_secret(ACTIVE_KEY_SECRET)
        except Exception as exc:  # noqa: BLE001 - never fails a launch
            self._emit_log(f"[omnillm] AVISO: no se pudo recordar el motor para adoptarlo tras un reinicio: {exc}")

    def _forget(self) -> None:
        if self.state_file is None:
            return
        try:
            self.state_file.unlink(missing_ok=True)
            if self._secrets is not None:
                self._secrets.delete_secret(ACTIVE_KEY_SECRET)
        except Exception:  # noqa: BLE001
            pass

    def adopt(self, settings: AppSettings, timeout: float = 3.0) -> bool:
        """At startup: if the engine launched before this OmniLLm started still answers on its health URL, follow
        it (as a background server) instead of reporting it stopped. Its key comes back from the secret store or,
        for a Strata preset, from Strata itself. True if adopted."""
        if self.state_file is None or not self.state_file.is_file():
            return False
        try:
            saved = ServerState.model_validate(json.loads(self.state_file.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001 - a damaged file: nothing to adopt
            self._forget()
            return False
        if not saved.health_url or not saved.engine or saved.status not in ("starting", "loading", "running"):
            self._forget()
            return False
        try:
            r = httpx.get(saved.health_url, timeout=timeout)
            alive = r.status_code == 200
            data = r.json() if alive else {}
        except Exception:  # noqa: BLE001
            alive, data = False, {}
        if not alive:
            self._forget()
            return False
        loading = isinstance(data, dict) and (
            (data.get("loading") is True and data.get("loaded") is False) or data.get("status") == "loading model"
        )
        if saved.config is not None:
            key = self._secrets.get_secret(ACTIVE_KEY_SECRET) if self._secrets is not None else ""
            if not key:
                try:
                    key = get_adapter(saved.engine).resolve_api_key(saved.config, settings)
                except Exception:  # noqa: BLE001
                    key = ""
            saved.config.api_key = key
        pid = saved.pid if saved.pid and psutil.pid_exists(saved.pid) else None
        saved.status = "loading" if loading else "running"
        saved.error = ""
        with self._lock:
            self._state = saved
            self._proc = None
            self._detached = True
            self._detached_misses = 0
            self._adopted_pid = pid
            self._current_settings = settings
            self._active_secrets = {s for s in ((saved.config.api_key if saved.config else ""), settings.hf_token) if s}
        self._emit_log(f"[omnillm] Motor en marcha adoptado tras el reinicio: {saved.model_name or saved.engine} ({saved.api_url}).")
        return True

    def _read_output(self, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is not None:
            for line in iter(proc.stdout.readline, ""):
                self._emit_log(line)
                low = line.lower()
                if "loading" in low or "planning weight" in low or "placed" in low:
                    with self._lock:
                        if self._proc is proc and self._state.status == "starting":
                            self._state.status = "loading"
                elif "weights  loaded" in low or "server is listening" in low or "application startup complete" in low:
                    with self._lock:
                        if self._proc is proc and self._state.status in ("starting", "loading"):
                            self._state.status = "running"

        rc = proc.wait()
        self._emit_log(f"[omnillm] Proceso finalizado con código {rc}")
        detaches = False
        try:
            detaches = bool(self._state.engine and get_adapter(self._state.engine).detaches_server)
        except Exception:
            detaches = False
        with self._lock:
            if self._proc is proc and self._state.status != "stopped" and rc == 0 and detaches:
                # The server keeps running in the background: follow it by its health URL.
                self._proc = None
                self._detached = True
                self._detached_misses = 0
                self._state.pid = None
                if self._state.status == "starting":
                    self._state.status = "loading"
                detached_now = True
            else:
                detached_now = False
        if detached_now:
            self._emit_log("[omnillm] El lanzador terminó; el servidor sigue en segundo plano.")
            return
        with self._lock:
            if self._proc is proc:
                self._proc = None
                if self._state.status != "stopped":
                    if rc != 0:
                        self._state.status = "error"
                        if not self._state.error:
                            self._state.error = f"El motor se detuvo inesperadamente (código {rc}). Revisa la consola."
                    else:
                        self._state.status = "stopped"
                    self._state.pid = None
                    gone = True
                else:
                    gone = False
            else:
                gone = False
        if gone:
            self._forget()

    def stop_engine(self, settings: Optional[AppSettings] = None) -> ServerState:
        cfg: Optional[LaunchConfig] = None
        with self._lock:
            proc = self._proc
            cfg = self._state.config
            prev_engine = self._state.engine
            adopted_pid = self._adopted_pid
            self._state.status = "stopped"
            self._state.pid = None
            self._proc = None
            self._detached = False
            self._adopted_pid = None
        self._forget()
        if proc is None and adopted_pid and psutil.pid_exists(adopted_pid):
            # An engine adopted after a restart: no Popen, but its process (and its children) can be stopped.
            self._emit_log(f"[omnillm] Deteniendo el motor adoptado (PID {adopted_pid})...")
            try:
                parent = psutil.Process(adopted_pid)
                family = [*parent.children(recursive=True), parent]
                for ps in family:
                    try:
                        ps.terminate()
                    except Exception:
                        pass
                _, alive = psutil.wait_procs(family, timeout=4)
                for ps in alive:
                    try:
                        ps.kill()
                    except Exception:
                        pass
            except Exception:
                pass

        if prev_engine and (settings or self._current_settings):
            try:
                get_adapter(prev_engine).stop_extra(cfg, settings or self._current_settings)  # type: ignore[arg-type]
            except Exception:
                pass

        if proc is not None and proc.poll() is None:
            self._emit_log(f"[omnillm] Deteniendo proceso PID {proc.pid}...")
            descendants: list[psutil.Process] = []
            parent_ps: Optional[psutil.Process] = None
            pgid: Optional[int] = None
            if os.name != "nt" and hasattr(os, "getpgid"):
                try:
                    pgid = os.getpgid(proc.pid)
                except Exception:
                    pgid = None
            try:
                parent_ps = psutil.Process(proc.pid)
                descendants = parent_ps.children(recursive=True)
            except Exception:
                pass

            for child in descendants:
                try:
                    child.terminate()
                except Exception:
                    pass
            if pgid is not None and hasattr(os, "killpg"):
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except Exception:
                    pass
            try:
                proc.terminate()
            except Exception:
                pass

            to_wait = [*descendants]
            if parent_ps is not None:
                to_wait.append(parent_ps)
            _, alive = psutil.wait_procs(to_wait, timeout=4)

            if alive:
                if os.name == "nt":
                    try:
                        subprocess.run(
                            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                            capture_output=True,
                            timeout=5,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        )
                    except Exception:
                        pass
                elif pgid is not None and hasattr(os, "killpg"):
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except Exception:
                        pass
                for rem in alive:
                    try:
                        rem.kill()
                    except Exception:
                        pass

        self._emit_log("[omnillm] Servidor detenido.")
        return self.get_state()

    def _detached_health_missed(self) -> None:
        """A background server that answered before and stops answering has gone away."""
        with self._lock:
            if not self._detached or self._state.status != "running":
                return
            self._detached_misses += 1
            if self._detached_misses < 3:
                return
            self._detached = False
            self._adopted_pid = None
            self._state.status = "stopped"
        self._forget()
        self._emit_log("[omnillm] El servidor en segundo plano dejó de responder.")

    async def _health_poll_loop(self) -> None:
        async with httpx.AsyncClient() as client:
            while True:
                try:
                    with self._lock:
                        st = self._state
                        proc = self._proc
                        detached = self._detached
                    if (proc is not None or detached) and st.health_url and st.status in ("starting", "loading", "running"):
                        try:
                            r = await client.get(st.health_url, timeout=1.5)
                            if r.status_code == 200:
                                new_status = "running"
                                try:
                                    data = r.json()
                                    if data.get("loading") is True and data.get("loaded") is False:
                                        new_status = "loading"
                                    elif data.get("status") == "loading model":
                                        new_status = "loading"
                                except Exception:
                                    pass
                                with self._lock:
                                    if self._proc is proc and (proc is not None or self._detached):
                                        self._state.status = new_status
                                        self._detached_misses = 0
                        except Exception:
                            if detached:
                                self._detached_health_missed()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    pass
                await asyncio.sleep(1.5)
