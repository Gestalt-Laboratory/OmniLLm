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
from secrets import token_urlsafe
from typing import Optional
from urllib.parse import urlparse

import json

import httpx
import psutil

from backend.engines import get_adapter
from backend.engines.base import LOCAL_ONLY_HOST, extra_args_listen_beyond, resolve_bind_host
from backend.services import engine_scope
from backend.services.engine_env import clean_engine_env
from backend.models import AppSettings, LaunchConfig, ServerState
from micro_harness.local_only import is_loopback_host
from micro_harness.secrets import SecretStore, mask_secret, redact_secrets_in_text, write_private_text

#: Secret-store entry with the key of the engine OmniLLm launched last (its state file never holds it).
ACTIVE_KEY_SECRET = "engine:active_api_key"
#: Engines that take no key: in service mode they stay on 127.0.0.1 without one.
KEYLESS_ENGINES = frozenset({"ollama"})
#: Service mode, at startup: the engine left running listened beyond this machine, so it was stopped (``adopt``).
STOPPED_NETWORK_ENGINE = "Se ha parado el motor anterior: escuchaba en la red. Vuelve a lanzarlo desde el Lanzador."
#: Service mode, at startup: an engine on loopback adopted with a key OmniLLm did not generate (``key_managed``).
RELAUNCH_FOR_INTERNAL_KEY = "Relánzalo para que su clave sea interna"
#: Service mode: what a launch that would listen beyond this machine gets (never expected: ``local_only``).
LOCAL_ONLY_REFUSAL = "En la Plataforma el motor solo escucha en este equipo; los demás entran por la pasarela."


def listen_addresses(port: int) -> Optional[set[str]]:
    """The addresses this machine's TCP sockets listen on at *port* (``0.0.0.0``, ``127.0.0.1``, ``::``…), or None
    when the system does not tell (macOS asks for root)."""
    try:
        conns = psutil.net_connections(kind="tcp")
    except Exception:  # noqa: BLE001 - psutil.AccessDenied: then only the saved state says where the engine listens
        return None
    return {c.laddr.ip for c in conns if c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == port}


def _url_port(url: str) -> int:
    """The port in *url*, or 0."""
    try:
        return urlparse(url or "").port or 0
    except ValueError:
        return 0


class ProcessManager:
    """Starts, monitors, and cleanly stops the active inference engine server."""

    def __init__(
        self,
        runtime_dir: Path,
        state_file: Optional[Path] = None,
        secrets: Optional[SecretStore] = None,
        service: bool = False,
    ) -> None:
        """``state_file`` remembers the engine OmniLLm launched (without its key, which goes to ``secrets``) so a
        restarted OmniLLm adopts it if it's still answering (``adopt``) instead of reporting it stopped.

        ``service`` (the Plataforma's service mode): every engine listens on 127.0.0.1 only, with a key generated at
        each launch that is never returned (``key_managed``; the router, the chat and the telemetry use it inside).
        Who else may use the model goes through the Plataforma's gateway and its router."""
        self.runtime_dir = runtime_dir
        self.state_file = state_file
        self._secrets = secrets
        self.service = service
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
            # In service mode the key is internal: not even masked.
            st.config.api_key = "" if (self.service or st.key_managed) else mask_secret(st.config.api_key)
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

    @staticmethod
    def local_only_config(config: LaunchConfig) -> LaunchConfig:
        """*config* as service mode launches it: 127.0.0.1 only, nothing from a Strata preset's access, and a new key
        (whatever the browser sent; none for an engine that takes none)."""
        return config.model_copy(update={
            "host": LOCAL_ONLY_HOST,
            "allow_external": False,
            "allow_unauthenticated_external": False,
            "strata_preset_access": "",
            "strata_preset_listen": "",
            "api_key": "" if config.engine in KEYLESS_ENGINES else token_urlsafe(32),
        })

    def start_engine(self, config: LaunchConfig, settings: AppSettings) -> ServerState:
        self.stop_engine(settings)

        adapter = get_adapter(config.engine)
        if self.service:
            config = self.local_only_config(config)
        else:
            key = adapter.resolve_api_key(config, settings)
            if key:
                # Chat, agents and connectors read the key from the running config.
                config = config.model_copy(update={"api_key": key})

        with self._lock:
            self._active_secrets = {s for s in (config.api_key, settings.hf_token) if s and s.strip()}

        if self.service:
            spec = adapter.build_launch_spec(config, settings, self.runtime_dir, local_only=True)
            if spec.external_access or not is_loopback_host(spec.bind_host):
                raise ValueError(LOCAL_ONLY_REFUSAL)
        else:
            spec = adapter.build_launch_spec(config, settings, self.runtime_dir)
        self._current_settings = settings

        for warn in spec.warnings:
            self._emit_log(f"[omnillm] AVISO: {warn}")
        self._emit_log(f"[omnillm] Iniciando {adapter.capability.name}: {spec.preview_cmd}")

        popen_kwargs: dict = {
            "cwd": spec.cwd,
            # Never the Plataforma's internal tokens nor the user's cloud keys (`engine_env`).
            "env": clean_engine_env(spec.env or os.environ),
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

        # Linux: the engine in a systemd scope of its own, so the memory killer takes it and not OmniLLm with it.
        try:
            argv, scope_unit = engine_scope.wrap(
                spec.argv, config.engine or "", cwd=spec.cwd, env=popen_kwargs.get("env")
            )
        except Exception as exc:  # noqa: BLE001 - isolation is a bonus: never the reason a launch fails
            self._emit_log(f"[omnillm] AVISO: no se pudo preparar el aislamiento del motor ({exc}); se lanza sin él.")
            argv, scope_unit = list(spec.argv), ""
        try:
            proc = subprocess.Popen(argv, **popen_kwargs)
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
                    key_managed=self.service,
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
                    key_managed=self.service,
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
                scope_unit=scope_unit,
                key_managed=self.service,
            )

        if scope_unit:
            self._emit_log(
                f"[omnillm] Motor aislado en su propia unidad de systemd ({scope_unit}): si el sistema se queda sin "
                "memoria, el candidato a caer es el motor y no OmniLLm."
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

    def adopt(self, settings: AppSettings, timeout: float = 3.0, *, service: bool = False) -> bool:
        """At startup: if the engine launched before this OmniLLm started still answers on its health URL, follow
        it (as a background server) instead of reporting it stopped. Its key comes back from the secret store or,
        for a Strata preset, from Strata itself. True if adopted.

        In service mode (``service``, or the manager's own): an engine that listens beyond this machine is stopped
        instead (its process and ``stop_extra``), also while it loads and does not answer yet, and the state says so
        (``STOPPED_NETWORK_ENGINE``); one on loopback whose key OmniLLm did not generate (``key_managed`` False) is
        adopted with a notice to relaunch it (``RELAUNCH_FOR_INTERNAL_KEY``). Where it listens comes from its saved
        state (``listens_beyond_loopback``) and from this machine's sockets on its port: the saved state of a launch
        whose extra arguments or Strata preset opened the network without OmniLLm knowing says 127.0.0.1."""
        service = service or self.service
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
        if (
            service
            and (alive or self._same_process(saved.pid, saved.started_at))
            and (self.listens_beyond_loopback(saved) or self._listening_on_network(saved))
        ):
            self._stop_network_engine(saved, settings)
            return False
        if not alive:
            self._forget()
            return False
        loading = isinstance(data, dict) and (
            (data.get("loading") is True and data.get("loaded") is False) or data.get("status") == "loading model"
        )
        key = ""
        if saved.config is not None:
            key = self._secrets.get_secret(ACTIVE_KEY_SECRET) if self._secrets is not None else ""
            if not key and not saved.key_managed:  # a generated key lives only in the secret store
                try:
                    key = get_adapter(saved.engine).resolve_api_key(saved.config, settings)
                except Exception:  # noqa: BLE001
                    key = ""
            saved.config.api_key = key
        pid = saved.pid if saved.pid and psutil.pid_exists(saved.pid) else None
        saved.status = "loading" if loading else "running"
        saved.error = ""
        if service and saved.engine not in KEYLESS_ENGINES and not (saved.key_managed and key):
            saved.error = RELAUNCH_FOR_INTERNAL_KEY
        with self._lock:
            self._state = saved
            self._proc = None
            self._detached = True
            self._detached_misses = 0
            self._adopted_pid = pid
            self._current_settings = settings
            self._active_secrets = {s for s in ((saved.config.api_key if saved.config else ""), settings.hf_token) if s}
        self._emit_log(f"[omnillm] Motor en marcha adoptado tras el reinicio: {saved.model_name or saved.engine} ({saved.api_url}).")
        if saved.error:
            self._emit_log(
                "[omnillm] AVISO: este motor no se lanzó con una clave interna de OmniLLm. "
                "Relánzalo desde el Lanzador para que su clave sea interna."
            )
        return True

    @staticmethod
    def listens_beyond_loopback(st: ServerState) -> bool:
        """Whether the engine of *st* listens beyond this machine, as far as its state tells: its address, what its
        launch asked (a Strata preset's access too) or, for a launch without ``local_only`` (``key_managed`` False),
        extra arguments that may have moved it (``extra_args_listen_beyond``). Service mode never uses one that
        does: ``adopt`` stops it and the router leaves it out."""
        if st.external_access or not is_loopback_host(st.bind_host or ""):
            return True
        cfg = st.config
        if cfg is None:
            return False
        preset_access = (cfg.strata_preset_access or "").strip().lower() if cfg.strata_preset.strip() else ""
        if resolve_bind_host(cfg)[1] or preset_access not in ("", "local"):
            return True
        return not st.key_managed and extra_args_listen_beyond(cfg.extra_args)

    @staticmethod
    def _listening_on_network(st: ServerState) -> bool:
        """Whether a socket of this machine listens beyond it on the port of *st*'s engine (False when the system
        does not tell). Whatever its saved state says: also a Strata preset whose access OmniLLm did not know."""
        port = next((p for p in (_url_port(st.health_url), _url_port(st.api_url)) if p), 0)
        if not port and st.config is not None:
            port = int(st.config.port or 0)
        addresses = listen_addresses(port) if port else None
        return bool(addresses) and any(not is_loopback_host(a) for a in addresses)

    def _stop_network_engine(self, saved: ServerState, settings: AppSettings) -> None:
        """Service mode, at startup: stop an engine left listening beyond this machine instead of adopting it."""
        self._emit_log(
            "[omnillm] AVISO: el motor que seguía en marcha escuchaba en la red (o se lanzó con argumentos que la "
            "abren); en la Plataforma los motores solo escuchan en este equipo: se para."
        )
        if saved.pid:
            self._terminate_tree(saved.pid, saved.started_at)
        if saved.engine:
            try:
                get_adapter(saved.engine).stop_extra(saved.config, settings)
            except Exception:  # noqa: BLE001
                pass
        self._forget()
        with self._lock:
            self._state = ServerState(
                status="stopped", engine=saved.engine, model_name=saved.model_name, error=STOPPED_NETWORK_ENGINE
            )
            self._proc = None
            self._detached = False
            self._adopted_pid = None
            self._current_settings = settings

    @staticmethod
    def _same_process(pid: Optional[int], started_at: Optional[float] = None) -> bool:
        """Whether process *pid* is still the one launched at *started_at* (not a later program given its pid)."""
        if not pid:
            return False
        try:
            return not started_at or psutil.Process(pid).create_time() <= started_at + 5.0
        except Exception:  # noqa: BLE001 - gone, or not ours to read
            return False

    @classmethod
    def _terminate_tree(cls, pid: int, started_at: Optional[float] = None) -> None:
        """Stop process *pid* and its children; not one that started after *started_at* (the pid went to another
        program since the engine was launched)."""
        if not cls._same_process(pid, started_at):
            return
        try:
            parent = psutil.Process(pid)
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

    def _read_output(self, proc: subprocess.Popen[str]) -> None:
        began = time.monotonic()
        first_line = ""
        if proc.stdout is not None:
            for line in iter(proc.stdout.readline, ""):
                self._emit_log(line)
                if not first_line and line.strip():
                    first_line = line.strip()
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
        # systemd-run reports its own failures in one line and exits at once, before the engine prints anything: an
        # engine's own line later in its life must not be taken for one.
        early = time.monotonic() - began < 15.0
        scope_failed = early and engine_scope.is_scope_failure(first_line)
        exec_failed = first_line if early and engine_scope.is_exec_failure(first_line) else ""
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
                        if self._state.scope_unit and not self._state.error:
                            if scope_failed:
                                # The next launch goes without a scope; the probe runs again later.
                                engine_scope.mark_failed()
                                self._state.error = (
                                    f"systemd-run no pudo aislar el motor en su unidad (código {rc}; mira la consola). "
                                    "Vuelve a lanzarlo: esta vez arrancará sin aislar. Para no intentarlo más, "
                                    f"arranca OmniLLm con {engine_scope.ENV_SWITCH}=0."
                                )
                            elif exec_failed:
                                safe = redact_secrets_in_text(exec_failed, set(self._active_secrets))
                                self._state.error = f"No se pudo iniciar el motor: {safe}"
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
            started_at = self._state.started_at
            self._state.status = "stopped"
            self._state.pid = None
            self._proc = None
            self._detached = False
            self._adopted_pid = None
        self._forget()
        if proc is None and adopted_pid and psutil.pid_exists(adopted_pid):
            # An engine adopted after a restart: no Popen, but its process (and its children) can be stopped.
            self._emit_log(f"[omnillm] Deteniendo el motor adoptado (PID {adopted_pid})...")
            self._terminate_tree(adopted_pid, started_at)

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
