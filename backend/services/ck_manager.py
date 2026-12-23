"""Lifecycle supervisor for Context Kernel services managed by OmniLLm.

Manages three local processes without using a shell:
1. ``ck-hub serve`` — local REST API for projects, sessions, vault, ingest and OpenSpec requirements.
2. Normal MCP engine — ``context-kernel --project multi --transport streamable-http --read-only``.
3. Confidential (NDA) MCP engine — same with ``--confidential`` / ``CK_CONFIDENTIAL=1`` and scrubbed cloud keys.

Follows ``context-kernel/spec/ecosistema.md`` §3–§4:
- ``ck-hub`` never inherits ``CK_CONFIDENTIAL`` (each child it spawns derives its mode from its project).
- Engine tokens live exclusively in the OS keyring via ``GatewayStore`` (never written to ``context_kernel.json``).
- When ``sync_gateway`` is enabled, ``GatewayStore``'s ``ContextSettings`` and tokens stay synchronised automatically.
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field, field_validator, model_validator

from backend.config_store import ROOT_DIR, bundle_root
from backend.gateway.ck_env import MANAGED_MESSAGE
from backend.gateway.models import ContextSettings
from backend.gateway.store import GatewayStore
from micro_harness.local_only import is_loopback_host
from micro_harness.secrets import ensure_private_dir, mask_secret, redact_secrets_in_text, write_private_text

ServiceId = Literal["hub", "normal_engine", "confidential_engine"]
SERVICE_IDS: tuple[ServiceId, ...] = ("hub", "normal_engine", "confidential_engine")

# `micro-harness` is deliberately absent: it can use cloud models and the engine can't tell which one it
# uses, so it is added by hand only where its model is verified local (spec ecosistema.md §3.2).
DEFAULT_CONFIDENTIAL_CLIENTS = "omnillm-router,opencode,dsh-mcp-client"
# Earlier default that listed micro-harness; a config still holding it unchanged is migrated on load.
_LEGACY_DEFAULT_CONFIDENTIAL_CLIENTS = "omnillm-router,micro-harness,opencode,dsh-mcp-client"
TOKEN_PREFIX = "ck_"
_MAX_LOG_LINES = 300

# Variables scrubbed from inherited environment so parent shells never leak selection/confidential flags.
_SCRUBBED_CK_VARS = (
    "CK_PROJECT",
    "CK_WORKSPACE",
    "CK_VAULT_PATH",
    "CK_DB_PATH",
    "CK_READ_ONLY",
    "CK_TRANSPORT",
    "CK_CONFIDENTIAL",
    "CK_HTTP_TOKEN",
    "CK_HTTP_ALLOWED_HOSTS",
)

# Cloud provider credentials. None reaches the confidential (NDA) engine; the others keep only the ones
# Context Kernel itself uses for normal projects (it refuses them for confidential ones on its own).
_CLOUD_SECRET_VARS = (
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENROUTER_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "DEEPSEEK_API_KEY",
    "MISTRAL_API_KEY",
    "GROQ_API_KEY",
    "TOGETHER_API_KEY",
    "FIREWORKS_API_KEY",
    "XAI_API_KEY",
    "COHERE_API_KEY",
    "PERPLEXITY_API_KEY",
    "MOONSHOT_API_KEY",
    "DASHSCOPE_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_ENDPOINT",
)
# Embedding providers of the normal engine (`CK_EMBEDDING_PROVIDER` auto|gemini|openrouter|openai): a normal
# project indexed with them needs the key to embed each query.
_ENGINE_EMBEDDING_VARS = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")
# ck-hub also runs normal projects' reindex (embeddings) and `ck-ingest --llm` (OPENAI_API_KEY/DEEPSEEK_API_KEY).
_HUB_CLOUD_VARS = (*_ENGINE_EMBEDDING_VARS, "DEEPSEEK_API_KEY")
# OmniLLm's own settings and secrets (OMNILLM_LAN_TOKEN…) never reach a Context Kernel process.
_OMNILLM_PREFIX = "OMNILLM_"


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _KERNEL32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    _KERNEL32.CreateJobObjectW.restype = wintypes.HANDLE
    _KERNEL32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _KERNEL32.SetInformationJobObject.restype = wintypes.BOOL
    _KERNEL32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _KERNEL32.OpenProcess.restype = wintypes.HANDLE
    _KERNEL32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _KERNEL32.AssignProcessToJobObject.restype = wintypes.BOOL
    _KERNEL32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _KERNEL32.TerminateJobObject.restype = wintypes.BOOL
    _KERNEL32.CloseHandle.argtypes = [wintypes.HANDLE]
    _KERNEL32.CloseHandle.restype = wintypes.BOOL

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            (name, ctypes.c_ulonglong)
            for name in (
                "ReadOperationCount",
                "WriteOperationCount",
                "OtherOperationCount",
                "ReadTransferCount",
                "WriteTransferCount",
                "OtherTransferCount",
            )
        ]

    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _JOB_EXTENDED_LIMITS = 9
    _KILL_ON_JOB_CLOSE = 0x2000
    _PROCESS_SET_QUOTA_AND_TERMINATE = 0x0100 | 0x0001


def _popen_group_kwargs() -> dict[str, Any]:
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _contain_process(proc: subprocess.Popen[Any]) -> None:
    if sys.platform != "win32":
        proc._ck_group = True  # type: ignore[attr-defined]
        return
    job = _KERNEL32.CreateJobObjectW(None, None)
    if not job:
        return
    limits = _ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = _KILL_ON_JOB_CLOSE
    handle = _KERNEL32.OpenProcess(_PROCESS_SET_QUOTA_AND_TERMINATE, False, proc.pid)
    ok = (
        bool(handle)
        and bool(_KERNEL32.SetInformationJobObject(job, _JOB_EXTENDED_LIMITS, ctypes.byref(limits), ctypes.sizeof(limits)))
        and bool(_KERNEL32.AssignProcessToJobObject(job, handle))
    )
    if handle:
        _KERNEL32.CloseHandle(handle)
    if not ok:
        _KERNEL32.CloseHandle(job)
        return
    proc._ck_job = job  # type: ignore[attr-defined]


def _kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    job = proc.__dict__.pop("_ck_job", None)
    contained_group = proc.__dict__.pop("_ck_group", False)
    if job is not None:
        _KERNEL32.TerminateJobObject(job, 1)
        _KERNEL32.CloseHandle(job)
    elif proc.poll() is not None and not contained_group:
        return
    elif sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            if proc.poll() is None:
                proc.terminate()
    try:
        proc.wait(timeout=6)
    except subprocess.TimeoutExpired:
        if sys.platform != "win32":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        proc.kill()


class ContextKernelConfig(BaseModel):
    """Non-secret configuration persisted in ``<data_dir>/context_kernel.json``."""

    enabled: bool = False
    repo_path: str = ""
    hub_db_path: str = ""
    host: str = "127.0.0.1"
    hub_port: int = Field(default=8765, ge=1024, le=65535)
    normal_port: int = Field(default=8766, ge=1024, le=65535)
    confidential_port: int = Field(default=8767, ge=1024, le=65535)
    sync_gateway: bool = True
    confidential_clients: str = DEFAULT_CONFIDENTIAL_CLIENTS
    sync_interval: float = Field(default=600.0, ge=0.0)

    @field_validator("host")
    @classmethod
    def _validate_host(cls, v: str) -> str:
        clean = (v or "127.0.0.1").strip()
        if not is_loopback_host(clean):
            raise ValueError("Context Kernel gestionado solo puede escuchar en loopback (127.0.0.1, localhost o ::1).")
        return clean

    @model_validator(mode="after")
    def _validate_distinct_ports(self) -> "ContextKernelConfig":
        ports = [self.hub_port, self.normal_port, self.confidential_port]
        if len(set(ports)) != 3:
            raise ValueError("Los puertos del Hub, Motor Normal y Motor Confidencial deben ser distintos entre sí.")
        return self


@dataclass
class DetectedCkInstallation:
    installed: bool
    repo_root: Optional[Path]
    hub_cmd: list[str]
    engine_cmd: list[str]
    extra_bin_dirs: list[Path]
    source: str
    detail: str = ""


def _venv_exe(venv_dir: Path, binary: str) -> Optional[Path]:
    if sys.platform == "win32":
        candidates = [venv_dir / "Scripts" / f"{binary}.exe", venv_dir / "Scripts" / f"{binary}.cmd"]
    else:
        candidates = [venv_dir / "bin" / binary]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _venv_bin_dir(venv_dir: Path) -> Optional[Path]:
    sub = venv_dir / ("Scripts" if sys.platform == "win32" else "bin")
    return sub if sub.is_dir() else None


def detect_ck_installation(repo_override: str = "") -> DetectedCkInstallation:
    """Locate ``ck-hub`` and ``context-kernel`` executables without requiring manual PATH edits."""
    candidates: list[tuple[Path, str]] = []
    if repo_override.strip():
        candidates.append((Path(repo_override.strip()).expanduser(), "override"))
    env_root = os.environ.get("OMNILLM_CK_ROOT", "").strip()
    if env_root:
        candidates.append((Path(env_root).expanduser(), "env"))
    candidates.append((bundle_root() / "context_kernel_bundled", "bundled"))
    candidates.append((ROOT_DIR.parent / "context-kernel", "sibling"))

    repo_root: Optional[Path] = None
    repo_source = ""
    for path, src in candidates:
        if (path / "hub" / "pyproject.toml").is_file() and (path / "engine" / "pyproject.toml").is_file():
            repo_root = path.resolve()
            repo_source = src
            break

    extra_bins: list[Path] = []
    hub_cmd: list[str] = []
    engine_cmd: list[str] = []

    if repo_root is not None:
        for pkg in ("ingest", "hub", "engine"):
            bdir = _venv_bin_dir(repo_root / pkg / ".venv")
            if bdir is not None:
                extra_bins.append(bdir)
        hub_exe = _venv_exe(repo_root / "hub" / ".venv", "ck-hub")
        eng_exe = _venv_exe(repo_root / "engine" / ".venv", "context-kernel")
        uv_exe = shutil.which("uv")
        if hub_exe is not None:
            hub_cmd = [str(hub_exe)]
        elif uv_exe:
            hub_cmd = [uv_exe, "run", "--offline", "--project", str(repo_root / "hub"), "ck-hub"]
        if eng_exe is not None:
            engine_cmd = [str(eng_exe)]
        elif uv_exe:
            engine_cmd = [uv_exe, "run", "--offline", "--project", str(repo_root / "engine"), "context-kernel"]

    if not hub_cmd:
        which_hub = shutil.which("ck-hub")
        if which_hub:
            hub_cmd = [which_hub]
            repo_source = repo_source or "path"
    if not engine_cmd:
        which_eng = shutil.which("context-kernel")
        if which_eng:
            engine_cmd = [which_eng]
            repo_source = repo_source or "path"

    installed = bool(hub_cmd and engine_cmd)
    if installed:
        detail = f"Detectado ({repo_source})" + (f" en {repo_root}" if repo_root else " en PATH")
    elif repo_override.strip() and repo_root is None:
        detail = f"La ruta indicada no contiene hub/pyproject.toml y engine/pyproject.toml: {repo_override}"
    else:
        detail = "No se encontró Context Kernel (instala ck-hub/context-kernel, clona ../context-kernel o configura repo_path)."
    return DetectedCkInstallation(
        installed=installed,
        repo_root=repo_root,
        hub_cmd=hub_cmd,
        engine_cmd=engine_cmd,
        extra_bin_dirs=extra_bins,
        source=repo_source or "missing",
        detail=detail,
    )


@dataclass
class ManagedProcessRuntime:
    service_id: ServiceId
    proc: Optional[subprocess.Popen[Any]] = None
    url: str = ""
    started_at: Optional[float] = None
    error: str = ""
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=_MAX_LOG_LINES))


class ContextKernelManager:
    """Supervises ``ck-hub`` plus the normal and confidential MCP engines from OmniLLm."""

    def __init__(
        self,
        data_dir: Path,
        gateway_store: GatewayStore,
        *,
        local_llm_url_provider: Optional[Callable[[], Optional[str]]] = None,
        spawner: Optional[Callable[..., subprocess.Popen[Any]]] = None,
        probe_fn: Optional[Callable[[ServiceId, str, str], AwaitableBool]] = None,
        startup_timeout_s: float = 15.0,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.config_path = self.data_dir / "context_kernel.json"
        self.default_ck_dir = self.data_dir / "context_kernel"
        self._gateway_store = gateway_store
        self._local_llm_url_provider = local_llm_url_provider
        self._spawner = spawner or subprocess.Popen
        self._probe_fn = probe_fn
        self._startup_timeout_s = startup_timeout_s
        self._lock = threading.RLock()
        self._op_lock = asyncio.Lock()
        self._config = self._load_config()
        self._services: dict[ServiceId, ManagedProcessRuntime] = {
            sid: ManagedProcessRuntime(service_id=sid) for sid in SERVICE_IDS
        }

    # ── configuration ────────────────────────────────────────────────────
    def _load_config(self) -> ContextKernelConfig:
        if not self.config_path.exists():
            return ContextKernelConfig()
        try:
            cfg = ContextKernelConfig.model_validate(json.loads(self.config_path.read_text(encoding="utf-8")))
        except Exception:
            return ContextKernelConfig()
        if cfg.confidential_clients.replace(" ", "") == _LEGACY_DEFAULT_CONFIDENTIAL_CLIENTS:
            cfg.confidential_clients = DEFAULT_CONFIDENTIAL_CLIENTS
        return cfg

    def _save_config(self) -> None:
        ensure_private_dir(self.data_dir)
        write_private_text(self.config_path, self._config.model_dump_json(indent=2) + "\n")

    def get_config(self) -> ContextKernelConfig:
        with self._lock:
            return self._config.model_copy()

    @property
    def managed_externally(self) -> bool:
        """The engines and hub come from the environment (``OMNILLM_CK_*``, e.g. the platform): OmniLLm must not
        start its own nor rewrite the gateway's engine settings."""
        return self._gateway_store.context_managed_externally

    def _refuse_if_external(self) -> None:
        if self.managed_externally:
            raise RuntimeError(MANAGED_MESSAGE)

    def set_config(self, cfg: ContextKernelConfig) -> ContextKernelConfig:
        with self._lock:
            self._config = cfg.model_copy()
            self._save_config()
            if cfg.sync_gateway and not self.managed_externally:
                self._sync_gateway_urls_only(cfg)
            return self.get_config()

    def resolved_hub_db_path(self, cfg: Optional[ContextKernelConfig] = None) -> Path:
        c = cfg or self.get_config()
        if c.hub_db_path.strip():
            return Path(c.hub_db_path.strip()).expanduser().resolve()
        return (self.default_ck_dir / "hub.db").resolve()

    def hub_base_url(self, cfg: Optional[ContextKernelConfig] = None) -> str:
        ext = self._gateway_store.external_context
        if ext is not None and ext.hub_url:
            return ext.hub_url
        c = cfg or self.get_config()
        host = f"[{c.host}]" if ":" in c.host and not c.host.startswith("[") else c.host
        return f"http://{host}:{c.hub_port}"

    def hub_token(self) -> str:
        """The bearer token of the hub given through the environment (``OMNILLM_CK_HUB_TOKEN``); none for its own."""
        ext = self._gateway_store.external_context
        return ext.hub_token if ext is not None and ext.hub_url else ""

    def engine_mcp_url(self, kind: Literal["normal", "confidencial"], cfg: Optional[ContextKernelConfig] = None) -> str:
        c = cfg or self.get_config()
        host = f"[{c.host}]" if ":" in c.host and not c.host.startswith("[") else c.host
        port = c.normal_port if kind == "normal" else c.confidential_port
        return f"http://{host}:{port}/mcp"

    # ── tokens & gateway sync ────────────────────────────────────────────
    def ensure_tokens(self) -> tuple[str, str]:
        """Ensure both normal and confidential tokens exist in the keyring and return them."""
        self._refuse_if_external()
        normal_tok = self._gateway_store.context_token("normal")
        conf_tok = self._gateway_store.context_token("confidencial")
        updates: dict[str, Optional[str]] = {}
        if not normal_tok:
            normal_tok = TOKEN_PREFIX + secrets.token_urlsafe(32)
            updates["normal"] = normal_tok
        if not conf_tok:
            conf_tok = TOKEN_PREFIX + secrets.token_urlsafe(32)
            updates["confidencial"] = conf_tok
        cfg = self.get_config()
        if updates or cfg.sync_gateway:
            current_settings = self._gateway_store.get_context_settings()
            settings = (
                ContextSettings(
                    normal_url=self.engine_mcp_url("normal", cfg),
                    confidential_url=self.engine_mcp_url("confidencial", cfg),
                )
                if cfg.sync_gateway
                else current_settings
            )
            self._gateway_store.set_context_settings(settings, updates)
        return normal_tok, conf_tok

    def _sync_gateway_urls_only(self, cfg: ContextKernelConfig) -> None:
        settings = ContextSettings(
            normal_url=self.engine_mcp_url("normal", cfg),
            confidential_url=self.engine_mcp_url("confidencial", cfg),
        )
        self._gateway_store.set_context_settings(settings, {})

    async def rotate_tokens(self) -> dict[str, Any]:
        """Generate fresh tokens for both MCP engines, store in keyring, and restart engines if running."""
        self._refuse_if_external()
        async with self._op_lock:
            cfg = self.get_config()
            new_normal = TOKEN_PREFIX + secrets.token_urlsafe(32)
            new_conf = TOKEN_PREFIX + secrets.token_urlsafe(32)
            current_settings = self._gateway_store.get_context_settings()
            settings = (
                ContextSettings(
                    normal_url=self.engine_mcp_url("normal", cfg),
                    confidential_url=self.engine_mcp_url("confidencial", cfg),
                )
                if cfg.sync_gateway
                else current_settings
            )
            self._gateway_store.set_context_settings(settings, {"normal": new_normal, "confidencial": new_conf})
            was_running = self.any_running()
        if was_running:
            await self.stop()
            await self.start()
        return self.status()

    # ── environment builders ─────────────────────────────────────────────
    @staticmethod
    def _base_child_env(extra_bin_dirs: list[Path], keep_cloud: tuple[str, ...] = ()) -> dict[str, str]:
        drop = set(_SCRUBBED_CK_VARS) | (set(_CLOUD_SECRET_VARS) - set(keep_cloud))
        env = {k: v for k, v in os.environ.items() if k not in drop and not k.upper().startswith(_OMNILLM_PREFIX)}
        env["OTEL_SDK_DISABLED"] = "true"
        env["PYTHONUNBUFFERED"] = "1"
        if extra_bin_dirs:
            prefix = os.pathsep.join(str(p) for p in extra_bin_dirs)
            existing = env.get("PATH", "")
            env["PATH"] = f"{prefix}{os.pathsep}{existing}" if existing else prefix
        return env

    def _points_at_router(self, url: str) -> bool:
        """True if ``url`` is OmniLLm's own router (which may forward to a public backend)."""
        try:
            parts = urlparse(url.strip())
            port = parts.port
        except ValueError:
            return False
        host = (parts.hostname or "").lower()
        router = self._gateway_store.get_config()
        if port is None or port != router.port:
            return False
        return host == router.host.lower() or _is_loopback_literal(host)

    def _build_hub_env(self, inst: DetectedCkInstallation) -> dict[str, str]:
        env = self._base_child_env(inst.extra_bin_dirs, keep_cloud=_HUB_CLOUD_VARS)
        # Never set CK_CONFIDENTIAL on ck-hub: each project child decides its own confidential mode.
        local_url = self._local_llm_url_provider() if self._local_llm_url_provider is not None else None
        if local_url:
            # The engine OmniLLm runs wins over an inherited value (which may be the router itself).
            env["CK_LLM_BASE_URL"] = local_url
        elif self._points_at_router(env.get("CK_LLM_BASE_URL", "")):
            # The router is on loopback but may route to a public backend: no ingest LLM rather than that.
            env.pop("CK_LLM_BASE_URL", None)
            env.pop("CK_LLM_API_KEY", None)
        return env

    def _build_engine_env(
        self,
        inst: DetectedCkInstallation,
        *,
        hub_db: Path,
        token: str,
        confidential: bool,
        confidential_clients: str,
    ) -> dict[str, str]:
        env = self._base_child_env(inst.extra_bin_dirs, keep_cloud=() if confidential else _ENGINE_EMBEDDING_VARS)
        env["CK_HUB_DB_PATH"] = str(hub_db)
        env["CK_HTTP_TOKEN"] = token
        if confidential:
            env["CK_CONFIDENTIAL"] = "1"
            clients = ",".join(
                dict.fromkeys(
                    c.strip()
                    for c in (confidential_clients or DEFAULT_CONFIDENTIAL_CLIENTS).split(",")
                    if c.strip()
                )
            )
            env["CK_CONFIDENTIAL_CLIENTS"] = clients or "omnillm-router"
        return env

    # ── process spawning & probing ───────────────────────────────────────
    def _attach_log_reader(self, rt: ManagedProcessRuntime, proc: subprocess.Popen[Any], secrets_to_redact: list[str]) -> None:
        stream = proc.stdout
        if stream is None:
            return

        def _reader() -> None:
            try:
                for raw in iter(stream.readline, ""):
                    if not raw:
                        break
                    line = redact_secrets_in_text(raw.rstrip("\r\n"), secrets_to_redact)
                    with self._lock:
                        rt.logs.append(line)
            except Exception:
                pass
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

        t = threading.Thread(target=_reader, name=f"ck-log-{rt.service_id}", daemon=True)
        t.start()

    async def _default_probe(self, service_id: ServiceId, url: str, token: str) -> bool:
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(1.5), follow_redirects=False, trust_env=False) as http:
                if service_id == "hub":
                    resp = await http.get(f"{url}/api")
                    return resp.status_code == 200
                headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
                if token:
                    headers["Authorization"] = f"Bearer {token}"
                payload = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {},
                        "clientInfo": {"name": "omnillm-router", "version": "1"},
                    },
                }
                resp = await http.post(url, json=payload, headers=headers)
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def _wait_until_ready(self, rt: ManagedProcessRuntime, token: str = "") -> bool:
        probe = self._probe_fn or self._default_probe
        deadline = time.monotonic() + self._startup_timeout_s
        while time.monotonic() < deadline:
            proc = rt.proc
            if proc is None:
                return False
            rc = proc.poll()
            if rc is not None:
                tail = " | ".join(list(rt.logs)[-4:])
                rt.error = f"El proceso terminó prematuramente (código {rc})" + (f": {tail}" if tail else ".")
                return False
            if await probe(rt.service_id, rt.url, token):
                rt.error = ""
                return True
            await asyncio.sleep(0.15)
        tail = " | ".join(list(rt.logs)[-3:])
        rt.error = f"Tiempo de espera agotado al iniciar {rt.service_id}" + (f": {tail}" if tail else ".")
        return False

    def _spawn_one(
        self,
        service_id: ServiceId,
        cmd: list[str],
        env: dict[str, str],
        cwd: Path,
        url: str,
        secrets_to_redact: list[str],
    ) -> ManagedProcessRuntime:
        rt = self._services[service_id]
        rt.logs.clear()
        rt.error = ""
        rt.url = url
        proc = self._spawner(
            cmd,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            **_popen_group_kwargs(),
        )
        _contain_process(proc)
        rt.proc = proc
        rt.started_at = time.time()
        self._attach_log_reader(rt, proc, secrets_to_redact)
        return rt

    # ── start / stop / status ────────────────────────────────────────────
    def _is_proc_running(self, sid: ServiceId) -> bool:
        proc = self._services[sid].proc
        return proc is not None and proc.poll() is None

    def any_running(self) -> bool:
        with self._lock:
            return any(self._is_proc_running(sid) for sid in SERVICE_IDS)

    def hub_running(self) -> bool:
        with self._lock:
            return self._is_proc_running("hub")

    async def start(self) -> dict[str, Any]:
        self._refuse_if_external()
        async with self._op_lock:
            await self._stop_unlocked()
            cfg = self.get_config()
            inst = detect_ck_installation(cfg.repo_path)
            if not inst.installed:
                for sid in SERVICE_IDS:
                    self._services[sid].error = inst.detail
                raise RuntimeError(inst.detail)

            hub_db = self.resolved_hub_db_path(cfg)
            ensure_private_dir(hub_db.parent)
            cwd = inst.repo_root or hub_db.parent
            normal_tok, conf_tok = self.ensure_tokens()
            redact_list = [t for t in (normal_tok, conf_tok) if t]

            # 1. Start ck-hub serve first so hub.db is created and ready before multi-project engines check it.
            hub_url = self.hub_base_url(cfg)
            hub_argv = [
                *inst.hub_cmd,
                "--db",
                str(hub_db),
                "serve",
                "--host",
                cfg.host,
                "--port",
                str(cfg.hub_port),
                "--sync-interval",
                str(cfg.sync_interval),
            ]
            hub_rt = self._spawn_one("hub", hub_argv, self._build_hub_env(inst), cwd, hub_url, redact_list)
            if not await self._wait_until_ready(hub_rt):
                err = hub_rt.error or "No se pudo iniciar ck-hub."
                await self._stop_unlocked(keep_errors=True)
                raise RuntimeError(err)

            # 2. Start both MCP engines in parallel (normal + confidential NDA).
            normal_url = self.engine_mcp_url("normal", cfg)
            normal_argv = [
                *inst.engine_cmd,
                "--project",
                "multi",
                "--transport",
                "streamable-http",
                "--read-only",
                "--host",
                cfg.host,
                "--port",
                str(cfg.normal_port),
            ]
            normal_env = self._build_engine_env(
                inst,
                hub_db=hub_db,
                token=normal_tok,
                confidential=False,
                confidential_clients=cfg.confidential_clients,
            )

            conf_url = self.engine_mcp_url("confidencial", cfg)
            conf_argv = [
                *inst.engine_cmd,
                "--project",
                "multi",
                "--confidential",
                "--transport",
                "streamable-http",
                "--read-only",
                "--host",
                cfg.host,
                "--port",
                str(cfg.confidential_port),
            ]
            conf_env = self._build_engine_env(
                inst,
                hub_db=hub_db,
                token=conf_tok,
                confidential=True,
                confidential_clients=cfg.confidential_clients,
            )

            normal_rt = self._spawn_one("normal_engine", normal_argv, normal_env, cwd, normal_url, redact_list)
            conf_rt = self._spawn_one("confidential_engine", conf_argv, conf_env, cwd, conf_url, redact_list)

            ok_normal, ok_conf = await asyncio.gather(
                self._wait_until_ready(normal_rt, normal_tok),
                self._wait_until_ready(conf_rt, conf_tok),
            )
            if not (ok_normal and ok_conf):
                errors = [rt.error for rt in (normal_rt, conf_rt) if rt.error]
                await self._stop_unlocked(keep_errors=True)
                raise RuntimeError(" · ".join(errors) or "No se pudieron iniciar los motores MCP de Context Kernel.")

            return self.status()

    async def _stop_unlocked(self, *, keep_errors: bool = False) -> None:
        procs: list[subprocess.Popen[Any]] = []
        with self._lock:
            for sid in ("confidential_engine", "normal_engine", "hub"):
                rt = self._services[sid]
                if rt.proc is not None:
                    procs.append(rt.proc)
                rt.proc = None
                rt.started_at = None
                if not keep_errors:
                    rt.error = ""
        if procs:
            await asyncio.to_thread(self._terminate_all, procs)

    @staticmethod
    def _terminate_all(procs: list[subprocess.Popen[Any]]) -> None:
        for proc in procs:
            try:
                _kill_process_tree(proc)
            except Exception:
                pass

    async def stop(self) -> dict[str, Any]:
        async with self._op_lock:
            await self._stop_unlocked()
            return self.status()

    def get_logs(self) -> dict[str, list[str]]:
        with self._lock:
            return {sid: list(self._services[sid].logs) for sid in SERVICE_IDS}

    def status(self) -> dict[str, Any]:
        with self._lock:
            cfg = self._config.model_copy()
            inst = detect_ck_installation(cfg.repo_path)
            hub_db = self.resolved_hub_db_path(cfg)
            urls = {
                "hub": self.hub_base_url(cfg),
                "normal_engine": self.engine_mcp_url("normal", cfg),
                "confidential_engine": self.engine_mcp_url("confidencial", cfg),
            }
            services: dict[str, dict[str, Any]] = {}
            all_running = True
            for sid in SERVICE_IDS:
                rt = self._services[sid]
                proc = rt.proc
                running = proc is not None and proc.poll() is None
                if not running and proc is not None and not rt.error:
                    rt.error = f"Proceso finalizado (código {proc.returncode})."
                all_running = all_running and running
                services[sid] = {
                    "running": running,
                    "pid": proc.pid if running and proc is not None else None,
                    "url": urls[sid],
                    "started_at": rt.started_at if running else None,
                    "error": rt.error,
                }
            gw_ctx = self._gateway_store.get_context_settings()
            return {
                "config": cfg.model_dump(),
                "installation": {
                    "installed": inst.installed,
                    "source": inst.source,
                    "repo_root": str(inst.repo_root) if inst.repo_root else "",
                    "detail": inst.detail,
                },
                "hub_db_path": str(hub_db),
                "managed_externally": self.managed_externally,
                "running": all_running,
                "any_running": any(s["running"] for s in services.values()),
                "services": services,
                "gateway_sync": {
                    "synced": (
                        gw_ctx.normal_url == urls["normal_engine"]
                        and gw_ctx.confidential_url == urls["confidential_engine"]
                    ),
                    "normal_url": gw_ctx.normal_url,
                    "confidential_url": gw_ctx.confidential_url,
                    "normal_token": mask_secret(self._gateway_store.context_token("normal")),
                    "confidential_token": mask_secret(self._gateway_store.context_token("confidencial")),
                },
            }


def _is_loopback_literal(host: str) -> bool:
    """``localhost`` or a loopback IP literal; no DNS (``127.evil.example`` is not loopback)."""
    clean = host.strip().lower().rstrip(".").strip("[]")
    if clean == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(clean)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback


# Type alias used in __init__ annotation without importing Coroutine boilerplate.
AwaitableBool = Any
