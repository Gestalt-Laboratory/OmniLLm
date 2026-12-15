"""Base engine adapter interface and shared helpers."""
from __future__ import annotations

import re
import shlex
import socket
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import psutil

from backend.models import AppSettings, EngineCapability, EngineStatus, LaunchConfig, LocalModel


@dataclass
class LaunchSpec:
    """Concrete process launch specification produced by an engine adapter."""

    argv: list[str]
    cwd: str
    env: dict[str, str] = field(default_factory=dict)
    preview_cmd: str = ""
    health_url: str = ""
    api_base_url: str = ""
    bind_host: str = "127.0.0.1"
    external_access: bool = False
    external_urls: list[str] = field(default_factory=list)
    generated_files: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    pre_commands: list[list[str]] = field(default_factory=list)


_SECRET_CLI_FLAGS = frozenset(
    {"--api-key", "--hf-token", "--token", "--password", "--secret", "--auth-token"}
)
_DISALLOWED_EXTRA_ARG_FLAGS = frozenset(
    {"--host", "--port", "--listen", "--log-file", "--trust-remote-code"}
)
_LOOPBACK_HOSTS = frozenset({"", "127.0.0.1", "localhost", "::1"})


def get_lan_ipv4_addresses() -> list[str]:
    """Return deduplicated non-loopback IPv4 addresses for this host, preferred route first."""
    found: list[str] = []
    sock: socket.socket | None = None
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("10.255.255.255", 1))
        primary = sock.getsockname()[0]
        if primary and not primary.startswith("127.") and not primary.startswith("169.254.") and primary != "0.0.0.0":
            found.append(primary)
    except Exception:
        pass
    finally:
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass

    try:
        for addrs in psutil.net_if_addrs().values():
            for addr in addrs:
                if addr.family != socket.AF_INET:
                    continue
                ip = (addr.address or "").strip()
                if (
                    ip
                    and not ip.startswith("127.")
                    and not ip.startswith("169.254.")
                    and ip != "0.0.0.0"
                    and ip not in found
                ):
                    found.append(ip)
    except Exception:
        pass

    return found


def resolve_bind_host(config: LaunchConfig) -> tuple[str, bool]:
    """Resolve effective bind address and whether the server accepts external connections."""
    raw = (config.host or "").strip()
    is_loopback = raw.lower() in _LOOPBACK_HOSTS
    if config.allow_external:
        return ("0.0.0.0" if is_loopback else raw), True
    if not is_loopback:
        return raw, True
    return "127.0.0.1", False


def build_external_urls(bind_host: str, port: int, external_access: bool) -> list[str]:
    """Build externally reachable HTTP base URLs for a bound host and port."""
    if not external_access:
        return []
    if bind_host in ("0.0.0.0", "::", ""):
        return [f"http://{ip}:{port}" for ip in get_lan_ipv4_addresses()]
    return [f"http://{bind_host}:{port}"]


def mask_argv_secrets(argv: list[str]) -> list[str]:
    """Return a copy of *argv* with CLI secret flag values masked."""
    masked: list[str] = []
    mask_next = False
    for arg in argv:
        if mask_next:
            masked.append("****")
            mask_next = False
            continue
        low = arg.lower()
        if low in _SECRET_CLI_FLAGS:
            masked.append(arg)
            mask_next = True
            continue
        if "=" in arg:
            flag, _, _ = arg.partition("=")
            if flag.lower() in _SECRET_CLI_FLAGS:
                masked.append(f"{flag}=****")
                continue
        masked.append(arg)
    return masked


def format_cmd_preview(argv: list[str]) -> str:
    """Format an argv list into a readable command line string, masking secrets."""
    out: list[str] = []
    mask_next = False
    for arg in argv:
        if mask_next:
            out.append("****")
            mask_next = False
            continue
        low = arg.lower()
        if low in _SECRET_CLI_FLAGS:
            out.append(arg)
            mask_next = True
            continue
        if "=" in arg:
            flag, _, _ = arg.partition("=")
            if flag.lower() in _SECRET_CLI_FLAGS:
                out.append(f"{flag}=****")
                continue
        if any(c in arg for c in (' ', '"', '\t', '&', '|', ';', '(', ')')) or arg == "":
            escaped = arg.replace('"', '\\"')
            out.append(f'"{escaped}"')
        else:
            out.append(arg)
    return " ".join(out)


def validate_extra_args(tokens: list[str]) -> list[str]:
    """Reject managed server, security, or logging flags passed via `extra_args`."""
    for token in tokens:
        flag = token.split("=", 1)[0].strip().lower().replace("_", "-")
        if flag in _DISALLOWED_EXTRA_ARG_FLAGS or flag.startswith("--api-key"):
            raise ValueError(
                f"Opción no permitida en extra_args: '{token}'. Configura este parámetro desde OmniLLm."
            )
    return tokens


def split_extra_args(extra: str) -> list[str]:
    """Parse extra CLI args safely without crashing on unmatched quotes."""
    text = (extra or "").strip()
    if not text:
        return []
    try:
        tokens = shlex.split(text, posix=False)
    except ValueError:
        tokens = text.split()
    return validate_extra_args(tokens)


def run_version_probe(argv: list[str], timeout: float = 3.0) -> str:
    """Run a quick version probe returning the first meaningful line when exit code is 0."""
    try:
        res = subprocess.run(
            argv,
            capture_output=True,
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode != 0:
            return ""
        raw = res.stdout or res.stderr or b""
        if b"\x00" in raw:
            out = raw.decode("utf-16-le", errors="replace").replace("\x00", "").strip()
        else:
            out = raw.decode("utf-8", errors="replace").strip()
        if not out:
            return ""
        for line in out.splitlines():
            clean = line.strip()
            if clean:
                return clean[:120]
    except Exception:
        return ""
    return ""


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Extract numeric Prometheus metrics (last value wins per metric name)."""
    result: dict[str, float] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)", s)
        if m:
            name, val = m.group(1), m.group(2)
            try:
                result[name] = result.get(name, 0.0) + float(val)
            except ValueError:
                pass
    return result


def parse_basalt_metrics_json(m: dict[str, Any]) -> dict[str, Any]:
    """Normalize Basalt / Strata JSON `/metrics` payload into telemetry counters."""
    out: dict[str, Any] = {}
    engine_info = m.get("engine") if isinstance(m.get("engine"), dict) else {}
    live = m.get("live") if isinstance(m.get("live"), dict) else {}
    totals = m.get("totals") if isinstance(m.get("totals"), dict) else {}
    requests = m.get("requests") if isinstance(m.get("requests"), list) else []
    last_req = m.get("last") if isinstance(m.get("last"), dict) else {}
    if not last_req and requests and isinstance(requests[0], dict):
        last_req = requests[0]

    live_tok_s = live.get("tok_s")
    if live_tok_s is None:
        live_tok_s = live.get("decode_tps")
    out["decode_tps"] = float(live_tok_s or 0.0)
    out["last_decode_tps"] = float(last_req.get("decode_tok_s") or last_req.get("decode_tps") or 0.0)
    out["last_request_id"] = str(last_req.get("id") or "")

    prefill = live.get("prefill_tok_s_mean")
    if prefill is None:
        prefill = live.get("prefill_tps")
    if prefill is None and last_req:
        pm_ms = float(last_req.get("prompt_ms") or 0.0)
        ptok = float(last_req.get("prompt_tokens") or 0.0)
        if pm_ms > 0 and ptok > 0:
            prefill = (ptok / pm_ms) * 1000.0
    out["prefill_tps"] = float(prefill or 0.0)

    ttft_s = last_req.get("ttft_s")
    if ttft_s is not None:
        out["last_ttft_ms"] = float(ttft_s) * 1000.0
    elif last_req.get("ttft_ms") is not None:
        out["last_ttft_ms"] = float(last_req.get("ttft_ms") or 0.0)

    tot_prompt = int(totals.get("prompt") or totals.get("prompt_tokens") or totals.get("in_tokens") or 0)
    tot_output = int(totals.get("written") or totals.get("completion_tokens") or totals.get("out_tokens") or 0)
    if live.get("state") in ("generating", "prompt", "prefill") or live.get("generated"):
        tot_output += int(live.get("generated") or 0)
    out["total_prompt_tokens"] = tot_prompt
    out["total_output_tokens"] = tot_output
    out["total_requests"] = int(totals.get("requests") or 0)

    slots_val = live.get("slots")
    if isinstance(slots_val, dict):
        out["active_slots"] = int(slots_val.get("active") or 0)
    else:
        slots_list = m.get("slots")
        if isinstance(slots_list, list) and slots_list:
            out["active_slots"] = sum(1 for s in slots_list if isinstance(s, dict) and s.get("busy"))
        else:
            out["active_slots"] = int(engine_info.get("running") or 0)

    return out


class BaseEngineAdapter(ABC):
    """Abstract adapter implemented by each inference engine."""

    capability: EngineCapability
    # True when the launch command starts the server in the background and exits with code 0
    # (`strata launch --no-tui`): the server is then followed by its health URL, not by the process.
    detaches_server: bool = False

    @abstractmethod
    def detect(self, settings: AppSettings) -> EngineStatus:
        """Detect installation status, binary path, and version."""

    @abstractmethod
    def build_launch_spec(
        self,
        config: LaunchConfig,
        settings: AppSettings,
        runtime_dir: Path,
    ) -> LaunchSpec:
        """Validate/prepare config and return executable LaunchSpec."""

    async def fetch_metrics(self, client: httpx.AsyncClient, base_url: str) -> dict[str, Any]:
        """Query engine metrics/health endpoint and return normalized telemetry dict."""
        return {}

    def probe_model(
        self,
        model: LocalModel,
        settings: AppSettings,
        runtime_dir: Path,
    ) -> tuple[bool, str]:
        """Verify whether *model* can actually load on this engine.

        Returns `(True, "")` when compatible, or `(False, reason)` otherwise.
        """
        if model.format not in self.capability.supported_formats:
            return False, f"Formato .{model.format} no soportado por {self.capability.name}"
        return True, ""

    def resolve_api_key(self, config: LaunchConfig, settings: AppSettings) -> str:
        """API key the engine will require when OmniLLm did not set one (e.g. a saved Strata preset)."""
        return ""

    def stop_extra(self, config: LaunchConfig | None, settings: AppSettings) -> None:
        """Optional secondary stop hook (e.g., `strata launch --stop`)."""
        return None
