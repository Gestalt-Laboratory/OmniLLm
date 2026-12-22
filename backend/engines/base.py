"""Base engine adapter interface and shared helpers."""
from __future__ import annotations

import ipaddress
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
#: Flags OmniLLm sets itself (where the engine listens, who may call it, its key, its log) or that run foreign code.
#: Refused abbreviated too: argparse (Strata, vLLM) takes any unambiguous prefix of a long option (`--acc lan`).
_DENIED_EXTRA_ARG_FLAGS = (
    "--host", "--port", "--listen", "--access", "--api-key", "--api-key-env", "--no-api-key", "--new-key",
    "--show-key", "--log-file", "--trust-remote-code",
)
#: Shortest abbreviation checked, in characters after `--` (shorter ones are too common to refuse).
_MIN_ABBREVIATION = 3
#: Shorter abbreviations refused all the same: Strata's own `launch` parser has no other option starting so, and
#: takes them for `--access` (`--ac lan` opens the network), `--new-key` (`--ne`: a key OmniLLm does not know) and
#: `--show-key` (`--sh`: launches nothing and prints the key into the engine's log).
_SHORT_DENIED_EXTRA_ARG_FLAGS = frozenset({"--ac", "--ne", "--sh"})
#: What `--set key=value` (Strata) must not change either; `--s`/`--se` are checked as `--set` (argparse takes them).
_SET_FLAG = "--set"
_DENIED_SET_KEYS = ("host", "listen", "access", "api-key", "apikey")
#: The flags that move where an engine listens, and the `--set` keys that do (`extra_args_listen_beyond`).
_LISTEN_FLAGS = ("--host", "--listen", "--access")
_LISTEN_SET_KEYS = ("host", "listen", "access")
_LOOPBACK_HOSTS = frozenset({"", "127.0.0.1", "localhost", "::1"})
#: Where an engine listens in the Plataforma's service mode (`local_only`): this machine only.
LOCAL_ONLY_HOST = "127.0.0.1"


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


def launch_bind_host(config: LaunchConfig, local_only: bool = False) -> tuple[str, bool]:
    """Where an engine listens: what *config* asks (`resolve_bind_host`), or 127.0.0.1 only with `local_only`."""
    return (LOCAL_ONLY_HOST, False) if local_only else resolve_bind_host(config)


def metrics_auth(api_key: str) -> dict[str, str]:
    """The header an engine's `/metrics` wants when it was launched with a key (never sent to `/health`)."""
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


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


def _flag_name(token: str) -> str:
    """The flag in *token* as the checks compare it: without its `=value`, lowercase, `_` as `-`."""
    return token.split("=", 1)[0].strip().lower().replace("_", "-")


def _flag_value(tokens: list[str], i: int) -> str:
    """The value of the flag at *tokens[i]*: after its `=`, else the next token ("" when there is none)."""
    token = tokens[i]
    return token.split("=", 1)[1] if "=" in token else (tokens[i + 1] if i + 1 < len(tokens) else "")


def _setting(value: str) -> tuple[str, str]:
    """A `--set` value as `(key, value)`: the key lowercase with `_` as `-`, both without quotes."""
    key, _, val = value.strip().strip("'\"").partition("=")
    return key.strip().lower().replace("_", "-"), val.strip().strip("'\"")


def _denied_flag(flag: str) -> bool:
    """*flag* (lowercase, `_` as `-`, without its `=value`) is one OmniLLm sets, or an abbreviation of one."""
    if flag in _DISALLOWED_EXTRA_ARG_FLAGS or flag in _SHORT_DENIED_EXTRA_ARG_FLAGS or flag.startswith("--api-key"):
        return True
    return len(flag) - 2 >= _MIN_ABBREVIATION and any(d.startswith(flag) for d in _DENIED_EXTRA_ARG_FLAGS)


def _denied_setting(value: str) -> bool:
    """A `--set` value (`key=value`) that changes where the engine listens or its key."""
    key, _ = _setting(value)
    return any(word in key for word in _DENIED_SET_KEYS)


def validate_extra_args(tokens: list[str]) -> list[str]:
    """Reject managed server, security, or logging flags passed via `extra_args`, abbreviated too."""
    for i, token in enumerate(tokens):
        flag = _flag_name(token)
        denied = flag.startswith("--") and _denied_flag(flag)
        if not denied and len(flag) > 2 and _SET_FLAG.startswith(flag):
            denied = _denied_setting(_flag_value(tokens, i))
        if denied:
            raise ValueError(
                f"Opción no permitida en extra_args: '{token}'. Configura este parámetro desde OmniLLm."
            )
    return tokens


def _extra_tokens(extra: str) -> list[str]:
    """*extra* split into arguments as the engines get them, without crashing on unmatched quotes."""
    text = (extra or "").strip()
    if not text:
        return []
    try:
        return shlex.split(text, posix=False)
    except ValueError:
        return text.split()


def split_extra_args(extra: str) -> list[str]:
    """Parse extra CLI args safely without crashing on unmatched quotes."""
    return validate_extra_args(_extra_tokens(extra))


def _local_address(value: str) -> bool:
    """*value* (a `--host`/`--listen` value) is this machine only: `localhost` or a loopback IP."""
    clean = value.strip().strip("'\"[]").lower()
    if clean == "localhost":
        return True
    try:
        return ipaddress.ip_address(clean.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def _opens_beyond(name: str, value: str) -> bool:
    """A listen setting (*name* is `host`, `listen` or `access`, or contains it) whose *value* is not this machine."""
    return value.strip().strip("'\"").lower() != "local" if "access" in name else not _local_address(value)


def extra_args_listen_beyond(extra: str) -> bool:
    """Whether a launch's extra arguments may have moved its engine beyond this machine: `--host`, `--listen` or
    `--access` abbreviated to any length, or a `--set` of one of them, with a value other than this machine.

    Stricter than `validate_extra_args`, for an engine already running whose saved address can't vouch for it:
    one launched by an OmniLLm from before that filter refused `--access lan`, or with an abbreviation shorter than
    it checks. Not for a `local_only` launch: its last flags keep it on this machine whatever came before them."""
    tokens = _extra_tokens(extra)
    for i, token in enumerate(tokens):
        flag = _flag_name(token)
        if not flag.startswith("--") or len(flag) <= 2:
            continue
        listen_flag = next((f for f in _LISTEN_FLAGS if f.startswith(flag)), "")
        if listen_flag and _opens_beyond(listen_flag, _flag_value(tokens, i)):
            return True
        if _SET_FLAG.startswith(flag):
            key, value = _setting(_flag_value(tokens, i))
            if any(word in key for word in _LISTEN_SET_KEYS) and _opens_beyond(key, value):
                return True
    return False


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
        *,
        local_only: bool = False,
    ) -> LaunchSpec:
        """Validate/prepare config and return executable LaunchSpec.

        `local_only` (the Plataforma's service mode): the engine listens on 127.0.0.1 only, whatever *config* asks,
        and needs the key in `config.api_key` where it takes one (OmniLLm generates it: never without a key)."""

    async def fetch_metrics(self, client: httpx.AsyncClient, base_url: str, api_key: str = "") -> dict[str, Any]:
        """Query engine metrics/health endpoint and return normalized telemetry dict.

        `api_key` is the engine's key, sent only to its `/metrics` (`metrics_auth`)."""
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
