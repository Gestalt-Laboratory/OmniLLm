"""Base engine adapter interface and shared helpers."""
from __future__ import annotations

import re
import shlex
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from backend.models import AppSettings, EngineCapability, EngineStatus, LaunchConfig


@dataclass
class LaunchSpec:
    """Concrete process launch specification produced by an engine adapter."""

    argv: list[str]
    cwd: str
    env: dict[str, str] = field(default_factory=dict)
    preview_cmd: str = ""
    health_url: str = ""
    api_base_url: str = ""
    generated_files: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    pre_commands: list[list[str]] = field(default_factory=list)


def format_cmd_preview(argv: list[str]) -> str:
    """Format an argv list into a readable command line string."""
    out: list[str] = []
    for arg in argv:
        if any(c in arg for c in (' ', '"', '\t', '&', '|', ';', '(', ')')) or arg == "":
            escaped = arg.replace('"', '\\"')
            out.append(f'"{escaped}"')
        else:
            out.append(arg)
    return " ".join(out)


def split_extra_args(extra: str) -> list[str]:
    """Parse extra CLI args safely without crashing on unmatched quotes."""
    text = (extra or "").strip()
    if not text:
        return []
    try:
        return shlex.split(text, posix=False)
    except ValueError:
        return text.split()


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


class BaseEngineAdapter(ABC):
    """Abstract adapter implemented by each inference engine."""

    capability: EngineCapability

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

    def stop_extra(self, config: LaunchConfig | None, settings: AppSettings) -> None:
        """Optional secondary stop hook (e.g., `strata launch --stop`)."""
        return None
