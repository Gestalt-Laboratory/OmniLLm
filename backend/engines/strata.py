"""Strata inference engine adapter."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

from backend.engines.base import (
    BaseEngineAdapter,
    LaunchSpec,
    format_cmd_preview,
    parse_basalt_metrics_json,
    run_version_probe,
    split_extra_args,
)
from backend.models import AppSettings, EngineCapability, EngineStatus, LaunchConfig


def _is_hy4_flash(config: LaunchConfig) -> bool:
    """Strata only accepts the expert placement flags for Hy4-Flash models."""
    target = f"{config.model_path} {config.model_name}".lower()
    return "hy4" in target


def _access_args(host: str) -> list[str]:
    """Map the bind host to Strata's access options.

    `--listen` only takes one address of a network card ("127.0.0.1 is no longer an address of this
    computer"), so loopback is `--access local` and all interfaces `--access lan`.
    """
    h = (host or "").strip().lower()
    if h in ("", "127.0.0.1", "localhost", "::1"):
        return ["--access", "local"]
    if h in ("0.0.0.0", "::"):
        return ["--access", "lan"]
    return ["--access", "address", "--listen", host.strip()]


def _clean_version(version: str) -> str:
    """`strata 0.2.28 (build 0.1.75.0; python 3.12 at /long/path...)` -> `strata 0.2.28 (build 0.1.75.0)`."""
    return re.sub(r";[^)]*\)?$", ")", version) if ";" in version else version


class StrataAdapter(BaseEngineAdapter):
    # `strata launch --no-tui` serves in the background, prints the address and returns.
    detaches_server = True
    capability = EngineCapability(
        id="strata",
        name="Strata",
        tagline="Motor local con soporte GGUF / .strata, auto-tuning y MoE",
        accent="#a78bfa",
        default_port=8080,
        supported_formats=["gguf", "strata"],
        kv_options=["auto", "fp16", "int8", "q8_0", "k8v4", "q4_0", "nvfp4"],
        supports_budgets=True,
        supports_resident_experts=True,
        supports_parallel=True,
        supports_vision=True,
        supports_speculative=True,
        supports_reasoning_effort=True,
        max_context_limit=1048576,
    )

    def detect(self, settings: AppSettings) -> EngineStatus:
        raw_path = settings.engine_paths.get("strata", "").strip()
        p = Path(raw_path) if raw_path else None
        installed = bool(p and p.exists() and p.is_file())
        version = ""
        notes = ""
        if installed and p is not None:
            if sys.platform == "win32" and p.suffix.lower() in (".cmd", ".bat"):
                version = run_version_probe(["cmd", "/c", str(p), "--version"])
            else:
                version = run_version_probe([str(p), "--version"])
            version = _clean_version(version)
        else:
            if sys.platform == "win32":
                notes = "Configura la ruta a strata.cmd o strata.exe en Ajustes"
            else:
                notes = "Instala Strata Terminal o configura la ruta a `strata` en Ajustes"

        return EngineStatus(
            id="strata",
            name="Strata",
            installed=installed,
            binary_path=str(p) if p else "",
            version=version,
            supported_formats=self.capability.supported_formats,
            default_port=self.capability.default_port,
            notes=notes,
            capability=self.capability,
        )

    def build_launch_spec(
        self,
        config: LaunchConfig,
        settings: AppSettings,
        runtime_dir: Path,
    ) -> LaunchSpec:
        default_bin = "strata.cmd" if sys.platform == "win32" else "strata"
        exe = settings.engine_paths.get("strata", "").strip() or default_bin
        exe_path = Path(exe)
        if sys.platform == "win32" and exe_path.suffix.lower() in (".cmd", ".bat"):
            argv = ["cmd", "/c", str(exe_path), "launch"]
        else:
            argv = [str(exe_path), "launch"]

        model_target = config.model_path
        if model_target:
            argv.extend(["--model-path", model_target])

        argv.extend([
            "--context",
            str(int(config.max_context)),
            "--parallel",
            str(max(1, int(config.parallel))),
            *_access_args(config.host),
            "--port",
            str(int(config.port)),
            "--yes",
            "--no-tui",
            "--restart",
        ])

        if config.kv_cache_type and config.kv_cache_type != "auto":
            argv.extend(["--kv", config.kv_cache_type])
        if config.vision in ("off", "on", "gpu", "cpu"):
            argv.extend(["--vision", config.vision])
        elif config.vision == "dynamic":
            argv.extend(["--vision", "gpu"])

        # Strata rejects these flags for every model but Hy4-Flash ("currently hy4-flash launch options").
        if _is_hy4_flash(config):
            argv.append("--resident-experts" if config.resident_experts else "--no-resident-experts")

        if config.gpu:
            argv.extend(["--gpu", config.gpu])
        if config.vram_budget_gib is not None and config.vram_budget_gib > 0:
            argv.extend(["--vram-budget-gib", str(config.vram_budget_gib)])
        if config.ram_budget_gib is not None and config.ram_budget_gib > 0:
            argv.extend(["--ram-budget-gib", str(config.ram_budget_gib)])
        if config.drafter in ("auto", "mtp", "dflash2", "dfly", "off"):
            argv.extend(["--drafting", config.drafter])
        if config.spec_tokens and config.spec_tokens > 0:
            argv.extend(["--draft-tokens", str(int(config.spec_tokens))])
        if config.reasoning_effort in ("off", "low", "high", "xhigh"):
            argv.extend(["--effort", config.reasoning_effort])

        if config.api_key:
            argv.extend(["--api-key", config.api_key])
        else:
            argv.append("--no-api-key")

        argv.extend(split_extra_args(config.extra_args))

        host_url = "127.0.0.1" if config.host in ("0.0.0.0", "::", "") else config.host
        base_url = f"http://{host_url}:{config.port}"
        return LaunchSpec(
            argv=argv,
            cwd=str(runtime_dir),
            preview_cmd=format_cmd_preview(argv),
            health_url=f"{base_url}/health",
            api_base_url=base_url,
        )

    async def fetch_metrics(self, client: httpx.AsyncClient, base_url: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        try:
            hr = await client.get(f"{base_url}/health", timeout=1.5)
            if hr.status_code == 200:
                hdata = hr.json()
                out["loaded"] = bool(hdata.get("loaded", hdata.get("status") == "ok"))
                out["loading"] = bool(hdata.get("loading", False))
        except Exception:
            pass
        try:
            mr = await client.get(f"{base_url}/metrics", headers={"Accept": "application/json"}, timeout=1.5)
            if mr.status_code == 200:
                m = mr.json()
                if isinstance(m, dict):
                    out.update(parse_basalt_metrics_json(m))
        except Exception:
            pass
        return out

    def stop_extra(self, config: LaunchConfig | None, settings: AppSettings) -> None:
        exe = settings.engine_paths.get("strata", "").strip()
        if not exe:
            return
        p = Path(exe)
        if not p.exists():
            return
        cmd = (
            ["cmd", "/c", str(p), "launch", "--stop"]
            if (sys.platform == "win32" and p.suffix.lower() in (".cmd", ".bat"))
            else [str(p), "launch", "--stop"]
        )
        try:
            subprocess.run(
                cmd,
                capture_output=True,
                timeout=8,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            pass
