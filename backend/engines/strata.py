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

_CMD_UNSAFE_RE = re.compile(r'[&|<>^%!"\r\n]')


def _resolve_strata_prefix(exe_path: Path) -> tuple[list[str], bool]:
    """Return `(argv_prefix, uses_cmd_shell)` avoiding `cmd /c` whenever possible."""
    if sys.platform != "win32" or exe_path.suffix.lower() not in (".cmd", ".bat"):
        return [str(exe_path)], False

    exe_sibling = exe_path.with_suffix(".exe")
    if exe_sibling.is_file():
        return [str(exe_sibling)], False

    if exe_path.parent.name.lower() == "bin":
        root = exe_path.parent.parent
        entry_py = root / "strata.py"
        if entry_py.is_file():
            for py_cand in (root / "python" / "python.exe", root / "python" / "bin" / "python.exe"):
                if py_cand.is_file():
                    return [str(py_cand), str(entry_py)], False

    return ["cmd", "/c", str(exe_path)], True


def _validate_cmd_safe_argv(argv: list[str]) -> None:
    """Reject Windows `cmd.exe` shell metacharacters in arguments passed via `cmd /c`."""
    check_args = argv[2:] if len(argv) >= 2 and argv[0].lower() == "cmd" and argv[1].lower() == "/c" else argv
    for arg in check_args:
        if _CMD_UNSAFE_RE.search(arg):
            raise ValueError(
                f"Argumento no permitido al ejecutar Strata mediante cmd.exe (contiene metacaracteres de shell): {arg!r}"
            )


class StrataAdapter(BaseEngineAdapter):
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
            prefix, uses_cmd = _resolve_strata_prefix(p)
            probe_argv = [*prefix, "--version"]
            if uses_cmd:
                try:
                    _validate_cmd_safe_argv(probe_argv)
                except ValueError as exc:
                    notes = str(exc)
                    probe_argv = []
            if probe_argv:
                version = run_version_probe(probe_argv)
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
        prefix, uses_cmd = _resolve_strata_prefix(exe_path)
        argv = [*prefix, "launch"]

        model_target = config.model_path
        if model_target:
            argv.extend(["--model-path", model_target])

        argv.extend([
            "--context",
            str(int(config.max_context)),
            "--parallel",
            str(max(1, int(config.parallel))),
            "--listen",
            config.host or "127.0.0.1",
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

        env: dict[str, str] = {}
        if config.api_key:
            env = dict(os.environ)
            env["STRATA_API_KEY"] = config.api_key
            argv.extend(["--api-key-env", "STRATA_API_KEY"])
        else:
            argv.append("--no-api-key")

        argv.extend(split_extra_args(config.extra_args))

        if uses_cmd:
            _validate_cmd_safe_argv(argv)

        host_url = "127.0.0.1" if config.host in ("0.0.0.0", "::", "") else config.host
        base_url = f"http://{host_url}:{config.port}"
        return LaunchSpec(
            argv=argv,
            cwd=str(runtime_dir),
            env=env,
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
        prefix, uses_cmd = _resolve_strata_prefix(p)
        cmd = [*prefix, "launch", "--stop"]
        if uses_cmd:
            try:
                _validate_cmd_safe_argv(cmd)
            except ValueError:
                return
        try:
            subprocess.run(
                cmd,
                capture_output=True,
                timeout=8,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            pass
