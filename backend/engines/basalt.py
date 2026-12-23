"""Basalt inference engine adapter."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Optional

import httpx

from backend.engines.base import (
    BaseEngineAdapter,
    LaunchSpec,
    _flag_name,
    build_external_urls,
    format_cmd_preview,
    launch_bind_host,
    metrics_auth,
    parse_basalt_metrics_json,
    run_version_probe,
    split_extra_args,
)
from backend.models import AppSettings, EngineCapability, EngineStatus, LaunchConfig, LocalModel
from backend.services.engine_env import clean_engine_env, run_engine
from backend.services.model_scanner import is_cloud_offloaded

_BASALT_SUBCMD_CACHE: dict[tuple[str, float, int], Optional[str]] = {}
_BASALT_CACHE_LOCK = threading.Lock()


def _detect_basalt_probe_subcommand(exe_path: Path) -> Optional[str]:
    try:
        resolved = exe_path.resolve()
        st = resolved.stat()
        key = (str(resolved), st.st_mtime, st.st_size)
    except OSError:
        return None

    with _BASALT_CACHE_LOCK:
        if key in _BASALT_SUBCMD_CACHE:
            return _BASALT_SUBCMD_CACHE[key]

    detected: Optional[str] = None
    try:
        res = run_engine(
            [str(exe_path), "--help"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=5,
        )
        raw = ((res.stdout or b"") + b"\n" + (res.stderr or b"")).decode("utf-8", errors="replace").lower()
        for subcmd in ("validate", "check", "inspect", "info"):
            if re.search(rf"(?:^|\s){subcmd}(?:\s|$)", raw, re.MULTILINE):
                detected = subcmd
                break
        if detected is None and "--plan" in raw:
            detected = "--plan"
    except Exception:
        detected = None

    with _BASALT_CACHE_LOCK:
        _BASALT_SUBCMD_CACHE[key] = detected
    return detected


class BasaltAdapter(BaseEngineAdapter):
    capability = EngineCapability(
        id="basalt",
        name="Basalt",
        tagline="Motor Blackwell NVFP4 / GGUF / MoE híbrido GPU+RAM",
        accent="#22d3ee",
        default_port=8080,
        supported_formats=["basalt"],
        kv_options=["auto", "fp16", "int8", "fp8", "nvfp4", "q4_0", "k8v4", "k8v5"],
        supports_vram_reserve=True,
        supports_resident_experts=True,
        supports_ple_io=True,
        supports_parallel=True,
        supports_vision=True,
        supports_speculative=True,
        supports_reasoning_effort=True,
        max_context_limit=1048576,
    )

    def detect(self, settings: AppSettings) -> EngineStatus:
        raw_path = settings.engine_paths.get("basalt", "").strip()
        p = Path(raw_path) if raw_path else None
        installed = bool(p and p.exists() and p.is_file())
        version = ""
        notes = ""
        if installed and p is not None:
            version = run_version_probe([str(p), "--version"])
            if not version:
                if sys.platform == "win32":
                    notes = "Ejecutable detectado (puede requerir aprobación en Control de aplicaciones)"
                elif sys.platform == "darwin":
                    notes = "Ejecutable detectado (verifica permisos chmod +x o Gatekeeper en macOS)"
                else:
                    notes = "Ejecutable detectado (verifica permisos de ejecución chmod +x)"
        else:
            if sys.platform == "win32":
                notes = "Configura la ruta a bin\\basalt.exe en Ajustes"
            else:
                notes = "Configura la ruta al binario `basalt` en Ajustes"

        return EngineStatus(
            id="basalt",
            name="Basalt",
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
        *,
        local_only: bool = False,
    ) -> LaunchSpec:
        default_bin = "basalt.exe" if sys.platform == "win32" else "basalt"
        exe = settings.engine_paths.get("basalt", "").strip() or default_bin
        exe_path = Path(exe)
        cwd = str(exe_path.parent.parent) if exe_path.parent.name.lower() == "bin" else str(exe_path.parent)
        if not Path(cwd).exists():
            cwd = str(runtime_dir)

        model_entry: dict[str, Any] = {
            "model": config.model_path,
            "gpu": config.gpu or "0",
            "max-context": int(config.max_context),
        }
        if config.kv_cache_type and config.kv_cache_type != "auto":
            model_entry["kv"] = config.kv_cache_type
        if config.vision and config.vision != "off":
            model_entry["vision"] = config.vision
        if config.parallel > 1:
            model_entry["max-running"] = int(config.parallel)
        if config.reasoning_effort and config.reasoning_effort != "auto":
            model_entry["reasoning-effort"] = config.reasoning_effort
        if config.temperature is not None:
            model_entry["temperature"] = float(config.temperature)
        if config.top_p is not None:
            model_entry["top-p"] = float(config.top_p)
        if config.top_k is not None and config.top_k > 0:
            model_entry["top-k"] = int(config.top_k)
        if config.min_p is not None and config.min_p > 0:
            model_entry["min-p"] = float(config.min_p)
        if config.repeat_penalty is not None and config.repeat_penalty != 1.0:
            model_entry["repetition-penalty"] = float(config.repeat_penalty)
        if config.seed >= 0:
            model_entry["seed"] = int(config.seed)

        engine_block: dict[str, Any] = {
            "resident-experts": bool(config.resident_experts),
            "vram-reserve-mib": int(config.vram_reserve_mib),
        }
        if config.ple_io in ("direct", "ram"):
            engine_block["ple-io"] = config.ple_io
        if config.spec_tokens and config.spec_tokens > 0:
            engine_block["spec"] = int(config.spec_tokens)
        if config.drafter and config.drafter != "auto":
            engine_block["drafter"] = config.drafter
        if config.ram_budget_gib is not None and config.ram_budget_gib > 0:
            engine_block["resident-budget-gib"] = float(config.ram_budget_gib)

        bind_host, external = launch_bind_host(config, local_only)
        port = int(config.port)
        basalt_cfg = {
            "version": 2,
            "models": [model_entry],
            "engine": engine_block,
            "server": {
                "host": bind_host,
                "port": port,
            },
        }

        cfg_path = runtime_dir / "basalt_active_config.json"
        cfg_text = json.dumps(basalt_cfg, indent=2, ensure_ascii=False)
        cfg_path.write_text(cfg_text, encoding="utf-8")

        argv = [str(exe_path), "serve", "--config", str(cfg_path)]
        env: dict[str, str] = {}
        if config.api_key:
            env = clean_engine_env(os.environ)
            env["BASALT_API_KEY"] = config.api_key
        extra = split_extra_args(config.extra_args)
        if any(len(f) > 3 and "--config".startswith(f) for f in map(_flag_name, extra)):
            # Where it listens, and with which model, is only in OmniLLm's file: a second one could replace it.
            raise ValueError("Opción no permitida en extra_args: '--config'. Configura Basalt desde OmniLLm.")
        argv.extend(extra)

        warnings: list[str] = []
        if config.model_path and not config.model_path.lower().endswith(".basalt"):
            warnings.append("Basalt está diseñado para paquetes .basalt; otro formato fallará al cargar.")
        if config.ple_io == "ram":
            warnings.append(
                "ple-io=ram bloquea toda la tabla n-gram en RAM (~15+ GiB adicionales sobre los expertos). "
                "Usa 'direct' si tienes poca RAM libre."
            )
        if external and not config.api_key:
            warnings.append(
                "El servidor es accesible desde la red local sin API Key. Configura una API Key si compartes la red."
            )

        host_url = "127.0.0.1" if bind_host in ("0.0.0.0", "::", "") else bind_host
        base_url = f"http://{host_url}:{port}"
        return LaunchSpec(
            argv=argv,
            cwd=cwd,
            env=env,
            preview_cmd=format_cmd_preview(argv),
            health_url=f"{base_url}/health",
            api_base_url=base_url,
            bind_host=bind_host,
            external_access=external,
            external_urls=build_external_urls(bind_host, port, external),
            generated_files={str(cfg_path): basalt_cfg},
            warnings=warnings,
        )

    async def fetch_metrics(self, client: httpx.AsyncClient, base_url: str, api_key: str = "") -> dict[str, Any]:
        out: dict[str, Any] = {}
        try:
            hr = await client.get(f"{base_url}/health", timeout=1.5)
            if hr.status_code == 200:
                hdata = hr.json()
                out["loaded"] = bool(hdata.get("loaded", False))
                out["loading"] = bool(hdata.get("loading", False))
        except Exception:
            pass

        try:
            mr = await client.get(
                f"{base_url}/metrics", headers={"Accept": "application/json", **metrics_auth(api_key)}, timeout=1.5
            )
            if mr.status_code == 200:
                m = mr.json()
                if isinstance(m, dict):
                    out.update(parse_basalt_metrics_json(m))
        except Exception:
            pass
        return out

    def probe_model(
        self,
        model: LocalModel,
        settings: AppSettings,
        runtime_dir: Path,
    ) -> tuple[bool, str]:
        """Validate `.basalt` package readability and run CLI validation if supported."""
        if model.format not in self.capability.supported_formats:
            return False, f"Formato .{model.format} no soportado por Basalt"

        model_path = Path(model.path)
        if not model_path.exists() or not model_path.is_file():
            return False, "El archivo .basalt no existe."
        if is_cloud_offloaded(model_path):
            return False, "Archivo en iCloud Drive no descargado localmente."
        try:
            if model_path.stat().st_size <= 0:
                return False, "El archivo .basalt está vacío."
            with open(model_path, "rb") as f:
                f.read(16)
        except OSError as exc:
            return False, f"No se pudo leer el archivo .basalt: {exc}"

        raw_exe = settings.engine_paths.get("basalt", "").strip()
        exe_path = Path(raw_exe) if raw_exe else None
        if exe_path and exe_path.exists() and exe_path.is_file():
            subcmd = _detect_basalt_probe_subcommand(exe_path)
            if subcmd:
                argv = (
                    [str(exe_path), "serve", "--model", str(model_path), "--plan"]
                    if subcmd == "--plan"
                    else [str(exe_path), subcmd, str(model_path)]
                )
                try:
                    res = run_engine(
                        argv,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        timeout=15,
                    )
                    if res.returncode != 0:
                        raw = (res.stderr or b"") + b"\n" + (res.stdout or b"")
                        lines = [ln.strip() for ln in raw.decode("utf-8", "replace").splitlines() if ln.strip()]
                        return False, lines[-1] if lines else f"Basalt rechazó el archivo (código {res.returncode})."
                except subprocess.TimeoutExpired:
                    return False, "Tiempo de espera agotado al validar el paquete .basalt."
                except OSError:
                    pass

        return True, ""
