"""Basalt inference engine adapter."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx

from backend.engines.base import (
    BaseEngineAdapter,
    LaunchSpec,
    format_cmd_preview,
    run_version_probe,
    split_extra_args,
)
from backend.models import AppSettings, EngineCapability, EngineStatus, LaunchConfig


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

        basalt_cfg = {
            "version": 2,
            "models": [model_entry],
            "engine": engine_block,
            "server": {
                "host": config.host or "127.0.0.1",
                "port": int(config.port),
            },
        }

        cfg_path = runtime_dir / "basalt_active_config.json"
        cfg_text = json.dumps(basalt_cfg, indent=2, ensure_ascii=False)
        cfg_path.write_text(cfg_text, encoding="utf-8")

        argv = [str(exe_path), "serve", "--config", str(cfg_path)]
        if config.api_key:
            argv.extend(["--api-key", config.api_key])
        argv.extend(split_extra_args(config.extra_args))

        warnings: list[str] = []
        if config.model_path and not config.model_path.lower().endswith(".basalt"):
            warnings.append("Basalt está diseñado para paquetes .basalt; otro formato fallará al cargar.")
        if config.ple_io == "ram":
            warnings.append(
                "ple-io=ram bloquea toda la tabla n-gram en RAM (~15+ GiB adicionales sobre los expertos). "
                "Usa 'direct' si tienes poca RAM libre."
            )

        host_url = "127.0.0.1" if config.host in ("0.0.0.0", "::", "") else config.host
        base_url = f"http://{host_url}:{config.port}"
        return LaunchSpec(
            argv=argv,
            cwd=cwd,
            preview_cmd=format_cmd_preview(argv),
            health_url=f"{base_url}/health",
            api_base_url=base_url,
            generated_files={str(cfg_path): basalt_cfg},
            warnings=warnings,
        )

    async def fetch_metrics(self, client: httpx.AsyncClient, base_url: str) -> dict[str, Any]:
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
            mr = await client.get(f"{base_url}/metrics", headers={"Accept": "application/json"}, timeout=1.5)
            if mr.status_code == 200:
                m = mr.json()
                live = m.get("live") or {}
                totals = m.get("totals") or {}
                last_req = m.get("last") or {}
                out["decode_tps"] = float(live.get("decode_tps") or last_req.get("decode_tps") or 0.0)
                out["prefill_tps"] = float(live.get("prefill_tps") or last_req.get("prefill_tps") or 0.0)
                out["total_prompt_tokens"] = int(totals.get("prompt_tokens") or totals.get("in_tokens") or 0)
                out["total_output_tokens"] = int(totals.get("completion_tokens") or totals.get("out_tokens") or 0)
                out["total_requests"] = int(totals.get("requests") or 0)
                slots = m.get("slots") or []
                if isinstance(slots, list):
                    out["active_slots"] = sum(1 for s in slots if isinstance(s, dict) and s.get("busy"))
        except Exception:
            pass
        return out
