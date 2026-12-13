"""llama.cpp (llama-server) inference engine adapter."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import httpx

from backend.engines.base import (
    BaseEngineAdapter,
    LaunchSpec,
    build_external_urls,
    format_cmd_preview,
    parse_prometheus_metrics,
    resolve_bind_host,
    run_version_probe,
    split_extra_args,
)
from backend.models import AppSettings, EngineCapability, EngineStatus, LaunchConfig


class LlamaCppAdapter(BaseEngineAdapter):
    capability = EngineCapability(
        id="llamacpp",
        name="llama.cpp",
        tagline="llama-server universal para GGUF, Unsloth UD, IQ/Q y multimodal",
        accent="#34d399",
        default_port=8080,
        supported_formats=["gguf"],
        kv_options=["auto", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"],
        kv_v_separate=True,
        supports_gpu_layers=True,
        supports_flash_attention=True,
        supports_mmap_mlock=True,
        supports_batch_sizes=True,
        supports_cpu_threads=True,
        supports_parallel=True,
        supports_vision=True,
        supports_mmproj=True,
        max_context_limit=1048576,
    )

    def detect(self, settings: AppSettings) -> EngineStatus:
        raw_path = settings.engine_paths.get("llamacpp", "").strip()
        p = Path(raw_path) if raw_path else None
        installed = bool(p and p.exists() and p.is_file())
        version = ""
        notes = ""
        if installed and p is not None:
            version = run_version_probe([str(p), "--version"])
        else:
            if sys.platform == "win32":
                notes = "Instala llama-server.exe y configura su ruta en Ajustes"
            elif sys.platform == "darwin":
                notes = "Instala con `brew install llama.cpp` o configura llama-server en Ajustes"
            else:
                notes = "Instala llama-server y configura su ruta en Ajustes"

        return EngineStatus(
            id="llamacpp",
            name="llama.cpp",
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
        default_bin = "llama-server.exe" if sys.platform == "win32" else "llama-server"
        exe = settings.engine_paths.get("llamacpp", "").strip() or default_bin
        exe_path = Path(exe)

        bind_host, external = resolve_bind_host(config)
        port = int(config.port)
        argv = [
            str(exe_path),
            "-m",
            config.model_path,
            "--host",
            bind_host,
            "--port",
            str(port),
            "-c",
            str(int(config.max_context)),
            "-n",
            str(int(config.max_output_tokens)),
            "-ngl",
            str(int(config.gpu_layers)),
            "-b",
            str(int(config.batch_size)),
            "-ub",
            str(int(config.ubatch_size)),
            "-np",
            str(max(1, int(config.parallel))),
            "--metrics",
            "--jinja",
        ]

        if config.kv_cache_type and config.kv_cache_type != "auto":
            argv.extend(["--cache-type-k", config.kv_cache_type])
            v_type = config.kv_cache_type_v.strip() if config.kv_cache_type_v else config.kv_cache_type
            argv.extend(["--cache-type-v", v_type])

        if config.flash_attention in ("on", "off"):
            argv.extend(["--flash-attn", config.flash_attention])
        if config.cpu_threads and config.cpu_threads > 0:
            argv.extend(["-t", str(int(config.cpu_threads))])
        if config.vision != "off" and config.mmproj_path:
            argv.extend(["--mmproj", config.mmproj_path])
        if config.mlock:
            argv.append("--mlock")
        if not config.mmap:
            argv.append("--no-mmap")
        if config.temperature is not None:
            argv.extend(["--temp", str(config.temperature)])
        if config.top_p is not None:
            argv.extend(["--top-p", str(config.top_p)])
        if config.top_k is not None and config.top_k > 0:
            argv.extend(["--top-k", str(int(config.top_k))])
        if config.min_p is not None and config.min_p > 0:
            argv.extend(["--min-p", str(config.min_p)])
        if config.repeat_penalty is not None and config.repeat_penalty != 1.0:
            argv.extend(["--repeat-penalty", str(config.repeat_penalty)])
        if config.seed >= 0:
            argv.extend(["--seed", str(int(config.seed))])
        if config.api_key:
            argv.extend(["--api-key", config.api_key])

        argv.extend(split_extra_args(config.extra_args))

        warnings: list[str] = []
        if config.model_path and not config.model_path.lower().endswith(".gguf"):
            warnings.append("llama.cpp requiere archivos .gguf (para shards multi-parte selecciona el -00001-of-NNNNN.gguf).")
        if external and not config.api_key:
            warnings.append(
                "El servidor es accesible desde la red local sin API Key. Configura una API Key si compartes la red."
            )

        cwd = str(exe_path.parent) if exe_path.parent.exists() else str(runtime_dir)
        host_url = "127.0.0.1" if bind_host in ("0.0.0.0", "::", "") else bind_host
        base_url = f"http://{host_url}:{port}"
        return LaunchSpec(
            argv=argv,
            cwd=cwd,
            preview_cmd=format_cmd_preview(argv),
            health_url=f"{base_url}/health",
            api_base_url=base_url,
            bind_host=bind_host,
            external_access=external,
            external_urls=build_external_urls(bind_host, port, external),
            warnings=warnings,
        )

    async def fetch_metrics(self, client: httpx.AsyncClient, base_url: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        try:
            hr = await client.get(f"{base_url}/health", timeout=1.5)
            if hr.status_code == 200:
                status_val = hr.json().get("status", "")
                out["loaded"] = status_val == "ok"
                out["loading"] = status_val == "loading model"
        except Exception:
            pass

        try:
            mr = await client.get(f"{base_url}/metrics", timeout=1.5)
            if mr.status_code == 200:
                p = parse_prometheus_metrics(mr.text)
                out["total_output_tokens"] = int(p.get("llamacpp:tokens_predicted_total", 0))
                out["total_prompt_tokens"] = int(p.get("llamacpp:prompt_tokens_total", 0))
                out["decode_tps"] = float(p.get("llamacpp:predicted_tokens_seconds", 0.0))
                out["prefill_tps"] = float(p.get("llamacpp:prompt_tokens_seconds", 0.0))
                out["active_slots"] = int(p.get("llamacpp:requests_processing", 0))
        except Exception:
            pass
        return out
