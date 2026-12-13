"""vLLM inference engine adapter (native Windows/Linux/macOS or Windows WSL2)."""
from __future__ import annotations

import os
import re
import shutil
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


def windows_to_wsl_path(path_str: str) -> str:
    """Convert `X:\\dir\\file` into `/mnt/x/dir/file` when passing local paths to WSL."""
    m = re.match(r"^([a-zA-Z]):[\\/](.*)$", path_str.strip())
    if not m:
        return path_str
    drive = m.group(1).lower()
    rest = m.group(2).replace("\\", "/")
    return f"/mnt/{drive}/{rest}"


class VllmAdapter(BaseEngineAdapter):
    capability = EngineCapability(
        id="vllm",
        name="vLLM",
        tagline="Alto rendimiento OpenAI compatible (Safetensors / FP8 / AWQ / GPTQ)",
        accent="#f59e0b",
        default_port=8000,
        supported_formats=["safetensors", "gguf"],
        kv_options=["auto", "fp8", "fp8_e4m3", "fp8_e5m2"],
        supports_vram_util=True,
        supports_tensor_parallel=True,
        supports_parallel=True,
        supports_quantization_flag=True,
        supports_dtype=True,
        supports_prefix_caching=True,
        supports_trust_remote_code=True,
        supports_wsl=True,
        max_context_limit=1048576,
    )

    def detect(self, settings: AppSettings) -> EngineStatus:
        is_windows = sys.platform == "win32"
        raw_path = settings.engine_paths.get("vllm", "").strip()
        if not raw_path and not is_windows:
            raw_path = shutil.which("vllm") or ""
        p = Path(raw_path) if raw_path else None
        native_ok = bool(p and p.exists() and p.is_file())
        wsl_exe = shutil.which("wsl") if is_windows else None
        installed = native_ok
        version = ""
        notes = ""

        if native_ok and p is not None:
            version = run_version_probe([str(p), "--version"])
        elif is_windows and settings.vllm_use_wsl and wsl_exe:
            cmd = ["wsl"]
            if settings.vllm_wsl_distro:
                cmd.extend(["-d", settings.vllm_wsl_distro])
            vllm_bin = settings.vllm_wsl_python or "vllm"
            cmd.extend(["--", vllm_bin, "--version"])
            version = run_version_probe(cmd, timeout=4.0)
            installed = bool(version)
            if not installed:
                notes = "WSL2 disponible; instala vLLM en WSL2 o configura ruta en Ajustes"
        else:
            if is_windows:
                notes = "Configura vLLM nativo o activa WSL2 en Ajustes"
            elif sys.platform == "darwin":
                notes = "vLLM no tiene soporte GPU oficial en macOS; usa llama.cpp, Ollama o Strata (Metal) o configura vllm-mlx"
            else:
                notes = "Instala vLLM (`pip install vllm`) o configura la ruta al binario en Ajustes"

        return EngineStatus(
            id="vllm",
            name="vLLM",
            installed=installed,
            binary_path=str(p) if native_ok and p else (f"wsl:{settings.vllm_wsl_python or 'vllm'}" if installed else ""),
            version=version,
            wsl_enabled=bool(is_windows and settings.vllm_use_wsl and not native_ok),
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
        is_windows = sys.platform == "win32"
        raw_path = settings.engine_paths.get("vllm", "").strip()
        if not raw_path and not is_windows:
            raw_path = shutil.which("vllm") or ""
        native_ok = bool(raw_path and Path(raw_path).exists())
        use_wsl = is_windows and settings.vllm_use_wsl and not native_ok

        model_arg = config.model_path
        if use_wsl and re.match(r"^[a-zA-Z]:[\\/]", model_arg):
            model_arg = windows_to_wsl_path(model_arg)

        bind_host, external = resolve_bind_host(config)
        port = int(config.port)
        vllm_args = [
            "serve",
            model_arg,
            "--host",
            bind_host,
            "--port",
            str(port),
            "--max-model-len",
            str(int(config.max_context)),
            "--gpu-memory-utilization",
            str(round(float(config.gpu_memory_utilization), 3)),
            "--tensor-parallel-size",
            str(max(1, int(config.tensor_parallel_size))),
            "--max-num-seqs",
            str(max(1, int(config.parallel))),
        ]

        if config.kv_cache_type and config.kv_cache_type != "auto":
            vllm_args.extend(["--kv-cache-dtype", config.kv_cache_type])
        if config.quantization:
            vllm_args.extend(["--quantization", config.quantization])
        if config.dtype and config.dtype != "auto":
            vllm_args.extend(["--dtype", config.dtype])
        if config.enable_prefix_caching:
            vllm_args.append("--enable-prefix-caching")
        if config.trust_remote_code:
            vllm_args.append("--trust-remote-code")
        if config.api_key:
            vllm_args.extend(["--api-key", config.api_key])

        vllm_args.extend(split_extra_args(config.extra_args))

        if use_wsl:
            argv = ["wsl"]
            if settings.vllm_wsl_distro:
                argv.extend(["-d", settings.vllm_wsl_distro])
            vllm_bin = (settings.vllm_wsl_python or "vllm").strip()
            if vllm_bin.endswith("python") or vllm_bin.endswith("python3"):
                argv.extend(["--", vllm_bin, "-m", "vllm.entrypoints.openai.api_server", *vllm_args[1:]])
            else:
                argv.extend(["--", vllm_bin, *vllm_args])
        else:
            argv = [raw_path or "vllm", *vllm_args]

        warnings: list[str] = []
        if external and not config.api_key:
            warnings.append(
                "El servidor es accesible desde la red local sin API Key. Configura una API Key si compartes la red."
            )

        host_url = "127.0.0.1" if bind_host in ("0.0.0.0", "::", "") else bind_host
        base_url = f"http://{host_url}:{port}"
        return LaunchSpec(
            argv=argv,
            cwd=str(runtime_dir),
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
            out["loaded"] = hr.status_code == 200
        except Exception:
            pass
        try:
            mr = await client.get(f"{base_url}/metrics", timeout=1.5)
            if mr.status_code == 200:
                p = parse_prometheus_metrics(mr.text)
                out["total_output_tokens"] = int(p.get("vllm:generation_tokens_total", 0))
                out["total_prompt_tokens"] = int(p.get("vllm:prompt_tokens_total", 0))
                out["decode_tps"] = float(p.get("vllm:avg_generation_throughput_toks_per_s", 0.0))
                out["prefill_tps"] = float(p.get("vllm:avg_prompt_throughput_toks_per_s", 0.0))
                out["active_slots"] = int(p.get("vllm:num_requests_running", 0))
                kv_perc = p.get("vllm:gpu_cache_usage_perc", 0.0)
                out["kv_used_pct"] = round(kv_perc * 100.0, 1) if kv_perc <= 1.0 else round(kv_perc, 1)
        except Exception:
            pass
        return out
