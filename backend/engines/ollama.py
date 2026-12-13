"""Ollama inference engine adapter."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

import httpx

from backend.engines.base import (
    BaseEngineAdapter,
    LaunchSpec,
    build_external_urls,
    format_cmd_preview,
    resolve_bind_host,
    run_version_probe,
    split_extra_args,
)
from backend.models import AppSettings, EngineCapability, EngineStatus, LaunchConfig


class OllamaAdapter(BaseEngineAdapter):
    capability = EngineCapability(
        id="ollama",
        name="Ollama",
        tagline="Daemon local con soporte de tags Ollama y GGUF via Modelfile",
        accent="#f472b6",
        default_port=11434,
        supported_formats=["ollama", "gguf"],
        kv_options=["auto", "f16", "q8_0", "q4_0"],
        supports_flash_attention=True,
        supports_parallel=True,
        max_context_limit=262144,
    )

    def detect(self, settings: AppSettings) -> EngineStatus:
        raw_path = settings.engine_paths.get("ollama", "").strip()
        p = Path(raw_path) if raw_path else None
        installed = bool(p and p.exists() and p.is_file())
        version = ""
        notes = ""
        if installed and p is not None:
            version = run_version_probe([str(p), "--version"])
        else:
            if sys.platform == "win32":
                notes = "Instala Ollama o configura la ruta a ollama.exe en Ajustes"
            elif sys.platform == "darwin":
                notes = "Instala Ollama (`brew install ollama` o app) y configura la ruta en Ajustes"
            else:
                notes = "Instala Ollama (`curl -fsSL https://ollama.com/install.sh | sh`) o configura su ruta en Ajustes"

        return EngineStatus(
            id="ollama",
            name="Ollama",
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
        default_bin = "ollama.exe" if sys.platform == "win32" else "ollama"
        exe = settings.engine_paths.get("ollama", "").strip() or default_bin
        exe_path = Path(exe)
        bind_host, external = resolve_bind_host(config)
        port = int(config.port)

        env = dict(os.environ)
        env["OLLAMA_HOST"] = f"{bind_host}:{port}"
        env["OLLAMA_NUM_PARALLEL"] = str(max(1, int(config.parallel)))
        if config.kv_cache_type and config.kv_cache_type != "auto":
            env["OLLAMA_KV_CACHE_TYPE"] = config.kv_cache_type
        if config.flash_attention == "on":
            env["OLLAMA_FLASH_ATTENTION"] = "1"
        elif config.flash_attention == "off":
            env["OLLAMA_FLASH_ATTENTION"] = "0"

        argv = [str(exe_path), "serve", *split_extra_args(config.extra_args)]

        generated_files: dict[str, Any] = {}
        warnings: list[str] = []
        if config.model_path and config.model_path.lower().endswith(".gguf"):
            slug = re.sub(r"[^a-z0-9-]+", "-", (config.model_name or Path(config.model_path).stem).lower()).strip("-")[:40]
            modelfile_path = runtime_dir / f"Modelfile.{slug or 'custom'}"
            lines = [
                f'FROM "{config.model_path}"',
                f"PARAMETER num_ctx {int(config.max_context)}",
                f"PARAMETER num_predict {int(config.max_output_tokens)}",
                f"PARAMETER temperature {float(config.temperature)}",
                f"PARAMETER top_p {float(config.top_p)}",
                f"PARAMETER top_k {int(config.top_k)}",
                f"PARAMETER repeat_penalty {float(config.repeat_penalty)}",
            ]
            content = "\n".join(lines) + "\n"
            modelfile_path.write_text(content, encoding="utf-8")
            generated_files[str(modelfile_path)] = content
            warnings.append(
                f"Se generará el modelo Ollama `llmforge-{slug or 'custom'}` desde el GGUF usando Modelfile."
            )

        if external:
            warnings.append(
                "Ollama queda accesible en la red local (no valida API Key de forma nativa; revisa tu firewall)."
            )

        host_url = "127.0.0.1" if bind_host in ("0.0.0.0", "::", "") else bind_host
        base_url = f"http://{host_url}:{port}"
        return LaunchSpec(
            argv=argv,
            cwd=str(runtime_dir),
            env=env,
            preview_cmd=f"OLLAMA_HOST={bind_host}:{port} " + format_cmd_preview(argv),
            health_url=f"{base_url}/api/tags",
            api_base_url=base_url,
            bind_host=bind_host,
            external_access=external,
            external_urls=build_external_urls(bind_host, port, external),
            generated_files=generated_files,
            warnings=warnings,
        )

    async def fetch_metrics(self, client: httpx.AsyncClient, base_url: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        try:
            r = await client.get(f"{base_url}/api/ps", timeout=1.5)
            if r.status_code == 200:
                models = r.json().get("models") or []
                out["loaded"] = len(models) > 0
                out["active_slots"] = len(models)
        except Exception:
            pass
        return out
