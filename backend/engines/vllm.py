"""vLLM inference engine adapter (native Windows/Linux/macOS or Windows WSL2)."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import httpx

from backend.engines.base import (
    LOCAL_ONLY_HOST,
    BaseEngineAdapter,
    LaunchSpec,
    build_external_urls,
    format_cmd_preview,
    launch_bind_host,
    metrics_auth,
    parse_prometheus_metrics,
    run_version_probe,
    split_extra_args,
)
from backend.models import (
    AppSettings,
    EngineCapability,
    EngineStatus,
    LaunchConfig,
    LocalModel,
    is_valid_wsl_distro,
    is_valid_wsl_python,
)
from backend.services.engine_env import clean_engine_env
from backend.services.model_scanner import (
    AUXILIARY_GGUF_ARCHS,
    AUXILIARY_GGUF_TYPES,
    inspect_gguf_header,
    is_cloud_offloaded,
)


def windows_to_wsl_path(path_str: str) -> str:
    """Convert `X:\\dir\\file` into `/mnt/x/dir/file` when passing local paths to WSL."""
    m = re.match(r"^([a-zA-Z]):[\\/](.*)$", path_str.strip())
    if not m:
        return path_str
    drive = m.group(1).lower()
    rest = m.group(2).replace("\\", "/")
    return f"/mnt/{drive}/{rest}"


def _wsl_base_cmd(distro: str) -> list[str]:
    cmd = ["wsl"]
    if distro:
        cmd.extend(["-d", distro])
    return cmd


def _resolve_wsl_bin(raw_bin: str, distro: str = "") -> str:
    """Resolve ``$HOME`` or ``~`` in *raw_bin* cleanly via WSL without shell interpolation at launch."""
    clean = (raw_bin or "vllm").strip() or "vllm"
    if not ("$HOME" in clean or clean.startswith("~/")):
        return clean
    try:
        res = subprocess.run(
            [*_wsl_base_cmd(distro), "--exec", "sh", "-c", 'printf %s "$HOME"'],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        home_val = (res.stdout or "").strip() if res.returncode == 0 else ""
        if home_val:
            if clean.startswith("~/"):
                return f"{home_val}/{clean[2:]}"
            return clean.replace("$HOME", home_val)
    except Exception:
        pass
    return clean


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
        elif (
            is_windows
            and settings.vllm_use_wsl
            and wsl_exe
            and is_valid_wsl_distro(settings.vllm_wsl_distro)
            and is_valid_wsl_python(settings.vllm_wsl_python)
        ):
            cmd = [*_wsl_base_cmd(settings.vllm_wsl_distro)]
            vllm_bin = _resolve_wsl_bin(settings.vllm_wsl_python or "vllm", settings.vllm_wsl_distro)
            cmd.extend(["--exec", vllm_bin, "--version"])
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
        *,
        local_only: bool = False,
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

        bind_host, external = launch_bind_host(config, local_only)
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

        env: dict[str, str] = {}
        if config.api_key:
            env = clean_engine_env(os.environ)
            env["VLLM_API_KEY"] = config.api_key
            if use_wsl:
                prev_wslenv = env.get("WSLENV", "")
                entries = [p for p in prev_wslenv.split(":") if p]
                if "VLLM_API_KEY/u" not in entries:
                    entries.append("VLLM_API_KEY/u")
                env["WSLENV"] = ":".join(entries)

        vllm_args.extend(split_extra_args(config.extra_args))
        if local_only:
            # Last: argparse keeps it, even after an abbreviation too short to refuse (`--ho 0.0.0.0`).
            vllm_args.extend(["--host", LOCAL_ONLY_HOST])

        if use_wsl:
            if not is_valid_wsl_distro(settings.vllm_wsl_distro):
                raise ValueError("`vllm_wsl_distro` contiene caracteres no permitidos.")
            if not is_valid_wsl_python(settings.vllm_wsl_python):
                raise ValueError("`vllm_wsl_python` contiene caracteres o formato no permitido.")
            argv = [*_wsl_base_cmd(settings.vllm_wsl_distro)]
            vllm_bin = _resolve_wsl_bin(settings.vllm_wsl_python or "vllm", settings.vllm_wsl_distro)
            if vllm_bin.endswith("python") or vllm_bin.endswith("python3"):
                argv.extend(["--exec", vllm_bin, "-m", "vllm.entrypoints.openai.api_server", *vllm_args[1:]])
            else:
                argv.extend(["--exec", vllm_bin, *vllm_args])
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
            env=env,
            preview_cmd=format_cmd_preview(argv),
            health_url=f"{base_url}/health",
            api_base_url=base_url,
            bind_host=bind_host,
            external_access=external,
            external_urls=build_external_urls(bind_host, port, external),
            warnings=warnings,
        )

    async def fetch_metrics(self, client: httpx.AsyncClient, base_url: str, api_key: str = "") -> dict[str, Any]:
        out: dict[str, Any] = {}
        try:
            hr = await client.get(f"{base_url}/health", timeout=1.5)
            out["loaded"] = hr.status_code == 200
        except Exception:
            pass
        try:
            mr = await client.get(f"{base_url}/metrics", headers=metrics_auth(api_key), timeout=1.5)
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

    def _find_vllm_python(self, raw_path: str) -> Optional[Path]:
        if not raw_path:
            return None
        p = Path(raw_path)
        for d in (p.parent,):
            for name in ("python3", "python", "python.exe"):
                cand = d / name
                if cand.exists() and cand.is_file():
                    return cand
        return None

    def probe_model(
        self,
        model: LocalModel,
        settings: AppSettings,
        runtime_dir: Path,
    ) -> tuple[bool, str]:
        """Verify safetensors/GGUF compatibility with vLLM without loading weights."""
        if model.format not in self.capability.supported_formats:
            return False, f"Formato .{model.format} no soportado por vLLM"

        if model.format == "gguf":
            model_path = Path(model.path)
            if Path(f"{model.path}.experts").exists():
                return False, "Modelo empaquetado de Strata (.experts); no compatible con vLLM."
            header = inspect_gguf_header(model_path)
            if header.cloud_offloaded:
                return False, header.error or "Archivo en iCloud Drive no descargado localmente."
            if not header.valid_magic:
                return False, header.error or "El archivo no tiene cabecera GGUF válida."
            if header.tensor_count == 0:
                return False, "El archivo GGUF no contiene tensores."
            if not header.architecture or header.architecture in AUXILIARY_GGUF_ARCHS:
                return False, f"Arquitectura GGUF no compatible o auxiliar ({header.architecture or 'desconocida'})."
            if header.general_type and header.general_type != "model":
                if header.general_type in AUXILIARY_GGUF_TYPES:
                    return False, f"Archivo GGUF auxiliar ({header.general_type}), no es un modelo principal."
                return False, f"Tipo GGUF no soportado por vLLM ({header.general_type})."
            if not header.has_tokenizer:
                return False, "El GGUF no incluye tokenizador (posible archivo auxiliar/MTP/mmproj)."
            if header.block_count is not None and header.block_count <= 1:
                return False, "El GGUF no contiene bloques de modelo completos (posible archivo auxiliar/MTP)."
            return True, ""

        # Safetensors directory validation
        model_dir = Path(model.path)
        if not model_dir.exists() or not model_dir.is_dir():
            return False, "La carpeta del modelo safetensors no existe."

        cfg_file = model_dir / "config.json"
        if not cfg_file.exists():
            return False, "Falta config.json en la carpeta del modelo."
        if is_cloud_offloaded(cfg_file):
            return False, "config.json está en iCloud Drive sin descargar localmente."

        try:
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as exc:
            return False, f"config.json inválido: {exc}"

        if not isinstance(cfg, dict) or (not cfg.get("model_type") and not cfg.get("architectures")):
            return False, "config.json no declara model_type ni architectures."

        raw_path = settings.engine_paths.get("vllm", "").strip()
        if not raw_path and sys.platform != "win32":
            raw_path = shutil.which("vllm") or ""
        bin_name = Path(raw_path).name.lower() if raw_path else "vllm"

        quant_cfg = cfg.get("quantization_config") or cfg.get("quantization")
        if (
            isinstance(quant_cfg, dict)
            and str(quant_cfg.get("mode", "")).lower() == "affine"
            and not quant_cfg.get("quant_method")
            and "mlx" not in bin_name
        ):
            return False, "Modelo cuantizado para MLX (affine), no compatible con vLLM estándar."

        index_file = model_dir / "model.safetensors.index.json"
        if index_file.exists():
            if is_cloud_offloaded(index_file):
                return False, "model.safetensors.index.json está en iCloud Drive sin descargar localmente."
            try:
                index_data = json.loads(index_file.read_text(encoding="utf-8"))
                weight_map = index_data.get("weight_map") if isinstance(index_data, dict) else None
                if isinstance(weight_map, dict) and weight_map:
                    shard_names = {str(v) for v in weight_map.values() if isinstance(v, str)}
                    missing = [s for s in sorted(shard_names) if not (model_dir / s).exists()]
                    if missing:
                        return False, f"Faltan archivos shard referenciados en index.json ({missing[0]})."
                    for s in shard_names:
                        if is_cloud_offloaded(model_dir / s):
                            return False, f"El archivo {s} está en iCloud Drive sin descargar localmente."
            except (OSError, UnicodeError, ValueError) as exc:
                return False, f"model.safetensors.index.json inválido: {exc}"

        st_files = list(model_dir.glob("*.safetensors"))
        if not st_files:
            return False, "No se encontraron archivos .safetensors en la carpeta."
        for stf in st_files:
            if is_cloud_offloaded(stf):
                return False, f"El archivo {stf.name} está en iCloud Drive sin descargar localmente."

        # Optional lightweight metadata-only check via vllm.config.ModelConfig
        is_windows = sys.platform == "win32"
        native_ok = bool(raw_path and Path(raw_path).exists())
        py_bin = self._find_vllm_python(raw_path) if native_ok else None
        probe_cmd: Optional[list[str]] = None
        probe_target = str(model_dir)
        py_snippet = (
            "import json, sys\n"
            "try:\n"
            "    from vllm.config import ModelConfig\n"
            "except Exception:\n"
            "    sys.exit(0)\n"
            "try:\n"
            "    ModelConfig(model=sys.argv[1], tokenizer=sys.argv[1], trust_remote_code=False)\n"
            "except Exception as exc:\n"
            "    msg = str(exc)\n"
            "    low = msg.lower()\n"
            "    if any(k in low for k in ('cuda', 'driver', 'nvidia', 'no gpu', 'device', 'torch.cuda')):\n"
            "        sys.exit(0)\n"
            "    print(msg)\n"
            "    sys.exit(2)\n"
        )
        if py_bin is not None:
            probe_cmd = [str(py_bin), "-c", py_snippet, probe_target]
        elif (
            is_windows
            and settings.vllm_use_wsl
            and shutil.which("wsl")
            and is_valid_wsl_distro(settings.vllm_wsl_distro)
            and is_valid_wsl_python(settings.vllm_wsl_python)
        ):
            wsl_target = windows_to_wsl_path(probe_target)
            raw_wsl_py = (settings.vllm_wsl_python or "python3").strip()
            wsl_py = _resolve_wsl_bin(raw_wsl_py, settings.vllm_wsl_distro)
            if wsl_py.endswith("python") or wsl_py.endswith("python3"):
                probe_cmd = [
                    *_wsl_base_cmd(settings.vllm_wsl_distro),
                    "--exec",
                    wsl_py,
                    "-c",
                    py_snippet,
                    wsl_target,
                ]

        if probe_cmd is not None:
            try:
                res = subprocess.run(
                    probe_cmd,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=15,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if res.returncode == 2:
                    raw_err = (res.stdout or b"") + b"\n" + (res.stderr or b"")
                    lines = [ln.strip() for ln in raw_err.decode("utf-8", "replace").splitlines() if ln.strip()]
                    return False, lines[-1][:220] if lines else "vLLM rechazó la configuración del modelo."
            except Exception:
                pass

        return True, ""
