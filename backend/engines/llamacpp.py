"""llama.cpp (llama-server) inference engine adapter."""
from __future__ import annotations

import os
import queue
import re
import signal
import socket
import subprocess
import sys
import threading
import time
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
from backend.models import AppSettings, EngineCapability, EngineStatus, LaunchConfig, LocalModel
from backend.services.engine_env import clean_engine_env

_LLAMA_LOG_PREFIX_RE = re.compile(r"^\d+\.\d+\.\d+\.\d+\s+[EIWD]\s+(?:[a-zA-Z_]+:\s*)?")
_LLAMA_LOAD_FAIL_MARKERS = (
    "error loading model",
    "failed to load model",
    "clip cannot be used",
    "unknown model architecture",
    "unknown pre-tokenizer",
    "invalid",
    "missing tensor",
    "not a valid gguf",
)
_LLAMA_SERVER_SUCCESS_MARKERS = (
    "server is listening",
    "http server listening",
    "main: model loaded",
    "load_model: loaded",
)
_LLAMA_SERVER_FAIL_MARKERS = (
    "error loading model",
    "failed to load model",
    "exiting due to model loading error",
)


def _extract_llama_error(output: str) -> str:
    """Extract a concise, human-readable model load error from llama.cpp output."""
    text = (output or "").strip()
    if not text:
        return "Error al cargar el modelo con llama.cpp."

    low = text.lower()
    idx = low.rfind("error loading model:")
    if idx != -1:
        tail = text[idx + len("error loading model:") :].splitlines()[0].strip()
        if tail:
            return tail[:220]

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in reversed(lines):
        cleaned = _LLAMA_LOG_PREFIX_RE.sub("", ln).strip()
        clow = cleaned.lower()
        if any(
            k in clow
            for k in (
                "failed to load model",
                "unknown",
                "invalid",
                "missing",
                "unsupported",
                "clip cannot be used",
            )
        ):
            return cleaned[:220]

    return _LLAMA_LOG_PREFIX_RE.sub("", lines[-1]).strip()[:220]


def _find_fit_params_binary(exe_path: Path) -> Optional[Path]:
    """Locate sibling `llama-fit-params` next to `llama-server`."""
    fit_name = "llama-fit-params.exe" if sys.platform == "win32" else "llama-fit-params"
    dirs: list[Path] = [exe_path.parent]
    try:
        resolved_parent = exe_path.resolve().parent
        if resolved_parent != exe_path.parent:
            dirs.append(resolved_parent)
    except OSError:
        pass
    for d in dirs:
        candidate = d / fit_name
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def _pick_ephemeral_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _terminate_probe_process(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    if os.name != "nt" and hasattr(os, "getpgid") and hasattr(os, "killpg"):
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
        except Exception:
            pass
    try:
        proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(timeout=2.5)
        return
    except Exception:
        pass
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=3,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            pass
    elif hasattr(os, "getpgid") and hasattr(os, "killpg"):
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    try:
        proc.kill()
        proc.wait(timeout=1.5)
    except Exception:
        pass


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
        *,
        local_only: bool = False,
    ) -> LaunchSpec:
        default_bin = "llama-server.exe" if sys.platform == "win32" else "llama-server"
        exe = settings.engine_paths.get("llamacpp", "").strip() or default_bin
        exe_path = Path(exe)

        bind_host, external = launch_bind_host(config, local_only)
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

        env: dict[str, str] = {}
        if config.api_key:
            env = clean_engine_env(os.environ)
            env["LLAMA_API_KEY"] = config.api_key

        argv.extend(split_extra_args(config.extra_args))
        if local_only:
            argv.extend(["--host", LOCAL_ONLY_HOST])  # last: the value that counts, whatever came before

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
            if hr.status_code == 200:
                status_val = hr.json().get("status", "")
                out["loaded"] = status_val == "ok"
                out["loading"] = status_val == "loading model"
        except Exception:
            pass

        try:
            mr = await client.get(f"{base_url}/metrics", headers=metrics_auth(api_key), timeout=1.5)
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

    def has_fast_probe(self, settings: AppSettings) -> bool:
        raw = settings.engine_paths.get("llamacpp", "").strip()
        if not raw:
            return False
        return _find_fit_params_binary(Path(raw)) is not None

    def _probe_with_llama_server(
        self,
        exe_path: Path,
        model_path: str,
        runtime_dir: Path,
        timeout: float = 20.0,
    ) -> tuple[bool, str]:
        port = _pick_ephemeral_port()
        argv = [
            str(exe_path),
            "-m",
            model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-ngl",
            "0",
            "-c",
            "64",
            "-np",
            "1",
            "--no-warmup",
        ]
        popen_kwargs: dict[str, Any] = {
            "cwd": str(exe_path.parent) if exe_path.parent.exists() else str(runtime_dir),
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
        else:
            popen_kwargs["start_new_session"] = True

        try:
            proc = subprocess.Popen(argv, **popen_kwargs)
        except Exception as exc:
            return False, f"No se pudo ejecutar llama-server para verificar el modelo: {exc}"

        line_q: queue.Queue[Optional[str]] = queue.Queue()

        def _reader() -> None:
            try:
                if proc.stdout is not None:
                    for ln in iter(proc.stdout.readline, ""):
                        line_q.put(ln)
            finally:
                line_q.put(None)

        reader_t = threading.Thread(target=_reader, daemon=True)
        reader_t.start()

        collected: list[str] = []
        deadline = time.monotonic() + timeout
        eof = False
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False, "Tiempo de espera agotado al probar la carga con llama-server."
                try:
                    item = line_q.get(timeout=min(0.25, remaining))
                except queue.Empty:
                    if proc.poll() is not None and eof:
                        break
                    continue

                if item is None:
                    eof = True
                    if proc.poll() is not None:
                        break
                    continue

                collected.append(item.rstrip())
                low = item.lower()
                if any(marker in low for marker in _LLAMA_SERVER_SUCCESS_MARKERS):
                    return True, ""
                if any(marker in low for marker in _LLAMA_SERVER_FAIL_MARKERS):
                    # Briefly drain immediate subsequent error lines for clearer diagnostics.
                    drain_end = time.monotonic() + 0.15
                    while time.monotonic() < drain_end:
                        try:
                            extra = line_q.get(timeout=0.05)
                            if extra is None:
                                break
                            collected.append(extra.rstrip())
                        except queue.Empty:
                            break
                    return False, _extract_llama_error("\n".join(collected))

            rc = proc.wait(timeout=1.0)
            if rc == 0 and any(
                marker in "\n".join(collected).lower() for marker in _LLAMA_SERVER_SUCCESS_MARKERS
            ):
                return True, ""
            if rc != 0:
                return False, _extract_llama_error("\n".join(collected)) or f"llama-server falló al cargar (código {rc})"
            return False, _extract_llama_error("\n".join(collected))
        finally:
            _terminate_probe_process(proc)

    def probe_model(
        self,
        model: LocalModel,
        settings: AppSettings,
        runtime_dir: Path,
    ) -> tuple[bool, str]:
        """Verify that llama.cpp can actually load the GGUF model."""
        if model.format not in self.capability.supported_formats:
            return False, f"Formato .{model.format} no soportado por llama.cpp"

        default_bin = "llama-server.exe" if sys.platform == "win32" else "llama-server"
        exe = settings.engine_paths.get("llamacpp", "").strip() or default_bin
        exe_path = Path(exe)
        if not exe_path.exists() or not exe_path.is_file():
            return False, "llama-server no está instalado o no se encontró el ejecutable."

        fit_bin = _find_fit_params_binary(exe_path)
        if fit_bin is not None:
            for cmd in (
                [str(fit_bin), "-m", model.path, "--device", "none", "-c", "512"],
                [str(fit_bin), "-m", model.path, "-c", "512", "-ngl", "0"],
            ):
                try:
                    res = subprocess.run(
                        cmd,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        timeout=20,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                except subprocess.TimeoutExpired:
                    return False, "Tiempo de espera agotado al verificar el modelo con llama-fit-params."
                except OSError:
                    break

                if res.returncode == 0:
                    return True, ""

                raw = (res.stderr or b"") + b"\n" + (res.stdout or b"")
                text = raw.decode("utf-8", errors="replace")
                low = text.lower()
                if "--device" in cmd and ("unknown argument" in low or "invalid argument" in low) and "--device" in low:
                    continue
                if any(marker in low for marker in _LLAMA_LOAD_FAIL_MARKERS):
                    return False, _extract_llama_error(text)
                break

        return self._probe_with_llama_server(exe_path, model.path, runtime_dir, timeout=20.0)
