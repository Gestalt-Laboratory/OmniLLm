"""Strata inference engine adapter."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import httpx

from backend.engines.base import (
    BaseEngineAdapter,
    LaunchSpec,
    build_external_urls,
    format_cmd_preview,
    parse_basalt_metrics_json,
    resolve_bind_host,
    run_version_probe,
    split_extra_args,
)
from backend.models import AppSettings, EngineCapability, EngineStatus, LaunchConfig, LocalModel, StrataPreset

# Preset names go on the command line (through `cmd /c` for strata.cmd on Windows): only plain names.
_SAFE_PRESET_NAME = re.compile(r"^[\w][\w .+-]{0,79}$")


def _is_hy4_flash(config: LaunchConfig) -> bool:
    """Strata only accepts the expert placement flags for Hy4-Flash models."""
    target = f"{config.model_path} {config.model_name}".lower()
    return "hy4" in target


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


def _strata_argv(settings: AppSettings, *args: str) -> list[str]:
    exe = settings.engine_paths.get("strata", "").strip() or ("strata.cmd" if sys.platform == "win32" else "strata")
    prefix, uses_cmd = _resolve_strata_prefix(Path(exe))
    argv = [*prefix, *args]
    if uses_cmd:
        _validate_cmd_safe_argv(argv)
    return argv


def _run_strata(settings: AppSettings, *args: str, timeout: float = 20.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        _strata_argv(settings, *args),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def parse_presets(raw: str) -> list[StrataPreset]:
    """Read `strata launch --list-presets --output json`."""
    data = json.loads(raw)
    out: list[StrataPreset] = []
    for item in data.get("presets") or []:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        out.append(
            StrataPreset(
                name=str(item["name"]),
                family=str(item.get("family") or ""),
                model=str(item.get("model") or item.get("custom_label") or ""),
                model_path=str(item.get("model_path") or ""),
                context=item.get("context") if isinstance(item.get("context"), int) else None,
                port=int(item.get("port") or 8080),
                access=str(item.get("access") or ""),
                listen=str(item.get("listen") or ""),
                vision=str(item.get("vision") or ""),
                has_api_key=item.get("api_key") == "set" and not item.get("no_key"),
                last_used=str(item.get("last_used") or ""),
            )
        )
    return out


def list_presets(settings: AppSettings) -> list[StrataPreset]:
    res = _run_strata(settings, "launch", "--list-presets", "--output", "json")
    if res.returncode != 0:
        raise RuntimeError((res.stderr or res.stdout or "strata launch --list-presets falló").strip()[-400:])
    return parse_presets(res.stdout)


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
            prefix, uses_cmd = _resolve_strata_prefix(p)
            probe_argv = [*prefix, "--version"]
            if uses_cmd:
                try:
                    _validate_cmd_safe_argv(probe_argv)
                except ValueError as exc:
                    notes = str(exc)
                    probe_argv = []
            if probe_argv:
                version = _clean_version(run_version_probe(probe_argv))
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

        preset = config.strata_preset.strip()
        if preset:
            return self._preset_launch_spec(argv, preset, config, settings, runtime_dir, uses_cmd=uses_cmd)

        model_target = config.model_path
        if model_target:
            argv.extend(["--model-path", model_target])

        bind_host, external = resolve_bind_host(config)
        port = int(config.port)
        argv.extend([
            "--context",
            str(int(config.max_context)),
            "--parallel",
            str(max(1, int(config.parallel))),
        ])
        if not external:
            argv.extend(["--access", "local"])
        elif bind_host in ("0.0.0.0", "::", ""):
            argv.extend(["--access", "lan"])
        else:
            argv.extend(["--access", "address", "--listen", bind_host])
        argv.extend([
            "--port",
            str(port),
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

    def _preset_launch_spec(
        self,
        argv: list[str],
        preset: str,
        config: LaunchConfig,
        settings: AppSettings,
        runtime_dir: Path,
        *,
        uses_cmd: bool = False,
    ) -> LaunchSpec:
        """Start a preset saved in Strata with its own settings.

        Any other flag would change the preset for this start, so only the port (to know where to
        find the server), the unattended flags and the user's extra arguments are added.
        """
        warnings: list[str] = []
        if not _SAFE_PRESET_NAME.match(preset):
            warnings.append(f"Nombre de preset no válido: {preset!r}")
            preset = ""
        argv = [*argv, "--preset", preset] if preset else list(argv)
        port = int(config.port)
        argv.extend(["--port", str(port), "--yes", "--no-tui", "--restart"])
        argv.extend(split_extra_args(config.extra_args))
        if uses_cmd:
            _validate_cmd_safe_argv(argv)

        access = (config.strata_preset_access or "").strip().lower()
        listen = (config.strata_preset_listen or "").strip()
        if preset and not access:
            try:
                for p in list_presets(settings):
                    if p.name == preset:
                        access = (p.access or "").strip().lower()
                        listen = (p.listen or "").strip()
                        break
            except Exception:
                pass

        bind_host = "127.0.0.1"
        external = False
        external_urls: list[str] = []
        if access == "lan":
            bind_host = "0.0.0.0"
            external = True
            external_urls = build_external_urls(bind_host, port, True)
        elif access == "address":
            bind_host = listen or config.host or "0.0.0.0"
            external = bind_host.lower() not in ("127.0.0.1", "localhost", "::1")
            if external:
                external_urls = build_external_urls(bind_host, port, True)
        elif access in ("cloudflare", "tailscale"):
            bind_host = "127.0.0.1"
            external = True
            warnings.append(f"Este preset expone el servidor mediante {access}.")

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
            external_urls=external_urls,
            warnings=warnings,
        )

    def resolve_api_key(self, config: LaunchConfig, settings: AppSettings) -> str:
        """A preset that shares beyond this computer has a key: ask Strata for it so OmniLLm can talk to it."""
        preset = config.strata_preset.strip()
        if not preset or config.api_key or not _SAFE_PRESET_NAME.match(preset):
            return ""
        try:
            res = _run_strata(settings, "launch", "--show-key", "--preset", preset, timeout=15)
        except Exception:
            return ""
        if res.returncode != 0:
            return ""
        lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
        return lines[-1] if len(lines) == 1 else ""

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

    def _run_plan_check(
        self,
        argv: list[str],
        cwd: Optional[Path] = None,
        timeout: float = 25.0,
    ) -> tuple[Optional[int], str]:
        """Execute `strata launch ... --plan` and return `(returncode, cleaned_error)`."""
        cwd_arg = str(cwd) if cwd and cwd.exists() else None
        try:
            res = subprocess.run(
                argv,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                cwd=cwd_arg,
                timeout=timeout,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired:
            return None, "Tiempo de espera agotado al validar el modelo con Strata (--plan)."
        except Exception as exc:
            return None, f"No se pudo ejecutar Strata (--plan): {exc}"

        if res.returncode == 0:
            return 0, ""

        raw = (res.stderr or b"") + (res.stdout or b"")
        text = raw.decode("utf-8", errors="replace").strip()
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return res.returncode, f"Strata rechazó el arranque (código {res.returncode})."

        for line in reversed(lines):
            if line.startswith("{"):
                try:
                    payload = json.loads(line)
                    err = payload.get("error") if isinstance(payload, dict) else None
                    if isinstance(err, dict) and err.get("message"):
                        return res.returncode, str(err["message"]).strip()
                except ValueError:
                    pass

        message = lines[-1]
        if message.lower().startswith("strata:"):
            message = message[len("strata:") :].strip()
        return res.returncode, message

    def probe_model(
        self,
        model: LocalModel,
        settings: AppSettings,
        runtime_dir: Path,
    ) -> tuple[bool, str]:
        """Validate model compatibility using `strata launch --plan`."""
        if model.format not in self.capability.supported_formats:
            return False, f"Formato .{model.format} no soportado por Strata"

        default_bin = "strata.cmd" if sys.platform == "win32" else "strata"
        exe = settings.engine_paths.get("strata", "").strip() or default_bin
        exe_prefix, uses_cmd = _resolve_strata_prefix(Path(exe))

        runtime_dir.mkdir(parents=True, exist_ok=True)
        argv = [
            *exe_prefix,
            "launch",
            "--model-path",
            model.path,
            "--yes",
            "--no-tui",
            "--plan",
        ]
        if uses_cmd:
            try:
                _validate_cmd_safe_argv(argv)
            except ValueError as exc:
                return False, str(exc)
        rc, message = self._run_plan_check(argv, cwd=runtime_dir, timeout=25.0)
        if rc == 0:
            return True, ""
        return False, message or "Strata rechazó el modelo al verificar compatibilidad."
