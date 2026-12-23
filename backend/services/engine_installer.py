"""One-click installer jobs and platform catalogs for inference engines."""
from __future__ import annotations

import hashlib
import hmac
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
from pydantic import BaseModel, Field

from backend.config_store import ConfigStore, bundle_root, detect_default_engine_paths, platform_key
from backend.engines.vllm import windows_to_wsl_path
from backend.models import EngineId
from backend.services.engine_env import clean_engine_env

# Pinned release tags and verified SHA-256 checksums (never `latest` or `| sh`)
PINNED_STRATA_VERSION = "v0.2.30"
PINNED_STRATA_SCRIPTS: dict[str, tuple[str, str]] = {
    "windows": (
        f"https://github.com/Niko1221/Strata/releases/download/{PINNED_STRATA_VERSION}/install.ps1",
        "231b6323ecd99b42ac645056a9c5d162b2e1610ad6d4a8956b24de996c86dde9",
    ),
    "unix": (
        f"https://github.com/Niko1221/Strata/releases/download/{PINNED_STRATA_VERSION}/install.sh",
        "d67f9fb21904dad2f19909452e67b79ba7f0fc93454b9447c3a02b91fc0002e4",
    ),
}

PINNED_OLLAMA_VERSION = "v0.40.22"
PINNED_OLLAMA_LINUX_SCRIPT = (
    f"https://github.com/ollama/ollama/releases/download/{PINNED_OLLAMA_VERSION}/install.sh",
    "17659c2456c9e65a3b11056b76da51774911cb822f47bf44f7f3ecc0c40528a8",
)

PINNED_LLAMACPP_VERSION = "b13171"
PINNED_LLAMACPP_SHA256: dict[str, str] = {
    "llama-b13171-bin-ubuntu-vulkan-arm64.tar.gz": "ca976ee4314b0555021d4592864b46f0529731bb13defbcd88d3b035d03c139f",
    "llama-b13171-bin-ubuntu-vulkan-x64.tar.gz": "40233e459624654c2d05cc4e43df51c3072be4ac255e3d83e69380fe1a2708b0",
    "llama-b13171-bin-ubuntu-x64.tar.gz": "9dfd06783e12d2d03db426fa77497f380acea847b8b3ce1c24b9d6b11b401e9b",
    "llama-b13171-bin-win-cpu-arm64.zip": "ce9979d10ef19cda45ffcec16fe32ccb390ab25b3316ddf2ccf4246cbbd12c98",
    "llama-b13171-bin-win-cpu-x64.zip": "5d91f747a77f5418ba825ec7f6b7a51c31fdbada720a51ad6ba3c3982525fbef",
    "llama-b13171-bin-win-cuda-12.4-x64.zip": "eeb76673d161f9711eccc069628d922ed2e21447f9204908a8b51c48bf07207b",
    "llama-b13171-bin-win-cuda-13.5-arm64.zip": "2a32965252bfd22afe5caebead355a2deebc70c95a600944c1f4e0689f295ca9",
    "llama-b13171-bin-win-cuda-13.5-x64.zip": "a3dda258640781774c571ad944708a854f8058970c5a64494c8e9af7d13b106a",
    "llama-b13171-bin-win-vulkan-arm64.zip": "4c2ad3b5f810514ab27c8ff7de22aa9d43df7abda6717867481056d79605c225",
    "llama-b13171-bin-win-vulkan-x64.zip": "71436f810fce3195ce5f90603184cc14da31f5401c60d1624ef8c723ff74a0cd",
}

PINNED_BASALT_VERSION = "v0.7.3"
PINNED_BASALT_SHA256: dict[str, str] = {
    "basalt-v0.7.3-linux-arm64.tar.gz": "1a325d51989301e7b1d88ceb0cd96084d939b0511259c461e49722657210b20a",
    "basalt-v0.7.3-linux-x64.tar.gz": "800395a6520157e02096d9397548e8da0f492077e13b4c8fbc409659132852a3",
    "basalt-v0.7.3-windows-arm64.zip": "41f47ed9a24d52bc97226d28ab87836b063488d0d574c680ef182e3ee421e87b",
    "basalt-v0.7.3-windows-x64.zip": "7da2e73c36262bec8d7d320eea5ac13eb8257989ff031332bd4975535ab11fbb",
}

PINNED_VLLM_VERSION = "0.35.0"
PINNED_PIP_VERSION = "25.1.1"


def _resolve_vllm_lock_path() -> Path:
    """Return the hashed requirements lockfile path for vLLM installations."""
    local_path = Path(__file__).resolve().parent / "vllm-requirements.lock"
    if local_path.is_file():
        return local_path
    bundled = bundle_root() / "backend" / "services" / "vllm-requirements.lock"
    if bundled.is_file():
        return bundled
    raise FileNotFoundError(
        "No se encontró backend/services/vllm-requirements.lock para verificar hashes de vLLM."
    )


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 256), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_file_sha256(path: Path, expected_sha256: str) -> str:
    """Verify SHA-256 of *path*; deletes *path* and raises ValueError on mismatch."""
    expected = (expected_sha256 or "").strip().lower()
    if expected.startswith("sha256:"):
        expected = expected[len("sha256:") :]
    if not expected:
        path.unlink(missing_ok=True)
        raise ValueError(f"Falta el hash SHA-256 esperado para verificar {path.name}.")
    actual = compute_sha256(path)
    if not hmac.compare_digest(actual, expected):
        path.unlink(missing_ok=True)
        raise ValueError(
            f"Verificación SHA-256 fallida para {path.name}: esperado {expected}, obtenido {actual}."
        )
    return actual


class EngineInstallCatalogItem(BaseModel):
    engine: EngineId
    name: str
    supported: bool = True
    method: str
    command_preview: str
    notes: str = ""
    version: str = ""
    sha256: str = ""


class EngineInstallJob(BaseModel):
    id: str
    engine: EngineId
    status: str = "running"  # running | completed | failed
    command_preview: str = ""
    logs: list[str] = Field(default_factory=list)
    binary_path: str = ""
    error: str = ""
    started_at: float = 0.0
    finished_at: Optional[float] = None


def _has_nvidia_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None


def get_install_catalog(plat: Optional[str] = None) -> list[EngineInstallCatalogItem]:
    """Return platform-appropriate installation instructions/methods for each engine."""
    p = plat or platform_key()
    arch = platform.machine().lower()
    is_arm = arch in ("arm64", "aarch64")

    if p == "windows":
        has_wsl = shutil.which("wsl") is not None
        strata_url, strata_sha = PINNED_STRATA_SCRIPTS["windows"]
        return [
            EngineInstallCatalogItem(
                engine="basalt",
                name="Basalt",
                supported=not is_arm or True,
                method="github_release",
                version=PINNED_BASALT_VERSION,
                command_preview=f"Descargar jesdga95/basalt {PINNED_BASALT_VERSION}, verificar SHA-256 y extraer en data/engines/basalt",
                notes="Requiere GPU NVIDIA Blackwell (CUDA 13).",
            ),
            EngineInstallCatalogItem(
                engine="strata",
                name="Strata",
                supported=True,
                method="script",
                version=PINNED_STRATA_VERSION,
                sha256=strata_sha,
                command_preview=f"Descargar {strata_url}, verificar SHA-256 ({strata_sha[:12]}…) y ejecutar powershell -File install.ps1",
                notes="Instalación oficial verificada sin permisos de administrador.",
            ),
            EngineInstallCatalogItem(
                engine="llamacpp",
                name="llama.cpp",
                supported=True,
                method="github_release",
                version=PINNED_LLAMACPP_VERSION,
                command_preview=f"Descargar ggml-org/llama.cpp {PINNED_LLAMACPP_VERSION}, verificar SHA-256 y extraer en data/engines/llamacpp",
                notes="Incluye llama-server.exe (CUDA si hay NVIDIA o Vulkan/CPU).",
            ),
            EngineInstallCatalogItem(
                engine="vllm",
                name="vLLM",
                supported=has_wsl,
                method="wsl_pip" if has_wsl else "unsupported",
                version=PINNED_VLLM_VERSION,
                command_preview=f"wsl --exec python3 -m venv $HOME/.omnillm-vllm && wsl --exec $HOME/.omnillm-vllm/bin/pip install pip=={PINNED_PIP_VERSION} && wsl --exec $HOME/.omnillm-vllm/bin/pip install --require-hashes -r backend/services/vllm-requirements.lock",
                notes="Se instala dentro de tu distro WSL2 por defecto." if has_wsl else "Instala primero WSL2 (`wsl --install`) para usar vLLM en Windows.",
            ),
            EngineInstallCatalogItem(
                engine="ollama",
                name="Ollama",
                supported=True,
                method="winget",
                version=PINNED_OLLAMA_VERSION,
                command_preview=f"winget install --id Ollama.Ollama --version {PINNED_OLLAMA_VERSION.lstrip('v')} --accept-package-agreements --accept-source-agreements",
                notes="Instalador oficial firmado mediante winget.",
            ),
        ]

    if p == "darwin":
        strata_url, strata_sha = PINNED_STRATA_SCRIPTS["unix"]
        return [
            EngineInstallCatalogItem(
                engine="basalt",
                name="Basalt",
                supported=False,
                method="unsupported",
                command_preview="No disponible en macOS (solo NVIDIA CUDA Windows/Linux)",
                notes="Usa llama.cpp, Ollama o Strata con aceleración Metal en Apple Silicon.",
            ),
            EngineInstallCatalogItem(
                engine="strata",
                name="Strata",
                supported=True,
                method="script",
                version=PINNED_STRATA_VERSION,
                sha256=strata_sha,
                command_preview=f"Descargar {strata_url}, verificar SHA-256 ({strata_sha[:12]}…) y ejecutar sh install.sh",
                notes="Instalación oficial verificada de Strata Terminal.",
            ),
            EngineInstallCatalogItem(
                engine="llamacpp",
                name="llama.cpp",
                supported=True,
                method="brew",
                command_preview="brew install llama.cpp",
                notes="Incluye soporte nativo Metal via Homebrew.",
            ),
            EngineInstallCatalogItem(
                engine="vllm",
                name="vLLM",
                supported=False,
                method="unsupported",
                command_preview="No soportado oficialmente en GPU macOS",
                notes="Recomendado llama.cpp u Ollama con Metal en macOS.",
            ),
            EngineInstallCatalogItem(
                engine="ollama",
                name="Ollama",
                supported=True,
                method="brew",
                command_preview="brew install ollama",
                notes="Instala el CLI/daemon de Ollama con Homebrew.",
            ),
        ]

    # Linux
    strata_url, strata_sha = PINNED_STRATA_SCRIPTS["unix"]
    ollama_url, ollama_sha = PINNED_OLLAMA_LINUX_SCRIPT
    return [
        EngineInstallCatalogItem(
            engine="basalt",
            name="Basalt",
            supported=True,
            method="github_release",
            version=PINNED_BASALT_VERSION,
            command_preview=f"Descargar jesdga95/basalt {PINNED_BASALT_VERSION}, verificar SHA-256 y extraer en data/engines/basalt",
            notes="Requiere GPU NVIDIA Blackwell + glibc 2.38+.",
        ),
        EngineInstallCatalogItem(
            engine="strata",
            name="Strata",
            supported=True,
            method="script",
            version=PINNED_STRATA_VERSION,
            sha256=strata_sha,
            command_preview=f"Descargar {strata_url}, verificar SHA-256 ({strata_sha[:12]}…) y ejecutar sh install.sh",
            notes="Instalación oficial verificada sin root.",
        ),
        EngineInstallCatalogItem(
            engine="llamacpp",
            name="llama.cpp",
            supported=True,
            method="github_release",
            version=PINNED_LLAMACPP_VERSION,
            command_preview=f"Descargar ggml-org/llama.cpp {PINNED_LLAMACPP_VERSION}, verificar SHA-256 y extraer en data/engines/llamacpp",
            notes="Descarga el binario Linux precompilado y lo registra automáticamente.",
        ),
        EngineInstallCatalogItem(
            engine="vllm",
            name="vLLM",
            supported=True,
            method="pip_venv",
            version=PINNED_VLLM_VERSION,
            command_preview=f"python3 -m venv data/engines/vllm-venv && pip install pip=={PINNED_PIP_VERSION} && pip install --require-hashes -r backend/services/vllm-requirements.lock",
            notes="Entorno virtual aislado con hashes verificados en el directorio de datos de OmniLLm.",
        ),
        EngineInstallCatalogItem(
            engine="ollama",
            name="Ollama",
            supported=True,
            method="script",
            version=PINNED_OLLAMA_VERSION,
            sha256=ollama_sha,
            command_preview=f"Descargar {ollama_url}, verificar SHA-256 ({ollama_sha[:12]}…) y ejecutar sh install.sh",
            notes="Instalador oficial fijado y verificado de Ollama para Linux.",
        ),
    ]


class EngineInstallerService:
    """Runs engine installation scripts/downloads asynchronously and updates settings."""

    def __init__(self, store: ConfigStore, on_complete: Optional[Callable[[], None]] = None) -> None:
        self._store = store
        self._on_complete = on_complete
        self._jobs: dict[str, EngineInstallJob] = {}
        self._lock = threading.Lock()

    def list_jobs(self) -> list[EngineInstallJob]:
        with self._lock:
            jobs = [j.model_copy(deep=True) for j in self._jobs.values()]
        jobs.sort(key=lambda j: j.started_at, reverse=True)
        return jobs

    def start_install(self, engine_id: EngineId) -> EngineInstallJob:
        plat = platform_key()
        item = next((c for c in get_install_catalog(plat) if c.engine == engine_id), None)
        if item is None or not item.supported:
            detail = item.notes if item else f"Motor {engine_id} no soportado en {plat}"
            raise ValueError(detail or f"Instalación automática no disponible para {engine_id} en {plat}")

        with self._lock:
            for existing in self._jobs.values():
                if existing.engine == engine_id and existing.status == "running":
                    return existing.model_copy(deep=True)

            job = EngineInstallJob(
                id=uuid.uuid4().hex[:10],
                engine=engine_id,
                status="running",
                command_preview=item.command_preview,
                logs=[f"[installer] Iniciando instalación de {item.name} ({plat})..."],
                started_at=time.time(),
            )
            self._jobs[job.id] = job

        t = threading.Thread(target=self._run_job, args=(job.id, item, plat), daemon=True)
        t.start()
        return job.model_copy(deep=True)

    def _append_log(self, job_id: str, line: str) -> None:
        clean = line.rstrip()
        if not clean:
            return
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.logs.append(clean)
                if len(job.logs) > 400:
                    job.logs = job.logs[-400:]

    def _run_subprocess(self, job_id: str, argv: list[str], cwd: Optional[Path] = None) -> int:
        self._append_log(job_id, f"$ {' '.join(argv)}")
        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "env": clean_engine_env(os.environ),
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
        }
        if cwd is not None:
            popen_kwargs["cwd"] = str(cwd)
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(argv, **popen_kwargs)
        if proc.stdout is not None:
            for line in iter(proc.stdout.readline, ""):
                self._append_log(job_id, line)
        return proc.wait()

    def _download_verified_file(
        self,
        job_id: str,
        url: str,
        dest: Path,
        expected_sha256: str,
    ) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        headers = {"Accept": "application/octet-stream", "User-Agent": "OmniLLm-Installer"}
        self._append_log(job_id, f"[installer] Descargando {dest.name} desde {url}...")

        with httpx.Client(
            follow_redirects=True,
            timeout=httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0),
        ) as client:
            with client.stream("GET", url, headers=headers) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length") or 0)
                downloaded = 0
                last_pct = -10
                with part.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        fh.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = int((downloaded * 100) / total)
                            if pct >= last_pct + 20:
                                last_pct = pct
                                self._append_log(
                                    job_id,
                                    f"[installer] Progreso descarga: {pct}% ({downloaded // (1024 * 1024)} MiB)",
                                )

        actual = verify_file_sha256(part, expected_sha256)
        self._append_log(job_id, f"[installer] SHA-256 verificado ({dest.name}): {actual}")
        part.replace(dest)
        return dest

    def _download_github_release_engine(
        self,
        job_id: str,
        repo: str,
        tag: str,
        expected_hashes: dict[str, str],
        engine_dir: Path,
        binary_names: tuple[str, ...],
        plat: str,
        prefer_cuda: bool = False,
    ) -> str:
        api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
        self._append_log(job_id, f"[installer] Consultando release fijado {tag} en {api_url}...")
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "OmniLLm-Installer"}
        with httpx.Client(follow_redirects=True, timeout=30.0) as client:
            r = client.get(api_url, headers=headers)
            r.raise_for_status()
            rel = r.json()

        assets = rel.get("assets") or []
        self._append_log(job_id, f"[installer] Release encontrado: {tag} ({len(assets)} archivos)")

        arch = platform.machine().lower()
        is_arm = arch in ("arm64", "aarch64")

        def score_asset(asset: dict[str, Any]) -> int:
            raw_name = str(asset.get("name") or "")
            if raw_name not in expected_hashes:
                return -1000
            name = raw_name.lower()
            if not (name.endswith(".zip") or name.endswith(".tar.gz") or name.endswith(".tgz")):
                return -1000
            if plat == "windows":
                if "win" not in name and "windows" not in name:
                    return -500
                if "arm64" in name and not is_arm:
                    return -400
                if is_arm and "arm64" not in name:
                    return -300
                score = 50
                if prefer_cuda and ("cudart" in name or "cuda" in name or "cu12" in name or "cu13" in name):
                    score += 5 if "cudart" in name else 40
                elif "vulkan" in name:
                    score += 20
                elif "cpu" in name or "x64" in name:
                    score += 10
                if "llama" in name and "bin" in name:
                    score += 30
                return score
            else:
                if "linux" not in name and "ubuntu" not in name:
                    return -500
                if is_arm and ("arm64" not in name and "aarch64" not in name):
                    return -300
                if not is_arm and ("arm64" in name or "aarch64" in name):
                    return -300
                score = 50
                if prefer_cuda and "cuda" in name:
                    score += 35
                elif "vulkan" in name:
                    score += 20
                if "x64" in name or "x86_64" in name:
                    score += 10
                return score

        ranked = sorted(assets, key=score_asset, reverse=True)
        chosen = ranked[0] if ranked and score_asset(ranked[0]) > 0 else None
        if chosen is None:
            raise RuntimeError(
                f"No se encontró un paquete precompilado verificado para {plat}/{arch} en {repo} ({tag})."
            )

        dl_url = str(chosen["browser_download_url"])
        asset_name = str(chosen["name"])
        engine_dir.mkdir(parents=True, exist_ok=True)
        archive_path = engine_dir / asset_name
        self._download_verified_file(job_id, dl_url, archive_path, expected_hashes[asset_name])

        self._append_log(job_id, f"[installer] Extrayendo {asset_name} en {engine_dir}...")
        if asset_name.lower().endswith(".zip"):
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extractall(engine_dir)
        else:
            with tarfile.open(archive_path, "r:gz") as tf:
                # filter="data" rejects absolute paths, `..` and links that leave engine_dir
                tf.extractall(engine_dir, filter="data")
        try:
            archive_path.unlink()
        except OSError:
            pass

        for target_name in binary_names:
            for candidate in engine_dir.rglob(target_name):
                if candidate.is_file():
                    if os.name != "nt":
                        try:
                            candidate.chmod(candidate.stat().st_mode | 0o755)
                        except OSError:
                            pass
                    return str(candidate)
        raise RuntimeError(f"Archivo extraído en {engine_dir}, pero no se encontró {binary_names[0]}.")

    def _run_job(self, job_id: str, item: EngineInstallCatalogItem, plat: str) -> None:
        engines_root = self._store.data_dir / "engines"
        engines_root.mkdir(parents=True, exist_ok=True)
        downloads_dir = engines_root / "_downloads"
        found_bin = ""

        try:
            if item.engine == "strata":
                if plat == "windows":
                    url, expected_sha = PINNED_STRATA_SCRIPTS["windows"]
                    script_path = self._download_verified_file(
                        job_id,
                        url,
                        downloads_dir / f"strata-{PINNED_STRATA_VERSION}-install.ps1",
                        expected_sha,
                    )
                    rc = self._run_subprocess(
                        job_id,
                        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script_path)],
                    )
                else:
                    url, expected_sha = PINNED_STRATA_SCRIPTS["unix"]
                    script_path = self._download_verified_file(
                        job_id,
                        url,
                        downloads_dir / f"strata-{PINNED_STRATA_VERSION}-install.sh",
                        expected_sha,
                    )
                    rc = self._run_subprocess(job_id, ["sh", str(script_path)])
                if rc != 0:
                    raise RuntimeError(f"El instalador de Strata terminó con código {rc}")

            elif item.engine == "ollama":
                if plat == "windows":
                    rc = self._run_subprocess(
                        job_id,
                        [
                            "winget",
                            "install",
                            "--id",
                            "Ollama.Ollama",
                            "--version",
                            PINNED_OLLAMA_VERSION.lstrip("v"),
                            "--accept-package-agreements",
                            "--accept-source-agreements",
                            "--silent",
                        ],
                    )
                elif plat == "darwin":
                    rc = self._run_subprocess(job_id, ["brew", "install", "ollama"])
                else:
                    url, expected_sha = PINNED_OLLAMA_LINUX_SCRIPT
                    script_path = self._download_verified_file(
                        job_id,
                        url,
                        downloads_dir / f"ollama-{PINNED_OLLAMA_VERSION}-install.sh",
                        expected_sha,
                    )
                    rc = self._run_subprocess(job_id, ["sh", str(script_path)])
                if rc != 0:
                    raise RuntimeError(f"La instalación de Ollama falló con código {rc}")

            elif item.engine == "llamacpp":
                if plat == "darwin":
                    rc = self._run_subprocess(job_id, ["brew", "install", "llama.cpp"])
                    if rc != 0:
                        raise RuntimeError(f"brew install llama.cpp falló con código {rc}")
                else:
                    bins = ("llama-server.exe",) if plat == "windows" else ("llama-server",)
                    found_bin = self._download_github_release_engine(
                        job_id,
                        "ggml-org/llama.cpp",
                        PINNED_LLAMACPP_VERSION,
                        PINNED_LLAMACPP_SHA256,
                        engines_root / "llamacpp",
                        bins,
                        plat,
                        prefer_cuda=_has_nvidia_gpu(),
                    )

            elif item.engine == "basalt":
                bins = ("basalt.exe",) if plat == "windows" else ("basalt",)
                found_bin = self._download_github_release_engine(
                    job_id,
                    "jesdga95/basalt",
                    PINNED_BASALT_VERSION,
                    PINNED_BASALT_SHA256,
                    engines_root / "basalt",
                    bins,
                    plat,
                    prefer_cuda=True,
                )

            elif item.engine == "vllm":
                lock_path = _resolve_vllm_lock_path()
                if plat == "windows":
                    wsl_lock = windows_to_wsl_path(str(lock_path))
                    rc = self._run_subprocess(
                        job_id,
                        ["wsl", "--exec", "sh", "-c", 'python3 -m venv "$HOME/.omnillm-vllm"'],
                    )
                    if rc != 0:
                        raise RuntimeError(f"La creación del entorno vLLM en WSL2 falló con código {rc}")
                    rc = self._run_subprocess(
                        job_id,
                        [
                            "wsl",
                            "--exec",
                            "sh",
                            "-c",
                            f'"$HOME/.omnillm-vllm/bin/pip" install "pip=={PINNED_PIP_VERSION}"',
                        ],
                    )
                    if rc != 0:
                        raise RuntimeError(f"La instalación de pip en WSL2 falló con código {rc}")
                    rc = self._run_subprocess(
                        job_id,
                        [
                            "wsl",
                            "--exec",
                            "sh",
                            "-c",
                            '"$HOME/.omnillm-vllm/bin/pip" install --require-hashes -r "$1"',
                            "--",
                            wsl_lock,
                        ],
                    )
                    if rc != 0:
                        raise RuntimeError(f"La instalación de vLLM en WSL2 falló con código {rc}")
                    s = self._store.get_settings()
                    s.vllm_use_wsl = True
                    s.vllm_wsl_python = "$HOME/.omnillm-vllm/bin/vllm"
                    self._store.save_settings(s)
                    found_bin = "wsl:$HOME/.omnillm-vllm/bin/vllm"
                else:
                    venv_dir = engines_root / "vllm-venv"
                    rc = self._run_subprocess(job_id, [sys.executable, "-m", "venv", str(venv_dir)])
                    if rc != 0:
                        raise RuntimeError(f"No se pudo crear el entorno virtual para vLLM (código {rc})")
                    pip_bin = venv_dir / "bin" / "pip"
                    rc = self._run_subprocess(
                        job_id,
                        [str(pip_bin), "install", f"pip=={PINNED_PIP_VERSION}"],
                    )
                    if rc != 0:
                        raise RuntimeError(f"pip install pip=={PINNED_PIP_VERSION} falló con código {rc}")
                    rc = self._run_subprocess(
                        job_id,
                        [str(pip_bin), "install", "--require-hashes", "-r", str(lock_path)],
                    )
                    if rc != 0:
                        raise RuntimeError(f"pip install vllm (--require-hashes) falló con código {rc}")
                    vllm_bin = venv_dir / "bin" / "vllm"
                    if vllm_bin.exists():
                        found_bin = str(vllm_bin)

            # Auto-discover binary and persist in settings
            detected = detect_default_engine_paths(data_dir=self._store.data_dir)
            resolved = found_bin or detected.get(item.engine, "")
            if resolved and not resolved.startswith("wsl:"):
                settings = self._store.get_settings()
                settings.engine_paths[item.engine] = resolved
                self._store.save_settings(settings)

            self._append_log(
                job_id,
                f"[installer] Instalación completada. Binario: {resolved or 'detectado en PATH'}",
            )
            with self._lock:
                job = self._jobs[job_id]
                job.status = "completed"
                job.binary_path = resolved
                job.finished_at = time.time()
            if self._on_complete is not None:
                try:
                    self._on_complete()
                except Exception:
                    pass
        except Exception as exc:
            err = str(exc)
            self._append_log(job_id, f"[installer] ERROR: {err}")
            with self._lock:
                job = self._jobs[job_id]
                job.status = "failed"
                job.error = err
                job.finished_at = time.time()
