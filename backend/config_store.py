"""Persistent configuration and preset store for OmniLLm."""
from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from backend.models import AppSettings, LaunchConfig, ModelFolder, ModelPreset
from micro_harness.secrets import CLEAR_SECRET_SENTINEL, SecretStore, is_masked_or_empty, mask_secret


def is_frozen() -> bool:
    """Return True when running from a PyInstaller frozen bundle."""
    return bool(getattr(sys, "frozen", False))


def bundle_root() -> Path:
    """Return the unpacked resource root when frozen, or project root in dev mode."""
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))


ROOT_DIR = Path(__file__).resolve().parents[1]


def platform_key() -> Literal["windows", "darwin", "linux"]:
    """Return normalized OS key based on sys.platform."""
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "darwin":
        return "darwin"
    return "linux"


def default_data_dir() -> Path:
    if is_frozen():
        plat = platform_key()
        if plat == "windows":
            local_app = Path(os.environ.get("LOCALAPPDATA", Path.home()))
            return local_app / "OmniLLm" / "data"
        if plat == "darwin":
            return Path.home() / "Library" / "Application Support" / "OmniLLm" / "data"
        xdg_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
        return xdg_data / "omnillm" / "data"
    return ROOT_DIR / "data"


def default_models_dir() -> Path:
    if is_frozen():
        if platform_key() == "linux":
            return Path.home() / "OmniLLm" / "models"
        return Path.home() / "Documents" / "OmniLLm" / "models"
    return ROOT_DIR / "models"


DATA_DIR = default_data_dir()
RUNTIME_DIR = DATA_DIR / "runtime"
SETTINGS_FILE = DATA_DIR / "settings.json"
PRESETS_FILE = DATA_DIR / "presets.json"
DEFAULT_MODELS_DIR = default_models_dir()


def _find_in_dir(root: Path, filename: str) -> str:
    if not root.exists():
        return ""
    for p in root.rglob(filename):
        if p.is_file():
            return str(p)
    return ""


def detect_default_engine_paths(data_dir: Optional[Path] = None) -> dict[str, str]:
    """Auto-discover installed engine binaries across Windows, macOS, and Linux."""
    plat = platform_key()
    user_home = Path.home()
    engines_root = (data_dir or default_data_dir()) / "engines"

    if plat == "windows":
        local_app = Path(os.environ.get("LOCALAPPDATA", user_home / "AppData" / "Local"))
        basalt_candidates: list[Path | str] = [
            _find_in_dir(engines_root / "basalt", "basalt.exe"),
            user_home / "Desktop" / "basalt-v0.7.2-windows-x64" / "bin" / "basalt.exe",
            shutil.which("basalt") or "",
        ]
        strata_candidates: list[Path | str] = [
            local_app / "Strata" / "terminal" / "current" / "bin" / "strata.cmd",
            shutil.which("strata") or "",
        ]
        llamacpp_candidates: list[Path | str] = [
            _find_in_dir(engines_root / "llamacpp", "llama-server.exe"),
            shutil.which("llama-server") or "",
            shutil.which("llama-server.exe") or "",
            user_home / "Desktop" / "llama-cpp" / "llama-server.exe",
            Path("C:/llama.cpp/llama-server.exe"),
        ]
        vllm_candidates: list[Path | str] = [
            shutil.which("vllm") or "",
        ]
        ollama_candidates: list[Path | str] = [
            shutil.which("ollama") or "",
            local_app / "Programs" / "Ollama" / "ollama.exe",
            Path("C:/Program Files/Ollama/ollama.exe"),
        ]
    elif plat == "darwin":
        basalt_candidates = [
            _find_in_dir(engines_root / "basalt", "basalt"),
            shutil.which("basalt") or "",
            Path("/opt/homebrew/bin/basalt"),
            Path("/usr/local/bin/basalt"),
            user_home / ".local" / "bin" / "basalt",
        ]
        strata_candidates = [
            shutil.which("strata") or "",
            user_home / ".local" / "share" / "strata" / "terminal" / "current" / "bin" / "strata",
            Path("/opt/homebrew/bin/strata"),
            Path("/usr/local/bin/strata"),
            Path("/Applications/Strata.app/Contents/MacOS/strata"),
        ]
        llamacpp_candidates = [
            _find_in_dir(engines_root / "llamacpp", "llama-server"),
            shutil.which("llama-server") or "",
            Path("/opt/homebrew/bin/llama-server"),
            Path("/usr/local/bin/llama-server"),
            user_home / ".local" / "bin" / "llama-server",
        ]
        vllm_candidates = [
            shutil.which("vllm") or "",
            Path("/opt/homebrew/bin/vllm"),
            Path("/usr/local/bin/vllm"),
            user_home / ".local" / "bin" / "vllm",
        ]
        ollama_candidates = [
            shutil.which("ollama") or "",
            Path("/opt/homebrew/bin/ollama"),
            Path("/usr/local/bin/ollama"),
            Path("/Applications/Ollama.app/Contents/Resources/ollama"),
        ]
    else:
        basalt_candidates = [
            _find_in_dir(engines_root / "basalt", "basalt"),
            shutil.which("basalt") or "",
            user_home / ".local" / "bin" / "basalt",
            Path("/usr/local/bin/basalt"),
            Path("/usr/bin/basalt"),
        ]
        strata_candidates = [
            shutil.which("strata") or "",
            user_home / ".local" / "share" / "strata" / "terminal" / "current" / "bin" / "strata",
            user_home / ".local" / "bin" / "strata",
            Path("/usr/local/bin/strata"),
            Path("/usr/bin/strata"),
        ]
        llamacpp_candidates = [
            _find_in_dir(engines_root / "llamacpp", "llama-server"),
            shutil.which("llama-server") or "",
            user_home / ".local" / "bin" / "llama-server",
            Path("/usr/local/bin/llama-server"),
            Path("/usr/bin/llama-server"),
        ]
        vllm_candidates = [
            engines_root / "vllm-venv" / "bin" / "vllm",
            shutil.which("vllm") or "",
            user_home / ".local" / "bin" / "vllm",
            Path("/usr/local/bin/vllm"),
            Path("/usr/bin/vllm"),
        ]
        ollama_candidates = [
            shutil.which("ollama") or "",
            Path("/usr/local/bin/ollama"),
            Path("/usr/bin/ollama"),
            user_home / ".local" / "bin" / "ollama",
        ]

    def first_existing(candidates: list[Path | str]) -> str:
        for item in candidates:
            if not item:
                continue
            p = Path(str(item))
            if p.exists() and p.is_file():
                return str(p)
        return ""

    return {
        "basalt": first_existing(basalt_candidates),
        "strata": first_existing(strata_candidates),
        "llamacpp": first_existing(llamacpp_candidates),
        "vllm": first_existing(vllm_candidates),
        "ollama": first_existing(ollama_candidates),
    }


def detect_default_folders() -> list[ModelFolder]:
    """Seed local model folders with existing model directories on this system."""
    plat = platform_key()
    user_home = Path.home()
    models_dir = default_models_dir()

    if plat == "windows":
        candidates = [
            (user_home / "Desktop" / "basalt-v0.7.2-windows-x64" / "models", "Basalt Models"),
            (Path("D:/strata/models"), "Strata Models"),
            (Path("D:/models"), "D: Models"),
            (Path("D:/lmStudio"), "LM Studio"),
            (models_dir, "OmniLLm Models"),
        ]
    elif plat == "darwin":
        candidates = [
            (user_home / "Models", "Models"),
            (user_home / ".lmstudio" / "models", "LM Studio"),
            (user_home / "Library" / "Application Support" / "Strata" / "models", "Strata Models"),
            (user_home / ".cache" / "lm-studio" / "models", "LM Studio Cache"),
            (models_dir, "OmniLLm Models"),
        ]
    else:
        candidates = [
            (user_home / "models", "Models"),
            (user_home / "Models", "Models"),
            (user_home / ".lmstudio" / "models", "LM Studio"),
            (user_home / ".cache" / "lm-studio" / "models", "LM Studio Cache"),
            (user_home / ".local" / "share" / "strata" / "models", "Strata Models"),
            (models_dir, "OmniLLm Models"),
        ]

    folders: list[ModelFolder] = []
    seen: set[str] = set()
    for path, label in candidates:
        norm = str(path).lower() if plat == "windows" else str(path)
        if norm in seen:
            continue
        if path == models_dir or path.exists():
            seen.add(norm)
            folders.append(ModelFolder(path=str(path), label=label, enabled=True))
    models_dir.mkdir(parents=True, exist_ok=True)
    return folders


class ConfigStore:
    """Thread-safe JSON persistence for settings and presets."""

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self.data_dir = data_dir or DATA_DIR
        self.runtime_dir = self.data_dir / "runtime"
        self.settings_file = self.data_dir / "settings.json"
        self.presets_file = self.data_dir / "presets.json"
        self._lock = threading.Lock()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self._secrets = SecretStore(service_name="omnillm", fallback_file=self.data_dir / ".secrets.json")
        self._settings = self._load_or_init_settings()
        self._presets = self._load_presets()

    def _load_or_init_settings(self) -> AppSettings:
        if self.settings_file.exists():
            try:
                raw = json.loads(self.settings_file.read_text(encoding="utf-8"))
                settings = AppSettings.model_validate(raw)
                changed = False
                if settings.hf_token and not is_masked_or_empty(settings.hf_token):
                    self._secrets.set_secret("hf_token", settings.hf_token.strip())
                    changed = True
                settings.hf_token = self._secrets.get_secret("hf_token")
                # Fill any newly discovered engine paths only if unset
                detected = detect_default_engine_paths(data_dir=self.data_dir)
                for k, v in detected.items():
                    if not settings.engine_paths.get(k) and v:
                        settings.engine_paths[k] = v
                        changed = True
                if not settings.default_download_dir:
                    settings.default_download_dir = str(default_models_dir())
                    changed = True
                if changed:
                    self._write_settings(settings)
                return settings
            except Exception:
                pass

        folders = detect_default_folders()
        engine_paths = detect_default_engine_paths(data_dir=self.data_dir)
        default_dl = folders[0].path if folders else str(default_models_dir())
        settings = AppSettings(
            model_folders=folders,
            default_download_dir=default_dl,
            hf_token=self._secrets.get_secret("hf_token"),
            engine_paths=engine_paths,
            vllm_use_wsl=(
                platform_key() == "windows"
                and shutil.which("wsl") is not None
                and not engine_paths.get("vllm")
            ),
            vllm_wsl_distro="",
            vllm_wsl_python="vllm",
        )
        self._write_settings(settings)
        return settings

    def _write_settings(self, settings: AppSettings) -> None:
        scrubbed = settings.model_copy(update={"hf_token": ""})
        self.settings_file.write_text(
            json.dumps(scrubbed.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def get_settings(self) -> AppSettings:
        with self._lock:
            return self._settings.model_copy(deep=True)

    def get_settings_masked(self) -> AppSettings:
        with self._lock:
            masked = self._settings.model_copy(deep=True)
        masked.hf_token = mask_secret(masked.hf_token)
        return masked

    def save_settings(self, settings: AppSettings) -> AppSettings:
        with self._lock:
            incoming_token = settings.hf_token
            if incoming_token == CLEAR_SECRET_SENTINEL:
                self._secrets.delete_secret("hf_token")
                resolved_token = ""
            elif is_masked_or_empty(incoming_token):
                resolved_token = self._settings.hf_token
            else:
                resolved_token = incoming_token.strip()
                self._secrets.set_secret("hf_token", resolved_token)

            self._settings = settings.model_copy(deep=True)
            self._settings.hf_token = resolved_token
            self._write_settings(self._settings)
            return self._settings.model_copy(deep=True)

    def add_folder(self, path: str, label: str = "") -> AppSettings:
        norm_new = str(Path(path)).rstrip("\\/")
        with self._lock:
            for f in self._settings.model_folders:
                if f.path.rstrip("\\/").lower() == norm_new.lower():
                    f.enabled = True
                    if label:
                        f.label = label
                    self._write_settings(self._settings)
                    return self._settings.model_copy(deep=True)
            lbl = label.strip() or Path(norm_new).name or norm_new
            self._settings.model_folders.append(ModelFolder(path=norm_new, label=lbl, enabled=True))
            self._write_settings(self._settings)
            return self._settings.model_copy(deep=True)

    def remove_folder(self, path: str) -> AppSettings:
        target = path.rstrip("\\/").lower()
        with self._lock:
            self._settings.model_folders = [
                f for f in self._settings.model_folders if f.path.rstrip("\\/").lower() != target
            ]
            self._write_settings(self._settings)
            return self._settings.model_copy(deep=True)

    def _load_presets(self) -> list[ModelPreset]:
        if not self.presets_file.exists():
            return []
        try:
            raw = json.loads(self.presets_file.read_text(encoding="utf-8"))
            return [ModelPreset.model_validate(item) for item in raw]
        except Exception:
            return []

    def _write_presets(self) -> None:
        self.presets_file.write_text(
            json.dumps([p.model_dump(mode="json") for p in self._presets], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def list_presets(self) -> list[ModelPreset]:
        with self._lock:
            return [p.model_copy(deep=True) for p in self._presets]

    def save_preset(self, name: str, config: LaunchConfig, preset_id: Optional[str] = None) -> ModelPreset:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            if preset_id:
                for idx, p in enumerate(self._presets):
                    if p.id == preset_id:
                        updated = ModelPreset(
                            id=preset_id,
                            name=name,
                            engine=config.engine,
                            model_path=config.model_path,
                            config=config,
                            updated_at=now,
                        )
                        self._presets[idx] = updated
                        self._write_presets()
                        return updated.model_copy(deep=True)
            # Also match by same name + engine if preset_id absent
            for idx, p in enumerate(self._presets):
                if p.name.lower() == name.strip().lower() and p.engine == config.engine:
                    updated = ModelPreset(
                        id=p.id,
                        name=name.strip(),
                        engine=config.engine,
                        model_path=config.model_path,
                        config=config,
                        updated_at=now,
                    )
                    self._presets[idx] = updated
                    self._write_presets()
                    return updated.model_copy(deep=True)

            created = ModelPreset(
                id=uuid.uuid4().hex[:10],
                name=name.strip(),
                engine=config.engine,
                model_path=config.model_path,
                config=config,
                updated_at=now,
            )
            self._presets.append(created)
            self._write_presets()
            return created.model_copy(deep=True)

    def delete_preset(self, preset_id: str) -> bool:
        with self._lock:
            before = len(self._presets)
            self._presets = [p for p in self._presets if p.id != preset_id]
            if len(self._presets) != before:
                self._write_presets()
                return True
            return False
