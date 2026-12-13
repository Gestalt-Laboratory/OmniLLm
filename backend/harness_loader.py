"""Bootstrap and runtime overlay manager for the embedded MicroHarness module.

This module uses ONLY Python stdlib so it can run from `backend.__init__`
before any third-party package or `micro_harness` submodule is imported.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tarfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Literal, Optional

ROOT_DIR = Path(__file__).resolve().parents[1]
SUBMODULE_DIR = ROOT_DIR / "external" / "MicroHarness"

_VERSION_RE = re.compile(r'APP_VERSION\s*=\s*["\']([^"\']+)["\']')
_SAFE_VER_RE = re.compile(r"^[0-9A-Za-z._-]+$")


@dataclass(frozen=True)
class HarnessRuntimeInfo:
    """Resolved location and version metadata for the active MicroHarness runtime."""

    version: str
    source: Literal["overlay", "bundled", "submodule"]
    root_dir: Path
    package_dir: Path
    ui_dir: Path
    bundled_version: str


def _is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def _bundle_root() -> Path:
    return Path(getattr(sys, "_MEIPASS", ROOT_DIR))


def _default_data_dir() -> Path:
    if _is_frozen():
        if sys.platform == "win32":
            local_app = Path(os.environ.get("LOCALAPPDATA", Path.home()))
            return local_app / "OmniLLm" / "data"
        if sys.platform == "darwin":
            return Path.home() / "Library" / "Application Support" / "OmniLLm" / "data"
        xdg_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
        return xdg_data / "omnillm" / "data"
    return ROOT_DIR / "data"


def parse_semver(tag: str) -> tuple[int, int, int]:
    """Parse a semantic version string like '1.0.3' or 'v1.0.3' into `(major, minor, patch)`."""
    raw = (tag or "").strip().lstrip("vV")
    core = raw.split("-", 1)[0].split("+", 1)[0]
    nums = [int(p) for p in re.findall(r"\d+", core)[:3]]
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def _read_version_from_package(pkg_dir: Path) -> str:
    ver_file = pkg_dir / "version.py"
    if not ver_file.is_file():
        return "0.0.0"
    try:
        text = ver_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "0.0.0"
    m = _VERSION_RE.search(text)
    return m.group(1).strip() if m else "0.0.0"


def resolve_harness_runtime(data_dir: Optional[Path] = None) -> HarnessRuntimeInfo:
    """Resolve whether MicroHarness loads from a newer overlay, bundled frozen copy, or git submodule."""
    target_data = Path(data_dir) if data_dir is not None else _default_data_dir()
    bundled_root = _bundle_root() / "micro_harness_bundled"
    if _is_frozen() and (bundled_root / "micro_harness" / "__init__.py").is_file():
        base_source: Literal["bundled", "submodule"] = "bundled"
        base_root = bundled_root
    elif (bundled_root / "micro_harness" / "__init__.py").is_file() and not (
        SUBMODULE_DIR / "micro_harness" / "__init__.py"
    ).is_file():
        base_source = "bundled"
        base_root = bundled_root
    else:
        base_source = "submodule"
        base_root = SUBMODULE_DIR

    base_pkg = base_root / "micro_harness"
    base_ui = base_root / "frontend" / "dist"
    base_ver = _read_version_from_package(base_pkg)

    runtime_dir = (target_data / "micro_harness_runtime").resolve()
    active_file = runtime_dir / "active.json"
    if active_file.is_file():
        try:
            meta = json.loads(active_file.read_text(encoding="utf-8"))
            rel_dir = str(meta.get("dir") or "").strip()
            if rel_dir:
                overlay_root = (runtime_dir / rel_dir).resolve()
                overlay_pkg = overlay_root / "micro_harness"
                overlay_ui = overlay_root / "frontend" / "dist"
                if (
                    overlay_root.is_relative_to(runtime_dir)
                    and (overlay_pkg / "__init__.py").is_file()
                    and (overlay_pkg / "version.py").is_file()
                    and (overlay_ui / "index.html").is_file()
                ):
                    overlay_ver = _read_version_from_package(overlay_pkg)
                    if parse_semver(overlay_ver) > parse_semver(base_ver):
                        return HarnessRuntimeInfo(
                            version=overlay_ver,
                            source="overlay",
                            root_dir=overlay_root,
                            package_dir=overlay_pkg,
                            ui_dir=overlay_ui,
                            bundled_version=base_ver,
                        )
        except Exception:
            pass

    return HarnessRuntimeInfo(
        version=base_ver,
        source=base_source,
        root_dir=base_root,
        package_dir=base_pkg,
        ui_dir=base_ui,
        bundled_version=base_ver,
    )


def bootstrap_micro_harness(data_dir: Optional[Path] = None) -> HarnessRuntimeInfo:
    """Ensure the active `micro_harness` runtime directory is first on `sys.path`."""
    info = resolve_harness_runtime(data_dir=data_dir)
    if not (info.package_dir / "__init__.py").is_file():
        raise RuntimeError(
            "No se encontró el submódulo de MicroHarness en "
            f"{info.package_dir}. Ejecuta `git submodule update --init --recursive` e inténtalo de nuevo."
        )

    root_str = str(info.root_dir)
    managed_markers = (
        str(SUBMODULE_DIR),
        str(_bundle_root() / "micro_harness_bundled"),
        "micro_harness_runtime",
    )
    sys.path[:] = [p for p in sys.path if not any(m in p for m in managed_markers)]
    sys.path.insert(0, root_str)
    return info


def _validate_tar_members(tar: tarfile.TarFile, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    for member in tar.getmembers():
        if member.issym() or member.islnk() or member.ischr() or member.isblk() or member.isfifo() or member.isdev():
            raise ValueError(f"Tipo de entrada no permitido en paquete MicroHarness: {member.name!r}")
        raw_name = member.name.replace("\\", "/")
        posix = PurePosixPath(raw_name)
        if posix.is_absolute() or ".." in posix.parts:
            raise ValueError(f"Ruta inválida en paquete MicroHarness: {member.name!r}")
        target = (dest_resolved / Path(*posix.parts)).resolve()
        if target != dest_resolved and not target.is_relative_to(dest_resolved):
            raise ValueError(f"Ruta escapa del directorio de destino: {member.name!r}")


def install_runtime_bundle(tar_path: Path, expected_version: str, data_dir: Path) -> tuple[bool, str]:
    """Verify and install a downloaded `MicroHarness-runtime-<ver>.tar.gz` overlay.

    Returns `(should_shutdown_app, status_message)` compatible with `UpdateManager.custom_installer`.
    """
    clean_ver = (expected_version or "").strip().lstrip("vV")
    if not clean_ver or not _SAFE_VER_RE.fullmatch(clean_ver) or clean_ver in (".", ".."):
        raise ValueError(f"Versión de runtime inválida: {expected_version!r}")

    runtime_dir = (Path(data_dir) / "micro_harness_runtime").resolve()
    versions_dir = runtime_dir / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = runtime_dir / f".staging-{clean_ver}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    try:
        with tarfile.open(tar_path, "r:gz") as tar:
            _validate_tar_members(tar, staging_dir)
            try:
                tar.extractall(path=staging_dir, filter="data")
            except TypeError:
                tar.extractall(path=staging_dir)

        pkg_dir = staging_dir / "micro_harness"
        ui_index = staging_dir / "frontend" / "dist" / "index.html"
        if not (pkg_dir / "__init__.py").is_file() or not (pkg_dir / "version.py").is_file():
            raise ValueError("El paquete runtime no contiene el módulo micro_harness válido.")
        if not ui_index.is_file():
            raise ValueError("El paquete runtime no contiene frontend/dist/index.html compilado.")

        actual_ver = _read_version_from_package(pkg_dir)
        if actual_ver == "0.0.0":
            actual_ver = clean_ver
        if not _SAFE_VER_RE.fullmatch(actual_ver) or actual_ver in (".", ".."):
            raise ValueError(f"Versión declarada inválida en paquete runtime: {actual_ver!r}")

        target_dir = (versions_dir / actual_ver).resolve()
        if not target_dir.is_relative_to(versions_dir):
            raise ValueError("Directorio de destino fuera de versions/")
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.move(str(staging_dir), str(target_dir))

        active_payload = {
            "version": actual_ver,
            "dir": f"versions/{actual_ver}",
            "installed_at": datetime.now(timezone.utc).isoformat(),
        }
        tmp_active = runtime_dir / "active.json.tmp"
        tmp_active.write_text(json.dumps(active_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_active, runtime_dir / "active.json")
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    return False, f"MicroHarness v{actual_ver} instalado. Reinicia OmniLLm para activar el motor actualizado."
