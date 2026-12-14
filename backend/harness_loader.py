"""Bootstrap and runtime overlay manager for the embedded MicroHarness module.

This module uses ONLY Python stdlib so it can run from `backend.__init__`
before any third-party package or `micro_harness` submodule is imported.
"""
from __future__ import annotations

import hashlib
import hmac
import importlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Optional

ROOT_DIR = Path(__file__).resolve().parents[1]
SUBMODULE_DIR = ROOT_DIR / "external" / "MicroHarness"

MICROHARNESS_MIN_VERSION = "1.0.4"
MICROHARNESS_MAX_EXCLUSIVE_VERSION = "1.1.0"

_VERSION_RE = re.compile(r'APP_VERSION\s*=\s*["\']([^"\']+)["\']')
_SAFE_VER_RE = re.compile(r"^[0-9A-Za-z._-]+$")
_STARTUP_WARNING: Optional[str] = None
_LOG = logging.getLogger(__name__)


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


def is_compatible_harness_version(version: str) -> bool:
    """Return True iff *version* falls inside `[MICROHARNESS_MIN_VERSION, MICROHARNESS_MAX_EXCLUSIVE_VERSION)`."""
    clean = (version or "").strip().lstrip("vV")
    if not clean or not _SAFE_VER_RE.fullmatch(clean):
        return False
    sv = parse_semver(clean)
    return parse_semver(MICROHARNESS_MIN_VERSION) <= sv < parse_semver(MICROHARNESS_MAX_EXCLUSIVE_VERSION)


def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 256), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _is_ignored_runtime_path(rel_parts: tuple[str, ...]) -> bool:
    if "__pycache__" in rel_parts:
        return True
    last = rel_parts[-1] if rel_parts else ""
    return last.endswith((".pyc", ".pyo"))


def _compute_tree_hashes(root_dir: Path) -> dict[str, str]:
    """Walk *root_dir* and return sorted `{rel_posix: sha256}`, refusing any symlinks."""
    root_res = root_dir.resolve()
    hashes: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root_dir, topdown=True, followlinks=False):
        cur = Path(dirpath)
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            dp = cur / d
            if dp.is_symlink():
                raise ValueError(f"Enlace simbólico no permitido en overlay: {dp}")
            if d == "__pycache__":
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fn in sorted(filenames):
            fp = cur / fn
            if fp.is_symlink():
                raise ValueError(f"Archivo simbólico no permitido en overlay: {fp}")
            rel = fp.relative_to(root_dir)
            if _is_ignored_runtime_path(rel.parts):
                continue
            if not fp.resolve().is_relative_to(root_res):
                raise ValueError(f"Archivo fuera del overlay: {fp}")
            hashes[rel.as_posix()] = _compute_file_sha256(fp)
    return dict(sorted(hashes.items()))


def _compute_tree_digest(files_map: dict[str, str]) -> str:
    canonical = json.dumps(files_map, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest().lower()


def _read_manifest_version(root_dir: Path) -> Optional[str]:
    mf = root_dir / "manifest.json"
    if not mf.is_file() or mf.is_symlink():
        return None
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    ver = str(data.get("version") or "").strip().lstrip("vV")
    return ver or None


def _broken_file(data_dir: Path) -> Path:
    return (Path(data_dir) / "micro_harness_runtime" / "broken.json").resolve()


def is_overlay_broken(data_dir: Path, version: str) -> bool:
    bf = _broken_file(data_dir)
    if not bf.is_file():
        return False
    try:
        data = json.loads(bf.read_text(encoding="utf-8"))
        return str(version).lstrip("vV") in data
    except Exception:
        return False


def mark_overlay_broken(data_dir: Path, version: str, reason: str) -> None:
    clean_ver = str(version or "").strip().lstrip("vV")
    runtime_dir = (Path(data_dir) / "micro_harness_runtime").resolve()
    runtime_dir.mkdir(parents=True, exist_ok=True)
    bf = runtime_dir / "broken.json"
    existing: dict[str, Any] = {}
    if bf.is_file():
        try:
            loaded = json.loads(bf.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:
            existing = {}
    existing[clean_ver] = {
        "reason": str(reason)[:500],
        "marked_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp = runtime_dir / "broken.json.tmp"
    tmp.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, bf)

    active_file = runtime_dir / "active.json"
    if active_file.is_file():
        try:
            meta = json.loads(active_file.read_text(encoding="utf-8"))
            if str(meta.get("version") or "").lstrip("vV") == clean_ver:
                active_file.unlink(missing_ok=True)
        except Exception:
            pass


def get_harness_startup_warning() -> Optional[str]:
    return _STARTUP_WARNING


def _validate_runtime_api(mod: Any) -> None:
    for sym in ("AgentHarness", "EndpointInfo"):
        if not hasattr(mod, sym):
            raise ImportError(f"micro_harness no exporta `{sym}`")
    lo = importlib.import_module("micro_harness.local_only")
    if not hasattr(lo, "LocalOnlyMiddleware"):
        raise ImportError("micro_harness.local_only no exporta `LocalOnlyMiddleware`")
    rt = importlib.import_module("micro_harness.router")
    if not hasattr(rt, "create_agent_router"):
        raise ImportError("micro_harness.router no exporta `create_agent_router`")
    up = importlib.import_module("micro_harness.updater")
    for sym in ("UpdateManager", "create_updates_router", "select_runtime_bundle_asset"):
        if not hasattr(up, sym):
            raise ImportError(f"micro_harness.updater no exporta `{sym}`")
    ver = importlib.import_module("micro_harness.version")
    for sym in ("APP_VERSION", "GITHUB_REPO"):
        if not hasattr(ver, sym):
            raise ImportError(f"micro_harness.version no exporta `{sym}`")


def probe_overlay_import(overlay_root: Path) -> tuple[bool, str]:
    """Verify overlay runtime imports cleanly before activating it."""
    pkg_dir = overlay_root / "micro_harness"
    if _is_frozen():
        for pyf in sorted(pkg_dir.rglob("*.py")):
            try:
                compile(pyf.read_text(encoding="utf-8"), str(pyf), "exec")
            except Exception as exc:
                return False, f"Error de sintaxis/compilación en {pyf.name}: {exc}"
        return True, ""

    probe_code = (
        "import importlib, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "mh = importlib.import_module('micro_harness')\n"
        "assert hasattr(mh, 'AgentHarness') and hasattr(mh, 'EndpointInfo')\n"
        "assert hasattr(importlib.import_module('micro_harness.local_only'), 'LocalOnlyMiddleware')\n"
        "assert hasattr(importlib.import_module('micro_harness.router'), 'create_agent_router')\n"
        "up = importlib.import_module('micro_harness.updater')\n"
        "for s in ('UpdateManager', 'create_updates_router', 'select_runtime_bundle_asset'):\n"
        "    assert hasattr(up, s)\n"
        "ver = importlib.import_module('micro_harness.version')\n"
        "assert hasattr(ver, 'APP_VERSION') and hasattr(ver, 'GITHUB_REPO')\n"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", probe_code, str(overlay_root)],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except Exception as exc:
        return False, str(exc)
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or f"código {res.returncode}").strip()
        return False, detail[-400:]
    return True, ""


def verify_overlay_integrity(overlay_root: Path, meta: dict[str, Any]) -> tuple[bool, str]:
    """Re-verify version identity, manifest, tree files, and SHA-256 checksums at startup."""
    meta_ver = str(meta.get("version") or "").strip().lstrip("vV")
    expected_files = meta.get("files")
    expected_tree_sha = str(meta.get("tree_sha256") or "").strip().lower()
    if not meta_ver or not isinstance(expected_files, dict) or not expected_files or not expected_tree_sha:
        return False, "Metadatos de integridad incompletos o ausentes en active.json."

    pkg_ver = _read_version_from_package(overlay_root / "micro_harness").lstrip("vV")
    if pkg_ver != meta_ver:
        return False, f"La versión de version.py ({pkg_ver}) no coincide con active.json ({meta_ver})."

    manifest_ver = _read_manifest_version(overlay_root)
    if manifest_ver is None or manifest_ver != meta_ver:
        return False, f"manifest.json ausente o su versión ({manifest_ver}) no coincide con ({meta_ver})."

    try:
        actual_files = _compute_tree_hashes(overlay_root)
    except Exception as exc:
        return False, str(exc)

    expected_norm = {str(k): str(v).lower() for k, v in expected_files.items()}
    if set(actual_files.keys()) != set(expected_norm.keys()):
        return False, "La lista de archivos del overlay difiere del manifiesto verificado."
    for rel, exp_hash in expected_norm.items():
        if not hmac.compare_digest(actual_files[rel], exp_hash):
            return False, f"Hash SHA-256 modificado en {rel}."
    if not hmac.compare_digest(_compute_tree_digest(actual_files), expected_tree_sha):
        return False, "Digest global del overlay modificado."
    return True, ""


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
                    and not overlay_root.is_symlink()
                    and not overlay_pkg.is_symlink()
                    and (overlay_pkg / "__init__.py").is_file()
                    and (overlay_pkg / "version.py").is_file()
                    and (overlay_ui / "index.html").is_file()
                ):
                    overlay_ver = _read_version_from_package(overlay_pkg)
                    if (
                        is_compatible_harness_version(overlay_ver)
                        and not is_overlay_broken(target_data, overlay_ver)
                        and verify_overlay_integrity(overlay_root, meta)[0]
                        and parse_semver(overlay_ver) > parse_semver(base_ver)
                    ):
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


def load_micro_harness_with_fallback(
    data_dir: Optional[Path] = None,
) -> tuple[HarnessRuntimeInfo, Optional[str]]:
    """Load `micro_harness` from active runtime, falling back to bundled/submodule if broken."""
    global _STARTUP_WARNING
    target_data = Path(data_dir) if data_dir is not None else _default_data_dir()
    info = bootstrap_micro_harness(data_dir=target_data)
    try:
        for mod_name in list(sys.modules):
            if mod_name == "micro_harness" or mod_name.startswith("micro_harness."):
                sys.modules.pop(mod_name, None)
        importlib.invalidate_caches()
        mod = importlib.import_module("micro_harness")
        _validate_runtime_api(mod)
        return info, _STARTUP_WARNING
    except Exception as exc:
        if info.source != "overlay":
            raise
        reason = f"{type(exc).__name__}: {exc}"
        mark_overlay_broken(target_data, info.version, reason)
        for mod_name in list(sys.modules):
            if mod_name == "micro_harness" or mod_name.startswith("micro_harness."):
                sys.modules.pop(mod_name, None)
        importlib.invalidate_caches()
        fallback = bootstrap_micro_harness(data_dir=target_data)
        mod = importlib.import_module("micro_harness")
        _validate_runtime_api(mod)
        warning = (
            f"Overlay de MicroHarness v{info.version} incompatible o dañado ({reason}); "
            f"restaurado automáticamente a v{fallback.version} ({fallback.source})."
        )
        _STARTUP_WARNING = warning
        _LOG.warning("%s", warning)
        return fallback, warning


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
    if not is_compatible_harness_version(clean_ver):
        raise ValueError(
            f"MicroHarness v{clean_ver} es incompatible con esta versión de OmniLLm "
            f"(rango compatible: >={MICROHARNESS_MIN_VERSION},<{MICROHARNESS_MAX_EXCLUSIVE_VERSION})."
        )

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

        manifest_ver = _read_manifest_version(staging_dir)
        if manifest_ver is None:
            raise ValueError("El paquete runtime no incluye manifest.json válido.")
        if manifest_ver != clean_ver:
            raise ValueError(
                f"La versión de manifest.json ({manifest_ver}) no coincide con el tag ({clean_ver})."
            )

        actual_ver = _read_version_from_package(pkg_dir).lstrip("vV")
        if actual_ver != clean_ver:
            raise ValueError(
                f"La versión de version.py ({actual_ver}) no coincide con el tag de la release ({clean_ver})."
            )

        ok_probe, probe_err = probe_overlay_import(staging_dir)
        if not ok_probe:
            raise ValueError(
                f"El runtime MicroHarness v{clean_ver} falló la comprobación de importación: {probe_err}"
            )

        bundle_sha256 = _compute_file_sha256(tar_path)
        target_dir = (versions_dir / actual_ver).resolve()
        if not target_dir.is_relative_to(versions_dir):
            raise ValueError("Directorio de destino fuera de versions/")
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.move(str(staging_dir), str(target_dir))

        files_map = _compute_tree_hashes(target_dir)
        tree_sha256 = _compute_tree_digest(files_map)

        active_payload = {
            "version": actual_ver,
            "dir": f"versions/{actual_ver}",
            "bundle_sha256": bundle_sha256,
            "tree_sha256": tree_sha256,
            "files": files_map,
            "installed_at": datetime.now(timezone.utc).isoformat(),
        }
        tmp_active = runtime_dir / "active.json.tmp"
        tmp_active.write_text(json.dumps(active_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        if os.name != "nt":
            try:
                os.chmod(tmp_active, 0o600)
            except OSError:
                pass
        os.replace(tmp_active, runtime_dir / "active.json")
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    return False, f"MicroHarness v{actual_ver} instalado. Reinicia OmniLLm para activar el motor actualizado."
