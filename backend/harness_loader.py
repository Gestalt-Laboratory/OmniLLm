"""Bootstrap and runtime overlay manager for the embedded MicroHarness module.

This module uses ONLY Python stdlib so it can run from `backend.__init__`
before any third-party package or `micro_harness` submodule is imported.
"""
from __future__ import annotations

import base64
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

# Base64-encoded 32-byte Ed25519 public key matching MicroHarness release signing key.
RELEASE_SIGNING_PUBLIC_KEY_B64 = "/hpqx/+oVHv/ZkrZUniLszFu/PhMhfm+GXIUq/mb8A8="

# Pure-Python RFC 8032 Ed25519 verification constants (keeps harness_loader stdlib-only).
_ED_Q = (1 << 255) - 19
_ED_L = (1 << 252) + 27742317777372353535851937790883648493
_ED_D = (-121665 * pow(121666, _ED_Q - 2, _ED_Q)) % _ED_Q
_ED_I = pow(2, (_ED_Q - 1) // 4, _ED_Q)


def _ed_xrecover(y: int) -> int:
    xx = (y * y - 1) * pow(_ED_D * y * y + 1, _ED_Q - 2, _ED_Q) % _ED_Q
    x = pow(xx, (_ED_Q + 3) // 8, _ED_Q)
    if (x * x - xx) % _ED_Q != 0:
        x = (x * _ED_I) % _ED_Q
    if x & 1:
        x = _ED_Q - x
    return x


_ED_BY = (4 * pow(5, _ED_Q - 2, _ED_Q)) % _ED_Q
_ED_BX = _ed_xrecover(_ED_BY)
_ED_B = (_ED_BX, _ED_BY, 1, (_ED_BX * _ED_BY) % _ED_Q)


def _ed_add(p: tuple[int, int, int, int], q: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = ((y1 - x1) * (y2 - x2)) % _ED_Q
    b = ((y1 + x1) * (y2 + x2)) % _ED_Q
    c = (2 * t1 * t2 * _ED_D) % _ED_Q
    d = (2 * z1 * z2) % _ED_Q
    e = (b - a) % _ED_Q
    f = (d - c) % _ED_Q
    g = (d + c) % _ED_Q
    h = (b + a) % _ED_Q
    return ((e * f) % _ED_Q, (g * h) % _ED_Q, (f * g) % _ED_Q, (e * h) % _ED_Q)


def _ed_scalarmult(p: tuple[int, int, int, int], e: int) -> tuple[int, int, int, int]:
    acc = (0, 1, 1, 0)
    cur = p
    while e > 0:
        if e & 1:
            acc = _ed_add(acc, cur)
        cur = _ed_add(cur, cur)
        e >>= 1
    return acc


def _ed_decode_point(raw: bytes) -> Optional[tuple[int, int, int, int]]:
    if len(raw) != 32:
        return None
    y = int.from_bytes(raw, "little") & ((1 << 255) - 1)
    sign = raw[31] >> 7
    if y >= _ED_Q:
        return None
    xx = (y * y - 1) * pow(_ED_D * y * y + 1, _ED_Q - 2, _ED_Q) % _ED_Q
    if xx == 0:
        if sign:
            return None
        x = 0
    else:
        x = pow(xx, (_ED_Q + 3) // 8, _ED_Q)
        if (x * x - xx) % _ED_Q != 0:
            x = (x * _ED_I) % _ED_Q
        if (x * x - xx) % _ED_Q != 0:
            return None
        if (x & 1) != sign:
            x = _ED_Q - x
    return (x, y, 1, (x * y) % _ED_Q)


def verify_ed25519_signature(message: bytes, signature: bytes, public_key: bytes) -> bool:
    """Verify an RFC 8032 Ed25519 signature using pure Python."""
    if len(signature) != 64 or len(public_key) != 32:
        return False
    a_pt = _ed_decode_point(public_key)
    r_bytes = signature[:32]
    r_pt = _ed_decode_point(r_bytes)
    s_int = int.from_bytes(signature[32:], "little")
    if a_pt is None or r_pt is None or s_int >= _ED_L:
        return False
    h = int.from_bytes(hashlib.sha512(r_bytes + public_key + message).digest(), "little") % _ED_L
    lhs = _ed_scalarmult(_ED_B, s_int)
    rhs = _ed_add(r_pt, _ed_scalarmult(a_pt, h))
    x1, y1, z1, _ = lhs
    x2, y2, z2, _ = rhs
    return (x1 * z2 - x2 * z1) % _ED_Q == 0 and (y1 * z2 - y2 * z1) % _ED_Q == 0


def _get_release_public_key_b64() -> str:
    return os.environ.get("OMNILLM_UPDATE_PUBKEY", "").strip() or RELEASE_SIGNING_PUBLIC_KEY_B64


def _decode_ed25519_signature(sig_raw: bytes) -> bytes:
    if len(sig_raw) == 64:
        return sig_raw
    return base64.b64decode(sig_raw.decode("utf-8").strip())


def _parse_sha256sums(content: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in (content or "").splitlines():
        clean = line.strip()
        if not clean or clean.startswith("#"):
            continue
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", clean)
        if m:
            out[Path(m.group(2).strip()).name] = m.group(1).lower()
    return out


def _verify_signed_bundle(
    sums_bytes: bytes,
    sig_raw: bytes,
    bundle_path: Path,
    expected_version: str,
) -> tuple[bool, str]:
    """Verify Ed25519 signature of SHA256SUMS and confirm *bundle_path* hash matches."""
    if not sums_bytes or not sig_raw:
        return False, "Faltan SHA256SUMS o SHA256SUMS.sig para verificar el runtime."
    try:
        pk_bytes = base64.b64decode(_get_release_public_key_b64().strip())
        sig_bytes = _decode_ed25519_signature(sig_raw)
    except Exception:
        return False, "Formato inválido en firma Ed25519 o clave pública."
    if not verify_ed25519_signature(sums_bytes, sig_bytes, pk_bytes):
        return False, "Firma Ed25519 inválida en SHA256SUMS.sig."

    sums_map = _parse_sha256sums(sums_bytes.decode("utf-8", errors="replace"))
    asset_name = f"MicroHarness-runtime-{expected_version}.tar.gz"
    expected_hash = sums_map.get(asset_name, "")
    if not expected_hash:
        return False, f"SHA256SUMS firmado no contiene un hash para {asset_name}."

    actual_hash = _compute_file_sha256(bundle_path)
    if not hmac.compare_digest(actual_hash, expected_hash):
        return False, f"El paquete {asset_name} no coincide con el hash firmado en SHA256SUMS."
    return True, ""


def _compute_tar_tree_hashes(tar_path: Path, expected_version: str, scratch_dest: Path) -> dict[str, str]:
    """Return `{rel_posix: sha256}` from inside a verified runtime `.tar.gz` archive."""
    hashes: dict[str, str] = {}
    manifest_ver: Optional[str] = None
    pkg_ver: Optional[str] = None

    with tarfile.open(tar_path, "r:gz") as tar:
        _validate_tar_members(tar, scratch_dest)
        for member in tar.getmembers():
            if not member.isfile():
                continue
            posix = PurePosixPath(member.name.replace("\\", "/"))
            rel_key = posix.as_posix()
            if rel_key in ("", "."):
                continue
            if _is_ignored_runtime_path(posix.parts):
                continue
            if rel_key in hashes:
                raise ValueError(f"Entrada duplicada en paquete MicroHarness: {rel_key!r}")
            fh = tar.extractfile(member)
            if fh is None:
                raise ValueError(f"No se pudo leer miembro del paquete: {rel_key!r}")
            with fh:
                data = fh.read()
            hashes[rel_key] = hashlib.sha256(data).hexdigest().lower()
            if rel_key == "manifest.json":
                try:
                    m_data = json.loads(data.decode("utf-8"))
                    if isinstance(m_data, dict):
                        manifest_ver = str(m_data.get("version") or "").strip().lstrip("vV") or None
                except Exception:
                    manifest_ver = None
            elif rel_key == "micro_harness/version.py":
                m_ver = _VERSION_RE.search(data.decode("utf-8", errors="replace"))
                pkg_ver = m_ver.group(1).strip().lstrip("vV") if m_ver else None

    if manifest_ver != expected_version:
        raise ValueError(
            f"La versión de manifest.json en el bundle ({manifest_ver}) no coincide con ({expected_version})."
        )
    if pkg_ver != expected_version:
        raise ValueError(
            f"La versión de version.py en el bundle ({pkg_ver}) no coincide con ({expected_version})."
        )
    return dict(sorted(hashes.items()))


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
    # Where the Plataforma (or anyone embedding OmniLLm) keeps its data; it wins over every default.
    override = os.environ.get("OMNILLM_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser()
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


def _purge_bytecode(root_dir: Path) -> None:
    """Delete the overlay's compiled files: they are not in the signed bundle, the comparison skips them and Python
    runs them instead of the signed source (a ``.pyc`` by unchecked hash is never compared with its ``.py``)."""
    for dirpath, dirnames, filenames in os.walk(root_dir, topdown=True, followlinks=False):
        for name in [d for d in dirnames if d == "__pycache__"]:
            dirnames.remove(name)
            shutil.rmtree(Path(dirpath) / name)  # a link raises: the overlay is refused
        for name in filenames:
            if name.endswith((".pyc", ".pyo")):
                (Path(dirpath) / name).unlink()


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


def _write_private_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(data)
    if os.name != "nt":
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
    os.replace(tmp, path)


def verify_overlay_integrity(
    overlay_root: Path,
    meta: dict[str, Any],
    runtime_dir: Optional[Path] = None,
) -> tuple[bool, str]:
    """Verify Ed25519 signature of SHA256SUMS, signed bundle hash, and extracted tree vs signed tar."""
    meta_ver = str(meta.get("version") or "").strip().lstrip("vV")
    if not meta_ver or not is_compatible_harness_version(meta_ver):
        return False, f"Versión de runtime inválida o incompatible en active.json: {meta_ver!r}."

    base_runtime = (
        runtime_dir.resolve()
        if runtime_dir is not None
        else (overlay_root.parent.parent if overlay_root.parent.name == "versions" else overlay_root.parent).resolve()
    )
    bundle_dir = (base_runtime / "bundles" / meta_ver).resolve()
    bundle_name = f"MicroHarness-runtime-{meta_ver}.tar.gz"
    bundle_path = bundle_dir / bundle_name
    sums_path = bundle_dir / "SHA256SUMS"
    sig_path = bundle_dir / "SHA256SUMS.sig"

    for p in (bundle_dir, bundle_path, sums_path, sig_path):
        if p.is_symlink() or not p.is_relative_to(base_runtime):
            return False, f"Ruta de firma o bundle inválida o simbólica: {p.name}."
    if not sums_path.is_file() or not sig_path.is_file():
        return False, "Falta SHA256SUMS o SHA256SUMS.sig para verificar la firma del overlay."
    if not bundle_path.is_file():
        return False, f"Falta el bundle firmado {bundle_name}."

    try:
        sums_bytes = sums_path.read_bytes()
        sig_raw = sig_path.read_bytes()
    except OSError as exc:
        return False, f"No se pudo leer la firma del overlay: {exc}"

    ok_sig, sig_err = _verify_signed_bundle(sums_bytes, sig_raw, bundle_path, meta_ver)
    if not ok_sig:
        return False, sig_err

    pkg_ver = _read_version_from_package(overlay_root / "micro_harness").lstrip("vV")
    if pkg_ver != meta_ver:
        return False, f"La versión de version.py ({pkg_ver}) no coincide con active.json ({meta_ver})."

    manifest_ver = _read_manifest_version(overlay_root)
    if manifest_ver is None or manifest_ver != meta_ver:
        return False, f"manifest.json ausente o su versión ({manifest_ver}) no coincide con ({meta_ver})."

    try:
        _purge_bytecode(overlay_root)
        signed_files = _compute_tar_tree_hashes(bundle_path, meta_ver, overlay_root)
        actual_files = _compute_tree_hashes(overlay_root)
    except Exception as exc:
        return False, str(exc)

    if set(actual_files.keys()) != set(signed_files.keys()):
        return False, "La lista de archivos del overlay difiere del bundle firmado."
    for rel, exp_hash in signed_files.items():
        if not hmac.compare_digest(actual_files[rel], exp_hash):
            return False, f"Hash SHA-256 modificado respecto al bundle firmado en {rel}."

    expected_tree_sha = str(meta.get("tree_sha256") or "").strip().lower()
    if expected_tree_sha and not hmac.compare_digest(_compute_tree_digest(actual_files), expected_tree_sha):
        return False, "Digest global del overlay modificado respecto a active.json."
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
    """Resolve whether MicroHarness loads from a newer signed overlay, bundled copy, or submodule."""
    global _STARTUP_WARNING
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
    rejection_reason = ""
    rejected_ver = ""

    if active_file.is_symlink():
        rejection_reason = "active.json no puede ser un enlace simbólico."
    elif active_file.is_file():
        try:
            meta = json.loads(active_file.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise ValueError("active.json no contiene un objeto JSON válido.")
            meta_ver = str(meta.get("version") or "").strip().lstrip("vV")
            rejected_ver = meta_ver
            rel_dir = str(meta.get("dir") or "").strip()
            expected_rel = f"versions/{meta_ver}" if meta_ver else ""
            if not meta_ver or not rel_dir or rel_dir != expected_rel:
                rejection_reason = "Ruta o versión inválida en active.json."
            else:
                overlay_root = (runtime_dir / rel_dir).resolve()
                overlay_pkg = overlay_root / "micro_harness"
                overlay_ui = overlay_root / "frontend" / "dist"
                if (
                    not overlay_root.is_relative_to(runtime_dir)
                    or overlay_root.is_symlink()
                    or overlay_pkg.is_symlink()
                    or not (overlay_pkg / "__init__.py").is_file()
                    or not (overlay_pkg / "version.py").is_file()
                    or not (overlay_ui / "index.html").is_file()
                ):
                    rejection_reason = "Estructura del overlay inválida o con enlaces simbólicos."
                else:
                    overlay_ver = _read_version_from_package(overlay_pkg)
                    rejected_ver = overlay_ver
                    if not is_compatible_harness_version(overlay_ver):
                        rejection_reason = f"Versión de overlay incompatible ({overlay_ver})."
                    elif is_overlay_broken(target_data, overlay_ver):
                        rejection_reason = f"Overlay v{overlay_ver} marcado como dañado."
                    else:
                        ok_integrity, integrity_err = verify_overlay_integrity(
                            overlay_root, meta, runtime_dir=runtime_dir
                        )
                        if not ok_integrity:
                            rejection_reason = integrity_err
                        elif parse_semver(overlay_ver) > parse_semver(base_ver):
                            _STARTUP_WARNING = None
                            return HarnessRuntimeInfo(
                                version=overlay_ver,
                                source="overlay",
                                root_dir=overlay_root,
                                package_dir=overlay_pkg,
                                ui_dir=overlay_ui,
                                bundled_version=base_ver,
                            )
        except Exception as exc:
            rejection_reason = f"Error leyendo o verificando active.json: {exc}"

    if rejection_reason:
        ver_label = f" v{rejected_ver}" if rejected_ver else ""
        warning = (
            f"Overlay de MicroHarness{ver_label} rechazado ({rejection_reason}); "
            f"arrancando con copia {base_source} v{base_ver}."
        )
        _STARTUP_WARNING = warning
        _LOG.warning("%s", warning)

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
    _STARTUP_WARNING = None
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


def install_runtime_bundle(
    tar_path: Path,
    expected_version: str,
    data_dir: Path,
    *,
    checksums_bytes: Optional[bytes] = None,
    checksums_sig_bytes: Optional[bytes] = None,
) -> tuple[bool, str]:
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
    bundles_dir = runtime_dir / "bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)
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

        if not checksums_bytes or not checksums_sig_bytes:
            raise ValueError(
                "Se requieren SHA256SUMS y SHA256SUMS.sig firmados para instalar el runtime de MicroHarness."
            )
        ok_sig, sig_err = _verify_signed_bundle(checksums_bytes, checksums_sig_bytes, tar_path, actual_ver)
        if not ok_sig:
            raise ValueError(sig_err)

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

        bundle_ver_dir = (bundles_dir / actual_ver).resolve()
        if not bundle_ver_dir.is_relative_to(bundles_dir):
            raise ValueError("Directorio de bundle fuera de bundles/")
        bundle_ver_dir.mkdir(parents=True, exist_ok=True)
        bundle_name = f"MicroHarness-runtime-{actual_ver}.tar.gz"
        _write_private_bytes(bundle_ver_dir / bundle_name, Path(tar_path).read_bytes())
        _write_private_bytes(bundle_ver_dir / "SHA256SUMS", checksums_bytes)
        _write_private_bytes(bundle_ver_dir / "SHA256SUMS.sig", checksums_sig_bytes)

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
        _write_private_bytes(
            runtime_dir / "active.json",
            json.dumps(active_payload, indent=2, ensure_ascii=False).encode("utf-8"),
        )
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    return False, f"MicroHarness v{actual_ver} instalado. Reinicia OmniLLm para activar el motor actualizado."
