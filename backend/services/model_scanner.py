"""Recursive multi-folder local model scanner."""
from __future__ import annotations

import hashlib
import os
import re
import stat
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from backend.models import AppSettings, EngineId, LocalModel, ModelFormat

SKIP_DIRS = {".cache", ".git", ".venv", "node_modules", "__pycache__", ".idea", ".vscode"}

SHARD_RE = re.compile(r"^(.*?)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
QUANT_RE = re.compile(
    r"(UD-IQ\d+_[A-Z0-9_]+|UD-Q\d+_[A-Z0-9_]+|IQ\d+_[A-Z0-9_]+|Q\d+_[A-Z0-9_]+|"
    r"NVFP4(?:-[A-Z0-9_]+)?|MXFP4|MXFP8|FP8|BF16|F16|FP16|AWQ|GPTQ|EXL3)",
    re.IGNORECASE,
)

AUXILIARY_GGUF_RE = re.compile(
    r"(?:^|[-_.\s])(mtp|ple|projector|lora|adapter|drafter|dflash\d*|vocab)(?:$|[-_.\s])"
    r"|^imatrix(?:[-_.\s]|$)",
    re.IGNORECASE,
)

AUXILIARY_GGUF_TYPES = frozenset({"mmproj", "adapter", "lora", "imatrix", "mtp", "ple", "drafter", "projector", "clip"})
AUXILIARY_GGUF_ARCHS = frozenset({"clip", "mmproj", "projector", "mtp"})
MMPROJ_GGUF_TYPES = frozenset({"mmproj", "projector", "clip"})
MAX_GGUF_ARRAY_DEPTH = 8

_GGUF_SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


@dataclass
class GgufHeaderInfo:
    """Lightweight metadata extracted from a GGUF file header."""

    valid_magic: bool
    version: int = 0
    tensor_count: int = 0
    kv_count: int = 0
    general_type: str = ""
    architecture: str = ""
    has_tokenizer: bool = False
    block_count: Optional[int] = None
    split_count: Optional[int] = None
    cloud_offloaded: bool = False
    error: str = ""


def is_cloud_offloaded(path: Path) -> bool:
    """Return True when a file on macOS is an iCloud Drive dataless placeholder."""
    if sys.platform != "darwin":
        return False
    try:
        st = os.stat(path)
    except OSError:
        return False
    sf_dataless = getattr(stat, "SF_DATALESS", 0x40000000)
    return bool(getattr(st, "st_flags", 0) & sf_dataless)


def is_auxiliary_gguf_name(filename: str) -> bool:
    """Return True for auxiliary non-standalone GGUF filenames (MTP, PLE, LoRA, etc.)."""
    stem = Path(filename).stem
    return bool(AUXILIARY_GGUF_RE.search(stem))


def _canonical_path_key(path: Path) -> str:
    try:
        return str(path.resolve()).lower()
    except OSError:
        return str(path).lower()


def inspect_gguf_header(path: Path) -> GgufHeaderInfo:
    """Inspect a GGUF header safely without touching macOS dataless cloud files."""
    if is_cloud_offloaded(path):
        return GgufHeaderInfo(
            valid_magic=False,
            cloud_offloaded=True,
            error="Archivo en iCloud Drive no descargado localmente",
        )

    try:
        with open(path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                return GgufHeaderInfo(valid_magic=False, error="El archivo no tiene cabecera GGUF válida")
            header_bytes = f.read(20)
            if len(header_bytes) < 20:
                return GgufHeaderInfo(valid_magic=False, error="Cabecera GGUF truncada")
            version, tensor_count, kv_count = struct.unpack("<IQQ", header_bytes)
            if version not in (1, 2, 3):
                return GgufHeaderInfo(
                    valid_magic=False,
                    version=version,
                    error=f"Versión de GGUF no soportada ({version})",
                )

            def read_exact(n: int) -> bytes:
                data = f.read(n)
                if len(data) != n:
                    raise EOFError("Cabecera GGUF truncada")
                return data

            def read_str() -> str:
                slen = struct.unpack("<Q", read_exact(8))[0]
                if slen > 16_777_216:
                    raise ValueError("Cadena de metadatos GGUF demasiado larga")
                return read_exact(slen).decode("utf-8", "replace")

            def skip_array(depth: int = 0) -> None:
                if depth > MAX_GGUF_ARRAY_DEPTH:
                    raise ValueError(f"Anidamiento de arrays GGUF excesivo (>{MAX_GGUF_ARRAY_DEPTH})")
                elem_type, count = struct.unpack("<IQ", read_exact(12))
                if count > 2_000_000:
                    raise ValueError("Array GGUF demasiado grande")
                if elem_type in _GGUF_SCALAR_FORMATS:
                    _, sz = _GGUF_SCALAR_FORMATS[elem_type]
                    f.seek(count * sz, 1)
                elif elem_type == 8:
                    for _ in range(count):
                        slen = struct.unpack("<Q", read_exact(8))[0]
                        if slen > 16_777_216:
                            raise ValueError("Elemento string de array GGUF demasiado largo")
                        f.seek(slen, 1)
                elif elem_type == 9:
                    for _ in range(count):
                        skip_array(depth + 1)
                else:
                    raise ValueError(f"Tipo de array GGUF desconocido: {elem_type}")

            def read_value(vtype: int) -> Any:
                if vtype in _GGUF_SCALAR_FORMATS:
                    fmt, sz = _GGUF_SCALAR_FORMATS[vtype]
                    return struct.unpack(fmt, read_exact(sz))[0]
                if vtype == 8:
                    return read_str()
                if vtype == 9:
                    skip_array(0)
                    return None
                raise ValueError(f"Tipo de metadato GGUF desconocido: {vtype}")

            info = GgufHeaderInfo(
                valid_magic=True,
                version=version,
                tensor_count=tensor_count,
                kv_count=kv_count,
            )

            max_kvs = min(kv_count, 4096)
            for _ in range(max_kvs):
                key = read_str()
                vtype = struct.unpack("<I", read_exact(4))[0]
                if key == "tokenizer.ggml.tokens" and vtype == 9:
                    info.has_tokenizer = True
                    skip_array(0)
                    continue
                val = read_value(vtype)
                if key == "general.type" and isinstance(val, str):
                    info.general_type = val.strip().lower()
                elif key == "general.architecture" and isinstance(val, str):
                    info.architecture = val.strip().lower()
                elif key == "tokenizer.ggml.model":
                    info.has_tokenizer = True
                elif key.endswith(".block_count") and isinstance(val, int) and not isinstance(val, bool):
                    info.block_count = val
                elif key == "split.count" and isinstance(val, int) and not isinstance(val, bool):
                    info.split_count = val

            return info
    except (OSError, EOFError, ValueError, struct.error, RecursionError) as exc:
        return GgufHeaderInfo(valid_magic=False, error=f"Error leyendo cabecera GGUF: {exc}")


def extract_quantization(name: str) -> str:
    m = QUANT_RE.search(name)
    return m.group(1).upper() if m else ""


def compatible_engines_for(fmt: ModelFormat) -> list[EngineId]:
    if fmt == "basalt":
        return ["basalt"]
    if fmt == "gguf":
        return ["llamacpp", "strata", "ollama", "vllm"]
    if fmt == "strata":
        return ["strata"]
    if fmt == "safetensors":
        return ["vllm"]
    if fmt == "ollama":
        return ["ollama"]
    return []


def _make_id(path_str: str) -> str:
    return hashlib.sha1(path_str.lower().encode("utf-8")).hexdigest()[:12]


def _scan_ollama_models() -> list[LocalModel]:
    try:
        res = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode != 0:
            return []
        models: list[LocalModel] = []
        lines = res.stdout.splitlines()
        for line in lines[1:]:
            parts = line.split()
            if not parts:
                continue
            tag = parts[0]
            models.append(
                LocalModel(
                    id=_make_id(f"ollama:{tag}"),
                    name=tag,
                    path=tag,
                    folder="Ollama Registry",
                    size_bytes=0,
                    format="ollama",
                    quantization="",
                    shard_count=1,
                    compatible_engines=["ollama"],
                )
            )
        return models
    except Exception:
        return []


def scan_local_models(settings: AppSettings, include_ollama: bool = True) -> list[LocalModel]:
    """Scan all enabled folders recursively for compatible LLM models."""
    results: list[LocalModel] = []
    seen_paths: set[str] = set()

    for folder in settings.model_folders:
        if not folder.enabled:
            continue
        root = Path(folder.path)
        if not root.exists() or not root.is_dir():
            continue

        folder_label = folder.label or root.name or str(root)

        # Track per-directory mmproj and sharded GGUFs
        mmproj_by_dir: dict[Path, list[Path]] = {}
        gguf_shards: dict[tuple[Path, str], list[tuple[int, int, Path]]] = {}
        standalone_files: list[tuple[ModelFormat, Path, int]] = []

        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".cache")]
            cur_dir = Path(dirpath)

            # Check for HuggingFace safetensors model directory
            if "config.json" in filenames:
                st_files = [cur_dir / fn for fn in filenames if fn.lower().endswith(".safetensors")]
                if st_files:
                    total_sz = sum(p.stat().st_size for p in st_files if p.exists())
                    key = str(cur_dir).lower()
                    if key not in seen_paths:
                        seen_paths.add(key)
                        results.append(
                            LocalModel(
                                id=_make_id(key),
                                name=cur_dir.name,
                                path=str(cur_dir),
                                folder=folder_label,
                                size_bytes=total_sz,
                                format="safetensors",
                                quantization=extract_quantization(cur_dir.name),
                                shard_count=len(st_files),
                                compatible_engines=compatible_engines_for("safetensors"),
                            )
                        )

            for fn in sorted(filenames, key=lambda n: ((cur_dir / n).is_symlink(), n.lower())):
                lower = fn.lower()
                fpath = cur_dir / fn
                try:
                    fsize = fpath.stat().st_size

                    if lower.endswith(".basalt"):
                        standalone_files.append(("basalt", fpath, fsize))
                    elif lower.endswith(".strata"):
                        standalone_files.append(("strata", fpath, fsize))
                    elif lower.endswith(".gguf"):
                        if "mmproj" in lower:
                            mmproj_by_dir.setdefault(cur_dir, []).append(fpath)
                            continue
                        m = SHARD_RE.match(fn)
                        if m:
                            stem = m.group(1)
                            if is_auxiliary_gguf_name(stem):
                                continue
                            idx = int(m.group(2))
                            total = int(m.group(3))
                            gguf_shards.setdefault((cur_dir, stem), []).append((idx, total, fpath))
                        else:
                            if is_auxiliary_gguf_name(fn):
                                continue
                            if not is_cloud_offloaded(fpath):
                                header = inspect_gguf_header(fpath)
                                if header.valid_magic:
                                    if header.general_type in MMPROJ_GGUF_TYPES or header.architecture in ("clip", "mmproj", "projector"):
                                        mmproj_by_dir.setdefault(cur_dir, []).append(fpath)
                                        continue
                                    if header.general_type in AUXILIARY_GGUF_TYPES or header.architecture in AUXILIARY_GGUF_ARCHS:
                                        continue
                            standalone_files.append(("gguf", fpath, fsize))
                except Exception:
                    continue

        # Emit standalone files
        for fmt, fpath, fsize in standalone_files:
            key = _canonical_path_key(fpath)
            if key in seen_paths:
                continue
            seen_paths.add(key)
            mmproj = ""
            if fmt == "gguf" and fpath.parent in mmproj_by_dir:
                mmproj = str(mmproj_by_dir[fpath.parent][0])
            results.append(
                LocalModel(
                    id=_make_id(key),
                    name=fpath.stem,
                    path=str(fpath),
                    folder=folder_label,
                    size_bytes=fsize,
                    format=fmt,
                    quantization=extract_quantization(fpath.name),
                    shard_count=1,
                    mmproj_path=mmproj,
                    compatible_engines=compatible_engines_for(fmt),
                )
            )

        # Emit grouped sharded GGUFs
        for (cur_dir, stem), entries in gguf_shards.items():
            entries.sort(key=lambda item: item[0])
            first_path = entries[0][2]
            if not is_cloud_offloaded(first_path):
                header = inspect_gguf_header(first_path)
                if header.valid_magic:
                    if header.general_type in MMPROJ_GGUF_TYPES or header.architecture in ("clip", "mmproj", "projector"):
                        mmproj_by_dir.setdefault(cur_dir, []).append(first_path)
                        continue
                    if header.general_type in AUXILIARY_GGUF_TYPES or header.architecture in AUXILIARY_GGUF_ARCHS:
                        continue
            key = _canonical_path_key(first_path)
            if key in seen_paths:
                continue
            seen_paths.add(key)
            total_size = 0
            for _, _, p in entries:
                try:
                    total_size += p.stat().st_size
                except OSError:
                    pass
            mmproj = str(mmproj_by_dir[cur_dir][0]) if cur_dir in mmproj_by_dir else ""
            results.append(
                LocalModel(
                    id=_make_id(key),
                    name=stem,
                    path=str(first_path),
                    folder=folder_label,
                    size_bytes=total_size,
                    format="gguf",
                    quantization=extract_quantization(stem),
                    shard_count=len(entries),
                    mmproj_path=mmproj,
                    compatible_engines=compatible_engines_for("gguf"),
                )
            )

    if include_ollama:
        results.extend(_scan_ollama_models())

    results.sort(key=lambda m: (m.format, m.name.lower()))
    return results
