"""Recursive multi-folder local model scanner."""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path

from backend.models import AppSettings, EngineId, LocalModel, ModelFormat

SKIP_DIRS = {".cache", ".git", ".venv", "node_modules", "__pycache__", ".idea", ".vscode"}

SHARD_RE = re.compile(r"^(.*?)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
QUANT_RE = re.compile(
    r"(UD-IQ\d+_[A-Z0-9_]+|UD-Q\d+_[A-Z0-9_]+|IQ\d+_[A-Z0-9_]+|Q\d+_[A-Z0-9_]+|"
    r"NVFP4(?:-[A-Z0-9_]+)?|MXFP4|MXFP8|FP8|BF16|F16|FP16|AWQ|GPTQ|EXL3)",
    re.IGNORECASE,
)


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

            for fn in filenames:
                lower = fn.lower()
                fpath = cur_dir / fn
                try:
                    fsize = fpath.stat().st_size
                except OSError:
                    continue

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
                        idx = int(m.group(2))
                        total = int(m.group(3))
                        gguf_shards.setdefault((cur_dir, stem), []).append((idx, total, fpath))
                    else:
                        standalone_files.append(("gguf", fpath, fsize))

        # Emit standalone files
        for fmt, fpath, fsize in standalone_files:
            key = str(fpath).lower()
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
            key = str(first_path).lower()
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
