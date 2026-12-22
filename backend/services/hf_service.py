"""Hugging Face model discovery, quantization inspector, and download manager."""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import httpx
from huggingface_hub import HfApi, hf_hub_url
from huggingface_hub.hf_api import RepoFile

from backend.models import (
    DownloadRequest,
    DownloadTask,
    EngineId,
    HFQuantOption,
    HFSearchResult,
    ModelFormat,
)
from backend.services.hf_downloader import DownloadCancelled, RemoteFile, discard_partial, download_file
from backend.services.model_scanner import compatible_engines_for, extract_quantization

SHARD_RE = re.compile(r"^(.*?)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)

CURATED_REPOS: list[HFSearchResult] = [
    HFSearchResult(
        repo_id="jesdga/Qwen4-35B-A3B-Basalt",
        author="jesdga",
        name="Qwen4-35B-A3B-Basalt",
        variant="basalt",
        compatible_engines=["basalt"],
        curated=True,
        description="Pack oficial .basalt NVFP4 + DFlash2 + visión para Qwen4-35B-A3B",
        tags=["basalt", "nvfp4", "qwen4"],
    ),
    HFSearchResult(
        repo_id="jesdga/Qwen3.8-Flash-Next-Basalt",
        author="jesdga",
        name="Qwen3.8-Flash-Next-Basalt",
        variant="basalt",
        compatible_engines=["basalt"],
        curated=True,
        description="Pack oficial .basalt NVFP4 + MTP drafter para Qwen3.8-Flash-Next",
        tags=["basalt", "nvfp4", "qwen3.8"],
    ),
    HFSearchResult(
        repo_id="jesdga/Gemma-4-Basalt",
        author="jesdga",
        name="Gemma-4-Basalt",
        variant="basalt",
        compatible_engines=["basalt"],
        curated=True,
        description="Packs .basalt NVFP4/F8 de Gemma 4 (26B-A4B, 31B, 12B)",
        tags=["basalt", "gemma4"],
    ),
    HFSearchResult(
        repo_id="unsloth/Qwen3-30B-A3B-GGUF",
        author="unsloth",
        name="Qwen3-30B-A3B-GGUF",
        variant="unsloth",
        compatible_engines=["llamacpp", "strata", "ollama"],
        curated=True,
        description="Cuantizaciones dinámicas Unsloth UD-Q4_K_XL / IQ / Q para MoE 30B-A3B",
        tags=["unsloth", "gguf", "qwen3"],
    ),
    HFSearchResult(
        repo_id="unsloth/Qwen3-32B-GGUF",
        author="unsloth",
        name="Qwen3-32B-GGUF",
        variant="unsloth",
        compatible_engines=["llamacpp", "strata", "ollama"],
        curated=True,
        description="Qwen3 32B Unsloth Dynamic 2.0 GGUF",
        tags=["unsloth", "gguf", "qwen3"],
    ),
    HFSearchResult(
        repo_id="unsloth/gemma-3-27b-it-GGUF",
        author="unsloth",
        name="gemma-3-27b-it-GGUF",
        variant="unsloth",
        compatible_engines=["llamacpp", "strata", "ollama"],
        curated=True,
        description="Gemma 3 27B IT con mmproj multimodal y cuantizaciones UD",
        tags=["unsloth", "gguf", "gemma3"],
    ),
    HFSearchResult(
        repo_id="huihui-ai/Qwen3-30B-A3B-abliterated",
        author="huihui-ai",
        name="Qwen3-30B-A3B-abliterated",
        variant="openuncensored",
        compatible_engines=["vllm"],
        curated=True,
        description="Variante sin censura (abliterated) para vLLM / Safetensors",
        tags=["uncensored", "abliterated", "safetensors"],
    ),
    HFSearchResult(
        repo_id="mradermacher/Qwen3-30B-A3B-abliterated-GGUF",
        author="mradermacher",
        name="Qwen3-30B-A3B-abliterated-GGUF",
        variant="openuncensored",
        compatible_engines=["llamacpp", "strata", "ollama"],
        curated=True,
        description="GGUF abliterated / openuncensored compatible con llama.cpp, Strata y Ollama",
        tags=["uncensored", "abliterated", "gguf"],
    ),
    HFSearchResult(
        repo_id="Qwen/Qwen3-8B-FP8",
        author="Qwen",
        name="Qwen3-8B-FP8",
        variant="official",
        compatible_engines=["vllm"],
        curated=True,
        description="Modelo oficial FP8 optimizado para vLLM en GPU de 12 GB",
        tags=["fp8", "vllm", "safetensors"],
    ),
]


def _classify_variant(repo_id: str, tags: list[str]) -> str:
    low = repo_id.lower()
    tag_str = " ".join(tags).lower()
    if low.startswith("unsloth/"):
        return "unsloth"
    if "basalt" in low or ".basalt" in tag_str:
        return "basalt"
    if any(k in low or k in tag_str for k in ("uncensored", "abliterated", "openuncensored", "heretic")):
        return "openuncensored"
    return "official"


def _infer_engines_from_repo(repo_id: str, tags: list[str], engine_filter: str) -> list[EngineId]:
    low = repo_id.lower()
    tag_set = {t.lower() for t in tags}
    if "basalt" in low:
        return ["basalt"]
    if "gguf" in tag_set or low.endswith("-gguf") or "gguf" in low:
        return ["llamacpp", "strata", "ollama"]
    if engine_filter == "vllm":
        return ["vllm"]
    if "safetensors" in tag_set or "transformers" in tag_set:
        return ["vllm"]
    return ["llamacpp", "strata", "ollama", "vllm"]


def _hardware_fit_badge(total_bytes: int, gpu_vram_mib: float, ram_total_bytes: int) -> tuple[str, str]:
    if total_bytes <= 0:
        return "unknown", "Tamaño desconocido"
    gib = total_bytes / (1024**3)
    vram_gib = gpu_vram_mib / 1024.0 if gpu_vram_mib > 0 else 0.0
    ram_gib = ram_total_bytes / (1024**3) if ram_total_bytes > 0 else 0.0

    if vram_gib > 0 and gib <= max(0.0, vram_gib - 1.5):
        return "vram_fit", f"Cabe íntegro en VRAM ({gib:.1f} / {vram_gib:.1f} GiB)"
    if vram_gib > 0 and gib <= vram_gib + 0.5:
        return "tight", f"Justo en VRAM ({gib:.1f} / {vram_gib:.1f} GiB) — usa KV int8/q8"
    if ram_gib > 0 and gib <= max(0.0, (vram_gib + ram_gib) - 6.0):
        return "hybrid_fit", f"Modo híbrido GPU+RAM ({gib:.1f} GiB)"
    return "too_large", f"Muy grande ({gib:.1f} GiB) para VRAM+RAM disponibles"


class HFService:
    """Manages Hugging Face queries, quantization listing, and active downloads."""

    def __init__(
        self,
        on_download_complete: Optional[Callable[[str], None]] = None,
        *,
        state_path: Optional[Path] = None,
        resolver: Optional[Callable[[str, list[str], str], list[RemoteFile]]] = None,
        transport: Optional[httpx.BaseTransport] = None,
        download_options: Optional[dict] = None,
    ) -> None:
        """``state_path`` keeps the download list across restarts; ``resolver``, ``transport`` and
        ``download_options`` (``download_file``'s chunk size, workers…) let tests replace the Hub."""
        self._lock = threading.Lock()
        self._tasks: dict[str, DownloadTask] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._on_download_complete = on_download_complete
        self._state_path = state_path
        self._resolver = resolver or self._resolve_remote
        self._transport = transport
        self._download_options = dict(download_options or {})
        self._interrupted: list[str] = []
        self._load_tasks()

    def _api(self, token: str = "") -> HfApi:
        tok = token.strip() or None
        return HfApi(token=tok)

    def search_models(
        self,
        q: str = "",
        engine: str = "all",
        variant: str = "all",
        limit: int = 24,
        token: str = "",
    ) -> list[HFSearchResult]:
        query = q.strip()
        results: list[HFSearchResult] = []
        seen: set[str] = set()

        # Include curated picks when query is empty or matches
        for item in CURATED_REPOS:
            if engine != "all" and engine not in item.compatible_engines:
                continue
            if variant != "all" and item.variant != variant:
                continue
            if query and query.lower() not in item.repo_id.lower() and query.lower() not in item.description.lower():
                continue
            results.append(item)
            seen.add(item.repo_id.lower())

        api = self._api(token)

        # Direct exact repo lookup when user enters "owner/repo"
        if "/" in query and " " not in query:
            try:
                m = api.model_info(query)
                rid = m.id
                if rid.lower() not in seen:
                    tags = list(getattr(m, "tags", None) or [])
                    compat = _infer_engines_from_repo(rid, tags, engine)
                    v = _classify_variant(rid, tags)
                    seen.add(rid.lower())
                    results.insert(
                        0,
                        HFSearchResult(
                            repo_id=rid,
                            author=rid.split("/")[0] if "/" in rid else "",
                            name=rid.split("/")[-1],
                            downloads=int(getattr(m, "downloads", 0) or 0),
                            likes=int(getattr(m, "likes", 0) or 0),
                            tags=tags[:8],
                            pipeline_tag=str(getattr(m, "pipeline_tag", "") or ""),
                            last_modified=str(getattr(m, "last_modified", "") or ""),
                            variant=v,
                            compatible_engines=compat,
                            curated=False,
                        ),
                    )
            except Exception:
                pass

        search_queries: list[tuple[Optional[str], Optional[str], Optional[str]]] = []

        # Build smart Hugging Face queries by variant + engine
        if variant == "unsloth":
            filt = "gguf" if engine in ("llamacpp", "strata", "ollama") else None
            search_queries.append(("unsloth", query or None, filt))
        elif variant == "openuncensored":
            base_q = f"{query} abliterated".strip() if query else "abliterated"
            alt_q = f"{query} uncensored".strip() if query else "openuncensored"
            if engine in ("llamacpp", "strata", "ollama"):
                search_queries.append((None, base_q, "gguf"))
                search_queries.append((None, alt_q, "gguf"))
            else:
                search_queries.append((None, base_q, None))
                search_queries.append((None, alt_q, None))
        elif variant == "basalt" or engine == "basalt":
            if query:
                search_queries.append((None, f"{query} Basalt", None))
            search_queries.append(("jesdga", query or "Basalt", None))
        else:
            author = None
            filt = "gguf" if engine in ("llamacpp", "strata", "ollama") else None
            q_eff = query or ("Qwen3" if engine == "vllm" else "Qwen")
            search_queries.append((author, q_eff, filt))

        for author, search_text, tag_filter in search_queries:
            if len(results) >= limit:
                break
            try:
                kwargs: dict = {
                    "sort": "downloads",
                    "limit": min(limit, 30),
                }
                if author:
                    kwargs["author"] = author
                if search_text:
                    kwargs["search"] = search_text
                if tag_filter:
                    kwargs["filter"] = tag_filter

                for m in api.list_models(**kwargs):
                    rid = m.id
                    if rid.lower() in seen:
                        continue
                    tags = list(getattr(m, "tags", None) or [])
                    compat = _infer_engines_from_repo(rid, tags, engine)
                    if engine != "all" and engine not in compat:
                        continue
                    v = _classify_variant(rid, tags)
                    if variant != "all" and v != variant:
                        # For openuncensored search allow abliterated/uncensored even if author isn't openuncensored
                        if variant != "openuncensored" or not any(
                            k in rid.lower() for k in ("uncensored", "abliterated", "openuncensored", "heretic")
                        ):
                            continue
                    seen.add(rid.lower())
                    results.append(
                        HFSearchResult(
                            repo_id=rid,
                            author=rid.split("/")[0] if "/" in rid else "",
                            name=rid.split("/")[-1],
                            downloads=int(getattr(m, "downloads", 0) or 0),
                            likes=int(getattr(m, "likes", 0) or 0),
                            tags=tags[:8],
                            pipeline_tag=str(getattr(m, "pipeline_tag", "") or ""),
                            last_modified=str(getattr(m, "last_modified", "") or ""),
                            variant=v,
                            compatible_engines=compat,
                            curated=False,
                        )
                    )
                    if len(results) >= limit:
                        break
            except Exception:
                continue

        return results[:limit]

    def get_repo_quants(
        self,
        repo_id: str,
        gpu_vram_mib: float = 0.0,
        ram_total_bytes: int = 0,
        token: str = "",
    ) -> list[HFQuantOption]:
        api = self._api(token)
        info = api.repo_info(repo_id=repo_id, files_metadata=True)
        siblings = getattr(info, "siblings", None) or []

        basalt_opts: list[HFQuantOption] = []
        gguf_single: list[tuple[str, int]] = []
        gguf_shards: dict[str, list[tuple[int, str, int]]] = {}
        mmproj_files: list[tuple[str, int]] = []
        safetensor_files: list[tuple[str, int]] = []

        for s in siblings:
            fname = getattr(s, "rfilename", "")
            sz = int(getattr(s, "size", 0) or 0)
            low = fname.lower()

            if low.endswith(".basalt"):
                q = extract_quantization(fname) or "NVFP4"
                fit, note = _hardware_fit_badge(sz, gpu_vram_mib, ram_total_bytes)
                basalt_opts.append(
                    HFQuantOption(
                        id=fname,
                        label=Path(fname).name,
                        quantization=q,
                        format="basalt",
                        files=[fname],
                        total_bytes=sz,
                        shard_count=1,
                        fit_status=fit,  # type: ignore[arg-type]
                        fit_note=note,
                    )
                )
            elif low.endswith(".gguf"):
                if "mmproj" in low:
                    mmproj_files.append((fname, sz))
                    continue
                m = SHARD_RE.match(Path(fname).name)
                if m:
                    stem = f"{Path(fname).parent.as_posix()}/{m.group(1)}".lstrip("./")
                    idx = int(m.group(2))
                    gguf_shards.setdefault(stem, []).append((idx, fname, sz))
                else:
                    gguf_single.append((fname, sz))
            elif low.endswith(".safetensors") or low in ("config.json", "tokenizer.json", "tokenizer_config.json"):
                safetensor_files.append((fname, sz))

        options: list[HFQuantOption] = []
        options.extend(basalt_opts)

        mmproj_names = [f for f, _ in mmproj_files]

        for fname, sz in gguf_single:
            q = extract_quantization(fname) or Path(fname).stem
            fit, note = _hardware_fit_badge(sz, gpu_vram_mib, ram_total_bytes)
            options.append(
                HFQuantOption(
                    id=fname,
                    label=Path(fname).name,
                    quantization=q,
                    format="gguf",
                    files=[fname],
                    total_bytes=sz,
                    shard_count=1,
                    mmproj_files=mmproj_names,
                    fit_status=fit,  # type: ignore[arg-type]
                    fit_note=note,
                )
            )

        for stem, entries in gguf_shards.items():
            entries.sort(key=lambda item: item[0])
            files = [e[1] for e in entries]
            total_sz = sum(e[2] for e in entries)
            q = extract_quantization(stem) or Path(stem).name
            fit, note = _hardware_fit_badge(total_sz, gpu_vram_mib, ram_total_bytes)
            options.append(
                HFQuantOption(
                    id=stem,
                    label=f"{Path(stem).name} ({len(files)} shards)",
                    quantization=q,
                    format="gguf",
                    files=files,
                    total_bytes=total_sz,
                    shard_count=len(files),
                    mmproj_files=mmproj_names,
                    fit_status=fit,  # type: ignore[arg-type]
                    fit_note=note,
                )
            )

        if not options and safetensor_files:
            total_sz = sum(sz for _, sz in safetensor_files)
            fit, note = _hardware_fit_badge(total_sz, gpu_vram_mib, ram_total_bytes)
            q = extract_quantization(repo_id) or "Safetensors"
            options.append(
                HFQuantOption(
                    id="__full_repo__",
                    label=f"Repositorio completo Safetensors ({len(safetensor_files)} archivos)",
                    quantization=q,
                    format="safetensors",
                    files=["__ALL__"],
                    total_bytes=total_sz,
                    shard_count=len(safetensor_files),
                    fit_status=fit,  # type: ignore[arg-type]
                    fit_note=note,
                )
            )

        options.sort(key=lambda o: o.total_bytes)
        return options

    # ── downloads ─────────────────────────────────────────────────────────
    def _save_tasks_locked(self) -> None:
        """The task list on disk (no token in it), so a restart of OmniLLm can resume what was running."""
        if self._state_path is None:
            return
        keep = list(self._tasks.values())[-50:]
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._state_path.with_name(self._state_path.name + ".tmp")
            tmp.write_text(json.dumps([t.model_dump(mode="json") for t in keep], ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self._state_path)
        except OSError:
            pass

    def _load_tasks(self) -> None:
        if self._state_path is None or not self._state_path.exists():
            return
        try:
            items = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for item in items if isinstance(items, list) else []:
            try:
                task = DownloadTask.model_validate(item)
            except ValueError:
                continue
            if task.status in ("queued", "downloading"):
                # Cut by the restart: its chunks on disk are kept, `resume_interrupted` carries on from them.
                task.status = "queued"
                task.phase = "reanudando"
                task.speed_mbps = 0.0
                task.eta_seconds = None
                self._interrupted.append(task.id)
            self._tasks[task.id] = task
            self._cancel_events[task.id] = threading.Event()

    def resume_interrupted(self, token: str = "") -> int:
        """Start again the downloads a restart cut (called once at start-up); returns how many."""
        with self._lock:
            ids, self._interrupted = list(self._interrupted), []
        for task_id in ids:
            self._launch(task_id, token)
        return len(ids)

    def _launch(self, task_id: str, token: str) -> None:
        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_events[task_id] = cancel_ev
            self._save_tasks_locked()
        threading.Thread(target=self._run_download, args=(task_id, token, cancel_ev), daemon=True).start()

    def start_download(self, req: DownloadRequest, token: str = "") -> DownloadTask:
        task_id = uuid.uuid4().hex[:10]
        files_to_fetch = list(req.files)
        if req.include_mmproj and req.mmproj_files:
            for mf in req.mmproj_files[:1]:
                if mf not in files_to_fetch:
                    files_to_fetch.append(mf)

        task = DownloadTask(
            id=task_id,
            repo_id=req.repo_id,
            quant_label=req.quant_label or req.repo_id,
            target_dir=req.target_dir,
            files=files_to_fetch,
            status="queued",
            downloaded_bytes=0,
            total_bytes=max(0, int(req.total_bytes)),
            percent=0.0,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        with self._lock:
            self._tasks[task_id] = task
        self._launch(task_id, token)
        return task.model_copy(deep=True)

    def retry_download(self, task_id: str, token: str = "") -> bool:
        """Carry on a failed or cancelled download from the chunks already on disk."""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task.status not in ("failed", "cancelled"):
                return False
            task.status = "queued"
            task.error = ""
            task.phase = ""
        self._launch(task_id, token)
        return True

    def _resolve_remote(self, repo_id: str, files: list[str], token: str) -> list[RemoteFile]:
        """The files to fetch, pinned to the repo's current commit, with their size and SHA-256."""
        api = self._api(token)
        revision = api.model_info(repo_id).sha
        if "__ALL__" in files:
            entries = [e for e in api.list_repo_tree(repo_id, revision=revision, recursive=True) if isinstance(e, RepoFile)]
        else:
            entries = [e for e in api.get_paths_info(repo_id, files, revision=revision) if isinstance(e, RepoFile)]
            missing = sorted(set(files) - {e.path for e in entries})
            if missing:
                raise RuntimeError(f"No están en {repo_id}: {', '.join(missing)}")
        return [
            RemoteFile(
                path=e.path,
                url=hf_hub_url(repo_id, e.path, revision=revision),
                size=int(e.size or 0),
                etag=(e.lfs.sha256 if e.lfs else (e.blob_id or "")),
            )
            for e in entries
        ]

    def _run_download(self, task_id: str, token: str, cancel_ev: threading.Event) -> None:
        with self._lock:
            task = self._tasks[task_id].model_copy(deep=True)
        base_dir = Path(task.target_dir)
        dest_dir = base_dir / task.repo_id.split("/")[-1] if "__ALL__" in task.files else base_dir
        progress = {"bytes": 0}
        plock = threading.Lock()

        def add(n: int) -> None:
            with plock:
                progress["bytes"] += n

        def set_phase(phase: str) -> None:
            with self._lock:
                self._tasks[task_id].phase = phase

        stop_monitor = threading.Event()

        def monitor() -> None:
            last_bytes, last_ts, speed, last_save = None, time.monotonic(), 0.0, time.monotonic()
            while not stop_monitor.wait(1.0):
                now = time.monotonic()
                with plock:
                    cur = progress["bytes"]
                if last_bytes is not None:
                    inst = max(0.0, (cur - last_bytes) / max(0.1, now - last_ts))
                    speed = inst if speed == 0.0 else 0.3 * inst + 0.7 * speed  # smoothed over ~3 s
                last_bytes, last_ts = cur, now
                with self._lock:
                    t = self._tasks[task_id]
                    t.downloaded_bytes = cur
                    if t.total_bytes > 0:
                        t.percent = min(99.9, round(cur / t.total_bytes * 100.0, 1))
                        t.eta_seconds = int(max(0, t.total_bytes - cur) / speed) if speed > 1024 else None
                    t.speed_mbps = round(speed / (1024 * 1024), 2)
                    if now - last_save > 5.0:
                        self._save_tasks_locked()
                        last_save = now

        remotes: list[RemoteFile] = []
        try:
            remotes = self._resolver(task.repo_id, task.files, token)
            with self._lock:
                t = self._tasks[task_id]
                t.status = "downloading"
                t.total_bytes = sum(r.size for r in remotes) or t.total_bytes
                self._save_tasks_locked()
            threading.Thread(target=monitor, daemon=True).start()
            headers = {"Authorization": f"Bearer {token.strip()}"} if token.strip() else {}
            saved = ""
            root = dest_dir.resolve()
            for remote in remotes:
                dest = (dest_dir / remote.path).resolve()
                if root not in dest.parents:
                    raise RuntimeError(f"Ruta fuera de la carpeta de destino: {remote.path}")
                download_file(remote, dest, headers=headers, cancel=cancel_ev, on_bytes=add, on_phase=set_phase,
                              transport=self._transport, **self._download_options)
                set_phase("")
                saved = saved or str(dest)
            stop_monitor.set()
            with self._lock:
                t = self._tasks[task_id]
                t.status = "completed"
                t.downloaded_bytes = t.total_bytes
                t.percent = 100.0
                t.speed_mbps = 0.0
                t.eta_seconds = 0
                t.phase = ""
                t.saved_path = saved
                self._save_tasks_locked()
            if self._on_download_complete:
                self._on_download_complete(str(base_dir))
        except DownloadCancelled:
            stop_monitor.set()
            for remote in remotes:  # cancelled by the user: nothing to resume
                discard_partial(dest_dir / remote.path)
            with self._lock:
                t = self._tasks[task_id]
                t.status = "cancelled"
                t.error = "Cancelada por el usuario"
                t.phase = ""
                t.speed_mbps = 0.0
                self._save_tasks_locked()
        except Exception as exc:  # noqa: BLE001 - shown on the task; its chunks stay for a retry
            stop_monitor.set()
            with self._lock:
                t = self._tasks[task_id]
                t.status = "failed"
                t.error = f"{exc} (lo descargado se conserva: «Reintentar» continúa desde ahí)"
                t.phase = ""
                t.speed_mbps = 0.0
                self._save_tasks_locked()

    def list_downloads(self) -> list[DownloadTask]:
        with self._lock:
            return [t.model_copy(deep=True) for t in reversed(list(self._tasks.values()))]

    def cancel_download(self, task_id: str) -> bool:
        with self._lock:
            ev = self._cancel_events.get(task_id)
            task = self._tasks.get(task_id)
            if not ev or not task:
                return False
            ev.set()
            if task.status in ("queued", "downloading"):
                task.error = "Cancelando…"
            return True
