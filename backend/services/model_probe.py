"""Engine load-compatibility probing and caching for discovered local models."""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

from backend.engines import get_adapter
from backend.engines.llamacpp import LlamaCppAdapter
from backend.models import (
    AppSettings,
    EngineCompatibleModelsResponse,
    EngineId,
    EngineStatus,
    LocalModel,
    ModelCompatibilityResult,
)
from backend.services.model_scanner import (
    AUXILIARY_GGUF_ARCHS,
    AUXILIARY_GGUF_TYPES,
    SHARD_RE,
    inspect_gguf_header,
    is_auxiliary_gguf_name,
    is_cloud_offloaded,
    scan_local_models,
)

# 2: Strata also accepts official builds it only recognises with --family/--model (strata scan), so results
# cached by version 1 (such builds "incompatible") are probed again.
CACHE_SCHEMA_VERSION = 2


def _binary_fingerprint(engine_status: EngineStatus) -> tuple[str, float, int]:
    bin_path = (engine_status.binary_path or "").strip()
    if not bin_path or bin_path.startswith("wsl:"):
        return bin_path, 0.0, 0
    p = Path(bin_path)
    try:
        resolved = p.resolve()
        st = resolved.stat()
        return str(resolved), float(st.st_mtime), int(st.st_size)
    except OSError:
        return bin_path, 0.0, 0


def _model_fingerprint(model: LocalModel) -> tuple[float, int, bool]:
    if model.format == "ollama":
        return 0.0, 0, False
    p = Path(model.path)
    if model.format == "safetensors" and p.is_dir():
        cfg = p / "config.json"
        try:
            st = cfg.stat() if cfg.exists() else p.stat()
            dataless = is_cloud_offloaded(cfg) or any(is_cloud_offloaded(f) for f in p.glob("*.safetensors"))
            return float(st.st_mtime), int(model.size_bytes), dataless
        except OSError:
            return 0.0, int(model.size_bytes), False
    try:
        st = p.stat()
        return float(st.st_mtime), int(st.st_size), is_cloud_offloaded(p)
    except OSError:
        return 0.0, 0, False


def _sharded_gguf_issue(p: Path) -> Optional[str]:
    """Verify shard completeness and cloud-offload status for sharded GGUFs."""
    m = SHARD_RE.match(p.name)
    if not m:
        return None
    stem = m.group(1)
    total = int(m.group(3))
    if total <= 1:
        return None
    found = 0
    for idx in range(1, total + 1):
        shard_path = p.parent / f"{stem}-{idx:05d}-of-{total:05d}.gguf"
        if shard_path.exists():
            if is_cloud_offloaded(shard_path):
                return f"El shard {shard_path.name} está en iCloud Drive sin descargar localmente."
            found += 1
    if found < total:
        return f"Faltan shards del modelo ({found}/{total})."
    return None


class ModelProbeService:
    """Probes whether discovered local models genuinely load with each engine."""

    def __init__(self, cache_path: Optional[Path] = None) -> None:
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        if self.cache_path is None or not self.cache_path.exists():
            return
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                entries = data.get("entries")
                if isinstance(entries, dict):
                    with self._lock:
                        self._cache = dict(entries)
        except Exception:
            pass

    def _save_cache(self) -> None:
        if self.cache_path is None:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                payload = {
                    "schema_version": CACHE_SCHEMA_VERSION,
                    "entries": dict(self._cache),
                }
            tmp_path = self.cache_path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_path.replace(self.cache_path)
        except Exception:
            pass

    @staticmethod
    def _make_cache_key(model: LocalModel, engine: EngineId, engine_status: EngineStatus) -> str:
        bin_path, bin_mtime, bin_size = _binary_fingerprint(engine_status)
        if model.format == "ollama":
            return f"v{CACHE_SCHEMA_VERSION}|{engine}|{bin_path}|{bin_mtime}|{model.path}"
        m_mtime, m_size, m_dataless = _model_fingerprint(model)
        return (
            f"v{CACHE_SCHEMA_VERSION}|{engine}|{bin_path}|{bin_mtime}|{bin_size}|"
            f"{model.path}|{m_mtime}|{m_size}|{int(m_dataless)}"
        )

    def invalidate(self, engine: Optional[EngineId] = None) -> None:
        with self._lock:
            if engine is None:
                self._cache.clear()
            else:
                prefix = f"v{CACHE_SCHEMA_VERSION}|{engine}|"
                for k in [k for k in self._cache if k.startswith(prefix)]:
                    self._cache.pop(k, None)
        self._save_cache()

    def _probe_single_internal(
        self,
        model: LocalModel,
        engine: EngineId,
        settings: AppSettings,
        runtime_dir: Path,
        engine_status: EngineStatus,
        force_refresh: bool = False,
    ) -> tuple[ModelCompatibilityResult, bool]:
        """Run single model probe and return `(result, ran_engine_probe)`."""
        adapter = get_adapter(engine)

        if model.format not in adapter.capability.supported_formats:
            return (
                ModelCompatibilityResult(
                    model_id=model.id,
                    model_path=model.path,
                    model_name=model.name,
                    format=model.format,
                    engine=engine,
                    compatible=False,
                    status="incompatible",
                    reason=f"Formato .{model.format} no soportado por {adapter.capability.name}",
                    checked_at=time.time(),
                ),
                False,
            )

        if not engine_status.installed:
            return (
                ModelCompatibilityResult(
                    model_id=model.id,
                    model_path=model.path,
                    model_name=model.name,
                    format=model.format,
                    engine=engine,
                    compatible=False,
                    status="engine_not_installed",
                    reason=engine_status.notes or f"{adapter.capability.name} no está instalado",
                    checked_at=time.time(),
                ),
                False,
            )

        if model.format != "ollama":
            p = Path(model.path)
            if not p.exists():
                return (
                    ModelCompatibilityResult(
                        model_id=model.id,
                        model_path=model.path,
                        model_name=model.name,
                        format=model.format,
                        engine=engine,
                        compatible=False,
                        status="incompatible",
                        reason="El archivo o carpeta del modelo no existe.",
                        checked_at=time.time(),
                    ),
                    False,
                )

            if is_cloud_offloaded(p):
                return (
                    ModelCompatibilityResult(
                        model_id=model.id,
                        model_path=model.path,
                        model_name=model.name,
                        format=model.format,
                        engine=engine,
                        compatible=False,
                        status="cloud_offloaded",
                        reason="Archivo en iCloud Drive no descargado localmente.",
                        checked_at=time.time(),
                    ),
                    False,
                )

            if model.format == "safetensors" and p.is_dir():
                if any(is_cloud_offloaded(stf) for stf in p.glob("*.safetensors")):
                    return (
                        ModelCompatibilityResult(
                            model_id=model.id,
                            model_path=model.path,
                            model_name=model.name,
                            format=model.format,
                            engine=engine,
                            compatible=False,
                            status="cloud_offloaded",
                            reason="Archivo en iCloud Drive no descargado localmente.",
                            checked_at=time.time(),
                        ),
                        False,
                    )

            if model.format == "gguf":
                if is_auxiliary_gguf_name(p.name):
                    return (
                        ModelCompatibilityResult(
                            model_id=model.id,
                            model_path=model.path,
                            model_name=model.name,
                            format=model.format,
                            engine=engine,
                            compatible=False,
                            status="incompatible",
                            reason="Archivo auxiliar (MTP/PLE/mmproj/adaptador), no es un modelo principal.",
                            checked_at=time.time(),
                        ),
                        False,
                    )

                shard_err = _sharded_gguf_issue(p)
                if shard_err:
                    status = "cloud_offloaded" if "iCloud" in shard_err else "incompatible"
                    return (
                        ModelCompatibilityResult(
                            model_id=model.id,
                            model_path=model.path,
                            model_name=model.name,
                            format=model.format,
                            engine=engine,
                            compatible=False,
                            status=status,
                            reason=shard_err,
                            checked_at=time.time(),
                        ),
                        False,
                    )

                header = inspect_gguf_header(p)
                if header.cloud_offloaded:
                    return (
                        ModelCompatibilityResult(
                            model_id=model.id,
                            model_path=model.path,
                            model_name=model.name,
                            format=model.format,
                            engine=engine,
                            compatible=False,
                            status="cloud_offloaded",
                            reason=header.error or "Archivo en iCloud Drive no descargado localmente.",
                            checked_at=time.time(),
                        ),
                        False,
                    )
                if not header.valid_magic:
                    return (
                        ModelCompatibilityResult(
                            model_id=model.id,
                            model_path=model.path,
                            model_name=model.name,
                            format=model.format,
                            engine=engine,
                            compatible=False,
                            status="incompatible",
                            reason=header.error or "El archivo no tiene cabecera GGUF válida.",
                            checked_at=time.time(),
                        ),
                        False,
                    )
                if header.general_type in AUXILIARY_GGUF_TYPES or header.architecture in AUXILIARY_GGUF_ARCHS:
                    aux_kind = header.general_type or header.architecture
                    return (
                        ModelCompatibilityResult(
                            model_id=model.id,
                            model_path=model.path,
                            model_name=model.name,
                            format=model.format,
                            engine=engine,
                            compatible=False,
                            status="incompatible",
                            reason=f"Archivo GGUF auxiliar ({aux_kind}), no es un modelo principal.",
                            checked_at=time.time(),
                        ),
                        False,
                    )

        cache_key = self._make_cache_key(model, engine, engine_status)
        if not force_refresh:
            with self._lock:
                cached_entry = self._cache.get(cache_key)
            if isinstance(cached_entry, dict) and "compatible" in cached_entry:
                ok_cached = bool(cached_entry["compatible"])
                return (
                    ModelCompatibilityResult(
                        model_id=model.id,
                        model_path=model.path,
                        model_name=model.name,
                        format=model.format,
                        engine=engine,
                        compatible=ok_cached,
                        status="compatible" if ok_cached else str(cached_entry.get("status") or "incompatible"),
                        reason=str(cached_entry.get("reason") or ""),
                        checked_at=float(cached_entry.get("checked_at") or time.time()),
                        cached=True,
                    ),
                    False,
                )

        try:
            ok, reason = adapter.probe_model(model, settings, runtime_dir)
            status_val: Any = "compatible" if ok else "incompatible"
        except Exception as exc:
            ok = False
            reason = f"Error al probar compatibilidad: {exc}"
            status_val = "error"

        now = time.time()
        res = ModelCompatibilityResult(
            model_id=model.id,
            model_path=model.path,
            model_name=model.name,
            format=model.format,
            engine=engine,
            compatible=ok,
            status=status_val,
            reason="" if ok else (reason or f"Incompatible con {adapter.capability.name}"),
            checked_at=now,
            cached=False,
        )
        if status_val != "error":
            with self._lock:
                self._cache[cache_key] = {
                    "compatible": res.compatible,
                    "status": res.status,
                    "reason": res.reason,
                    "checked_at": res.checked_at,
                }
        return res, True

    def probe_single(
        self,
        model: LocalModel,
        engine: EngineId,
        settings: AppSettings,
        runtime_dir: Path,
        engine_status: Optional[EngineStatus] = None,
        force_refresh: bool = False,
    ) -> ModelCompatibilityResult:
        adapter = get_adapter(engine)
        status = engine_status or adapter.detect(settings)
        res, ran_probe = self._probe_single_internal(
            model=model,
            engine=engine,
            settings=settings,
            runtime_dir=runtime_dir,
            engine_status=status,
            force_refresh=force_refresh,
        )
        if ran_probe:
            self._save_cache()
        return res

    def get_compatible_models(
        self,
        engine: EngineId,
        settings: AppSettings,
        runtime_dir: Path,
        models: Optional[list[LocalModel]] = None,
        force_refresh: bool = False,
    ) -> EngineCompatibleModelsResponse:
        if models is None:
            models = scan_local_models(settings, include_ollama=True)

        adapter = get_adapter(engine)
        engine_status = adapter.detect(settings)
        if force_refresh:
            self.invalidate(engine)

        max_workers = 3
        if isinstance(adapter, LlamaCppAdapter) and not adapter.has_fast_probe(settings):
            max_workers = 1

        results: list[Optional[tuple[ModelCompatibilityResult, bool]]] = [None] * len(models)
        if len(models) <= 1 or max_workers == 1:
            for idx, m in enumerate(models):
                results[idx] = self._probe_single_internal(
                    model=m,
                    engine=engine,
                    settings=settings,
                    runtime_dir=runtime_dir,
                    engine_status=engine_status,
                    force_refresh=force_refresh,
                )
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {
                    pool.submit(
                        self._probe_single_internal,
                        m,
                        engine,
                        settings,
                        runtime_dir,
                        engine_status,
                        force_refresh,
                    ): idx
                    for idx, m in enumerate(models)
                }
                for fut, idx in futures.items():
                    results[idx] = fut.result()

        compatible_models: list[LocalModel] = []
        rejected_models: list[ModelCompatibilityResult] = []
        probed_count = 0
        any_new_probe = False

        for model, item in zip(models, results):
            assert item is not None
            res, ran_probe = item
            if ran_probe:
                probed_count += 1
                any_new_probe = True
            elif res.cached:
                probed_count += 1
            if res.compatible:
                compatible_models.append(model)
            else:
                rejected_models.append(res)

        if any_new_probe:
            self._save_cache()

        return EngineCompatibleModelsResponse(
            engine=engine,
            engine_installed=engine_status.installed,
            engine_notes=engine_status.notes,
            compatible_models=compatible_models,
            rejected_models=rejected_models,
            probed_count=probed_count,
        )
