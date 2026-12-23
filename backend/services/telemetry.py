"""Live CPU, RAM, GPU, and token throughput telemetry collector."""
from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
import psutil

from backend.engines import get_adapter
from backend.models import EngineId, GpuTelemetry, TelemetrySnapshot


def query_nvidia_gpus() -> list[GpuTelemetry]:
    """Query NVIDIA GPUs via nvidia-smi without popping a console window."""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode != 0:
            return []
        gpus: list[GpuTelemetry] = []
        for line in res.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 11:
                continue

            def fnum(val: str) -> float:
                try:
                    return float(val)
                except ValueError:
                    return 0.0

            gpus.append(
                GpuTelemetry(
                    index=int(fnum(parts[0])),
                    name=parts[1],
                    util_gpu=fnum(parts[2]),
                    util_mem=fnum(parts[3]),
                    vram_used_mib=fnum(parts[4]),
                    vram_total_mib=fnum(parts[5]),
                    temp_c=fnum(parts[6]),
                    power_w=fnum(parts[7]),
                    power_limit_w=fnum(parts[8]),
                    sm_clock_mhz=fnum(parts[9]),
                    mem_clock_mhz=fnum(parts[10]),
                )
            )
        return gpus
    except Exception:
        return []


_MACOS_DISPLAY_CACHE: Optional[str] = None
_MACOS_DISPLAY_LOCK = threading.Lock()


def _parse_vram_string_mib(raw_val: Any) -> float:
    """Parse macOS VRAM strings such as '16 GB', '4096 MB' into MiB."""
    if not raw_val:
        return 0.0
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(TB|GB|GiB|MB|MiB)", str(raw_val), re.IGNORECASE)
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit == "tb":
        return val * 1024.0 * 1024.0
    if unit in ("gb", "gib"):
        return val * 1024.0
    return val


def parse_macos_displays_json(
    raw_json: str,
    ram_used_bytes: int = 0,
    ram_total_bytes: int = 0,
) -> list[GpuTelemetry]:
    """Parse `system_profiler SPDisplaysDataType -json` into GpuTelemetry items."""
    try:
        data = json.loads(raw_json)
    except Exception:
        return []
    entries = data.get("SPDisplaysDataType") or []
    if not isinstance(entries, list):
        return []

    gpus: list[GpuTelemetry] = []
    for idx, item in enumerate(entries):
        if not isinstance(item, dict):
            continue
        name = str(item.get("sppci_model") or item.get("_name") or "Apple GPU").strip()
        vendor = str(item.get("spdisplays_vendor") or "").lower()
        bus = str(item.get("sppci_bus") or "").lower()
        cores = str(item.get("sppci_cores") or "").strip()

        vram_total_mib = _parse_vram_string_mib(
            item.get("spdisplays_vram") or item.get("spdisplays_vram_shared")
        )
        vram_used_mib = 0.0
        is_apple_unified = (
            "apple" in name.lower()
            or "apple" in vendor
            or bus == "spdisplays_builtin"
        )
        if vram_total_mib <= 0 and is_apple_unified and ram_total_bytes > 0:
            # Apple Silicon unified memory: Metal wired limit is ~75% of system RAM
            vram_total_mib = round((ram_total_bytes / (1024.0 * 1024.0)) * 0.75, 1)
            vram_used_mib = round(min(vram_total_mib, (ram_used_bytes / (1024.0 * 1024.0)) * 0.75), 1)
            if cores and f"({cores}" not in name:
                name = f"{name} ({cores}-core Metal)"

        gpus.append(
            GpuTelemetry(
                index=idx,
                name=name,
                util_gpu=0.0,
                util_mem=round((vram_used_mib / vram_total_mib) * 100.0, 1) if vram_total_mib > 0 else 0.0,
                vram_used_mib=vram_used_mib,
                vram_total_mib=vram_total_mib,
            )
        )
    return gpus


def query_macos_gpus() -> list[GpuTelemetry]:
    """Query macOS GPU info (Apple Silicon Metal / discrete) via cached system_profiler."""
    global _MACOS_DISPLAY_CACHE
    with _MACOS_DISPLAY_LOCK:
        raw = _MACOS_DISPLAY_CACHE
        if raw is None:
            try:
                res = subprocess.run(
                    ["system_profiler", "SPDisplaysDataType", "-json"],
                    capture_output=True,
                    text=True,
                    timeout=3.5,
                )
                raw = res.stdout if res.returncode == 0 else ""
            except Exception:
                raw = ""
            _MACOS_DISPLAY_CACHE = raw

    if not raw:
        return []
    vm = psutil.virtual_memory()
    return parse_macos_displays_json(raw, int(vm.used), int(vm.total))


def _first_float(d: dict[str, Any], keys: tuple[str, ...]) -> float:
    for k in keys:
        if k in d:
            m = re.search(r"[-+]?[0-9]*\.?[0-9]+", str(d[k]))
            if m:
                try:
                    return float(m.group(0))
                except ValueError:
                    pass
    return 0.0


def parse_rocm_smi_json(raw_json: str) -> list[GpuTelemetry]:
    """Parse `rocm-smi ... --json` output into GpuTelemetry entries."""
    try:
        data = json.loads(raw_json)
    except Exception:
        return []
    if not isinstance(data, dict):
        return []

    gpus: list[GpuTelemetry] = []
    for idx, (card_key, info) in enumerate(sorted(data.items())):
        if not isinstance(info, dict):
            continue
        name = str(
            info.get("Card Series")
            or info.get("Card model")
            or info.get("Card SKU")
            or f"AMD GPU ({card_key})"
        ).strip()
        util_gpu = _first_float(info, ("GPU use (%)",))
        util_mem = _first_float(info, ("GPU Memory Allocated (VRAM%)", "GPU memory use (%)"))
        vram_total_b = _first_float(info, ("VRAM Total Memory (B)",))
        vram_used_b = _first_float(info, ("VRAM Total Used Memory (B)",))
        vram_total_mib = round(vram_total_b / (1024.0 * 1024.0), 1) if vram_total_b > 0 else 0.0
        vram_used_mib = round(vram_used_b / (1024.0 * 1024.0), 1) if vram_used_b > 0 else 0.0
        temp_c = _first_float(
            info,
            (
                "Temperature (Sensor edge) (C)",
                "Temperature (Sensor junction) (C)",
                "Temperature (Sensor memory) (C)",
            ),
        )
        power_w = _first_float(
            info,
            (
                "Average Graphics Package Power (W)",
                "Current Socket Graphics Package Power (W)",
            ),
        )
        gpus.append(
            GpuTelemetry(
                index=idx,
                name=name,
                util_gpu=util_gpu,
                util_mem=util_mem,
                vram_used_mib=vram_used_mib,
                vram_total_mib=vram_total_mib,
                temp_c=temp_c,
                power_w=power_w,
            )
        )
    return gpus


def query_linux_amd_gpus() -> list[GpuTelemetry]:
    """Query AMD GPUs on Linux using rocm-smi JSON, falling back to /sys/class/drm."""
    try:
        res = subprocess.run(
            [
                "rocm-smi",
                "--showproductname",
                "--showuse",
                "--showmemuse",
                "--showmeminfo",
                "vram",
                "--showtemp",
                "--showpower",
                "--json",
            ],
            capture_output=True,
            text=True,
            timeout=2.5,
        )
        if res.returncode == 0 and res.stdout.strip():
            parsed = parse_rocm_smi_json(res.stdout)
            if parsed:
                return parsed
    except Exception:
        pass

    drm_root = Path("/sys/class/drm")
    if not drm_root.exists():
        return []
    gpus: list[GpuTelemetry] = []
    for idx, card_dir in enumerate(sorted(drm_root.glob("card[0-9]*"))):
        dev = card_dir / "device"
        vram_tot_f = dev / "mem_info_vram_total"
        if not vram_tot_f.exists():
            continue
        try:
            tot_b = int(vram_tot_f.read_text(encoding="utf-8").strip())
            used_f = dev / "mem_info_vram_used"
            used_b = int(used_f.read_text(encoding="utf-8").strip()) if used_f.exists() else 0
            busy_f = dev / "gpu_busy_percent"
            util = float(busy_f.read_text(encoding="utf-8").strip()) if busy_f.exists() else 0.0
            temp_c = 0.0
            hwmon_root = dev / "hwmon"
            if hwmon_root.exists():
                for tfile in hwmon_root.glob("hwmon*/temp1_input"):
                    try:
                        temp_c = round(int(tfile.read_text(encoding="utf-8").strip()) / 1000.0, 1)
                        break
                    except Exception:
                        pass
            gpus.append(
                GpuTelemetry(
                    index=idx,
                    name=f"Linux GPU ({card_dir.name})",
                    util_gpu=util,
                    vram_used_mib=round(used_b / (1024.0 * 1024.0), 1),
                    vram_total_mib=round(tot_b / (1024.0 * 1024.0), 1),
                    temp_c=temp_c,
                )
            )
        except Exception:
            continue
    return gpus


def query_gpus() -> list[GpuTelemetry]:
    """Query GPUs across NVIDIA (Windows/Linux), Apple Silicon/Metal (macOS), and AMD ROCm (Linux)."""
    nvidia = query_nvidia_gpus()
    if nvidia:
        return nvidia
    if sys.platform == "darwin":
        return query_macos_gpus()
    if sys.platform.startswith("linux"):
        return query_linux_amd_gpus()
    return []


class TelemetryService:
    """Collects 1-second hardware + inference token metrics and broadcasts over WebSockets."""

    def __init__(
        self,
        active_engine_provider: Callable[[], tuple[Optional[EngineId], str, str]],
        history_len: int = 120,
        api_key_provider: Callable[[], str] = lambda: "",
    ) -> None:
        """``api_key_provider`` gives the running engine's key (internal in the Plataforma's service mode), which
        engines ask for on their ``/metrics``."""
        self._active_engine_provider = active_engine_provider
        self._api_key_provider = api_key_provider
        self._history: deque[TelemetrySnapshot] = deque(maxlen=history_len)
        self._subscribers: set[asyncio.Queue[TelemetrySnapshot]] = set()
        self._lock = threading.Lock()
        self._task: Optional[asyncio.Task[None]] = None
        self._client = httpx.AsyncClient(trust_env=False)

        # Token counters accumulated from Playground/proxy requests + engine polling
        self._proxy_prompt_tokens = 0
        self._proxy_output_tokens = 0
        self._proxy_requests = 0
        self._live_decode_tps = 0.0
        self._live_prefill_tps = 0.0
        self._peak_tps = 0.0
        self._last_ttft_ms = 0.0
        self._last_live_ts = 0.0
        self._eng_prompt_offset = 0
        self._eng_output_offset = 0
        self._eng_requests_offset = 0
        self._last_raw_eng_prompt = 0
        self._last_raw_eng_output = 0
        self._last_raw_eng_reqs = 0
        self._last_seen_req_id = ""

    def record_generation_progress(
        self,
        decode_tps: float = 0.0,
        ttft_ms: Optional[float] = None,
    ) -> None:
        with self._lock:
            self._live_decode_tps = round(decode_tps, 2)
            self._last_live_ts = time.time()
            if decode_tps > self._peak_tps:
                self._peak_tps = round(decode_tps, 2)
            if ttft_ms is not None and ttft_ms > 0:
                self._last_ttft_ms = round(ttft_ms, 1)

    def record_generation_complete(
        self,
        prompt_tokens: int,
        output_tokens: int,
        decode_tps: float,
        ttft_ms: Optional[float] = None,
    ) -> None:
        with self._lock:
            self._proxy_prompt_tokens += max(0, int(prompt_tokens))
            self._proxy_output_tokens += max(0, int(output_tokens))
            self._proxy_requests += 1
            self._live_decode_tps = round(decode_tps, 2)
            self._last_live_ts = time.time()
            if decode_tps > self._peak_tps:
                self._peak_tps = round(decode_tps, 2)
            if ttft_ms is not None and ttft_ms > 0:
                self._last_ttft_ms = round(ttft_ms, 1)

    def reset_token_counters(self) -> None:
        with self._lock:
            self._proxy_prompt_tokens = 0
            self._proxy_output_tokens = 0
            self._proxy_requests = 0
            self._live_decode_tps = 0.0
            self._live_prefill_tps = 0.0
            self._peak_tps = 0.0
            self._last_ttft_ms = 0.0
            self._last_live_ts = 0.0
            self._eng_prompt_offset = self._last_raw_eng_prompt
            self._eng_output_offset = self._last_raw_eng_output
            self._eng_requests_offset = self._last_raw_eng_reqs

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        await self._client.aclose()

    def _engine_key(self) -> str:
        try:
            return str(self._api_key_provider() or "")
        except Exception:  # noqa: BLE001 - telemetry never fails for it: /metrics just answers 401
            return ""

    def subscribe(self) -> asyncio.Queue[TelemetrySnapshot]:
        q: asyncio.Queue[TelemetrySnapshot] = asyncio.Queue(maxsize=32)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[TelemetrySnapshot]) -> None:
        self._subscribers.discard(q)

    def get_history(self) -> list[TelemetrySnapshot]:
        with self._lock:
            return list(self._history)

    def get_latest(self) -> TelemetrySnapshot:
        with self._lock:
            if self._history:
                return self._history[-1]
        return self._collect_hardware_sync()

    def _collect_hardware_sync(self) -> TelemetrySnapshot:
        cpu_total = psutil.cpu_percent(interval=None)
        cpu_cores = psutil.cpu_percent(interval=None, percpu=True)
        vm = psutil.virtual_memory()
        gpus = query_gpus()
        return TelemetrySnapshot(
            timestamp=time.time(),
            cpu_percent=round(cpu_total, 1),
            cpu_per_core=[round(c, 1) for c in cpu_cores],
            ram_used_bytes=int(vm.used),
            ram_total_bytes=int(vm.total),
            ram_percent=round(vm.percent, 1),
            gpus=gpus,
        )

    def merge_engine_metrics(
        self,
        snap: TelemetrySnapshot,
        engine_metrics: dict[str, Any],
        now: Optional[float] = None,
    ) -> TelemetrySnapshot:
        """Merge engine-reported metrics with local proxy/agent counters into snap."""
        ts = now if now is not None else time.time()
        with self._lock:
            eng_decode = float(engine_metrics.get("decode_tps", 0.0) or 0.0)
            eng_last_decode = float(engine_metrics.get("last_decode_tps", 0.0) or 0.0)
            eng_req_id = str(engine_metrics.get("last_request_id", "") or "")
            eng_prefill = float(engine_metrics.get("prefill_tps", 0.0) or 0.0)
            eng_ttft = float(engine_metrics.get("last_ttft_ms", 0.0) or 0.0)
            raw_prompt = int(engine_metrics.get("total_prompt_tokens", 0) or 0)
            raw_output = int(engine_metrics.get("total_output_tokens", 0) or 0)
            raw_reqs = int(engine_metrics.get("total_requests", 0) or 0)

            if raw_prompt < self._eng_prompt_offset:
                self._eng_prompt_offset = 0
            if raw_output < self._eng_output_offset:
                self._eng_output_offset = 0
            if raw_reqs < self._eng_requests_offset:
                self._eng_requests_offset = 0

            self._last_raw_eng_prompt = raw_prompt
            self._last_raw_eng_output = raw_output
            self._last_raw_eng_reqs = raw_reqs

            eng_prompt = max(0, raw_prompt - self._eng_prompt_offset)
            eng_output = max(0, raw_output - self._eng_output_offset)
            eng_reqs = max(0, raw_reqs - self._eng_requests_offset)

            if eng_ttft > 0:
                self._last_ttft_ms = round(eng_ttft, 1)
            if eng_prefill > 0:
                self._live_prefill_tps = round(eng_prefill, 2)

            if eng_req_id and eng_req_id != self._last_seen_req_id:
                first_sight = not self._last_seen_req_id
                self._last_seen_req_id = eng_req_id
                if not first_sight and eng_last_decode > 0:
                    self._live_decode_tps = round(eng_last_decode, 2)
                    self._last_live_ts = ts
                    if eng_last_decode > self._peak_tps:
                        self._peak_tps = round(eng_last_decode, 2)

            # Decay live decode tps to 0 if idle > 5s and engine reports 0
            if eng_decode > 0:
                decode_tps = eng_decode
                self._live_decode_tps = round(eng_decode, 2)
                self._last_live_ts = ts
            elif ts - self._last_live_ts < 5.0:
                decode_tps = self._live_decode_tps
            else:
                decode_tps = 0.0

            if decode_tps > self._peak_tps:
                self._peak_tps = round(decode_tps, 2)

            total_prompt = max(eng_prompt, self._proxy_prompt_tokens)
            total_output = max(eng_output, self._proxy_output_tokens)

            snap.decode_tps = round(decode_tps, 2)
            snap.prefill_tps = round(eng_prefill or self._live_prefill_tps, 2)
            snap.total_prompt_tokens = total_prompt
            snap.total_output_tokens = total_output
            snap.total_tokens = total_prompt + total_output
            snap.total_requests = max(eng_reqs, self._proxy_requests)
            snap.last_ttft_ms = self._last_ttft_ms
            snap.peak_tps = self._peak_tps
            snap.active_slots = int(engine_metrics.get("active_slots", 0) or 0)
            snap.kv_used_pct = float(engine_metrics.get("kv_used_pct", 0.0) or 0.0)
            return snap

    async def _loop(self) -> None:
        psutil.cpu_percent(interval=None)
        while True:
            try:
                snap = await asyncio.to_thread(self._collect_hardware_sync)
                engine_id, status, api_url = self._active_engine_provider()
                engine_metrics: dict[str, Any] = {}
                if engine_id and status in ("loading", "running") and api_url:
                    try:
                        adapter = get_adapter(engine_id)
                        # The key, only once the health loop knows that who answers is the engine ("running").
                        key = self._engine_key() if status == "running" else ""
                        engine_metrics = await adapter.fetch_metrics(self._client, api_url, key)
                    except Exception:
                        engine_metrics = {}

                snap = self.merge_engine_metrics(snap, engine_metrics)
                with self._lock:
                    self._history.append(snap)

                for q in list(self._subscribers):
                    if q.full():
                        try:
                            q.get_nowait()
                        except asyncio.QueueEmpty:
                            pass
                    try:
                        q.put_nowait(snap)
                    except asyncio.QueueFull:
                        pass
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            await asyncio.sleep(1.0)
