"""Pydantic v2 data models for OmniLLm."""
from __future__ import annotations

import re
from pathlib import PureWindowsPath
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

_WSL_PYTHON_RE = re.compile(
    r"^(?:\$HOME/|~/|/)?[A-Za-z0-9_.][A-Za-z0-9._-]*(?:/[A-Za-z0-9._-]+)*$"
)
_WSL_DISTRO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_NETWORK_URI_PREFIXES = ("smb://", "cifs://", "nfs://", "file://", "http://", "https://")


def is_unc_or_network_path(raw: str) -> bool:
    """Return True if *raw* looks like a UNC, SMB, or network path."""
    s = (raw or "").strip()
    if not s:
        return False
    if s.startswith(("\\\\", "//")):
        return True
    low = s.lower()
    if low.startswith(_NETWORK_URI_PREFIXES):
        return True
    return PureWindowsPath(s).drive.startswith("\\\\")


def is_valid_wsl_python(raw: str) -> bool:
    """Return True if *raw* is empty or a safe POSIX binary name/path without shell metacharacters."""
    s = (raw or "").strip()
    if not s:
        return True
    if any(ch in s for ch in ("\x00", "\n", "\r")) or any(seg in (".", "..") for seg in s.split("/")):
        return False
    return bool(_WSL_PYTHON_RE.match(s))


def is_valid_wsl_distro(raw: str) -> bool:
    """Return True if *raw* is empty or a safe WSL distribution name."""
    s = (raw or "").strip()
    if not s:
        return True
    return bool(_WSL_DISTRO_RE.match(s))


def validate_folder_path(raw: str) -> str:
    """Validate and return stripped *raw*, rejecting UNC or network paths."""
    s = (raw or "").strip()
    if is_unc_or_network_path(s):
        raise ValueError(f"No se permiten rutas UNC o de red: {s}")
    return s


def validate_settings_security(settings: "AppSettings") -> None:
    """Validate security-sensitive fields of *settings* before persisting."""
    if not is_valid_wsl_python(settings.vllm_wsl_python):
        raise ValueError("`vllm_wsl_python` contiene caracteres o formato no permitido.")
    if not is_valid_wsl_distro(settings.vllm_wsl_distro):
        raise ValueError("`vllm_wsl_distro` contiene caracteres no permitidos.")
    validate_folder_path(settings.default_download_dir)
    for folder in settings.model_folders:
        validate_folder_path(folder.path)

EngineId = Literal["basalt", "strata", "llamacpp", "vllm", "ollama"]
ModelFormat = Literal["basalt", "gguf", "strata", "safetensors", "ollama"]


class EngineCapability(BaseModel):
    """UI and parameter capability metadata for an engine."""

    id: EngineId
    name: str
    tagline: str
    accent: str
    default_port: int
    supported_formats: list[ModelFormat]
    kv_options: list[str]
    kv_v_separate: bool = False
    supports_gpu_layers: bool = False
    supports_vram_util: bool = False
    supports_vram_reserve: bool = False
    supports_budgets: bool = False
    supports_resident_experts: bool = False
    supports_ple_io: bool = False
    supports_flash_attention: bool = False
    supports_mmap_mlock: bool = False
    supports_tensor_parallel: bool = False
    supports_batch_sizes: bool = False
    supports_cpu_threads: bool = False
    supports_parallel: bool = True
    supports_vision: bool = False
    supports_mmproj: bool = False
    supports_speculative: bool = False
    supports_reasoning_effort: bool = False
    supports_quantization_flag: bool = False
    supports_dtype: bool = False
    supports_prefix_caching: bool = False
    supports_trust_remote_code: bool = False
    supports_wsl: bool = False
    max_context_limit: int = 1048576


class EngineStatus(BaseModel):
    """Runtime detection and installation status of an engine."""

    id: EngineId
    name: str
    installed: bool
    binary_path: str = ""
    version: str = ""
    wsl_enabled: bool = False
    supported_formats: list[ModelFormat] = Field(default_factory=list)
    default_port: int = 8080
    notes: str = ""
    capability: EngineCapability


class ModelFolder(BaseModel):
    """A configured local directory scanned for model files."""

    path: str
    label: str = ""
    enabled: bool = True


class LocalModel(BaseModel):
    """A discovered local model across configured folders."""

    id: str
    name: str
    path: str
    folder: str
    size_bytes: int = 0
    format: ModelFormat
    quantization: str = ""
    shard_count: int = 1
    mmproj_path: str = ""
    compatible_engines: list[EngineId] = Field(default_factory=list)


class ModelCompatibilityResult(BaseModel):
    """Result of probing whether a local model loads on a given engine."""

    model_id: str
    model_path: str
    model_name: str = ""
    format: ModelFormat
    engine: EngineId
    compatible: bool
    status: Literal["compatible", "incompatible", "engine_not_installed", "cloud_offloaded", "error"]
    reason: str = ""
    checked_at: float = 0.0
    cached: bool = False


class EngineCompatibleModelsResponse(BaseModel):
    """Filtered compatible models and rejection reasons for a target engine."""

    engine: EngineId
    engine_installed: bool
    engine_notes: str = ""
    compatible_models: list[LocalModel] = Field(default_factory=list)
    rejected_models: list[ModelCompatibilityResult] = Field(default_factory=list)
    probed_count: int = 0


class StrataPreset(BaseModel):
    """A launch preset saved in Strata (`strata launch --list-presets --output json`)."""

    name: str
    family: str = ""
    model: str = ""
    model_path: str = ""
    context: Optional[int] = None
    port: int = 8080
    access: str = ""
    listen: str = ""
    vision: str = ""
    has_api_key: bool = False
    last_used: str = ""


class LaunchConfig(BaseModel):
    """Full parameter configuration before loading a model on an engine."""

    engine: EngineId = "basalt"
    model_path: str = ""
    model_name: str = ""
    # Strata only: start a preset saved in Strata (`strata launch --preset NAME`) instead of model_path.
    strata_preset: str = ""
    strata_preset_access: str = ""
    strata_preset_listen: str = ""
    host: str = "127.0.0.1"
    allow_external: bool = False
    allow_unauthenticated_external: bool = False
    port: int = 8080
    api_key: str = ""
    preset_id: str = ""

    # Context & generation
    max_context: int = 262144
    max_output_tokens: int = 131072

    # KV cache
    kv_cache_type: str = "auto"
    kv_cache_type_v: str = ""

    # Hardware / Memory
    gpu: str = "0"
    gpu_layers: int = -1
    gpu_memory_utilization: float = 0.85
    vram_reserve_mib: int = 700
    vram_budget_gib: Optional[float] = None
    ram_budget_gib: Optional[float] = None
    resident_experts: bool = True
    ple_io: str = "direct"
    flash_attention: str = "auto"
    mmap: bool = True
    mlock: bool = False
    tensor_parallel_size: int = 1
    cpu_threads: int = 0
    batch_size: int = 2048
    ubatch_size: int = 512

    # Concurrency / Vision / Speculative / Engine specifics
    parallel: int = 4
    vision: str = "off"
    mmproj_path: str = ""
    spec_tokens: int = 0
    drafter: str = "auto"
    reasoning_effort: str = "auto"
    quantization: str = ""
    dtype: str = "auto"
    trust_remote_code: bool = False
    enable_prefix_caching: bool = True

    # Sampling defaults
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 40
    min_p: float = 0.05
    repeat_penalty: float = 1.0
    seed: int = -1

    extra_args: str = ""


class ModelPreset(BaseModel):
    """Saved parameter preset for a model and engine."""

    id: str
    name: str
    engine: EngineId
    model_path: str
    config: LaunchConfig
    updated_at: str


class AppSettings(BaseModel):
    """Persistent application configuration."""

    model_folders: list[ModelFolder] = Field(default_factory=list)
    default_download_dir: str = ""
    hf_token: str = ""
    engine_paths: dict[str, str] = Field(default_factory=dict)
    vllm_use_wsl: bool = True
    vllm_wsl_distro: str = ""
    vllm_wsl_python: str = "vllm"


class HFSearchResult(BaseModel):
    """Summary of a Hugging Face model repository."""

    repo_id: str
    author: str = ""
    name: str = ""
    downloads: int = 0
    likes: int = 0
    tags: list[str] = Field(default_factory=list)
    pipeline_tag: str = ""
    last_modified: str = ""
    variant: str = "official"
    compatible_engines: list[EngineId] = Field(default_factory=list)
    curated: bool = False
    description: str = ""


class HFQuantOption(BaseModel):
    """A downloadable quantization or variant inside a Hugging Face repo."""

    id: str
    label: str
    quantization: str
    format: ModelFormat
    files: list[str]
    total_bytes: int
    shard_count: int = 1
    mmproj_files: list[str] = Field(default_factory=list)
    fit_status: Literal["vram_fit", "hybrid_fit", "tight", "too_large", "unknown"] = "unknown"
    fit_note: str = ""


class DownloadRequest(BaseModel):
    """Request to download a model quantization from Hugging Face."""

    repo_id: str
    files: list[str]
    target_dir: str
    quant_label: str = ""
    include_mmproj: bool = True
    mmproj_files: list[str] = Field(default_factory=list)
    total_bytes: int = 0


class DownloadTask(BaseModel):
    """Live state of a Hugging Face download job."""

    id: str
    repo_id: str
    quant_label: str
    target_dir: str
    files: list[str]
    status: Literal["queued", "downloading", "completed", "failed", "cancelled"]
    downloaded_bytes: int = 0
    total_bytes: int = 0
    percent: float = 0.0
    speed_mbps: float = 0.0
    eta_seconds: Optional[int] = None
    error: str = ""
    saved_path: str = ""
    created_at: str = ""
    #: What it is doing beyond downloading: ``verificando`` (SHA-256), ``reanudando`` (after a restart).
    phase: str = ""


class GpuTelemetry(BaseModel):
    """Live telemetry for one NVIDIA GPU."""

    index: int
    name: str
    util_gpu: float = 0.0
    util_mem: float = 0.0
    vram_used_mib: float = 0.0
    vram_total_mib: float = 0.0
    temp_c: float = 0.0
    power_w: float = 0.0
    power_limit_w: float = 0.0
    sm_clock_mhz: float = 0.0
    mem_clock_mhz: float = 0.0


class TelemetrySnapshot(BaseModel):
    """1-second system + active engine telemetry frame."""

    timestamp: float
    cpu_percent: float
    cpu_per_core: list[float] = Field(default_factory=list)
    ram_used_bytes: int = 0
    ram_total_bytes: int = 0
    ram_percent: float = 0.0
    gpus: list[GpuTelemetry] = Field(default_factory=list)
    decode_tps: float = 0.0
    prefill_tps: float = 0.0
    total_prompt_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    total_requests: int = 0
    last_ttft_ms: float = 0.0
    peak_tps: float = 0.0
    active_slots: int = 0
    kv_used_pct: float = 0.0


class ServerState(BaseModel):
    """Current managed inference server state."""

    status: Literal["stopped", "starting", "loading", "running", "error"] = "stopped"
    engine: Optional[EngineId] = None
    model_name: str = ""
    model_path: str = ""
    pid: Optional[int] = None
    api_url: str = ""
    health_url: str = ""
    bind_host: str = "127.0.0.1"
    external_access: bool = False
    external_urls: list[str] = Field(default_factory=list)
    preview_cmd: str = ""
    started_at: Optional[float] = None
    error: str = ""
    config: Optional[LaunchConfig] = None
    #: Linux: the systemd scope the engine runs in (``backend.services.engine_scope``); "" when not isolated.
    scope_unit: str = ""
    #: Launched in the Plataforma's service mode: on 127.0.0.1 only, with a key OmniLLm generated and never shows
    #: (Ollama takes none). False for an engine launched any other way, also once adopted after a restart.
    key_managed: bool = False


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatStreamRequest(BaseModel):
    messages: list[ChatMessage]
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    model: Optional[str] = None
    stream: bool = True


class FolderAddRequest(BaseModel):
    path: str
    label: str = ""


class FolderDeleteRequest(BaseModel):
    path: str


class PickFileRequest(BaseModel):
    title: str = "Seleccionar archivo de modelo o ejecutable"
    filetypes: list[tuple[str, str]] = Field(
        default_factory=lambda: [
            ("Modelos LLM", "*.basalt *.gguf *.strata *.bin *.safetensors"),
            ("Ejecutables", "*.exe *.cmd *.bat"),
            ("Todos los archivos", "*.*"),
        ]
    )


class EnginePreviewResponse(BaseModel):
    command: str
    argv: list[str]
    api_url: str
    health_url: str
    bind_host: str = "127.0.0.1"
    external_access: bool = False
    external_urls: list[str] = Field(default_factory=list)
    generated_files: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
