import {
  AppSettings,
  ClientConfigResult,
  ClientsStatus,
  DownloadTask,
  EnginePreviewResponse,
  EngineStatus,
  ExternalClientId,
  FSBrowseResponse,
  HFQuantOption,
  HFSearchResult,
  LaunchConfig,
  LocalModel,
  ModelFolder,
  ModelPreset,
  ServerState,
  SystemInfo,
  TelemetrySnapshot,
} from './types'

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  })
  if (!res.ok) {
    let msg = `HTTP ${res.status}`
    try {
      const data = await res.json()
      msg = data.detail || data.error || msg
    } catch {
      /* ignore */
    }
    throw new Error(msg)
  }
  return res.json() as Promise<T>
}

export const DEFAULT_LAUNCH_CONFIG: LaunchConfig = {
  engine: 'basalt',
  model_path: '',
  model_name: '',
  host: '127.0.0.1',
  port: 8080,
  api_key: '',
  max_context: 32768,
  max_output_tokens: 4096,
  kv_cache_type: 'auto',
  kv_cache_type_v: '',
  gpu: '0',
  gpu_layers: -1,
  gpu_memory_utilization: 0.85,
  vram_reserve_mib: 700,
  vram_budget_gib: null,
  ram_budget_gib: null,
  resident_experts: true,
  ple_io: 'direct',
  flash_attention: 'auto',
  mmap: true,
  mlock: false,
  tensor_parallel_size: 1,
  cpu_threads: 0,
  batch_size: 2048,
  ubatch_size: 512,
  parallel: 1,
  vision: 'off',
  mmproj_path: '',
  spec_tokens: 0,
  drafter: 'auto',
  reasoning_effort: 'auto',
  quantization: '',
  dtype: 'auto',
  trust_remote_code: false,
  enable_prefix_caching: true,
  temperature: 0.7,
  top_p: 0.95,
  top_k: 40,
  min_p: 0.05,
  repeat_penalty: 1.0,
  seed: -1,
  extra_args: '',
}

export const api = {
  getSystemInfo: () => request<SystemInfo>('/api/system/info'),
  getTelemetryHistory: () => request<TelemetrySnapshot[]>('/api/telemetry/history'),
  resetTelemetry: () => request<{ status: string }>('/api/telemetry/reset', { method: 'POST' }),

  getEngines: () => request<EngineStatus[]>('/api/engines'),
  autodetectEngines: () => request<AppSettings>('/api/engines/detect', { method: 'POST' }),
  previewEngine: (config: LaunchConfig) =>
    request<EnginePreviewResponse>('/api/engines/preview', {
      method: 'POST',
      body: JSON.stringify(config),
    }),
  startEngine: (config: LaunchConfig) =>
    request<ServerState>('/api/engines/start', {
      method: 'POST',
      body: JSON.stringify(config),
    }),
  stopEngine: () => request<ServerState>('/api/engines/stop', { method: 'POST' }),
  getEngineStatus: () => request<ServerState>('/api/engines/status'),
  clearLogs: () => request<{ status: string }>('/api/logs/clear', { method: 'POST' }),

  getLocalModels: () => request<LocalModel[]>('/api/models/local'),
  rescanModels: () => request<LocalModel[]>('/api/models/rescan', { method: 'POST' }),
  getFolders: () => request<ModelFolder[]>('/api/folders'),
  addFolder: (path: string, label = '') =>
    request<AppSettings>('/api/folders', {
      method: 'POST',
      body: JSON.stringify({ path, label }),
    }),
  removeFolder: (path: string) =>
    request<AppSettings>('/api/folders', {
      method: 'DELETE',
      body: JSON.stringify({ path }),
    }),
  pickFolder: () => request<{ path: string | null }>('/api/dialogs/pick-folder', { method: 'POST' }),
  pickFile: (title: string, filetypes?: [string, string][]) =>
    request<{ path: string | null }>('/api/dialogs/pick-file', {
      method: 'POST',
      body: JSON.stringify({ title, filetypes }),
    }),
  browseFS: (path = '', mode: 'file' | 'folder' = 'file', extensions = '') => {
    const params = new URLSearchParams({ path, mode, extensions })
    return request<FSBrowseResponse>(`/api/fs/browse?${params.toString()}`)
  },

  getPresets: () => request<ModelPreset[]>('/api/presets'),
  savePreset: (name: string, config: LaunchConfig, id?: string) =>
    request<ModelPreset>('/api/presets', {
      method: 'POST',
      body: JSON.stringify({ id, name, config }),
    }),
  deletePreset: (id: string) => request<{ deleted: boolean }>(`/api/presets/${id}`, { method: 'DELETE' }),

  searchHF: (q: string, engine: string, variant: string, limit = 24) => {
    const params = new URLSearchParams({ q, engine, variant, limit: String(limit) })
    return request<HFSearchResult[]>(`/api/hf/search?${params.toString()}`)
  },
  getHFRepoFiles: (repoId: string) => {
    const params = new URLSearchParams({ repo_id: repoId })
    return request<HFQuantOption[]>(`/api/hf/repo-files?${params.toString()}`)
  },
  startHFDownload: (payload: {
    repo_id: string
    files: string[]
    target_dir: string
    quant_label: string
    include_mmproj: boolean
    mmproj_files: string[]
    total_bytes: number
  }) =>
    request<DownloadTask>('/api/hf/download', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getHFDownloads: () => request<DownloadTask[]>('/api/hf/downloads'),
  cancelHFDownload: (taskId: string) =>
    request<{ cancelled: boolean }>(`/api/hf/downloads/${taskId}/cancel`, { method: 'POST' }),

  getSettings: () => request<AppSettings>('/api/settings'),
  saveSettings: (settings: AppSettings) =>
    request<AppSettings>('/api/settings', {
      method: 'PUT',
      body: JSON.stringify(settings),
    }),

  getClientsStatus: () => request<ClientsStatus>('/api/clients/status'),
  configureClient: (client: ExternalClientId) =>
    request<ClientConfigResult>(`/api/clients/configure/${client}`, { method: 'POST' }),
}

export function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return '0 B'
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB']
  let i = 0
  let v = bytes
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024
    i++
  }
  return `${v.toFixed(i >= 2 ? 2 : 0)} ${units[i]}`
}

export function formatCompactNumber(n: number): string {
  if (!n || n <= 0) return '0'
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`
  return String(n)
}

export function wsUrl(path: string): string {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${proto}//${window.location.host}${path}`
}
