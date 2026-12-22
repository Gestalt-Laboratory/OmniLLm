import {
  AIProvidersResponse,
  AgentConfig,
  AgentPromptEntry,
  AgentSession,
  AgentSessionSummary,
  AgentStatus,
  AppModeInfo,
  AppSettings,
  ClientConfigResult,
  ClientsStatus,
  CkGovernanceInfo,
  CkJobInfo,
  CkProjectContextStatus,
  CkProjectSummary,
  CkRequirementsOverview,
  CkSessionItem,
  CkVaultInspect,
  CkVaultNoteDetail,
  ContextKernelConfig,
  ContextKernelStatus,
  DownloadTask,
  EngineCompatibleModelsResponse,
  EngineId,
  EngineInstallCatalogItem,
  EngineInstallJob,
  EnginePreviewResponse,
  EngineStatus,
  ExternalClientId,
  GatewayBackend,
  GatewayCatalogEntry,
  GatewayClient,
  GatewayClientCreated,
  GatewayCkEngine,
  GatewayConfig,
  GatewayContextSettings,
  GatewayContextTest,
  GatewayRecentEntry,
  GatewayRoute,
  GatewayRouteView,
  GatewayStatus,
  GatewayHubProject,
  GatewayUsageGroup,
  GatewayUsageSettings,
  GatewayUsageSummary,
  FSBrowseResponse,
  HFQuantOption,
  HFSearchResult,
  LaunchConfig,
  LocalModel,
  MCPServerConfig,
  ModelFolder,
  ModelPreset,
  ServerState,
  StrataPreset,
  SystemInfo,
  TelemetrySnapshot,
  UpdateState,
  WorkspaceTrustInfo,
} from './types'
import { withBase } from './base'
import { actsAsService, gatewayConfigFor, knownServiceMode, launchConfigFor, setKnownServiceMode } from './serviceMode'

/** Filters of the usage ledger (dates as YYYY-MM-DD, both included). */
export interface UsageFilters {
  since?: string
  until?: string
  person?: string
  project?: string
  client?: string
  model?: string
  backend?: string
}

function usageQuery(params: UsageFilters & { group_by?: string }): string {
  const q = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== '') q.set(k, v)
  return q.toString()
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(withBase(url), {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  })
  if (!res.ok) {
    let msg = `HTTP ${res.status}`
    try {
      const data = await res.json()
      const detail = data.detail || data.error || msg
      // FastAPI validation errors come as a list of {msg, loc}.
      msg = Array.isArray(detail)
        ? detail.map((d: { msg?: string }) => (d && d.msg) || String(d)).join(' · ')
        : typeof detail === 'string'
          ? detail
          : JSON.stringify(detail)
    } catch {
      /* ignore */
    }
    throw new Error(msg)
  }
  return res.json() as Promise<T>
}

// Launches, previews, saved presets and the router's listening settings go as the Plataforma's service mode needs
// them (this machine only, no external access, no key from the browser) unless OmniLLm is known to run standalone:
// whatever a page sends, here and only here (serviceMode.ts).
function launchAsSent(config: LaunchConfig): LaunchConfig {
  return launchConfigFor(config, actsAsService(knownServiceMode()))
}

function gatewayAsSent(config: GatewayConfig): GatewayConfig {
  return gatewayConfigFor(config, actsAsService(knownServiceMode()))
}

export const DEFAULT_LAUNCH_CONFIG: LaunchConfig = {
  engine: 'basalt',
  model_path: '',
  model_name: '',
  host: '127.0.0.1',
  allow_external: false,
  port: 8080,
  api_key: '',
  preset_id: '',
  max_context: 262144,
  max_output_tokens: 131072,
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
  parallel: 4,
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
  // Keeps the mode for what is sent and for App (serviceMode.ts). A failure leaves it as it was: never standalone.
  getAppMode: () =>
    request<AppModeInfo>('/api/app/mode').then((res) => {
      setKnownServiceMode(Boolean(res.service))
      return res
    }),
  getSystemInfo: () => request<SystemInfo>('/api/system/info'),
  getTelemetryHistory: () => request<TelemetrySnapshot[]>('/api/telemetry/history'),
  resetTelemetry: () => request<{ status: string }>('/api/telemetry/reset', { method: 'POST' }),

  getEngines: () => request<EngineStatus[]>('/api/engines'),
  autodetectEngines: () => request<AppSettings>('/api/engines/detect', { method: 'POST' }),
  getEngineInstallCatalog: () => request<EngineInstallCatalogItem[]>('/api/engines/install/catalog'),
  installEngine: (engineId: EngineId) =>
    request<EngineInstallJob>(`/api/engines/install/${engineId}`, { method: 'POST' }),
  getEngineInstallJobs: () => request<EngineInstallJob[]>('/api/engines/install/jobs'),
  getStrataPresets: () => request<StrataPreset[]>('/api/engines/strata/presets'),
  previewEngine: (config: LaunchConfig) =>
    request<EnginePreviewResponse>('/api/engines/preview', {
      method: 'POST',
      body: JSON.stringify(launchAsSent(config)),
    }),
  startEngine: (config: LaunchConfig) =>
    request<ServerState>('/api/engines/start', {
      method: 'POST',
      body: JSON.stringify(launchAsSent(config)),
    }),
  stopEngine: () => request<ServerState>('/api/engines/stop', { method: 'POST' }),
  getEngineStatus: () => request<ServerState>('/api/engines/status'),
  clearLogs: () => request<{ status: string }>('/api/logs/clear', { method: 'POST' }),

  getLocalModels: () => request<LocalModel[]>('/api/models/local'),
  getCompatibleModels: (engine: EngineId, refresh = false) => {
    const params = new URLSearchParams({ engine, refresh: String(refresh) })
    return request<EngineCompatibleModelsResponse>(`/api/models/compatible?${params.toString()}`)
  },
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
      body: JSON.stringify({ id, name, config: launchAsSent(config) }),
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
  retryHFDownload: (taskId: string) =>
    request<{ retried: boolean }>(`/api/hf/downloads/${taskId}/retry`, { method: 'POST' }),

  getSettings: () => request<AppSettings>('/api/settings'),
  saveSettings: (settings: AppSettings) =>
    request<AppSettings>('/api/settings', {
      method: 'PUT',
      body: JSON.stringify(settings),
    }),

  getClientsStatus: () => request<ClientsStatus>('/api/clients/status'),

  // Model router (gateway)
  getGatewayStatus: () => request<GatewayStatus>('/api/gateway/status'),
  setGatewayConfig: (cfg: GatewayConfig) =>
    request<GatewayStatus>('/api/gateway/config', { method: 'PUT', body: JSON.stringify(gatewayAsSent(cfg)) }),
  getGatewayBackends: () => request<GatewayBackend[]>('/api/gateway/backends'),
  getGatewayCatalog: () => request<GatewayCatalogEntry[]>('/api/gateway/catalog'),
  saveGatewayBackend: (b: GatewayBackend) =>
    request<GatewayBackend>(`/api/gateway/backends/${encodeURIComponent(b.id)}`, { method: 'PUT', body: JSON.stringify(b) }),
  deleteGatewayBackend: (id: string) =>
    request<{ deleted: boolean }>(`/api/gateway/backends/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  getGatewayRoutes: () => request<GatewayRouteView[]>('/api/gateway/routes'),
  saveGatewayRoute: (r: GatewayRoute) =>
    request<GatewayRouteView>(`/api/gateway/routes/${encodeURIComponent(r.id)}`, { method: 'PUT', body: JSON.stringify(r) }),
  deleteGatewayRoute: (id: string) =>
    request<{ deleted: boolean }>(`/api/gateway/routes/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  getGatewayClients: () => request<GatewayClient[]>('/api/gateway/clients'),
  createGatewayClient: (body: { id: string; name: string; nda: boolean; person?: string }) =>
    request<GatewayClientCreated>('/api/gateway/clients', { method: 'POST', body: JSON.stringify(body) }),
  getGatewayContext: () => request<GatewayContextSettings>('/api/gateway/context'),
  saveGatewayContext: (body: {
    normal_url: string
    confidential_url: string
    normal_token?: string
    confidential_token?: string
  }) => request<GatewayContextSettings>('/api/gateway/context', { method: 'PUT', body: JSON.stringify(body) }),
  testGatewayContext: (engine: GatewayCkEngine, project: string) =>
    request<GatewayContextTest>('/api/gateway/context/test', { method: 'POST', body: JSON.stringify({ engine, project }) }),
  updateGatewayClient: (
    id: string,
    body: {
      name?: string
      nda?: boolean
      ck_project?: string
      ck_engine?: GatewayCkEngine
      ck_specs?: boolean
      person?: string
      ck_projects?: string[]
    },
  ) =>
    request<GatewayClient>(`/api/gateway/clients/${encodeURIComponent(id)}`, { method: 'PATCH', body: JSON.stringify(body) }),
  deleteGatewayClient: (id: string) =>
    request<{ deleted: boolean }>(`/api/gateway/clients/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  getGatewayRecent: () => request<GatewayRecentEntry[]>('/api/gateway/recent'),
  getGatewayHubProjects: () => request<GatewayHubProject[]>('/api/gateway/projects'),
  rotateGatewayClient: (id: string) =>
    request<GatewayClientCreated>(`/api/gateway/clients/${encodeURIComponent(id)}/rotate`, { method: 'POST' }),
  getGatewayUsage: (groupBy: GatewayUsageGroup[], filters: UsageFilters = {}) =>
    request<GatewayUsageSummary>(`/api/gateway/usage?${usageQuery({ ...filters, group_by: groupBy.join(',') })}`),
  gatewayUsageCsvUrl: (filters: UsageFilters = {}) => withBase(`/api/gateway/usage.csv?${usageQuery(filters)}`),
  getGatewayUsageSettings: () => request<GatewayUsageSettings>('/api/gateway/usage/settings'),
  setGatewayUsageSettings: (s: GatewayUsageSettings) =>
    request<GatewayUsageSettings>('/api/gateway/usage/settings', { method: 'PUT', body: JSON.stringify(s) }),
  configureClient: (client: ExternalClientId) =>
    request<ClientConfigResult>(`/api/clients/configure/${client}`, { method: 'POST' }),

  // MicroHarness
  agentStatus: () => request<AgentStatus>('/api/agent/status'),
  agentListProviders: () => request<AIProvidersResponse>('/api/agent/providers'),
  agentDetectOmniLLm: () =>
    request<{
      found: boolean
      omnillm_port?: number | null
      status: string
      engine: string
      model: string
      models?: string[]
      base_url: string
    }>('/api/agent/providers/omnillm/detect', { method: 'POST' }),
  agentTestProvider: (
    providerId: string,
    body: { base_url?: string; api_key?: string; api_format?: 'openai' | 'anthropic' },
  ) =>
    request<{ ok: boolean; status_code?: number; models: string[]; error?: string }>(
      `/api/agent/providers/${encodeURIComponent(providerId)}/test`,
      { method: 'POST', body: JSON.stringify(body) },
    ),
  agentGetConfig: () => request<AgentConfig>('/api/agent/config'),
  agentSaveConfig: (cfg: AgentConfig) =>
    request<AgentConfig>('/api/agent/config', { method: 'PUT', body: JSON.stringify(cfg) }),
  agentListPrompts: () => request<AgentPromptEntry[]>('/api/agent/prompts'),
  agentPreviewPrompt: (workspace?: string) =>
    request<{ rendered: string; tool_count: number; warnings: string[] }>(
      `/api/agent/prompts/rendered${workspace ? `?workspace=${encodeURIComponent(workspace)}` : ''}`,
    ),
  agentSavePrompt: (name: string, content: string) =>
    request<AgentPromptEntry>(`/api/agent/prompts/${encodeURIComponent(name)}`, {
      method: 'PUT',
      body: JSON.stringify({ content }),
    }),
  agentResetPrompt: (name: string) =>
    request<AgentPromptEntry>(`/api/agent/prompts/${encodeURIComponent(name)}/reset`, {
      method: 'POST',
    }),
  agentListMcp: () => request<MCPServerConfig[]>('/api/agent/mcp'),
  agentSaveMcp: (servers: MCPServerConfig[]) =>
    request<MCPServerConfig[]>('/api/agent/mcp', {
      method: 'PUT',
      body: JSON.stringify(servers),
    }),
  agentTestMcp: (name: string) =>
    request<{ name: string; ok: boolean; tool_count: number; tools: Array<Record<string, unknown>> }>(
      `/api/agent/mcp/${encodeURIComponent(name)}/test`,
      { method: 'POST' },
    ),
  agentListTools: () =>
    request<{
      core_tools: Array<{ name: string; description: string; source: string }>
      mcp_tools: Array<{ qualified_name: string; server_name: string; tool_name: string; description: string }>
      warnings: string[]
      total: number
    }>('/api/agent/tools'),
  agentListSessions: () => request<AgentSessionSummary[]>('/api/agent/sessions'),
  agentCreateSession: (title = 'Nueva sesión', workspace = '') =>
    request<AgentSession>('/api/agent/sessions', {
      method: 'POST',
      body: JSON.stringify({ title, workspace }),
    }),
  agentGetSession: (id: string) => request<AgentSession>(`/api/agent/sessions/${id}`),
  agentDeleteSession: (id: string) =>
    request<{ deleted: boolean }>(`/api/agent/sessions/${id}`, { method: 'DELETE' }),
  agentCompactSession: (id: string) =>
    request<AgentSession>(`/api/agent/sessions/${id}/compact`, { method: 'POST' }),
  agentAbortSession: (id: string) =>
    request<{ aborted: boolean }>(`/api/agent/sessions/${id}/abort`, { method: 'POST' }),
  agentGetWorkspaceTrust: (workspace?: string) =>
    request<WorkspaceTrustInfo>(
      `/api/agent/workspace/trust${workspace ? `?workspace=${encodeURIComponent(workspace)}` : ''}`,
    ),
  agentSetWorkspaceTrust: (workspace: string, trusted: boolean) =>
    request<WorkspaceTrustInfo>('/api/agent/workspace/trust', {
      method: 'POST',
      body: JSON.stringify({ workspace, trusted }),
    }),
  agentRespondApproval: (
    approvalId: string,
    decision: 'deny' | 'allow_once' | 'allow_session' | 'allow_always',
  ) =>
    request<{ ok: boolean }>(`/api/agent/approvals/${encodeURIComponent(approvalId)}`, {
      method: 'POST',
      body: JSON.stringify({ decision }),
    }),

  getUpdateStatus: (base = '/api/updates') => request<UpdateState>(`${base}/status`),
  checkUpdates: (base = '/api/updates') => request<UpdateState>(`${base}/check`, { method: 'POST' }),
  applyUpdate: (base = '/api/updates') => request<UpdateState>(`${base}/apply`, { method: 'POST' }),
  dismissUpdate: (base = '/api/updates') => request<UpdateState>(`${base}/dismiss`, { method: 'POST' }),
  saveUpdatePrefs: (
    prefs: { auto_check_updates?: boolean; auto_install_updates?: boolean },
    base = '/api/updates',
  ) =>
    request<UpdateState>(`${base}/preferences`, {
      method: 'PUT',
      body: JSON.stringify(prefs),
    }),

  // Context Kernel (managed services + ck-hub proxy)
  getCkStatus: () => request<ContextKernelStatus>('/api/context-kernel/status'),
  saveCkConfig: (cfg: ContextKernelConfig) =>
    request<ContextKernelStatus>('/api/context-kernel/config', {
      method: 'PUT',
      body: JSON.stringify(cfg),
    }),
  startCk: () => request<ContextKernelStatus>('/api/context-kernel/start', { method: 'POST' }),
  stopCk: () => request<ContextKernelStatus>('/api/context-kernel/stop', { method: 'POST' }),
  rotateCkTokens: () => request<ContextKernelStatus>('/api/context-kernel/rotate-tokens', { method: 'POST' }),
  getCkLogs: () =>
    request<{ hub: string[]; normal_engine: string[]; confidential_engine: string[] }>('/api/context-kernel/logs'),
  listCkProjects: () => request<{ items: CkProjectSummary[]; count: number }>('/api/context-kernel/hub/projects'),
  createCkProject: (body: {
    name: string
    repo_path: string
    vault_path?: string
    domain?: string
    embeddings?: string
    confidential?: boolean
    description?: string
  }) =>
    request<CkProjectSummary>('/api/context-kernel/hub/projects', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  deleteCkProject: (projectId: string) =>
    request<{ deleted: boolean; project_id: string }>(
      `/api/context-kernel/hub/projects/${encodeURIComponent(projectId)}`,
      { method: 'DELETE' },
    ),
  getCkProjectStatus: (projectId: string) =>
    request<CkProjectContextStatus>(`/api/context-kernel/hub/projects/${encodeURIComponent(projectId)}/status`),
  startCkIngest: (projectId: string, action: 'scan' | 'drift' | 'queue', llm = false) =>
    request<CkJobInfo>(`/api/context-kernel/hub/projects/${encodeURIComponent(projectId)}/ingest`, {
      method: 'POST',
      body: JSON.stringify({ action, llm }),
    }),
  startCkReindex: (projectId: string, confirm = false) =>
    request<CkJobInfo>(`/api/context-kernel/hub/projects/${encodeURIComponent(projectId)}/index`, {
      method: 'POST',
      body: JSON.stringify({ confirm }),
    }),
  getCkJob: (jobId: string) => request<CkJobInfo>(`/api/context-kernel/hub/jobs/${encodeURIComponent(jobId)}`),
  getCkProjectVault: (projectId: string) =>
    request<CkVaultInspect>(`/api/context-kernel/hub/projects/${encodeURIComponent(projectId)}/vault`),
  getCkProjectVaultNote: (projectId: string, noteId: string) =>
    request<CkVaultNoteDetail>(
      `/api/context-kernel/hub/projects/${encodeURIComponent(projectId)}/vault/note/${encodeURIComponent(noteId)}`,
    ),
  getCkProjectGovernance: (projectId: string) =>
    request<CkGovernanceInfo>(`/api/context-kernel/hub/projects/${encodeURIComponent(projectId)}/governance`),
  syncCkProjectRules: (projectId: string, checkOnly = false) =>
    request<{ in_sync: boolean; updated: string[]; drifted: string[] }>(
      `/api/context-kernel/hub/projects/${encodeURIComponent(projectId)}/rules/sync`,
      {
        method: 'POST',
        body: JSON.stringify({ check_only: checkOnly }),
      },
    ),
  getCkProjectRequirements: (projectId: string) =>
    request<CkRequirementsOverview>(`/api/context-kernel/hub/projects/${encodeURIComponent(projectId)}/requirements`),
  approveCkRequirementsChange: (projectId: string, changeId: string, approvedBy: string) =>
    request<{ requirements: CkRequirementsOverview }>(
      `/api/context-kernel/hub/projects/${encodeURIComponent(projectId)}/requirements/changes/${encodeURIComponent(changeId)}/approve`,
      {
        method: 'POST',
        body: JSON.stringify({ approved_by: approvedBy }),
      },
    ),
  listCkProjectSessions: (projectId: string, q = '') => {
    const params = q.trim() ? `?q=${encodeURIComponent(q.trim())}` : ''
    return request<{ items: CkSessionItem[]; count: number }>(
      `/api/context-kernel/hub/projects/${encodeURIComponent(projectId)}/sessions${params}`,
    )
  },
  syncCkProjectSessions: (projectId: string) =>
    request<{ session_ids: string[]; errors: string[] }>(
      `/api/context-kernel/hub/projects/${encodeURIComponent(projectId)}/sessions/sync`,
      {
        method: 'POST',
        body: JSON.stringify({ materialize: true }),
      },
    ),
  createCkSessionHandoff: (projectId: string, sessionId: string, targetAgent = 'opencode', tokenBudget = 2000) =>
    request<{ prompt_briefing?: string; governance?: Record<string, unknown>; files_touched?: string[] }>(
      `/api/context-kernel/hub/projects/${encodeURIComponent(projectId)}/sessions/${encodeURIComponent(sessionId)}/handoff`,
      {
        method: 'POST',
        body: JSON.stringify({ target_agent: targetAgent, token_budget: tokenBudget }),
      },
    ),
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
  return `${proto}//${window.location.host}${withBase(path)}`
}
