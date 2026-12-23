export type EngineId = 'basalt' | 'strata' | 'llamacpp' | 'vllm' | 'ollama'
export type ModelFormat = 'basalt' | 'gguf' | 'strata' | 'safetensors' | 'ollama'

export interface EngineCapability {
  id: EngineId
  name: string
  tagline: string
  accent: string
  default_port: number
  supported_formats: ModelFormat[]
  kv_options: string[]
  kv_v_separate: boolean
  supports_gpu_layers: boolean
  supports_vram_util: boolean
  supports_vram_reserve: boolean
  supports_budgets: boolean
  supports_resident_experts: boolean
  supports_ple_io: boolean
  supports_flash_attention: boolean
  supports_mmap_mlock: boolean
  supports_tensor_parallel: boolean
  supports_batch_sizes: boolean
  supports_cpu_threads: boolean
  supports_parallel: boolean
  supports_vision: boolean
  supports_mmproj: boolean
  supports_speculative: boolean
  supports_reasoning_effort: boolean
  supports_quantization_flag: boolean
  supports_dtype: boolean
  supports_prefix_caching: boolean
  supports_trust_remote_code: boolean
  supports_wsl: boolean
  max_context_limit: number
}

export interface EngineStatus {
  id: EngineId
  name: string
  installed: boolean
  binary_path: string
  version: string
  wsl_enabled: boolean
  supported_formats: ModelFormat[]
  default_port: number
  notes: string
  capability: EngineCapability
}

export interface ModelFolder {
  path: string
  label: string
  enabled: boolean
}

export interface LocalModel {
  id: string
  name: string
  path: string
  folder: string
  size_bytes: number
  format: ModelFormat
  quantization: string
  shard_count: number
  mmproj_path: string
  compatible_engines: EngineId[]
}

export interface ModelCompatibilityResult {
  model_id: string
  model_path: string
  model_name: string
  format: ModelFormat
  engine: EngineId
  compatible: boolean
  status: 'compatible' | 'incompatible' | 'engine_not_installed' | 'cloud_offloaded' | 'error'
  reason: string
  checked_at: number
  cached: boolean
}

export interface EngineCompatibleModelsResponse {
  engine: EngineId
  engine_installed: boolean
  engine_notes: string
  compatible_models: LocalModel[]
  rejected_models: ModelCompatibilityResult[]
  probed_count: number
}

export interface LaunchConfig {
  engine: EngineId
  model_path: string
  model_name: string
  /** Strata only: start a preset saved in Strata instead of model_path. */
  strata_preset?: string
  strata_preset_access?: string
  strata_preset_listen?: string
  host: string
  allow_external?: boolean
  allow_unauthenticated_external?: boolean
  port: number
  api_key: string
  preset_id?: string
  max_context: number
  max_output_tokens: number
  kv_cache_type: string
  kv_cache_type_v: string
  gpu: string
  gpu_layers: number
  gpu_memory_utilization: number
  vram_reserve_mib: number
  vram_budget_gib: number | null
  ram_budget_gib: number | null
  resident_experts: boolean
  ple_io: string
  flash_attention: string
  mmap: boolean
  mlock: boolean
  tensor_parallel_size: number
  cpu_threads: number
  batch_size: number
  ubatch_size: number
  parallel: number
  vision: string
  mmproj_path: string
  spec_tokens: number
  drafter: string
  reasoning_effort: string
  quantization: string
  dtype: string
  trust_remote_code: boolean
  enable_prefix_caching: boolean
  temperature: number
  top_p: number
  top_k: number
  min_p: number
  repeat_penalty: number
  seed: number
  extra_args: string
}

export interface ModelPreset {
  id: string
  name: string
  engine: EngineId
  model_path: string
  config: LaunchConfig
  updated_at: string
}

export interface AppSettings {
  model_folders: ModelFolder[]
  default_download_dir: string
  hf_token: string
  engine_paths: Record<string, string>
  vllm_use_wsl: boolean
  vllm_wsl_distro: string
  vllm_wsl_python: string
}

export interface HFSearchResult {
  repo_id: string
  author: string
  name: string
  downloads: number
  likes: number
  tags: string[]
  pipeline_tag: string
  last_modified: string
  variant: string
  compatible_engines: EngineId[]
  curated: boolean
  description: string
}

export interface HFQuantOption {
  id: string
  label: string
  quantization: string
  format: ModelFormat
  files: string[]
  total_bytes: number
  shard_count: number
  mmproj_files: string[]
  fit_status: 'vram_fit' | 'hybrid_fit' | 'tight' | 'too_large' | 'unknown'
  fit_note: string
}

export interface DownloadTask {
  id: string
  repo_id: string
  quant_label: string
  target_dir: string
  files: string[]
  status: 'queued' | 'downloading' | 'completed' | 'failed' | 'cancelled'
  downloaded_bytes: number
  total_bytes: number
  percent: number
  speed_mbps: number
  eta_seconds: number | null
  error: string
  saved_path: string
  created_at: string
  /** verificando (SHA-256) · reanudando (after a restart) */
  phase?: string
}

export interface GpuTelemetry {
  index: number
  name: string
  util_gpu: number
  util_mem: number
  vram_used_mib: number
  vram_total_mib: number
  temp_c: number
  power_w: number
  power_limit_w: number
  sm_clock_mhz: number
  mem_clock_mhz: number
}

export interface TelemetrySnapshot {
  timestamp: number
  cpu_percent: number
  cpu_per_core: number[]
  ram_used_bytes: number
  ram_total_bytes: number
  ram_percent: number
  gpus: GpuTelemetry[]
  decode_tps: number
  prefill_tps: number
  total_prompt_tokens: number
  total_output_tokens: number
  total_tokens: number
  total_requests: number
  last_ttft_ms: number
  peak_tps: number
  active_slots: number
  kv_used_pct: number
}

export interface ServerState {
  status: 'stopped' | 'starting' | 'loading' | 'running' | 'error'
  engine: EngineId | null
  model_name: string
  model_path: string
  pid: number | null
  api_url: string
  health_url: string
  bind_host?: string
  external_access?: boolean
  external_urls?: string[]
  preview_cmd: string
  started_at: number | null
  error: string
  config: LaunchConfig | null
  /** Service mode: true when OmniLLm launched it with an internal key; false on an engine adopted with a key of
   * its own (it has to be relaunched). Absent on older backends. */
  key_managed?: boolean
}

export interface SystemInfo {
  os: string
  platform_system?: 'windows' | 'darwin' | 'linux'
  python: string
  cpu_count_logical: number
  cpu_count_physical: number
  ram_total_bytes: number
  ram_available_bytes: number
  gpus: GpuTelemetry[]
  lan_ips?: string[]
}

export interface EnginePreviewResponse {
  command: string
  argv: string[]
  api_url: string
  health_url: string
  bind_host?: string
  external_access?: boolean
  external_urls?: string[]
  generated_files: Record<string, unknown>
  warnings: string[]
}

export interface FSBrowseEntry {
  name: string
  path: string
  is_dir: boolean
  size_bytes: number
}

export interface FSShortcut {
  label: string
  path: string
}

export interface FSBrowseResponse {
  current_path: string
  parent_path: string
  drives: string[]
  shortcuts: FSShortcut[]
  entries: FSBrowseEntry[]
}

export type ExternalClientId = 'opencode' | 'deepseek-harness'

export interface ExternalClientInfo {
  id: ExternalClientId
  title: string
  config_path: string
  exists: boolean
  installed: boolean
}

export type ClientsStatus = Record<ExternalClientId, ExternalClientInfo>

export interface ClientConfigResult {
  client: ExternalClientId
  title: string
  path: string
  backup_path: string
  model_id: string
  base_url: string
  provider: string
  preview: string
  /** `router`: through the OmniLLm router (own key, `omnillm` model); `motor`: straight to the engine. */
  via?: 'router' | 'motor'
}

// ── Model router (gateway) ────────────────────────────────────────────────
export type GatewayPrivacy = 'privado' | 'publico'
export type GatewayApiFormat = 'openai' | 'anthropic'

export interface GatewayConfig {
  enabled: boolean
  host: string
  port: number
  // Names other machines may call it by (its host name, a DNS alias); its IPs are accepted without listing them
  allowed_hosts?: string[]
}

export interface GatewayStatus {
  config: GatewayConfig
  running: boolean
  url: string
  // Addresses other machines can use to call it (its IPs, then the names above); empty on loopback
  lan_hosts?: string[]
  error: string
  local_engine: { running: boolean; model: string }
  backends: number
  clients: number
}

/** Price of a backend in the router's currency (per million tokens, and per hour of use). All zero = free. */
export interface GatewayTariff {
  input_mtok: number
  /** null = same as input_mtok */
  cached_mtok: number | null
  output_mtok: number
  hour: number
}

export interface GatewayUsageSettings {
  currency: string
  /** Internal rate of the engine OmniLLm runs (its GPU hour, or per token). */
  local: GatewayTariff
  /** Most that one account, and the whole router, may spend in a day, in that currency (0 = no limit). */
  daily_cost_per_account: number
  daily_cost_total: number
}

export type GatewayUsageGroup = 'person' | 'project' | 'client' | 'model' | 'backend' | 'day' | 'month'

export interface GatewayUsageRow {
  person?: string
  project?: string
  client?: string
  model?: string
  backend?: string
  day?: string
  month?: string
  requests: number
  errors: number
  prompt_tokens: number
  output_tokens: number
  cache_read_tokens: number
  /** Requests whose tokens the backend didn't report (estimated). */
  estimated: number
  cost: number
  seconds: number
  currencies: string[]
}

export interface GatewayUsageSummary {
  currency: string
  group_by: GatewayUsageGroup[]
  rows: GatewayUsageRow[]
  totals: Omit<GatewayUsageRow, GatewayUsageGroup | 'currencies'>
}

export interface GatewayBackend {
  id: string
  name: string
  base_url: string
  api_format: GatewayApiFormat
  privacy: GatewayPrivacy
  api_key: string
  models: string[]
  extra_headers: Record<string, string>
  provider: string
  /** Context window of its models (sizes the Context Kernel package); null = unknown (32k). */
  context_window: number | null
  /** Thinking-mode APIs that need `reasoning_content` echoed back (DeepSeek, Kimi…). */
  reasoning_content_echo: boolean
  /** Its price, for the usage ledger (missing on older servers). */
  tariff?: GatewayTariff
  /** How its key is sent to an Anthropic-format API (null = x-api-key). */
  auth?: 'x-api-key' | 'bearer' | null
  enabled: boolean
}

export type GatewayRouteKind = 'fusion' | 'fallback'
export type GatewayFusionMode = 'revision' | 'sintesis'

/** A composite route clients ask for as `fusion/<id>` or `fallback/<id>` (listed in /v1/models). */
export interface GatewayRoute {
  id: string
  kind: GatewayRouteKind
  description: string
  models: string[]
  /** Fusion only: who writes the answer ('' = the first model). */
  synthesizer: string
  /** Fusion only: cap on each panel draft or review (null = the request's; reviews 1024). */
  panel_max_tokens: number | null
  /** Fusion only: revision = solve → review → fix; sintesis = panel → synthesis. */
  mode?: GatewayFusionMode
  /** Fusion sintesis only: the panel on every turn, not just the user's. */
  every_turn?: boolean
  enabled: boolean
}

export interface GatewayRouteView extends GatewayRoute {
  name: string
  /** '' = no member can be routed now. */
  privacy: GatewayPrivacy | ''
  unavailable: { model: string; reason: string }[]
}

export interface GatewayCatalogModel {
  id: string
  name?: string
  contextLength?: number
  maxOutputTokens?: number
  toolCalling?: boolean
  supportsVision?: boolean
  supportsReasoning?: boolean
}

/** A backend template: OmniRoute's provider registry plus local servers. */
/** A Context Kernel project, as the router lists it to publish it to users. */
export interface GatewayHubProject {
  project_id: string
  name: string
  confidential: boolean
  context_mode: 'libre' | 'ligero' | 'estricto'
}

export interface GatewayCatalogEntry {
  /** One of the main LLM API providers, offered first. */
  featured?: boolean
  provider: string
  name: string
  category: 'local' | 'remote'
  api_format: GatewayApiFormat
  base_url: string
  auth: 'bearer' | 'x-api-key' | 'none'
  requires_api_key: boolean
  privacy: GatewayPrivacy
  extra_headers: Record<string, string>
  default_context_length: number | null
  context_window: number | null
  passthrough_models: boolean
  requires_reasoning_content_echo: boolean
  models: GatewayCatalogModel[]
}

export type GatewayCkEngine = 'normal' | 'confidencial'

export interface GatewayClient {
  id: string
  name: string
  nda: boolean
  key_hint: string
  created_at: number
  /** Who this key belongs to, for the usage ledger. */
  person?: string
  /** Context Kernel project whose context and specs the router adds to each user turn. */
  ck_project: string
  ck_engine: GatewayCkEngine
  ck_specs: boolean
  /** Projects this key may ask for per request (X-OmniLLm-Project); "*" = all. */
  ck_projects?: string[]
}

export interface GatewayContextSettings {
  normal_url: string
  confidential_url: string
  /** Masked; send it back unchanged to keep it, empty to delete it. */
  normal_token: string
  confidential_token: string
  client_name: string
  /** The engines come from OMNILLM_CK_* (e.g. the platform supervises them): read-only. */
  managed_externally?: boolean
}

export interface GatewayContextTest {
  ok: boolean
  error?: string
  confidential?: boolean
  requirements_status?: string
  requirements?: number
  notes?: number
  confidential_notice?: string | null
}

export interface GatewayClientCreated extends GatewayClient {
  key: string
  note: string
}

export interface GatewayRecentEntry {
  ts: number
  client: string
  model: string
  backend: string
  privacy: GatewayPrivacy | ''
  confidential: boolean
  status: number
  ms: number
  /** Client API, or `cliente→backend` when the router translated it. */
  api?: string
  /** Context Kernel stage: ok/cache with notes, error, rechazado… */
  context?: string
  person?: string
  project?: string
  prompt_tokens?: number
  output_tokens?: number
  cache_read_tokens?: number
  /** The backend reported no usage: tokens are an estimate. */
  estimated?: boolean
  cost?: number
  currency?: string
}

export interface StrataPreset {
  name: string
  family: string
  model: string
  model_path: string
  context: number | null
  port: number
  access: string
  listen?: string
  vision: string
  has_api_key: boolean
  last_used: string
}

export interface EngineInstallCatalogItem {
  engine: EngineId
  name: string
  supported: boolean
  method: string
  command_preview: string
  notes: string
  version?: string
  sha256?: string
}

export interface EngineInstallJob {
  id: string
  engine: EngineId
  status: 'running' | 'completed' | 'failed'
  command_preview: string
  logs: string[]
  binary_path: string
  error: string
  started_at: number
  finished_at: number | null
}

export interface ProviderUserConfig {
  base_url: string
  api_key: string
  model: string
  api_format?: 'openai' | 'anthropic' | null
}

export interface AIProviderInfo {
  id: string
  name: string
  category: 'local' | 'remote'
  featured: boolean
  badge: string
  description: string
  api_format: 'openai' | 'anthropic'
  default_base_url: string
  default_model: string
  suggested_models: string[]
  requires_api_key: boolean
  api_key_placeholder: string
  docs_hint: string
  extra_headers: Record<string, string>
}

export interface AIProvidersResponse {
  active_provider: string
  standalone: boolean
  providers: AIProviderInfo[]
  provider_configs: Record<string, ProviderUserConfig>
}

export interface AppModeInfo {
  mode: 'omnillm' | 'microharness'
  name: string
  version: string
  micro_harness_version?: string
  /** OmniLLm as a service of the Plataforma: no embedded MicroHarness. */
  service?: boolean
  micro_harness_source?: string
}

export interface AgentConfig {
  workspace_dir: string
  max_steps: number
  temperature: number
  max_tokens: number
  enable_core_tools: boolean
  enable_mcp: boolean
  active_provider: string
  provider_configs: Record<string, ProviderUserConfig>
  base_url_override: string
  model_override: string
  api_key_override: string
  extra_system_note: string
  allowed_paths?: string[]
  tool_approvals?: Record<string, 'ask' | 'allow'>
  trusted_workspaces?: string[]
}

export interface WorkspaceTrustInfo {
  workspace: string
  has_instructions: boolean
  instruction_files: string[]
  trusted: boolean
  requires_confirmation: boolean
}

export interface ToolApprovalRequest {
  approval_id: string
  session_id: string
  tool: string
  arguments: Record<string, unknown>
}

export interface AgentStatus {
  ready: boolean
  base_url: string
  model: string
  engine: string
  reason: string
  workspace_dir: string
  mcp_count: number
  active_provider?: string
  provider_name?: string
  api_format?: 'openai' | 'anthropic'
  standalone?: boolean
}

export interface AgentPromptEntry {
  name: string
  description: string
  content: string
  default_content: string
  file_path: string
  is_customized: boolean
}

export interface MCPServerConfig {
  name: string
  transport: 'stdio' | 'http'
  enabled: boolean
  command: string
  args: string[]
  env: Record<string, string>
  inherit_env?: boolean
  url: string
  headers: Record<string, string>
  timeout_s: number
}

export interface AgentSessionSummary {
  id: string
  title: string
  workspace: string
  created_at: number
  updated_at: number
  message_count: number
}

export interface AgentSession {
  id: string
  title: string
  workspace: string
  created_at: number
  updated_at: number
  messages: Array<{
    role: 'user' | 'assistant' | 'tool'
    content?: string
    reasoning?: string
    tool_calls?: Array<{
      id: string
      type: string
      function: { name: string; arguments: string }
    }>
    tool_call_id?: string
    name?: string
    ok?: boolean
  }>
}

export type UpdateStatus =
  | 'idle'
  | 'checking'
  | 'available'
  | 'up_to_date'
  | 'downloading'
  | 'installing'
  | 'ready_to_restart'
  | 'error'

export interface UpdateState {
  app_name: string
  github_repo: string
  current_version: string
  latest_version: string
  release_url: string
  release_name: string
  release_notes: string
  published_at: string
  asset_name: string
  asset_url: string
  asset_size_bytes: number
  downloaded_bytes: number
  download_progress_pct: number
  status: UpdateStatus
  error: string
  message: string
  checked_at: string
  update_available: boolean
  dismissed: boolean
  auto_check_updates: boolean
  auto_install_updates: boolean
  can_self_update: boolean
  is_frozen: boolean
}

export interface ContextKernelConfig {
  enabled: boolean
  repo_path: string
  hub_db_path: string
  host: string
  hub_port: number
  normal_port: number
  confidential_port: number
  sync_gateway: boolean
  confidential_clients: string
  sync_interval: number
}

export interface ContextKernelServiceState {
  running: boolean
  pid: number | null
  url: string
  started_at: number | null
  error: string
}

export interface ContextKernelStatus {
  config: ContextKernelConfig
  installation: {
    installed: boolean
    source: string
    repo_root: string
    detail: string
  }
  hub_db_path: string
  /** The platform (OMNILLM_CK_*) supervises ck-hub and the engines: OmniLLm starts none of its own. */
  managed_externally?: boolean
  running: boolean
  any_running: boolean
  services: {
    hub: ContextKernelServiceState
    normal_engine: ContextKernelServiceState
    confidential_engine: ContextKernelServiceState
  }
  gateway_sync: {
    synced: boolean
    normal_url: string
    confidential_url: string
    normal_token: string
    confidential_token: string
  }
}

export type CkEmbeddingProvider = 'auto' | 'gemini' | 'openrouter' | 'openai' | 'local' | 'hash'

export interface CkProjectSummary {
  project_id: string
  name: string
  repo_path: string
  vault_path: string
  domain: string
  index_db_path: string
  embeddings: CkEmbeddingProvider
  description: string
  confidential: boolean
  session_count: number
  vault_exists: boolean
  vault_notes: number
  index_exists: boolean
  last_sync: string | null
  created_at: string
  updated_at: string
}

export interface CkJobInfo {
  job_id: string
  project_id: string
  action: string
  status: 'running' | 'ok' | 'error'
  returncode: number | null
  started_at: string
  finished_at: string | null
  output: string[]
}

export interface CkVaultNoteEntry {
  id: string
  title: string
  type: string
  domain: string
  provenance: string
  volatility: string
  status: string
  pinned: boolean
  rel_path: string
  updated_at?: string
}

export interface CkVaultInspect {
  configured: boolean
  path: string | null
  total_notes: number
  pinned_count: number
  sessions_materialized: number
  domains: Record<string, number>
  statuses: Record<string, number>
  provenances: Record<string, number>
  has_review_queue_file: boolean
  review_queue: CkVaultNoteEntry[]
  notes: CkVaultNoteEntry[]
}

export interface CkVaultNoteDetail {
  id: string
  title: string
  rel_path: string
  frontmatter: Record<string, unknown>
  body: string
}

export interface CkGovernanceInfo {
  rules: {
    available: boolean
    standards_path: string
    in_sync: boolean
    updated: string[]
    unchanged: string[]
    drifted: string[]
    profile?: {
      status: string
      reviewed_by: string
      reviewed_at: string
      components: Array<{
        id: string
        path: string
        language: string
        version: string
        runtime: string
        package_manager: string
        naming: Record<string, string>
        checks: string[]
      }>
      rules: Array<{
        id: string
        description: string
        pattern: string
        paths: string[]
      }>
      error?: string
    }
  }
  bridge: {
    exists: boolean
    path: string
    data: Record<string, unknown> | null
    error?: string
  }
}

export interface CkRequirementsOverview {
  available: boolean
  dir: string
  status: 'vigente' | 'no-valido' | 'ausente'
  digest: string
  errors: string[]
  count: number
  capabilities: Array<{
    id: string
    description?: string
    always?: boolean
    requirements: Array<{
      id: string
      name: string
      text: string
      scenarios: Array<{
        name: string
        checks: string[]
        unknown_checks?: string[]
      }>
    }>
  }>
  changes: Array<{
    id: string
    why: string
    what: string
    tasks: { done: number; total: number }
    errors: string[]
    approvable: boolean
  }>
  archived: Array<{
    id: string
    approved_by: string
    approved_at: string
  }>
}

export interface CkSessionItem {
  session_id: string
  agent: string
  title: string
  workspace: string
  phase?: string | null
  updated_at: string
  message_count?: number
  files_touched?: string[]
  snippet?: string
}

export interface CkProjectContextStatus {
  index?: {
    exists?: boolean
    indexed_notes?: number
    unindexed_count?: number
    changed_count?: number
    deleted_count?: number
    invalid_count?: number
  }
  vault?: {
    total_notes?: number
  }
  sessions?: {
    hub_sessions?: number
    missing_notes_count?: number
    last_sync?: string | null
  }
  running_job?: CkJobInfo | null
  project?: {
    project_id: string
    embeddings: string
    confidential: boolean
    paid_embeddings: boolean
  }
}
