import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  Activity,
  Bot,
  CloudDownload,
  Copy,
  Cpu,
  Database,
  FolderKanban,
  Globe,
  Lock,
  Network,
  Plug,
  Rocket,
  Settings as SettingsIcon,
  Square,
} from 'lucide-react'
import { api, DEFAULT_LAUNCH_CONFIG, wsUrl } from './api'
import { UpdateBanner } from './components/UpdateBanner'
import { ContextKernelPage } from './pages/ContextKernelPage'
import { DashboardPage } from './pages/DashboardPage'
import { HubPage } from './pages/HubPage'
import { LauncherPage } from './pages/LauncherPage'
import { ModelsPage } from './pages/ModelsPage'
import { RouterPage } from './pages/RouterPage'
import { UsageCard } from './pages/RouterUsage'
import { SettingsPage } from './pages/SettingsPage'
import { currentBase, withBase } from './base'
import {
  AppSettings,
  ClientConfigResult,
  ClientsStatus,
  EngineId,
  EngineStatus,
  ExternalClientId,
  LaunchConfig,
  LocalModel,
  ModelPreset,
  ServerState,
  SystemInfo,
  TelemetrySnapshot,
} from './types'

type TabId =
  | 'monitor'
  | 'launcher'
  | 'models'
  | 'hub'
  | 'router'
  | 'providers'
  | 'users'
  | 'usage'
  | 'context-kernel'
  | 'chat'
  | 'settings'

// Embedded in the Plataforma shell (`?embedded=1&tab=…`): only the page, without sidebar or update banners. The shell
// owns the navigation, the agent (MicroHarness) and Context Kernel, so those tabs are not offered here.
const PARAMS = new URLSearchParams(window.location.search)
const EMBEDDED = PARAMS.get('embedded') === '1'
// `usage` (the router's ledger on its own) only embedded: the Plataforma gives it its own section.
// `providers`, `users` and `usage` split the router page into the Plataforma's sections.
const EMBEDDABLE_TABS: TabId[] = ['monitor', 'launcher', 'models', 'hub', 'router', 'providers', 'users', 'usage', 'settings']

/** The usage ledger on its own (the Plataforma's «Consumo» section). */
function UsagePage() {
  const [error, setError] = useState('')
  return (
    <>
      {error && <div className="alert-banner" style={{ marginBottom: 12 }}>{error}</div>}
      <UsageCard onError={setError} />
    </>
  )
}

function embeddableTab(value: unknown): TabId | null {
  return EMBEDDABLE_TABS.includes(value as TabId) ? (value as TabId) : null
}

const EMPTY_TELEMETRY: TelemetrySnapshot = {
  timestamp: 0,
  cpu_percent: 0,
  cpu_per_core: [],
  ram_used_bytes: 0,
  ram_total_bytes: 0,
  ram_percent: 0,
  gpus: [],
  decode_tps: 0,
  prefill_tps: 0,
  total_prompt_tokens: 0,
  total_output_tokens: 0,
  total_tokens: 0,
  total_requests: 0,
  last_ttft_ms: 0,
  peak_tps: 0,
  active_slots: 0,
  kv_used_pct: 0,
}

export function App() {
  const [appMode, setAppMode] = useState<'loading' | 'omnillm' | 'microharness'>('loading')
  // OmniLLm as a service of the Plataforma (`OMNILLM_SERVICE=1`): MicroHarness is its own service there. `null`
  // until /api/app/mode answers, so nothing asks the embedded MicroHarness before knowing it exists.
  const [serviceMode, setServiceMode] = useState<boolean | null>(null)
  const [appVersion, setAppVersion] = useState('')
  const [mhVersion, setMhVersion] = useState('')
  const [mhSource, setMhSource] = useState('')
  const mhFrameRef = useRef<HTMLIFrameElement>(null)
  const [tab, setTab] = useState<TabId>(() => (EMBEDDED && embeddableTab(PARAMS.get('tab'))) || 'monitor')
  const [engines, setEngines] = useState<EngineStatus[]>([])
  const [localModels, setLocalModels] = useState<LocalModel[]>([])
  const [presets, setPresets] = useState<ModelPreset[]>([])
  const [settings, setSettings] = useState<AppSettings>({
    model_folders: [],
    default_download_dir: '',
    hf_token: '',
    engine_paths: {},
    vllm_use_wsl: true,
    vllm_wsl_distro: '',
    vllm_wsl_python: 'vllm',
  })
  const [serverState, setServerState] = useState<ServerState>({
    status: 'stopped',
    engine: null,
    model_name: '',
    model_path: '',
    pid: null,
    api_url: '',
    health_url: '',
    preview_cmd: '',
    started_at: null,
    error: '',
    config: null,
  })
  const [config, setConfig] = useState<LaunchConfig>(DEFAULT_LAUNCH_CONFIG)
  const [history, setHistory] = useState<TelemetrySnapshot[]>([])
  const [latest, setLatest] = useState<TelemetrySnapshot>(EMPTY_TELEMETRY)
  const [logs, setLogs] = useState<string[]>([])
  const [clientsStatus, setClientsStatus] = useState<ClientsStatus | null>(null)
  const [systemInfo, setSystemInfo] = useState<SystemInfo | null>(null)
  const [clientBusy, setClientBusy] = useState<ExternalClientId | null>(null)
  const [clientResult, setClientResult] = useState<ClientConfigResult | null>(null)
  const [clientError, setClientError] = useState('')

  const refreshAll = useCallback(async () => {
    const [eng, mods, pres, sett, st, hist, clSt, sysInfo] = await Promise.all([
      api.getEngines(),
      api.getLocalModels(),
      api.getPresets(),
      api.getSettings(),
      api.getEngineStatus(),
      api.getTelemetryHistory(),
      api.getClientsStatus().catch(() => null),
      api.getSystemInfo().catch(() => null),
    ])
    setEngines(eng)
    setLocalModels(mods)
    setPresets(pres)
    setSettings(sett)
    setServerState(st)
    if (clSt) setClientsStatus(clSt)
    if (sysInfo) setSystemInfo(sysInfo)
    if (hist.length > 0) {
      setHistory(hist)
      setLatest(hist[hist.length - 1])
    }
  }, [])

  useEffect(() => {
    if (!EMBEDDED) return
    const onMessage = (ev: MessageEvent) => {
      if (ev.origin !== window.location.origin) return
      const payload = ev.data as { type?: string; tab?: string } | null
      const next = payload?.type === 'plataforma:set-tab' ? embeddableTab(payload.tab) : null
      if (next) setTab(next)
    }
    window.addEventListener('message', onMessage)
    return () => window.removeEventListener('message', onMessage)
  }, [])

  useEffect(() => {
    api
      .getAppMode()
      .then((res) => {
        setAppMode(res.mode)
        setAppVersion(res.version || '')
        setServiceMode(Boolean(res.service))
        setMhVersion(res.micro_harness_version || '')
        setMhSource(res.micro_harness_source || '')
      })
      .catch(() => {
        setAppMode('omnillm')
        setServiceMode(false)
      })
  }, [])

  useEffect(() => {
    if (appMode === 'omnillm') {
      refreshAll().catch(() => {})
    }
  }, [appMode, refreshAll])

  // Notify embedded MicroHarness iframe when the engine status changes
  useEffect(() => {
    if (tab !== 'chat') return
    mhFrameRef.current?.contentWindow?.postMessage(
      { type: 'omnillm:server-status', status: serverState.status },
      window.location.origin,
    )
  }, [tab, serverState.status])
  // Poll server status lightly every 2s so status pill always reflects health
  useEffect(() => {
    if (appMode !== 'omnillm') return
    const id = setInterval(() => {
      api
        .getEngineStatus()
        .then(setServerState)
        .catch(() => {})
    }, 2000)
    return () => clearInterval(id)
  }, [appMode])

  // WebSocket Telemetry
  useEffect(() => {
    if (appMode !== 'omnillm') return
    let ws: WebSocket | null = null
    let closed = false
    const connect = () => {
      ws = new WebSocket(wsUrl('/ws/telemetry'))
      ws.onmessage = (ev) => {
        try {
          const snap = JSON.parse(ev.data) as TelemetrySnapshot
          setLatest(snap)
          setHistory((prev) => [...prev.slice(-119), snap])
        } catch {
          /* ignore */
        }
      }
      ws.onclose = () => {
        if (!closed) setTimeout(connect, 2000)
      }
    }
    connect()
    return () => {
      closed = true
      ws?.close()
    }
  }, [appMode])

  // WebSocket Logs
  useEffect(() => {
    if (appMode !== 'omnillm') return
    let ws: WebSocket | null = null
    let closed = false
    const connect = () => {
      setLogs([])
      ws = new WebSocket(wsUrl('/ws/logs'))
      ws.onmessage = (ev) => {
        setLogs((prev) => [...prev.slice(-1999), ev.data])
      }
      ws.onclose = () => {
        if (!closed) setTimeout(connect, 2500)
      }
    }
    connect()
    return () => {
      closed = true
      ws?.close()
    }
  }, [appMode])

  const handleStart = async (cfg: LaunchConfig) => {
    const st = await api.startEngine(cfg)
    setServerState(st)
    setTab('monitor')
  }

  const handleStop = async () => {
    const st = await api.stopEngine()
    setServerState(st)
  }

  const handleConfigureClient = async (client: ExternalClientId) => {
    setClientBusy(client)
    setClientError('')
    try {
      const res = await api.configureClient(client)
      setClientResult(res)
      const clSt = await api.getClientsStatus().catch(() => null)
      if (clSt) setClientsStatus(clSt)
    } catch (e) {
      setClientError(e instanceof Error ? e.message : 'No se pudo configurar el cliente')
    } finally {
      setClientBusy(null)
    }
  }

  const handleLoadInLauncher = (model: LocalModel, preferredEngine?: EngineId) => {
    const eng = preferredEngine || model.compatible_engines[0] || 'llamacpp'
    const engObj = engines.find((e) => e.id === eng)
    setConfig((prev) => ({
      ...prev,
      engine: eng,
      port: engObj?.default_port ?? prev.port,
      model_path: model.path,
      model_name: model.name,
      mmproj_path: model.mmproj_path || '',
      vision: model.mmproj_path ? 'gpu' : 'off',
      kv_cache_type: 'auto',
    }))
    setTab('launcher')
  }

  const statusPillClass =
    serverState.status === 'running'
      ? 'pill ok'
      : serverState.status === 'loading' || serverState.status === 'starting'
        ? 'pill info'
        : serverState.status === 'error'
          ? 'pill err'
          : 'pill'

  const statusLabel: Record<ServerState['status'], string> = {
    stopped: 'Detenido',
    starting: 'Iniciando...',
    loading: 'Cargando pesos...',
    running: 'En línea',
    error: 'Error',
  }

  const gpu0 = latest.gpus[0]

  return (
    <div className="app-shell" style={EMBEDDED ? { gridTemplateColumns: '1fr' } : undefined}>
      {EMBEDDED ? null : (
      <aside className="sidebar">
        <div className="brand">
          <img src={withBase('/logo-icon.png')} alt="OmniLLm" className="brand-logo" />
          <div>
            <div className="brand-title">OmniLLm</div>
            <div className="brand-sub">Local Multi-Engine Inference</div>
          </div>
        </div>

        <nav className="nav-list">
          <button className={`nav-item ${tab === 'monitor' ? 'active' : ''}`} onClick={() => setTab('monitor')}>
            <Activity size={17} />
            Monitor
          </button>
          <button className={`nav-item ${tab === 'launcher' ? 'active' : ''}`} onClick={() => setTab('launcher')}>
            <Rocket size={17} />
            Lanzador
          </button>
          <button className={`nav-item ${tab === 'models' ? 'active' : ''}`} onClick={() => setTab('models')}>
            <FolderKanban size={17} />
            Modelos Locales
            <span className="nav-badge mono">{localModels.length}</span>
          </button>
          <button className={`nav-item ${tab === 'hub' ? 'active' : ''}`} onClick={() => setTab('hub')}>
            <CloudDownload size={17} />
            Hugging Face
          </button>
          <button className={`nav-item ${tab === 'router' ? 'active' : ''}`} onClick={() => setTab('router')}>
            <Network size={17} />
            Router
          </button>
          <button className={`nav-item ${tab === 'context-kernel' ? 'active' : ''}`} onClick={() => setTab('context-kernel')}>
            <Database size={17} />
            Context Kernel
          </button>
          {serviceMode ? null : (
            <button className={`nav-item ${tab === 'chat' ? 'active' : ''}`} onClick={() => setTab('chat')}>
              <Bot size={17} />
              MicroHarness
            </button>
          )}
          <button className={`nav-item ${tab === 'settings' ? 'active' : ''}`} onClick={() => setTab('settings')}>
            <SettingsIcon size={17} />
            Ajustes
          </button>
        </nav>

        <div className="sidebar-footer">
          <div style={{ display: 'flex', justifyContent: 'space-between', color: 'var(--text-secondary)' }}>
            <span>Motores listos</span>
            <span className="mono">
              {engines.filter((e) => e.installed).length}/{engines.length}
            </span>
          </div>
          {appVersion && (
            <div style={{ display: 'flex', justifyContent: 'space-between', color: 'var(--text-muted)', fontSize: 11.5 }}>
              <span>Versión</span>
              <span className="mono">v{appVersion}</span>
            </div>
          )}
          {mhVersion && (
            <div
              style={{ display: 'flex', justifyContent: 'space-between', color: 'var(--text-muted)', fontSize: 11.5 }}
              title={mhSource ? `Origen: ${mhSource}` : undefined}
            >
              <span>MicroHarness</span>
              <span className="mono">v{mhVersion}</span>
            </div>
          )}
          {gpu0 && (
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, color: 'var(--text-muted)' }}>
              <Cpu size={13} color="var(--emerald)" />
              <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{gpu0.name}</span>
            </div>
          )}
        </div>
      </aside>
      )}

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <span className={statusPillClass}>
              <span className={`dot ${serverState.status !== 'stopped' && serverState.status !== 'error' ? 'pulse' : ''}`} />
              {statusLabel[serverState.status]}
            </span>
            {serverState.engine && (
              <span className="pill violet mono">
                {serverState.engine} · {serverState.model_name || serverState.config?.strata_preset || 'sin nombre'}
              </span>
            )}
            {serverState.api_url && serverState.status === 'running' && (
              <>
                <button
                  className="pill info mono"
                  style={{ cursor: 'pointer' }}
                  onClick={() => navigator.clipboard?.writeText(`${serverState.api_url}/v1`)}
                  title="Copiar URL API OpenAI"
                >
                  {serverState.api_url}/v1 <Copy size={11} />
                </button>
                {serverState.external_access ? (
                  serverState.external_urls && serverState.external_urls.length > 0 ? (
                    <button
                      className="pill ok mono"
                      style={{ cursor: 'pointer' }}
                      onClick={() => navigator.clipboard?.writeText(`${serverState.external_urls![0]}/v1`)}
                      title="Servidor accesible en red local — clic para copiar URL LAN"
                    >
                      <Globe size={11} /> LAN · {serverState.external_urls[0]}/v1 <Copy size={11} />
                    </button>
                  ) : (
                    <span className="pill ok" title="Escuchando conexiones externas en la red local">
                      <Globe size={11} /> LAN ({serverState.bind_host || '0.0.0.0'})
                    </span>
                  )
                ) : (
                  <span className="pill" title="Solo accesible desde este equipo (127.0.0.1)">
                    <Lock size={11} /> Solo local
                  </span>
                )}
                <button
                  className="btn btn-sm"
                  disabled={clientBusy !== null}
                  onClick={() => handleConfigureClient('opencode')}
                  title="Configurar OpenCode para usar el modelo activo"
                >
                  <Plug size={12} color="var(--cyan)" />
                  {clientBusy === 'opencode' ? 'Configurando...' : 'Configurar OpenCode'}
                </button>
                <button
                  className="btn btn-sm"
                  disabled={clientBusy !== null}
                  onClick={() => handleConfigureClient('deepseek-harness')}
                  title="Configurar DeepSeek Harness para usar el modelo activo"
                >
                  <Plug size={12} color="var(--violet)" />
                  {clientBusy === 'deepseek-harness' ? 'Configurando...' : 'Configurar DeepSeek Harness'}
                </button>
              </>
            )}
          </div>

          <div className="topbar-right">
            <span className="pill mono" style={{ color: 'var(--cyan)' }}>
              {latest.decode_tps.toFixed(1)} tok/s
            </span>
            {gpu0 && (
              <span className="pill mono">
                VRAM {(gpu0.vram_used_mib / 1024).toFixed(1)}/{(gpu0.vram_total_mib / 1024).toFixed(1)} GiB
              </span>
            )}
            {(serverState.status === 'running' ||
              serverState.status === 'loading' ||
              serverState.status === 'starting') && (
              <button className="btn btn-sm btn-danger" onClick={handleStop}>
                <Square size={13} /> Detener
              </button>
            )}
          </div>
        </header>

        {EMBEDDED ? null : (
          <>
            <UpdateBanner />
            {serviceMode === false ? <UpdateBanner endpointPrefix="/api/updates/microharness" /> : null}
          </>
        )}

        <main className="content-scroll">
          {tab === 'monitor' && (
            <DashboardPage
              history={history}
              latest={latest}
              serverState={serverState}
              logs={logs}
              clientsStatus={clientsStatus}
              clientBusy={clientBusy}
              clientResult={clientResult}
              clientError={clientError}
              onConfigureClient={handleConfigureClient}
              onClearLogs={async () => {
                await api.clearLogs()
                setLogs([])
              }}
              onResetTokens={async () => {
                await api.resetTelemetry()
              }}
            />
          )}

          {tab === 'launcher' && (
            <LauncherPage
              engines={engines}
              localModels={localModels}
              presets={presets}
              config={config}
              setConfig={setConfig}
              serverState={serverState}
              lanIps={systemInfo?.lan_ips ?? []}
              onStart={handleStart}
              onStop={handleStop}
              onPresetsChanged={async () => setPresets(await api.getPresets())}
              onEnginesChanged={refreshAll}
            />
          )}

          {tab === 'models' && (
            <ModelsPage
              folders={settings.model_folders}
              models={localModels}
              onRefresh={refreshAll}
              onLoadInLauncher={handleLoadInLauncher}
            />
          )}

          {tab === 'hub' && (
            <HubPage
              folders={settings.model_folders}
              defaultDownloadDir={settings.default_download_dir}
              onDownloadCompleted={refreshAll}
            />
          )}

          {tab === 'chat' && serviceMode === false && (
            <iframe
              ref={mhFrameRef}
              src={withBase(`/micro-harness/?embedded=1&api_base=${encodeURIComponent(currentBase() || '/')}`)}
              title="MicroHarness"
              style={{
                width: '100%',
                height: 'calc(100vh - 96px)',
                border: 'none',
                borderRadius: 10,
                background: 'transparent',
              }}
              onLoad={() =>
                mhFrameRef.current?.contentWindow?.postMessage(
                  { type: 'omnillm:server-status', status: serverState.status },
                  window.location.origin,
                )
              }
            />
          )}

          {tab === 'router' && <RouterPage showUsage={!EMBEDDED} />}
          {tab === 'providers' && <RouterPage showUsage={false} view="providers" />}
          {tab === 'users' && <RouterPage showUsage={false} view="users" />}
          {tab === 'usage' && <UsagePage />}
          {tab === 'context-kernel' && <ContextKernelPage />}

          {tab === 'settings' && (
            <SettingsPage
              settings={settings}
              serviceMode={serviceMode}
              platformSystem={systemInfo?.platform_system || 'windows'}
              onSave={async (s) => {
                const updated = await api.saveSettings(s)
                setSettings(updated)
                setEngines(await api.getEngines())
              }}
              onAutodetect={async () => {
                const updated = await api.autodetectEngines()
                setSettings(updated)
                setEngines(await api.getEngines())
              }}
            />
          )}
        </main>
      </div>
    </div>
  )
}

export default App
