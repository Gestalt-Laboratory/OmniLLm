import React, { useEffect, useMemo, useRef, useState } from 'react'
import {
  BookmarkPlus,
  CheckCircle2,
  Copy,
  Cpu,
  Download,
  FolderOpen,
  Globe,
  KeyRound,
  Layers,
  Lock,
  Play,
  RefreshCw,
  Sliders,
  Square,
  Terminal,
  Trash2,
  Zap,
} from 'lucide-react'
import { api, formatBytes } from '../api'
import { FileBrowserModal } from '../components/FileBrowserModal'
import {
  EngineCompatibleModelsResponse,
  EngineId,
  EngineInstallCatalogItem,
  EngineInstallJob,
  EnginePreviewResponse,
  EngineStatus,
  LaunchConfig,
  LocalModel,
  ModelPreset,
  ServerState,
  StrataPreset,
} from '../types'

interface LauncherPageProps {
  engines: EngineStatus[]
  localModels: LocalModel[]
  presets: ModelPreset[]
  config: LaunchConfig
  setConfig: React.Dispatch<React.SetStateAction<LaunchConfig>>
  serverState: ServerState
  /** OmniLLm as a service of the Plataforma: no network access block nor engine key, and nothing to confirm. Every
   * launch, preview and saved preset stays on 127.0.0.1 with no key: `api` sends them so (OmniLLm makes the key). */
  serviceMode?: boolean
  lanIps?: string[]
  onStart: (cfg: LaunchConfig) => Promise<void>
  onStop: () => Promise<void>
  onPresetsChanged: () => Promise<void>
  onEnginesChanged: () => Promise<void>
}

const CONTEXT_QUICK = [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]

function isExternalHostValue(host: string): boolean {
  const v = (host || '').trim().toLowerCase()
  return Boolean(v && v !== '127.0.0.1' && v !== 'localhost' && v !== '::1')
}

function generateRandomApiKey(): string {
  const bytes = new Uint8Array(12)
  if (typeof crypto !== 'undefined' && crypto.getRandomValues) {
    crypto.getRandomValues(bytes)
  } else {
    for (let i = 0; i < bytes.length; i++) bytes[i] = Math.floor(Math.random() * 256)
  }
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')
  return `omnillm-${hex}`
}

export const LauncherPage: React.FC<LauncherPageProps> = ({
  engines,
  localModels,
  presets,
  config,
  setConfig,
  serverState,
  serviceMode = false,
  lanIps = [],
  onStart,
  onStop,
  onPresetsChanged,
  onEnginesChanged,
}) => {
  const [compatData, setCompatData] = useState<EngineCompatibleModelsResponse | null>(null)
  const [probingModels, setProbingModels] = useState(false)
  const [probeError, setProbeError] = useState('')
  const [probeNonce, setProbeNonce] = useState(0)
  const forceRefreshRef = useRef(false)
  const [preview, setPreview] = useState<EnginePreviewResponse | null>(null)
  const [presetName, setPresetName] = useState('')
  const [busy, setBusy] = useState(false)
  const [feedback, setFeedback] = useState('')
  const [browserTarget, setBrowserTarget] = useState<'model' | 'mmproj' | null>(null)
  const [installCatalog, setInstallCatalog] = useState<EngineInstallCatalogItem[]>([])
  const [installJobs, setInstallJobs] = useState<EngineInstallJob[]>([])
  const [installErr, setInstallErr] = useState('')
  const [strataPresets, setStrataPresets] = useState<StrataPreset[]>([])
  const [strataPresetsErr, setStrataPresetsErr] = useState('')

  useEffect(() => {
    api.getEngineInstallCatalog().then(setInstallCatalog).catch(() => {})
    api.getEngineInstallJobs().then(setInstallJobs).catch(() => {})
  }, [])

  const hasRunningInstall = installJobs.some((j) => j.status === 'running')

  useEffect(() => {
    if (!hasRunningInstall) return
    const id = setInterval(async () => {
      try {
        const jobs = await api.getEngineInstallJobs()
        setInstallJobs(jobs)
        if (!jobs.some((j) => j.status === 'running')) {
          await onEnginesChanged()
        }
      } catch {
        /* ignore */
      }
    }, 1500)
    return () => clearInterval(id)
  }, [hasRunningInstall, onEnginesChanged])

  const handleInstallEngine = async (eid: EngineId) => {
    const cat = installCatalog.find((c) => c.engine === eid)
    if (cat) {
      const ver = cat.version ? ` (${cat.version})` : ''
      const ok = window.confirm(
        `¿Instalar ${cat.name}${ver}?\n\nAcción exacta:\n${cat.command_preview}`,
      )
      if (!ok) return
    }
    setInstallErr('')
    try {
      await api.installEngine(eid)
      setInstallJobs(await api.getEngineInstallJobs())
    } catch (e) {
      setInstallErr(e instanceof Error ? e.message : `No se pudo instalar ${eid}`)
    }
  }

  const activeEngine = useMemo(
    () => engines.find((e) => e.id === config.engine) ?? engines[0],
    [engines, config.engine],
  )
  const cap = activeEngine?.capability

  useEffect(() => {
    let cancelled = false
    const isManualRefresh = forceRefreshRef.current
    forceRefreshRef.current = false

    setCompatData(null)
    setProbingModels(true)
    setProbeError('')

    api
      .getCompatibleModels(config.engine, isManualRefresh)
      .then((res) => {
        if (cancelled) return
        setCompatData(res)
      })
      .catch((err) => {
        if (cancelled) return
        setProbeError(err instanceof Error ? err.message : 'No se pudieron verificar los modelos compatibles')
      })
      .finally(() => {
        if (!cancelled) setProbingModels(false)
      })

    return () => {
      cancelled = true
    }
  }, [config.engine, localModels, engines, probeNonce])

  const compatibleModels = useMemo(
    () => (compatData?.engine === config.engine ? compatData.compatible_models : []),
    [compatData, config.engine],
  )

  const relevantRejected = useMemo(() => {
    if (!compatData || compatData.engine !== config.engine) return []
    const supported = activeEngine?.supported_formats ?? []
    return compatData.rejected_models.filter(
      (r) => r.status !== 'engine_not_installed' && supported.includes(r.format),
    )
  }, [compatData, config.engine, activeEngine])

  // Asked again when the mode becomes known too: `api` sends the preview as that mode needs.
  useEffect(() => {
    const timer = setTimeout(() => {
      api
        .previewEngine(config)
        .then(setPreview)
        .catch(() => {})
    }, 180)
    return () => clearTimeout(timer)
  }, [config, serviceMode])

  const selectEngine = (eid: EngineId) => {
    const eng = engines.find((e) => e.id === eid)
    setConfig((prev) => {
      const wasScannedModel = localModels.some((m) => m.path === prev.model_path)
      return {
        ...prev,
        engine: eid,
        port: eng?.default_port ?? prev.port,
        kv_cache_type: 'auto',
        kv_cache_type_v: '',
        ...(wasScannedModel ? { model_path: '', model_name: '', mmproj_path: '' } : {}),
      }
    })
  }

  useEffect(() => {
    if (config.engine !== 'strata') return
    setStrataPresetsErr('')
    api
      .getStrataPresets()
      .then(setStrataPresets)
      .catch((e: unknown) => setStrataPresetsErr(e instanceof Error ? e.message : String(e)))
  }, [config.engine, activeEngine?.installed])

  const selectStrataPreset = (name: string) => {
    const preset = strataPresets.find((p) => p.name === name)
    if (!preset) {
      setConfig((prev) => ({
        ...prev,
        strata_preset: '',
        strata_preset_access: '',
        strata_preset_listen: '',
      }))
      return
    }
    const access = (preset.access || '').trim().toLowerCase()
    const listen = (preset.listen || '').trim()
    const isExternal = Boolean(access && access !== 'local')
    setConfig((prev) => ({
      ...prev,
      strata_preset: preset.name,
      strata_preset_access: access,
      strata_preset_listen: listen,
      model_path: '',
      model_name: `${preset.name} (${preset.model || preset.family})`,
      port: preset.port || prev.port,
      max_context: preset.context || prev.max_context,
      allow_external: isExternal,
      allow_unauthenticated_external: false,
      host: listen || (isExternal ? '0.0.0.0' : '127.0.0.1'),
    }))
  }

  const usingStrataPreset = config.engine === 'strata' && !!config.strata_preset
  const selectedStrataPreset = usingStrataPreset
    ? strataPresets.find((p) => p.name === config.strata_preset)
    : undefined

  const selectLocalModel = (modelPath: string) => {
    const found = compatibleModels.find((m) => m.path === modelPath)
    if (!found) {
      setConfig((prev) => ({
        ...prev,
        model_path: modelPath,
        strata_preset: '',
        strata_preset_access: '',
        strata_preset_listen: '',
      }))
      return
    }
    setConfig((prev) => ({
      ...prev,
      strata_preset: '',
      strata_preset_access: '',
      strata_preset_listen: '',
      model_path: found.path,
      model_name: found.name,
      mmproj_path: found.mmproj_path || prev.mmproj_path,
      vision: found.mmproj_path && prev.vision === 'off' ? 'gpu' : prev.vision,
    }))
  }

  const handleBrowseModel = () => {
    setBrowserTarget('model')
  }

  const handleBrowseMmproj = () => {
    setBrowserTarget('mmproj')
  }

  const loadPresetConfig = (p: ModelPreset) => {
    setConfig({
      ...p.config,
      preset_id: p.id,
      allow_external: p.config.allow_external ?? isExternalHostValue(p.config.host),
    })
  }

  const handleSavePreset = async () => {
    const name = presetName.trim() || `${config.engine}-${config.model_name || 'custom'}`
    await api.savePreset(name, config)
    setPresetName('')
    setFeedback(`Preset "${name}" guardado`)
    setTimeout(() => setFeedback(''), 3000)
    await onPresetsChanged()
  }

  const handleLaunch = async () => {
    // Service mode: always this machine only, with the key OmniLLm makes (`api` sends it so); nothing to confirm.
    const externalEnabled =
      !serviceMode &&
      Boolean(
        config.allow_external ||
          isExternalHostValue(config.host) ||
          (usingStrataPreset && config.strata_preset_access && config.strata_preset_access !== 'local')
      )
    let effectiveConfig: LaunchConfig = config
    if (externalEnabled) {
      const hasAuth =
        config.engine === 'ollama'
          ? false
          : usingStrataPreset
            ? Boolean(selectedStrataPreset?.has_api_key || config.api_key.trim())
            : Boolean(config.api_key.trim())
      if (!hasAuth) {
        const msg =
          config.engine === 'ollama'
            ? 'Ollama no admite API Key nativa en acceso LAN. ¿Confirmas exponer Ollama en la red sin autenticación?'
            : 'Vas a iniciar el servidor con acceso externo sin API Key. Cualquier dispositivo en tu red podrá usarlo. ¿Continuar sin autenticación?'
        if (!window.confirm(msg)) {
          return
        }
        effectiveConfig = { ...config, allow_unauthenticated_external: true }
        setConfig((p) => ({ ...p, allow_unauthenticated_external: true }))
      }
    }
    setBusy(true)
    try {
      await onStart(effectiveConfig)
    } finally {
      setBusy(false)
    }
  }

  const isRunning = serverState.status === 'running' || serverState.status === 'loading' || serverState.status === 'starting'
  const installedEngines = engines.filter((e) => e.installed)
  const otherEngines = engines.filter((e) => !e.installed)
  const selectedEngine = engines.find((e) => e.id === config.engine)

  // Never open on an engine that isn't installed: the running one, else the first installed.
  const pickedDefault = useRef(false)
  useEffect(() => {
    if (pickedDefault.current || !engines.length) return
    pickedDefault.current = true
    // An engine already running and an empty form: show what is running, so «Relanzar» repeats it. Its key comes
    // masked from the server: left empty (a Strata preset's is asked again; OmniLLm keeps the one it generated).
    const live = serverState.config
    if (isRunning && live && !config.model_path && !config.strata_preset) {
      const masked = Boolean(live.api_key && (live.api_key.includes('…') || live.api_key === '****'))
      setConfig({ ...live, api_key: masked ? '' : live.api_key })
      return
    }
    if (selectedEngine?.installed) return
    const running = isRunning && serverState.engine ? engines.find((e) => e.id === serverState.engine && e.installed) : undefined
    const target = running || installedEngines[0]
    if (target && target.id !== config.engine) selectEngine(target.id)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [engines])

  const launchDisabled = busy || (!config.model_path && !usingStrataPreset)
  const statusLabel: Record<string, string> = {
    running: 'En marcha',
    loading: 'Cargando modelo',
    starting: 'Arrancando',
    error: 'Error',
    stopped: 'Parado',
  }

  return (
    <>
      {/* 1. Engine: one row of tiles, with the launch actions */}
      <div className="card">
        <div className="card-header" style={{ marginBottom: 10 }}>
          <h3 className="card-title">
            <Cpu size={16} color="var(--cyan)" />
            Motor
          </h3>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            {presets.length > 0 && (
              <select
                className="select"
                style={{ width: 200 }}
                value=""
                onChange={(e) => {
                  const p = presets.find((x) => x.id === e.target.value)
                  if (p) loadPresetConfig(p)
                }}
              >
                <option value="">Cargar preset guardado...</option>
                {presets.map((p) => (
                  <option key={p.id} value={p.id}>
                    [{p.engine}] {p.name}
                  </option>
                ))}
              </select>
            )}
            {isRunning && (
              <button className="btn btn-danger" type="button" onClick={onStop}>
                <Square size={15} />
                Detener
              </button>
            )}
            <button className="btn btn-primary" type="button" disabled={launchDisabled} onClick={handleLaunch}>
              <Play size={15} />
              {isRunning ? 'Relanzar' : 'Lanzar'}
            </button>
          </div>
        </div>

        <div className="engine-tiles" role="radiogroup" aria-label="Motor de inferencia">
          {[...installedEngines, ...otherEngines].map((eng) => {
            const selected = eng.id === config.engine
            const live = isRunning && serverState.engine === eng.id
            const cat = installCatalog.find((c) => c.engine === eng.id)
            const job = installJobs.find((j) => j.engine === eng.id && j.status === 'running')
            const state = live
              ? statusLabel[serverState.status] || 'En marcha'
              : eng.installed
                ? eng.wsl_enabled
                  ? 'Listo · WSL2'
                  : 'Listo'
                : job
                  ? 'Instalando…'
                  : cat?.supported
                    ? 'Instalar'
                    : 'No disponible'
            return (
              <button
                key={eng.id}
                type="button"
                role="radio"
                aria-checked={selected}
                className={`engine-tile${selected ? ' selected' : ''}${eng.installed ? '' : ' off'}`}
                style={{ ['--accent' as string]: eng.capability.accent } as React.CSSProperties}
                title={`${eng.capability.tagline} · ${eng.supported_formats.map((f) => '.' + f).join(' ')}${
                  !eng.installed && cat?.supported ? `\nPulsa para instalarlo: ${cat.command_preview}` : ''
                }`}
                disabled={Boolean(job) || (!eng.installed && !cat?.supported)}
                onClick={() => (eng.installed ? selectEngine(eng.id) : handleInstallEngine(eng.id))}
              >
                <span className="engine-tile-badge">{eng.name.slice(0, 1)}</span>
                <span className="engine-tile-text">
                  <span className="engine-tile-name">{eng.name}</span>
                  <span className={`engine-tile-state${live ? ' live' : ''}`}>
                    {!eng.installed && !job && cat?.supported ? <Download size={11} /> : null}
                    {state}
                  </span>
                </span>
              </button>
            )
          })}
        </div>

        {installErr && (
          <div className="alert-banner" style={{ marginTop: 10 }}>
            {installErr}
          </div>
        )}

        {installJobs.length > 0 && (installJobs[0].status === 'running' || Date.now() / 1000 - (installJobs[0].finished_at || 0) < 300) && (
          <div style={{ marginTop: 12, border: '1px solid var(--border-subtle)', borderRadius: 10, padding: '10px 12px', background: 'rgba(0,0,0,0.25)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
              <span className="mono" style={{ fontSize: 12 }}>
                Instalador ({installJobs[0].engine}) · estado:{' '}
                <strong style={{ color: installJobs[0].status === 'completed' ? 'var(--emerald)' : installJobs[0].status === 'failed' ? 'var(--rose)' : 'var(--cyan)' }}>
                  {installJobs[0].status}
                </strong>
              </span>
              <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                {installJobs[0].command_preview}
              </span>
            </div>
            <pre className="mono" style={{ margin: 0, fontSize: 11, maxHeight: 140, overflowY: 'auto', whiteSpace: 'pre-wrap', color: 'var(--text-secondary)' }}>
              {installJobs[0].logs.slice(-25).join('\n')}
            </pre>
          </div>
        )}
      </div>

      {/* 2. Model selection + presets */}
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">
            <Layers size={16} color="var(--violet)" />
            2. Modelo ({probingModels ? 'verificando...' : `${compatibleModels.length} compatibles`})
          </h3>
          <button
            type="button"
            className="btn btn-sm"
            disabled={probingModels}
            onClick={() => {
              forceRefreshRef.current = true
              setProbeNonce((n) => n + 1)
            }}
          >
            <RefreshCw size={13} />
            {probingModels ? 'Verificando...' : 'Re-verificar'}
          </button>
        </div>

        {config.engine === 'strata' && (
          <div className="field" style={{ marginBottom: 14 }}>
            <label>Preset guardado en Strata (modelos oficiales: elige por nombre, no por ruta)</label>
            <select
              className="select"
              value={config.strata_preset || ''}
              onChange={(e) => selectStrataPreset(e.target.value)}
            >
              <option value="">-- Sin preset: usar un archivo de modelo --</option>
              {strataPresets.map((p) => (
                <option key={p.name} value={p.name}>
                  {p.name} · {p.model || p.family}
                  {p.context ? ` · ${Math.round(p.context / 1024)}K` : ''}
                  {/* In service mode neither applies: always this machine, with an internal key. */}
                  {!serviceMode && p.access ? ` · acceso ${p.access}` : ''}
                  {!serviceMode && p.has_api_key ? ' · con clave' : ''}
                </option>
              ))}
            </select>
            {strataPresetsErr && (
              <span style={{ fontSize: 12, color: 'var(--rose)' }}>{strataPresetsErr}</span>
            )}
            {!strataPresetsErr && strataPresets.length === 0 && (
              <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                No hay presets: créalos con <code>strata launch</code> o <code>--save-preset NOMBRE</code>.
              </span>
            )}
            {usingStrataPreset && serviceMode && (
              <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                Se arranca con los ajustes del preset y los argumentos extra de esta página. En la Plataforma
                escucha solo en este equipo y con una clave interna, diga lo que diga el preset.
              </span>
            )}
            {usingStrataPreset && !serviceMode && (
              <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                Se arranca con los ajustes del preset
                {selectedStrataPreset?.access ? ` (acceso: ${selectedStrataPreset.access})` : ''}. De esta
                página solo se usan el puerto y los argumentos extra; el acceso de red viene definido por el
                preset de Strata.
              </span>
            )}
          </div>
        )}

        <div className="form-grid" style={{ gridTemplateColumns: '1.4fr 1fr auto' }}>
          <div className="field">
            <label>Modelo compatible verificado con {activeEngine?.name ?? config.engine}</label>
            <select
              className="select"
              disabled={probingModels}
              value={!probingModels && compatibleModels.some((m) => m.path === config.model_path) ? config.model_path : ''}
              onChange={(e) => selectLocalModel(e.target.value)}
            >
              <option value="">
                {probingModels
                  ? `Verificando modelos compatibles con ${activeEngine?.name ?? config.engine}...`
                  : compatData && !compatData.engine_installed
                    ? `-- ${activeEngine?.name ?? config.engine} no está instalado --`
                    : compatibleModels.length === 0
                      ? `-- No hay modelos compatibles verificados para ${activeEngine?.name ?? config.engine} --`
                      : '-- Elige un modelo compatible verificado o escribe ruta/repo --'}
              </option>
              {compatibleModels.map((m) => (
                <option key={m.id} value={m.path}>
                  [{m.folder}] {m.name} ({m.quantization || m.format.toUpperCase()} · {formatBytes(m.size_bytes)})
                </option>
              ))}
            </select>
          </div>

          <div className="field">
            <label>Ruta local o Repo HuggingFace / Tag Ollama</label>
            <input
              className="input mono"
              placeholder={
                config.engine === 'vllm'
                  ? 'Ej: Qwen/Qwen3-8B-FP8 o ruta a carpeta'
                  : config.engine === 'ollama'
                    ? 'Ej: qwen3:32b o ruta a .gguf'
                    : 'Ruta completa al modelo...'
              }
              value={config.model_path}
              onChange={(e) => setConfig((prev) => ({ ...prev, model_path: e.target.value, strata_preset: '' }))}
            />
          </div>

          <div className="field" style={{ justifyContent: 'flex-end' }}>
            <label>&nbsp;</label>
            <button className="btn" type="button" onClick={handleBrowseModel}>
              <FolderOpen size={15} />
              Elegir archivo...
            </button>
          </div>
        </div>

        {probeError && (
          <div className="alert-banner" style={{ marginTop: 10 }}>
            {probeError}
          </div>
        )}

        {!probeError && !probingModels && compatData && !compatData.engine_installed && compatData.engine_notes && (
          <div style={{ marginTop: 10, fontSize: 12, color: 'var(--text-muted)' }}>
            {compatData.engine_notes}
          </div>
        )}

        {!probeError && !probingModels && relevantRejected.length > 0 && (
          <details style={{ marginTop: 10, fontSize: 12, color: 'var(--text-secondary)' }}>
            <summary style={{ cursor: 'pointer', userSelect: 'none' }}>
              {relevantRejected.length} archivo(s) de formato compatible descartado(s) al probar la carga
            </summary>
            <ul style={{ margin: '8px 0 0 18px', padding: 0, display: 'flex', flexDirection: 'column', gap: 4 }}>
              {relevantRejected.map((r) => (
                <li key={`${r.engine}-${r.model_path}`} className="mono" style={{ fontSize: 11.5 }}>
                  <strong>{r.model_name || r.model_path}</strong> — {r.reason}
                </li>
              ))}
            </ul>
          </details>
        )}
      </div>

      {/* 3. Full Parameter Configuration (folded: the defaults, or a Strata preset, usually suffice) */}
      <details className="card" style={{ padding: '12px 16px' }}>
        <summary style={{ cursor: 'pointer', fontWeight: 600 }}>
          Ajustes avanzados{' '}
          <span style={{ fontWeight: 400, fontSize: 12, color: 'var(--text-muted)' }}>
            contexto {config.max_context.toLocaleString('es-ES')} · salida {config.max_output_tokens.toLocaleString('es-ES')} · KV {config.kv_cache_type} · {serviceMode ? 'sampling y visión' : 'sampling, visión y red'}
          </span>
        </summary>
      <div className="two-col" style={{ marginTop: 12 }}>
        {/* Context, KV, Memory */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              <Sliders size={16} color="var(--emerald)" />
              3. Contexto, Salida, KV Cache y Memoria
            </h3>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div className="field">
              <label>
                <span>Contexto máximo (tokens)</span>
                <span className="mono" style={{ color: 'var(--cyan)' }}>
                  {config.max_context.toLocaleString()}
                </span>
              </label>
              <input
                type="range"
                min={2048}
                max={cap?.max_context_limit ?? 262144}
                step={2048}
                value={config.max_context}
                onChange={(e) => setConfig((p) => ({ ...p, max_context: Number(e.target.value) }))}
              />
              <div className="chip-row">
                {CONTEXT_QUICK.filter((v) => v <= (cap?.max_context_limit ?? 1048576)).map((v) => (
                  <button
                    key={v}
                    type="button"
                    className={`chip mono ${config.max_context === v ? 'active' : ''}`}
                    onClick={() => setConfig((p) => ({ ...p, max_context: v }))}
                  >
                    {v >= 1048576 ? '1M' : `${Math.round(v / 1024)}K`}
                  </button>
                ))}
              </div>
            </div>

            <div className="form-grid">
              <div className="field">
                <label>Salida máxima de tokens</label>
                <input
                  type="number"
                  className="input mono"
                  min={128}
                  max={262144}
                  value={config.max_output_tokens}
                  onChange={(e) => setConfig((p) => ({ ...p, max_output_tokens: Number(e.target.value) || 4096 }))}
                />
              </div>

              <div className="field">
                <label>Caché KV ({cap?.kv_v_separate ? 'K' : 'Formato'})</label>
                <select
                  className="select mono"
                  value={config.kv_cache_type}
                  onChange={(e) => setConfig((p) => ({ ...p, kv_cache_type: e.target.value }))}
                >
                  {(cap?.kv_options ?? ['auto', 'fp16', 'int8']).map((kv) => (
                    <option key={kv} value={kv}>
                      {kv}
                    </option>
                  ))}
                </select>
              </div>

              {cap?.kv_v_separate && (
                <div className="field">
                  <label>Caché KV (V separado)</label>
                  <select
                    className="select mono"
                    value={config.kv_cache_type_v}
                    onChange={(e) => setConfig((p) => ({ ...p, kv_cache_type_v: e.target.value }))}
                  >
                    <option value="">Igual que K</option>
                    {cap.kv_options
                      .filter((x) => x !== 'auto')
                      .map((kv) => (
                        <option key={kv} value={kv}>
                          {kv}
                        </option>
                      ))}
                  </select>
                </div>
              )}

              <div className="field">
                <label>Slots paralelos</label>
                <input
                  type="number"
                  className="input mono"
                  min={1}
                  max={64}
                  value={config.parallel}
                  onChange={(e) => setConfig((p) => ({ ...p, parallel: Math.max(1, Number(e.target.value) || 1) }))}
                />
              </div>
            </div>

            <div className="form-grid">
              <div className="field">
                <label>GPU(s) ID</label>
                <input
                  className="input mono"
                  value={config.gpu}
                  onChange={(e) => setConfig((p) => ({ ...p, gpu: e.target.value }))}
                  placeholder="0 o 0,1"
                />
              </div>

              {cap?.supports_gpu_layers && (
                <div className="field">
                  <label>Capas en GPU (-ngl, -1=todas)</label>
                  <input
                    type="number"
                    className="input mono"
                    min={-1}
                    max={256}
                    value={config.gpu_layers}
                    onChange={(e) => setConfig((p) => ({ ...p, gpu_layers: Number(e.target.value) }))}
                  />
                </div>
              )}

              {cap?.supports_vram_reserve && (
                <div className="field">
                  <label>Reserva VRAM libre (MiB)</label>
                  <input
                    type="number"
                    className="input mono"
                    min={256}
                    max={8192}
                    value={config.vram_reserve_mib}
                    onChange={(e) => setConfig((p) => ({ ...p, vram_reserve_mib: Number(e.target.value) || 700 }))}
                  />
                </div>
              )}

              {cap?.supports_vram_util && (
                <div className="field">
                  <label>Utilización VRAM (0.1 - 0.99)</label>
                  <input
                    type="number"
                    step="0.05"
                    min="0.1"
                    max="0.99"
                    className="input mono"
                    value={config.gpu_memory_utilization}
                    onChange={(e) => setConfig((p) => ({ ...p, gpu_memory_utilization: Number(e.target.value) || 0.85 }))}
                  />
                </div>
              )}

              {cap?.supports_budgets && (
                <>
                  <div className="field">
                    <label>Presupuesto VRAM (GiB, vacío=auto)</label>
                    <input
                      type="number"
                      step="0.5"
                      className="input mono"
                      value={config.vram_budget_gib ?? ''}
                      onChange={(e) =>
                        setConfig((p) => ({
                          ...p,
                          vram_budget_gib: e.target.value ? Number(e.target.value) : null,
                        }))
                      }
                    />
                  </div>
                  <div className="field">
                    <label>Presupuesto RAM (GiB, vacío=auto)</label>
                    <input
                      type="number"
                      step="1"
                      className="input mono"
                      value={config.ram_budget_gib ?? ''}
                      onChange={(e) =>
                        setConfig((p) => ({
                          ...p,
                          ram_budget_gib: e.target.value ? Number(e.target.value) : null,
                        }))
                      }
                    />
                  </div>
                </>
              )}

              {cap?.supports_ple_io && (
                <div className="field">
                  <label>Tabla PLE (n-gram I/O)</label>
                  <select
                    className="select"
                    value={config.ple_io}
                    onChange={(e) => setConfig((p) => ({ ...p, ple_io: e.target.value }))}
                  >
                    <option value="direct">direct (SSD bajo demanda)</option>
                    <option value="ram">ram (bloquear en RAM)</option>
                  </select>
                </div>
              )}

              {cap?.supports_flash_attention && (
                <div className="field">
                  <label>Flash Attention</label>
                  <select
                    className="select"
                    value={config.flash_attention}
                    onChange={(e) => setConfig((p) => ({ ...p, flash_attention: e.target.value }))}
                  >
                    <option value="auto">auto</option>
                    <option value="on">on</option>
                    <option value="off">off</option>
                  </select>
                </div>
              )}

              {cap?.supports_batch_sizes && (
                <>
                  <div className="field">
                    <label>Batch / uBatch</label>
                    <div style={{ display: 'flex', gap: 6 }}>
                      <input
                        type="number"
                        className="input mono"
                        value={config.batch_size}
                        onChange={(e) => setConfig((p) => ({ ...p, batch_size: Number(e.target.value) || 2048 }))}
                      />
                      <input
                        type="number"
                        className="input mono"
                        value={config.ubatch_size}
                        onChange={(e) => setConfig((p) => ({ ...p, ubatch_size: Number(e.target.value) || 512 }))}
                      />
                    </div>
                  </div>
                  <div className="field">
                    <label>Hilos CPU (0=auto)</label>
                    <input
                      type="number"
                      className="input mono"
                      min={0}
                      max={128}
                      value={config.cpu_threads}
                      onChange={(e) => setConfig((p) => ({ ...p, cpu_threads: Number(e.target.value) || 0 }))}
                    />
                  </div>
                </>
              )}
            </div>

            <div className="form-grid">
              {cap?.supports_resident_experts && (
                <label className="toggle-row">
                  <span>Expertos MoE residentes en RAM</span>
                  <input
                    type="checkbox"
                    checked={config.resident_experts}
                    onChange={(e) => setConfig((p) => ({ ...p, resident_experts: e.target.checked }))}
                  />
                </label>
              )}
              {cap?.supports_mmap_mlock && (
                <>
                  <label className="toggle-row">
                    <span>Usar mmap</span>
                    <input
                      type="checkbox"
                      checked={config.mmap}
                      onChange={(e) => setConfig((p) => ({ ...p, mmap: e.target.checked }))}
                    />
                  </label>
                  <label className="toggle-row">
                    <span>Bloquear RAM (mlock)</span>
                    <input
                      type="checkbox"
                      checked={config.mlock}
                      onChange={(e) => setConfig((p) => ({ ...p, mlock: e.target.checked }))}
                    />
                  </label>
                </>
              )}
              {cap?.supports_prefix_caching && (
                <label className="toggle-row">
                  <span>Prefix Caching</span>
                  <input
                    type="checkbox"
                    checked={config.enable_prefix_caching}
                    onChange={(e) => setConfig((p) => ({ ...p, enable_prefix_caching: e.target.checked }))}
                  />
                </label>
              )}
            </div>
          </div>
        </div>

        {/* Sampling, Vision, Speculative, Network */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              <Zap size={16} color="var(--amber)" />
              {serviceMode ? '4. Sampling, Visión y Speculative' : '4. Sampling, Visión, Speculative y Red'}
            </h3>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div className="form-grid">
              <div className="field">
                <label>Temperature</label>
                <input
                  type="number"
                  step="0.05"
                  min={0}
                  max={2}
                  className="input mono"
                  value={config.temperature}
                  onChange={(e) => setConfig((p) => ({ ...p, temperature: Number(e.target.value) }))}
                />
              </div>
              <div className="field">
                <label>Top P</label>
                <input
                  type="number"
                  step="0.05"
                  min={0}
                  max={1}
                  className="input mono"
                  value={config.top_p}
                  onChange={(e) => setConfig((p) => ({ ...p, top_p: Number(e.target.value) }))}
                />
              </div>
              <div className="field">
                <label>Top K</label>
                <input
                  type="number"
                  min={0}
                  max={200}
                  className="input mono"
                  value={config.top_k}
                  onChange={(e) => setConfig((p) => ({ ...p, top_k: Number(e.target.value) }))}
                />
              </div>
              <div className="field">
                <label>Min P</label>
                <input
                  type="number"
                  step="0.01"
                  min={0}
                  max={1}
                  className="input mono"
                  value={config.min_p}
                  onChange={(e) => setConfig((p) => ({ ...p, min_p: Number(e.target.value) }))}
                />
              </div>
              <div className="field">
                <label>Repeat Penalty</label>
                <input
                  type="number"
                  step="0.05"
                  min={0.5}
                  max={2}
                  className="input mono"
                  value={config.repeat_penalty}
                  onChange={(e) => setConfig((p) => ({ ...p, repeat_penalty: Number(e.target.value) }))}
                />
              </div>
              <div className="field">
                <label>Seed (-1 aleatorio)</label>
                <input
                  type="number"
                  className="input mono"
                  value={config.seed}
                  onChange={(e) => setConfig((p) => ({ ...p, seed: Number(e.target.value) }))}
                />
              </div>
            </div>

            <div className="form-grid">
              {cap?.supports_vision && (
                <div className="field">
                  <label>Visión / Imágenes</label>
                  <select
                    className="select"
                    value={config.vision}
                    onChange={(e) => setConfig((p) => ({ ...p, vision: e.target.value }))}
                  >
                    <option value="off">off (desactivado)</option>
                    <option value="dynamic">dynamic (GPU sin VRAM fija)</option>
                    <option value="gpu">gpu (en VRAM)</option>
                    <option value="cpu">cpu</option>
                  </select>
                </div>
              )}

              {cap?.supports_mmproj && (
                <div className="field">
                  <label>Archivo mmproj (Visión GGUF)</label>
                  <div style={{ display: 'flex', gap: 6 }}>
                    <input
                      className="input mono"
                      value={config.mmproj_path}
                      onChange={(e) => setConfig((p) => ({ ...p, mmproj_path: e.target.value }))}
                      placeholder="Opcional..."
                    />
                    <button className="btn btn-sm" type="button" onClick={handleBrowseMmproj}>
                      ...
                    </button>
                  </div>
                </div>
              )}

              {cap?.supports_speculative && (
                <>
                  <div className="field">
                    <label>Speculative / Drafter</label>
                    <select
                      className="select"
                      value={config.drafter}
                      onChange={(e) => setConfig((p) => ({ ...p, drafter: e.target.value }))}
                    >
                      <option value="auto">auto</option>
                      <option value="dflash2">dflash2</option>
                      <option value="mtp">mtp</option>
                      <option value="dfly">dfly</option>
                      <option value="off">off</option>
                    </select>
                  </div>
                  <div className="field">
                    <label>Draft tokens (--spec, 0=default)</label>
                    <input
                      type="number"
                      min={0}
                      max={32}
                      className="input mono"
                      value={config.spec_tokens}
                      onChange={(e) => setConfig((p) => ({ ...p, spec_tokens: Number(e.target.value) || 0 }))}
                    />
                  </div>
                </>
              )}

              {cap?.supports_reasoning_effort && (
                <div className="field">
                  <label>Reasoning Effort</label>
                  <select
                    className="select"
                    value={config.reasoning_effort}
                    onChange={(e) => setConfig((p) => ({ ...p, reasoning_effort: e.target.value }))}
                  >
                    <option value="auto">auto</option>
                    <option value="none">none / off</option>
                    <option value="low">low</option>
                    <option value="medium">medium</option>
                    <option value="high">high</option>
                    <option value="xhigh">xhigh</option>
                  </select>
                </div>
              )}

              {cap?.supports_quantization_flag && (
                <div className="field">
                  <label>Cuantización vLLM (fp8, awq, gptq...)</label>
                  <input
                    className="input mono"
                    value={config.quantization}
                    onChange={(e) => setConfig((p) => ({ ...p, quantization: e.target.value }))}
                    placeholder="Vacío = auto"
                  />
                </div>
              )}

              {cap?.supports_dtype && (
                <div className="field">
                  <label>Dtype</label>
                  <select
                    className="select"
                    value={config.dtype}
                    onChange={(e) => setConfig((p) => ({ ...p, dtype: e.target.value }))}
                  >
                    <option value="auto">auto</option>
                    <option value="bfloat16">bfloat16</option>
                    <option value="float16">float16</option>
                  </select>
                </div>
              )}
            </div>

            {/* Network access, port and engine key: not in service mode (always 127.0.0.1, internal key). */}
            {!serviceMode && (() => {
              const externalEnabled = Boolean(config.allow_external || isExternalHostValue(config.host))
              const previewExternalUrls =
                preview?.external_urls && preview.external_urls.length > 0
                  ? preview.external_urls
                  : externalEnabled
                    ? isExternalHostValue(config.host) && config.host !== '0.0.0.0' && config.host !== '::'
                      ? [`http://${config.host}:${config.port}`]
                      : lanIps.map((ip) => `http://${ip}:${config.port}`)
                    : []

              return (
                <div
                  style={{
                    border: '1px solid var(--border-subtle)',
                    borderRadius: 10,
                    padding: 12,
                    background: 'rgba(255,255,255,0.02)',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 10,
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                    <div>
                      <div style={{ fontSize: 13, fontWeight: 600 }}>Acceso de red al servidor</div>
                      <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                        {usingStrataPreset
                          ? `Controlado por el preset de Strata (${selectedStrataPreset?.access || config.strata_preset_access || 'local'}).`
                          : 'Elige si el modelo responde únicamente en este equipo o también desde otros dispositivos de tu red.'}
                      </div>
                    </div>
                    <div style={{ display: 'flex', gap: 6 }}>
                      <button
                        type="button"
                        disabled={usingStrataPreset}
                        className={`btn btn-sm ${!externalEnabled ? 'btn-primary' : ''}`}
                        onClick={() =>
                          setConfig((p) => ({
                            ...p,
                            allow_external: false,
                            allow_unauthenticated_external: false,
                            host: '127.0.0.1',
                          }))
                        }
                      >
                        <Lock size={13} /> Solo este equipo
                      </button>
                      <button
                        type="button"
                        disabled={usingStrataPreset}
                        className={`btn btn-sm ${externalEnabled ? 'btn-primary' : ''}`}
                        onClick={() =>
                          setConfig((p) => {
                            const needsGeneratedKey = p.engine !== 'ollama' && !p.api_key.trim()
                            return {
                              ...p,
                              allow_external: true,
                              allow_unauthenticated_external: false,
                              host: isExternalHostValue(p.host) ? p.host : '0.0.0.0',
                              api_key: needsGeneratedKey ? generateRandomApiKey() : p.api_key,
                              preset_id: needsGeneratedKey ? '' : p.preset_id,
                            }
                          })
                        }
                      >
                        <Globe size={13} /> Permitir acceso externo (LAN)
                      </button>
                    </div>
                  </div>

                  <div className="form-grid">
                    <div className="field">
                      <label>Host de escucha</label>
                      <input
                        className="input mono"
                        disabled={usingStrataPreset}
                        value={config.host}
                        onChange={(e) => {
                          const v = e.target.value
                          setConfig((p) => ({
                            ...p,
                            host: v,
                            allow_external: isExternalHostValue(v),
                            allow_unauthenticated_external: false,
                          }))
                        }}
                      />
                    </div>
                    <div className="field">
                      <label>Puerto</label>
                      <input
                        type="number"
                        className="input mono"
                        value={config.port}
                        onChange={(e) => setConfig((p) => ({ ...p, port: Number(e.target.value) || 8080 }))}
                      />
                    </div>
                    <div className="field">
                      <label>API Key {externalEnabled ? '(recomendada)' : '(opcional)'}</label>
                      <div style={{ display: 'flex', gap: 6 }}>
                        <input
                          className="input mono"
                          value={config.api_key}
                          onChange={(e) =>
                            setConfig((p) => ({
                              ...p,
                              api_key: e.target.value,
                              preset_id: '',
                              allow_unauthenticated_external: false,
                            }))
                          }
                          placeholder={externalEnabled ? 'Recomendada para red local...' : 'Sin clave en 127.0.0.1'}
                        />
                        <button
                          type="button"
                          className="btn btn-sm"
                          title="Generar una API Key aleatoria"
                          onClick={() =>
                            setConfig((p) => ({
                              ...p,
                              api_key: generateRandomApiKey(),
                              preset_id: '',
                              allow_unauthenticated_external: false,
                            }))
                          }
                        >
                          <KeyRound size={13} /> Generar
                        </button>
                      </div>
                    </div>
                  </div>

                  {externalEnabled && (
                    <div
                      style={{
                        borderRadius: 8,
                        padding: '8px 10px',
                        background: 'rgba(34, 211, 238, 0.08)',
                        border: '1px solid rgba(34, 211, 238, 0.28)',
                        display: 'flex',
                        flexDirection: 'column',
                        gap: 6,
                        fontSize: 12,
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                        <Globe size={13} color="var(--cyan)" />
                        <span>Accesible desde fuera del equipo:</span>
                        {previewExternalUrls.length > 0 ? (
                          previewExternalUrls.map((u) => (
                            <button
                              key={u}
                              type="button"
                              className="pill info mono"
                              style={{ cursor: 'pointer' }}
                              title="Copiar URL externa OpenAI (/v1)"
                              onClick={() => navigator.clipboard?.writeText(`${u}/v1`)}
                            >
                              {u}/v1 <Copy size={11} />
                            </button>
                          ))
                        ) : (
                          <span className="mono" style={{ color: 'var(--text-secondary)' }}>
                            Escuchando en todas las interfaces ({config.host || '0.0.0.0'}:{config.port})
                          </span>
                        )}
                      </div>
                      <div style={{ color: 'var(--text-secondary)', fontSize: 11.5 }}>
                        {config.engine === 'ollama' ? (
                          <span style={{ color: 'var(--amber)' }}>
                            Aviso: Ollama no soporta autenticación por API Key nativa en LAN; expónlo solo en redes de confianza.{' '}
                          </span>
                        ) : !config.api_key && !selectedStrataPreset?.has_api_key ? (
                          <span style={{ color: 'var(--amber)' }}>
                            Aviso: sin API Key cualquiera en tu red podrá usar el servidor; se pedirá confirmación explícita al iniciar.{' '}
                          </span>
                        ) : null}
                        Si otro equipo no logra conectar, permite el puerto {config.port} en el firewall del sistema.
                      </div>
                    </div>
                  )}
                </div>
              )
            })()}

            <div className="field">
              <label>Argumentos CLI extra</label>
              <input
                className="input mono"
                value={config.extra_args}
                onChange={(e) => setConfig((p) => ({ ...p, extra_args: e.target.value }))}
                placeholder="Flags adicionales pasados al motor..."
              />
            </div>
          </div>
        </div>
      </div>
      </details>

      {/* Preview + Actions */}
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">
            <Terminal size={16} color="var(--cyan)" />
            Comando y presets
          </h3>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <input
              className="input"
              style={{ width: 190 }}
              placeholder="Nombre del preset..."
              value={presetName}
              onChange={(e) => setPresetName(e.target.value)}
            />
            <button className="btn" type="button" onClick={handleSavePreset}>
              <BookmarkPlus size={15} />
              Guardar Preset
            </button>
          </div>
        </div>

        {feedback && (
          <div className="pill ok" style={{ marginBottom: 10 }}>
            <CheckCircle2 size={13} /> {feedback}
          </div>
        )}

        {preview?.warnings.map((w, i) => (
          <div key={i} className="alert-banner warn" style={{ marginBottom: 10 }}>
            {w}
          </div>
        ))}

        <div className="console-box" style={{ height: 'auto', maxHeight: 110 }}>
          <div className="log-line">{preview?.command || 'Selecciona un modelo para generar el comando...'}</div>
        </div>

        {presets.length > 0 && (
          <div style={{ marginTop: 12, display: 'flex', flexWrap: 'wrap', gap: 8 }}>
            {presets.map((p) => (
              <div key={p.id} className="pill">
                <button
                  type="button"
                  style={{ background: 'none', border: 'none', color: 'inherit', cursor: 'pointer', padding: 0 }}
                  onClick={() => loadPresetConfig(p)}
                >
                  [{p.engine}] {p.name}
                </button>
                <button
                  type="button"
                  style={{ background: 'none', border: 'none', color: 'var(--rose)', cursor: 'pointer', padding: 0, display: 'flex' }}
                  onClick={async () => {
                    await api.deletePreset(p.id)
                    await onPresetsChanged()
                  }}
                >
                  <Trash2 size={12} />
                </button>
              </div>
            ))}
          </div>
        )}
      </div>

      <FileBrowserModal
        open={browserTarget !== null}
        mode="file"
        title={
          browserTarget === 'mmproj'
            ? 'Seleccionar proyector de visión (mmproj.gguf)'
            : 'Seleccionar archivo de modelo (.basalt / .gguf / .strata)'
        }
        initialPath={
          browserTarget === 'mmproj'
            ? config.mmproj_path || config.model_path
            : config.model_path
        }
        extensions={browserTarget === 'mmproj' ? '.gguf' : '.basalt,.gguf,.strata,.safetensors,.bin'}
        onSelect={(chosen) => {
          if (browserTarget === 'mmproj') {
            setConfig((prev) => ({ ...prev, mmproj_path: chosen }))
          } else {
            const name = chosen.split(/[\\/]/).pop() || ''
            setConfig((prev) => ({ ...prev, model_path: chosen, model_name: name }))
          }
        }}
        onClose={() => setBrowserTarget(null)}
      />
    </>
  )
}
