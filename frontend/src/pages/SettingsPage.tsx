import React, { useEffect, useState } from 'react'
import { CheckCircle2, Download, ExternalLink, FolderOpen, RefreshCw, Save, Settings as SettingsIcon } from 'lucide-react'
import { api } from '../api'
import { FileBrowserModal } from '../components/FileBrowserModal'
import { AppSettings, EngineId, EngineInstallCatalogItem, EngineInstallJob, UpdateState } from '../types'

interface SettingsPageProps {
  settings: AppSettings
  platformSystem?: 'windows' | 'darwin' | 'linux'
  onSave: (s: AppSettings) => Promise<void>
  onAutodetect: () => Promise<void>
  /** OmniLLm as a service of the Plataforma: no embedded MicroHarness, so no MicroHarness updates either (`null`:
   * not known yet). */
  serviceMode?: boolean | null
}

function getEngineLabels(platformSystem: 'windows' | 'darwin' | 'linux') {
  if (platformSystem === 'darwin') {
    return [
      { key: 'basalt', label: 'Basalt (basalt)', placeholder: '/usr/local/bin/basalt' },
      { key: 'strata', label: 'Strata Terminal (strata)', placeholder: '~/.local/share/strata/terminal/current/bin/strata' },
      { key: 'llamacpp', label: 'llama.cpp (llama-server)', placeholder: '/opt/homebrew/bin/llama-server' },
      { key: 'vllm', label: 'vLLM / vllm-mlx (opcional)', placeholder: '/opt/homebrew/bin/vllm' },
      { key: 'ollama', label: 'Ollama (ollama)', placeholder: '/opt/homebrew/bin/ollama' },
    ]
  }
  if (platformSystem === 'linux') {
    return [
      { key: 'basalt', label: 'Basalt (basalt)', placeholder: '/usr/local/bin/basalt' },
      { key: 'strata', label: 'Strata Terminal (strata)', placeholder: '~/.local/share/strata/terminal/current/bin/strata' },
      { key: 'llamacpp', label: 'llama.cpp (llama-server)', placeholder: '/usr/local/bin/llama-server' },
      { key: 'vllm', label: 'vLLM (nativo CUDA / ROCm)', placeholder: '~/.local/bin/vllm' },
      { key: 'ollama', label: 'Ollama (ollama)', placeholder: '/usr/local/bin/ollama' },
    ]
  }
  return [
    { key: 'basalt', label: 'Basalt (basalt.exe)', placeholder: 'C:\\...\\basalt-v0.7.2-windows-x64\\bin\\basalt.exe' },
    { key: 'strata', label: 'Strata (strata.cmd / strata.exe)', placeholder: '%LOCALAPPDATA%\\Strata\\terminal\\current\\bin\\strata.cmd' },
    { key: 'llamacpp', label: 'llama.cpp (llama-server.exe)', placeholder: 'C:\\llama.cpp\\llama-server.exe' },
    { key: 'vllm', label: 'vLLM (binario nativo, opcional si usas WSL2)', placeholder: 'vllm' },
    { key: 'ollama', label: 'Ollama (ollama.exe)', placeholder: '%LOCALAPPDATA%\\Programs\\Ollama\\ollama.exe' },
  ]
}

export const SettingsPage: React.FC<SettingsPageProps> = ({
  settings,
  platformSystem = 'windows',
  onSave,
  onAutodetect,
  serviceMode = false,
}) => {
  const isWindows = platformSystem === 'windows'
  const engineLabels = getEngineLabels(platformSystem)
  const [draft, setDraft] = useState<AppSettings>({ ...settings, hf_token: '' })
  const [hfTokenMask, setHfTokenMask] = useState(settings.hf_token || '')
  const [savedMsg, setSavedMsg] = useState('')
  const [installCatalog, setInstallCatalog] = useState<EngineInstallCatalogItem[]>([])
  const [installJobs, setInstallJobs] = useState<EngineInstallJob[]>([])
  const [installErr, setInstallErr] = useState('')
  const [updateState, setUpdateState] = useState<UpdateState | null>(null)
  const [checkingUpdate, setCheckingUpdate] = useState(false)
  const [mhUpdateState, setMhUpdateState] = useState<UpdateState | null>(null)
  const [checkingMhUpdate, setCheckingMhUpdate] = useState(false)
  const [browserState, setBrowserState] = useState<{
    open: boolean
    mode: 'file' | 'folder'
    title: string
    initialPath: string
    engineKey?: string
  }>({ open: false, mode: 'file', title: '', initialPath: '' })

  useEffect(() => {
    setDraft({ ...settings, hf_token: '' })
    setHfTokenMask(settings.hf_token || '')
  }, [settings])

  useEffect(() => {
    api.getEngineInstallCatalog().then(setInstallCatalog).catch(() => {})
    api.getEngineInstallJobs().then(setInstallJobs).catch(() => {})
    api.getUpdateStatus().then(setUpdateState).catch(() => {})
    if (serviceMode === false) api.getUpdateStatus('/api/updates/microharness').then(setMhUpdateState).catch(() => {})
  }, [serviceMode])

  const hasRunningInstall = installJobs.some((j) => j.status === 'running')

  useEffect(() => {
    if (!hasRunningInstall) return
    const id = setInterval(async () => {
      try {
        const jobs = await api.getEngineInstallJobs()
        setInstallJobs(jobs)
        if (!jobs.some((j) => j.status === 'running')) {
          await onAutodetect()
          setDraft(await api.getSettings())
        }
      } catch {
        /* ignore */
      }
    }, 1500)
    return () => clearInterval(id)
  }, [hasRunningInstall, onAutodetect])

  const handleInstall = async (eid: EngineId) => {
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

  const handleSave = async () => {
    await onSave(draft)
    setSavedMsg('Configuración guardada correctamente')
    setTimeout(() => setSavedMsg(''), 3000)
  }

  const pickExe = (engineKey: string) => {
    setBrowserState({
      open: true,
      mode: 'file',
      title: `Seleccionar ejecutable para ${engineKey}`,
      initialPath: draft.engine_paths[engineKey] || '',
      engineKey,
    })
  }

  const pickDefaultDl = () => {
    setBrowserState({
      open: true,
      mode: 'folder',
      title: 'Seleccionar carpeta de descargas por defecto',
      initialPath: draft.default_download_dir || '',
    })
  }

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">
              <SettingsIcon size={16} color="var(--cyan)" />
              Rutas de Motores de Inferencia
            </h3>
            <p className="section-subtitle">
              Configura la ruta al ejecutable de cada motor o pulsa Autodetectar.
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button
              className="btn"
              type="button"
              onClick={async () => {
                await onAutodetect()
                const fresh = await api.getSettings()
                setDraft(fresh)
              }}
            >
              <RefreshCw size={14} /> Autodetectar
            </button>
            <button className="btn btn-primary" type="button" onClick={handleSave}>
              <Save size={14} /> Guardar Ajustes
            </button>
          </div>
        </div>

        {savedMsg && (
          <div className="pill ok" style={{ marginBottom: 12 }}>
            <CheckCircle2 size={13} /> {savedMsg}
          </div>
        )}

        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          {engineLabels.map((item) => {
            const cat = installCatalog.find((c) => c.engine === item.key)
            const runningJob = installJobs.find((j) => j.engine === item.key && j.status === 'running')
            const missing = !(draft.engine_paths[item.key] || '').trim()
            return (
              <div className="field" key={item.key}>
                <label>{item.label}</label>
                <div style={{ display: 'flex', gap: 8 }}>
                  <input
                    className="input mono"
                    placeholder={item.placeholder}
                    value={draft.engine_paths[item.key] || ''}
                    onChange={(e) =>
                      setDraft((prev) => ({
                        ...prev,
                        engine_paths: { ...prev.engine_paths, [item.key]: e.target.value },
                      }))
                    }
                  />
                  <button className="btn" type="button" onClick={() => pickExe(item.key)}>
                    <FolderOpen size={14} /> Buscar...
                  </button>
                  {missing && cat?.supported && (
                    <button
                      className="btn btn-primary"
                      type="button"
                      disabled={Boolean(runningJob)}
                      title={cat.command_preview}
                      onClick={() => handleInstall(item.key as EngineId)}
                    >
                      <Download size={14} /> {runningJob ? 'Instalando...' : 'Instalar'}
                    </button>
                  )}
                </div>
              </div>
            )
          })}
        </div>

        {installErr && (
          <div className="alert-banner" style={{ marginTop: 10 }}>
            {installErr}
          </div>
        )}

        {installJobs.length > 0 && (
          <div style={{ marginTop: 12, border: '1px solid var(--border-subtle)', borderRadius: 10, padding: '10px 12px', background: 'rgba(0,0,0,0.25)' }}>
            <div className="mono" style={{ fontSize: 12, marginBottom: 6 }}>
              Última instalación ({installJobs[0].engine}): <strong>{installJobs[0].status}</strong>
            </div>
            <pre className="mono" style={{ margin: 0, fontSize: 11, maxHeight: 130, overflowY: 'auto', whiteSpace: 'pre-wrap', color: 'var(--text-secondary)' }}>
              {installJobs[0].logs.slice(-20).join('\n')}
            </pre>
          </div>
        )}
      </div>

      <div className="two-col">
        {isWindows ? (
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">vLLM en Windows (WSL2)</h3>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <label className="toggle-row">
                <span>Ejecutar vLLM a través de WSL2 cuando no hay binario nativo</span>
                <input
                  type="checkbox"
                  checked={draft.vllm_use_wsl}
                  onChange={(e) => setDraft((p) => ({ ...p, vllm_use_wsl: e.target.checked }))}
                />
              </label>
              <div className="field">
                <label>Distro WSL2 (vacío = distro por defecto)</label>
                <input
                  className="input mono"
                  placeholder="Ej: Ubuntu-24.04"
                  value={draft.vllm_wsl_distro}
                  onChange={(e) => setDraft((p) => ({ ...p, vllm_wsl_distro: e.target.value }))}
                />
              </div>
              <div className="field">
                <label>Comando vLLM o Python dentro de WSL2</label>
                <input
                  className="input mono"
                  placeholder="vllm o /home/user/.venv/bin/python"
                  value={draft.vllm_wsl_python}
                  onChange={(e) => setDraft((p) => ({ ...p, vllm_wsl_python: e.target.value }))}
                />
              </div>
            </div>
          </div>
        ) : (
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">
                {platformSystem === 'darwin'
                  ? 'Entorno Nativo (macOS / Apple Silicon)'
                  : 'Entorno Nativo (Linux CUDA / ROCm)'}
              </h3>
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10, color: 'var(--text-secondary)', fontSize: 13 }}>
              <p style={{ margin: 0, lineHeight: 1.5 }}>
                {platformSystem === 'darwin'
                  ? 'Todos los motores se ejecutan de forma nativa en macOS aprovechando aceleración Metal (Apple Silicon) y memoria unificada.'
                  : 'Todos los motores (incluido vLLM, llama.cpp, Strata y Ollama) se ejecutan de forma nativa sobre Linux con CUDA o ROCm sin capas de emulación.'}
              </p>
              <p style={{ margin: 0, color: 'var(--text-muted)', fontSize: 12 }}>
                Si algún binario descargado no arranca, asegúrate de darle permisos con <code className="mono">chmod +x</code>.
              </p>
            </div>
          </div>
        )}

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Hugging Face & Descargas</h3>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div className="field">
              <label>Carpeta de descarga por defecto</label>
              <div style={{ display: 'flex', gap: 8 }}>
                <input
                  className="input mono"
                  value={draft.default_download_dir}
                  onChange={(e) => setDraft((p) => ({ ...p, default_download_dir: e.target.value }))}
                />
                <button className="btn" type="button" onClick={pickDefaultDl}>
                  <FolderOpen size={14} />
                </button>
              </div>
            </div>
            <div className="field">
              <label>Token de Hugging Face (opcional, para repos privados o gated)</label>
              <div style={{ display: 'flex', gap: 8 }}>
                <input
                  type="password"
                  className="input mono"
                  placeholder={hfTokenMask ? `Guardado: ${hfTokenMask} (vacío = mantener)` : 'hf_...'}
                  value={draft.hf_token}
                  onChange={(e) => setDraft((p) => ({ ...p, hf_token: e.target.value }))}
                />
                {hfTokenMask && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => {
                      setDraft((p) => ({ ...p, hf_token: '__CLEAR__' }))
                      setHfTokenMask('')
                    }}
                  >
                    Borrar
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>

      <div className="card" style={{ marginTop: 16 }}>
        <div className="card-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <Download size={16} color="var(--cyan)" />
            <h3 className="card-title">Actualizaciones desde GitHub</h3>
            {updateState && (
              <span className="pill info mono" style={{ fontSize: 11.5 }}>
                v{updateState.current_version}
              </span>
            )}
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button
              className="btn"
              type="button"
              disabled={checkingUpdate || updateState?.status === 'downloading' || updateState?.status === 'installing'}
              onClick={async () => {
                setCheckingUpdate(true)
                try {
                  setUpdateState(await api.checkUpdates())
                } finally {
                  setCheckingUpdate(false)
                }
              }}
            >
              <RefreshCw size={14} className={checkingUpdate ? 'spin' : ''} /> Buscar actualizaciones ahora
            </button>
            {updateState?.update_available && (
              <button
                className="btn btn-primary"
                type="button"
                disabled={updateState.status === 'downloading' || updateState.status === 'installing'}
                onClick={async () => {
                  setUpdateState(await api.applyUpdate())
                }}
              >
                <Download size={14} /> Actualizar a v{updateState.latest_version}
              </button>
            )}
            {updateState?.release_url && (
              <a
                className="btn"
                href={updateState.release_url}
                target="_blank"
                rel="noreferrer"
                style={{ textDecoration: 'none' }}
              >
                <ExternalLink size={14} /> GitHub Releases
              </a>
            )}
          </div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <label className="toggle-row">
            <span>Buscar nuevas versiones automáticamente al iniciar</span>
            <input
              type="checkbox"
              checked={updateState?.auto_check_updates ?? true}
              onChange={async (e) => {
                const next = await api.saveUpdatePrefs({ auto_check_updates: e.target.checked })
                setUpdateState(next)
              }}
            />
          </label>
          <label className="toggle-row">
            <span>Descargar e instalar automáticamente al iniciar cuando haya actualización (solo si no hay motor activo)</span>
            <input
              type="checkbox"
              checked={updateState?.auto_install_updates ?? false}
              onChange={async (e) => {
                const next = await api.saveUpdatePrefs({ auto_install_updates: e.target.checked })
                setUpdateState(next)
              }}
            />
          </label>
          {updateState?.message && (
            <div className="mono" style={{ fontSize: 12, color: updateState.error ? 'var(--rose)' : 'var(--text-secondary)' }}>
              {updateState.message}
            </div>
          )}
        </div>
      </div>

      {serviceMode !== false ? null : (
        <div className="card" style={{ marginTop: 16 }}>
          <div className="card-header">
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <Download size={16} color="var(--violet)" />
              <h3 className="card-title">Actualizaciones de MicroHarness integrado</h3>
              {mhUpdateState && (
                <span className="pill info mono" style={{ fontSize: 11.5 }}>
                  v{mhUpdateState.current_version}
                </span>
              )}
            </div>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              <button
                className="btn"
                type="button"
                disabled={checkingMhUpdate || mhUpdateState?.status === 'downloading' || mhUpdateState?.status === 'installing'}
                onClick={async () => {
                  setCheckingMhUpdate(true)
                  try {
                    setMhUpdateState(await api.checkUpdates('/api/updates/microharness'))
                  } finally {
                    setCheckingMhUpdate(false)
                  }
                }}
              >
                <RefreshCw size={14} className={checkingMhUpdate ? 'spin' : ''} /> Buscar ahora
              </button>
              {mhUpdateState?.update_available && (
                <button
                  className="btn btn-primary"
                  type="button"
                  disabled={mhUpdateState.status === 'downloading' || mhUpdateState.status === 'installing'}
                  onClick={async () => {
                    setMhUpdateState(await api.applyUpdate('/api/updates/microharness'))
                  }}
                >
                  <Download size={14} /> Instalar v{mhUpdateState.latest_version}
                </button>
              )}
              {mhUpdateState?.release_url && (
                <a
                  className="btn"
                  href={mhUpdateState.release_url}
                  target="_blank"
                  rel="noreferrer"
                  style={{ textDecoration: 'none' }}
                >
                  <ExternalLink size={14} /> GitHub Releases
                </a>
              )}
            </div>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <label className="toggle-row">
              <span>Buscar actualizaciones de MicroHarness automáticamente al iniciar</span>
              <input
                type="checkbox"
                checked={mhUpdateState?.auto_check_updates ?? true}
                onChange={async (e) => {
                  const next = await api.saveUpdatePrefs(
                    { auto_check_updates: e.target.checked },
                    '/api/updates/microharness',
                  )
                  setMhUpdateState(next)
                }}
              />
            </label>
            <label className="toggle-row">
              <span>Descargar e instalar automáticamente actualizaciones del runtime MicroHarness</span>
              <input
                type="checkbox"
                checked={mhUpdateState?.auto_install_updates ?? false}
                onChange={async (e) => {
                  const next = await api.saveUpdatePrefs(
                    { auto_install_updates: e.target.checked },
                    '/api/updates/microharness',
                  )
                  setMhUpdateState(next)
                }}
              />
            </label>
            {mhUpdateState?.message && (
              <div className="mono" style={{ fontSize: 12, color: mhUpdateState.error ? 'var(--rose)' : 'var(--text-secondary)' }}>
                {mhUpdateState.message}
              </div>
            )}
          </div>
        </div>
      )}

      <FileBrowserModal
        open={browserState.open}
        mode={browserState.mode}
        title={browserState.title}
        initialPath={browserState.initialPath}
        extensions={browserState.mode === 'file' && isWindows ? '.exe,.cmd,.bat' : ''}
        onSelect={(chosen) => {
          if (browserState.engineKey) {
            const k = browserState.engineKey
            setDraft((prev) => ({
              ...prev,
              engine_paths: { ...prev.engine_paths, [k]: chosen },
            }))
          } else {
            setDraft((prev) => ({ ...prev, default_download_dir: chosen }))
          }
        }}
        onClose={() => setBrowserState((prev) => ({ ...prev, open: false }))}
      />
    </>
  )
}
