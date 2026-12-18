import React, { useCallback, useEffect, useState } from 'react'
import {
  BookOpen,
  CheckCircle2,
  Copy,
  Database,
  FileText,
  FolderOpen,
  KeyRound,
  Lock,
  MessageSquare,
  Play,
  Plus,
  RefreshCw,
  Save,
  Search,
  Settings2,
  ShieldCheck,
  Square,
  Terminal,
  Trash2,
} from 'lucide-react'
import { api } from '../api'
import {
  CkEmbeddingProvider,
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
} from '../types'

type ProjectSubTab = 'status' | 'vault' | 'requirements' | 'sessions'

function errText(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

export function ContextKernelPage() {
  const [status, setStatus] = useState<ContextKernelStatus | null>(null)
  const [cfgDraft, setCfgDraft] = useState<ContextKernelConfig | null>(null)
  const [showSettings, setShowSettings] = useState(false)
  const [showLogs, setShowLogs] = useState(false)
  const [logs, setLogs] = useState<{ hub: string[]; normal_engine: string[]; confidential_engine: string[] }>({
    hub: [],
    normal_engine: [],
    confidential_engine: [],
  })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  // Projects state
  const [projects, setProjects] = useState<CkProjectSummary[]>([])
  const [selectedId, setSelectedId] = useState('')
  const [subTab, setSubTab] = useState<ProjectSubTab>('status')
  const [showNewProject, setShowNewProject] = useState(false)
  const [newProj, setNewProj] = useState({
    name: '',
    repo_path: '',
    vault_path: '',
    domain: '',
    confidential: false,
    embeddings: 'auto' as CkEmbeddingProvider,
    description: '',
  })

  // Selected project sub-views
  const [projStatus, setProjStatus] = useState<CkProjectContextStatus | null>(null)
  const [activeJob, setActiveJob] = useState<CkJobInfo | null>(null)
  const [vaultInfo, setVaultInfo] = useState<CkVaultInspect | null>(null)
  const [selectedNote, setSelectedNote] = useState<CkVaultNoteDetail | null>(null)
  const [govInfo, setGovInfo] = useState<CkGovernanceInfo | null>(null)
  const [reqsInfo, setReqsInfo] = useState<CkRequirementsOverview | null>(null)
  const [approverName, setApproverName] = useState('')
  const [sessions, setSessions] = useState<CkSessionItem[]>([])
  const [sessionQuery, setSessionQuery] = useState('')
  const [handoffBriefing, setHandoffBriefing] = useState('')

  const loadProjects = useCallback(async (hubRunning: boolean) => {
    if (!hubRunning) {
      setProjects([])
      return
    }
    try {
      const res = await api.listCkProjects()
      setProjects(res.items)
      setSelectedId((prev) => {
        if (prev && res.items.some((p) => p.project_id === prev)) return prev
        return res.items[0]?.project_id || ''
      })
    } catch (e) {
      setError(errText(e))
    }
  }, [])

  const refreshStatus = useCallback(async () => {
    try {
      const st = await api.getCkStatus()
      setStatus(st)
      setCfgDraft((prev) => prev || st.config)
      await loadProjects(st.services.hub.running)
    } catch (e) {
      setError(errText(e))
    }
  }, [loadProjects])

  useEffect(() => {
    refreshStatus()
  }, [refreshStatus])

  const loadProjectSubView = useCallback(
    async (pid: string, tab: ProjectSubTab) => {
      if (!pid || !status?.services.hub.running) return
      try {
        if (tab === 'status') {
          const st = await api.getCkProjectStatus(pid)
          setProjStatus(st)
          if (st.running_job) setActiveJob(st.running_job)
        } else if (tab === 'vault') {
          const [v, g] = await Promise.all([api.getCkProjectVault(pid), api.getCkProjectGovernance(pid)])
          setVaultInfo(v)
          setGovInfo(g)
        } else if (tab === 'requirements') {
          setReqsInfo(await api.getCkProjectRequirements(pid))
        } else if (tab === 'sessions') {
          const s = await api.listCkProjectSessions(pid, sessionQuery)
          setSessions(s.items)
        }
      } catch (e) {
        setError(errText(e))
      }
    },
    [sessionQuery, status?.services.hub.running],
  )

  useEffect(() => {
    setSelectedNote(null)
    setHandoffBriefing('')
    if (selectedId && status?.services.hub.running) {
      loadProjectSubView(selectedId, subTab)
    }
  }, [selectedId, subTab, status?.services.hub.running, loadProjectSubView])

  // Poll active background job (scan / drift / queue / reindex)
  useEffect(() => {
    if (!activeJob || activeJob.status !== 'running') return
    const id = setInterval(async () => {
      try {
        const updated = await api.getCkJob(activeJob.job_id)
        setActiveJob(updated)
        if (updated.status !== 'running' && selectedId) {
          await loadProjects(true)
          await loadProjectSubView(selectedId, subTab)
        }
      } catch {
        /* ignore transient poll failures */
      }
    }, 1500)
    return () => clearInterval(id)
  }, [activeJob, selectedId, subTab, loadProjects, loadProjectSubView])

  const handleStart = async () => {
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const st = await api.startCk()
      setStatus(st)
      setCfgDraft(st.config)
      setNotice('Servicios de Context Kernel iniciados y sincronizados con el Router.')
      await loadProjects(st.services.hub.running)
    } catch (e) {
      setError(errText(e))
      await refreshStatus()
    } finally {
      setBusy(false)
    }
  }

  const handleStop = async () => {
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const st = await api.stopCk()
      setStatus(st)
      setProjects([])
      setNotice('Servicios de Context Kernel detenidos.')
    } catch (e) {
      setError(errText(e))
    } finally {
      setBusy(false)
    }
  }

  const handleRotateTokens = async () => {
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const st = await api.rotateCkTokens()
      setStatus(st)
      setNotice('Tokens de los motores MCP rotados en el keyring del sistema y actualizados en el Router.')
    } catch (e) {
      setError(errText(e))
    } finally {
      setBusy(false)
    }
  }

  const handleSaveConfig = async () => {
    if (!cfgDraft) return
    setBusy(true)
    setError('')
    setNotice('')
    try {
      const st = await api.saveCkConfig(cfgDraft)
      setStatus(st)
      setCfgDraft(st.config)
      setNotice('Configuración de Context Kernel guardada.')
    } catch (e) {
      setError(errText(e))
    } finally {
      setBusy(false)
    }
  }

  const handleLoadLogs = async () => {
    try {
      setLogs(await api.getCkLogs())
      setShowLogs(true)
    } catch (e) {
      setError(errText(e))
    }
  }

  const handleCreateProject = async (e: React.FormEvent) => {
    e.preventDefault()
    setBusy(true)
    setError('')
    try {
      const created = await api.createCkProject({
        name: newProj.name.trim(),
        repo_path: newProj.repo_path.trim(),
        vault_path: newProj.vault_path.trim() || undefined,
        domain: newProj.domain.trim() || undefined,
        confidential: newProj.confidential,
        embeddings: newProj.confidential && !['hash', 'local'].includes(newProj.embeddings) ? 'hash' : newProj.embeddings,
        description: newProj.description.trim(),
      })
      setShowNewProject(false)
      setNewProj({
        name: '',
        repo_path: '',
        vault_path: '',
        domain: '',
        confidential: false,
        embeddings: 'auto',
        description: '',
      })
      await loadProjects(true)
      setSelectedId(created.project_id)
      setNotice(`Proyecto «${created.name}» registrado (${created.confidential ? 'NDA Confidencial' : 'Normal'}).`)
    } catch (err) {
      setError(errText(err))
    } finally {
      setBusy(false)
    }
  }

  const handleDeleteProject = async (pid: string, name: string) => {
    if (!window.confirm(`¿Quitar el proyecto «${name}» del registro de Context Kernel? (No borra el repositorio ni el vault en disco)`)) {
      return
    }
    setBusy(true)
    setError('')
    try {
      await api.deleteCkProject(pid)
      await loadProjects(true)
      setNotice(`Proyecto «${name}» eliminado del registro.`)
    } catch (err) {
      setError(errText(err))
    } finally {
      setBusy(false)
    }
  }

  const handleRunIngest = async (action: 'scan' | 'drift' | 'queue') => {
    if (!selectedId) return
    setError('')
    try {
      const job = await api.startCkIngest(selectedId, action, false)
      setActiveJob(job)
    } catch (err) {
      setError(errText(err))
    }
  }

  const handleRunReindex = async () => {
    if (!selectedId) return
    setError('')
    const isPaid = Boolean(projStatus?.project?.paid_embeddings)
    if (isPaid && !window.confirm('Este proyecto usa embeddings de un proveedor remoto con coste por token. ¿Confirmas reindexar?')) {
      return
    }
    try {
      const job = await api.startCkReindex(selectedId, isPaid)
      setActiveJob(job)
    } catch (err) {
      setError(errText(err))
    }
  }

  const selectedProject = projects.find((p) => p.project_id === selectedId) || null
  const hubRunning = Boolean(status?.services.hub.running)

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {error && (
        <div className="card" style={{ borderColor: 'rgba(251, 113, 133, 0.45)', padding: '12px 16px', color: '#fda4af' }}>
          {error}
        </div>
      )}
      {notice && (
        <div className="card" style={{ borderColor: 'rgba(52, 211, 153, 0.4)', padding: '12px 16px', color: '#6ee7b7' }}>
          {notice}
        </div>
      )}

      {/* 1. Managed services supervisor card */}
      <div className="card">
        <div className="card-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <Database size={18} color="var(--cyan)" />
              <h2 style={{ margin: 0, fontSize: 16 }}>Context Kernel — Servicios Gestionados</h2>
              {status?.running ? (
                <span className="pill ok">
                  <span className="dot pulse" /> Activo
                </span>
              ) : status?.any_running ? (
                <span className="pill warn">Parcial</span>
              ) : (
                <span className="pill">Detenido</span>
              )}
              {status?.gateway_sync.synced && (
                <span className="pill info" title="URLs y tokens sincronizados con la página Router">
                  <ShieldCheck size={12} /> Sincronizado con Router
                </span>
              )}
            </div>
            <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginTop: 4 }}>
              Supervisión local de <span className="mono">ck-hub</span> y de los motores MCP normal y confidencial (NDA) sin exponer puertos fuera de loopback.
            </div>
            {status?.managed_externally && (
              <div style={{ fontSize: 12.5, color: 'var(--amber, #a66b00)', marginTop: 4 }}>
                Los gestiona quien arrancó OmniLLm (la plataforma, variables <span className="mono">OMNILLM_CK_*</span>): OmniLLm no arranca los suyos.
              </div>
            )}
          </div>

          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            {!status?.any_running ? (
              <button className="btn btn-primary" disabled={busy || !status?.installation.installed || !!status?.managed_externally} onClick={handleStart}>
                <Play size={14} /> {busy ? 'Iniciando...' : 'Iniciar Context Kernel'}
              </button>
            ) : (
              <button className="btn btn-danger" disabled={busy} onClick={handleStop}>
                <Square size={14} /> Detener
              </button>
            )}
            <button className="btn btn-sm" disabled={busy} onClick={handleRotateTokens} title="Generar nuevos tokens Bearer en el keyring del sistema">
              <KeyRound size={13} /> Rotar tokens
            </button>
            <button className="btn btn-sm" disabled={busy} onClick={() => setShowSettings((v) => !v)}>
              <Settings2 size={13} /> Ajustes
            </button>
            <button className="btn btn-sm" disabled={busy} onClick={showLogs ? () => setShowLogs(false) : handleLoadLogs}>
              <Terminal size={13} /> {showLogs ? 'Ocultar logs' : 'Logs'}
            </button>
            <button className="btn btn-sm" disabled={busy} onClick={refreshStatus} title="Refrescar estado">
              <RefreshCw size={13} />
            </button>
          </div>
        </div>

        {status && (
          <div className="engine-grid" style={{ marginTop: 14 }}>
            <div className="kpi-card">
              <div className="kpi-label">
                <span>Session & Project Hub</span>
                <span className={`pill ${status.services.hub.running ? 'ok' : status.services.hub.error ? 'err' : ''}`}>
                  {status.services.hub.running ? `PID ${status.services.hub.pid}` : 'Detenido'}
                </span>
              </div>
              <div className="mono" style={{ fontSize: 13 }}>{status.services.hub.url}</div>
              <div className="kpi-sub">
                {status.services.hub.error || `SQLite: ${status.hub_db_path}`}
              </div>
            </div>

            <div className="kpi-card">
              <div className="kpi-label">
                <span>Motor MCP Normal (Solo lectura)</span>
                <span className={`pill ${status.services.normal_engine.running ? 'ok' : status.services.normal_engine.error ? 'err' : ''}`}>
                  {status.services.normal_engine.running ? `PID ${status.services.normal_engine.pid}` : 'Detenido'}
                </span>
              </div>
              <div className="mono" style={{ fontSize: 13 }}>{status.services.normal_engine.url}</div>
              <div className="kpi-sub">
                {status.services.normal_engine.error || `Token keyring: ${status.gateway_sync.normal_token || 'sin token'}`}
              </div>
            </div>

            <div className="kpi-card">
              <div className="kpi-label">
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                  <Lock size={12} color="var(--emerald)" /> Motor MCP Confidencial (NDA)
                </span>
                <span className={`pill ${status.services.confidential_engine.running ? 'ok' : status.services.confidential_engine.error ? 'err' : ''}`}>
                  {status.services.confidential_engine.running ? `PID ${status.services.confidential_engine.pid}` : 'Detenido'}
                </span>
              </div>
              <div className="mono" style={{ fontSize: 13 }}>{status.services.confidential_engine.url}</div>
              <div className="kpi-sub">
                {status.services.confidential_engine.error ||
                  `CK_CONFIDENTIAL=1 · Token: ${status.gateway_sync.confidential_token || 'sin token'}`}
              </div>
            </div>
          </div>
        )}

        {status && !status.installation.installed && (
          <div style={{ marginTop: 12, fontSize: 12.5, color: 'var(--amber)' }}>
            {status.installation.detail}
          </div>
        )}

        {showSettings && cfgDraft && (
          <div style={{ marginTop: 16, paddingTop: 14, borderTop: '1px solid var(--border-subtle)' }}>
            <div className="form-grid">
              <div className="field">
                <label>Puerto ck-hub</label>
                <input
                  className="input mono"
                  type="number"
                  value={cfgDraft.hub_port}
                  onChange={(e) => setCfgDraft({ ...cfgDraft, hub_port: Number(e.target.value) || 8765 })}
                />
              </div>
              <div className="field">
                <label>Puerto Motor MCP Normal</label>
                <input
                  className="input mono"
                  type="number"
                  value={cfgDraft.normal_port}
                  onChange={(e) => setCfgDraft({ ...cfgDraft, normal_port: Number(e.target.value) || 8766 })}
                />
              </div>
              <div className="field">
                <label>Puerto Motor MCP Confidencial (NDA)</label>
                <input
                  className="input mono"
                  type="number"
                  value={cfgDraft.confidential_port}
                  onChange={(e) => setCfgDraft({ ...cfgDraft, confidential_port: Number(e.target.value) || 8767 })}
                />
              </div>
              <div className="field">
                <label>Ruta repo context-kernel (vacío = autodetección)</label>
                <input
                  className="input mono"
                  placeholder={status?.installation.repo_root || '../context-kernel'}
                  value={cfgDraft.repo_path}
                  onChange={(e) => setCfgDraft({ ...cfgDraft, repo_path: e.target.value })}
                />
              </div>
              <div className="field">
                <label>Ruta hub.db (vacío = carpeta de datos de OmniLLm)</label>
                <input
                  className="input mono"
                  placeholder={status?.hub_db_path || ''}
                  value={cfgDraft.hub_db_path}
                  onChange={(e) => setCfgDraft({ ...cfgDraft, hub_db_path: e.target.value })}
                />
              </div>
              <div className="field">
                <label>Clientes permitidos en motor NDA</label>
                <input
                  className="input mono"
                  value={cfgDraft.confidential_clients}
                  onChange={(e) => setCfgDraft({ ...cfgDraft, confidential_clients: e.target.value })}
                />
              </div>
            </div>
            <div style={{ display: 'flex', gap: 18, alignItems: 'center', marginTop: 12, flexWrap: 'wrap' }}>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 13 }}>
                <input
                  type="checkbox"
                  checked={cfgDraft.enabled}
                  onChange={(e) => setCfgDraft({ ...cfgDraft, enabled: e.target.checked })}
                />
                Iniciar automáticamente con OmniLLm
              </label>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 13 }}>
                <input
                  type="checkbox"
                  checked={cfgDraft.sync_gateway}
                  onChange={(e) => setCfgDraft({ ...cfgDraft, sync_gateway: e.target.checked })}
                />
                Sincronizar URLs y tokens con el Router automáticamente
              </label>
              <button className="btn btn-primary btn-sm" disabled={busy} onClick={handleSaveConfig}>
                <Save size={13} /> Guardar configuración
              </button>
            </div>
          </div>
        )}

        {showLogs && (
          <div style={{ marginTop: 16, paddingTop: 14, borderTop: '1px solid var(--border-subtle)', display: 'grid', gap: 10 }}>
            {(['hub', 'normal_engine', 'confidential_engine'] as const).map((sid) => (
              <div key={sid}>
                <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginBottom: 4 }} className="mono">
                  {sid} ({logs[sid].length} líneas)
                </div>
                <pre
                  className="mono"
                  style={{
                    margin: 0,
                    padding: 10,
                    borderRadius: 8,
                    background: '#060911',
                    border: '1px solid var(--border-subtle)',
                    maxHeight: 140,
                    overflow: 'auto',
                    fontSize: 11.5,
                    color: 'var(--text-secondary)',
                  }}
                >
                  {logs[sid].length > 0 ? logs[sid].join('\n') : '(sin salida registrada)'}
                </pre>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* 2. Registered Projects Card */}
      <div className="card">
        <div className="card-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
          <div>
            <h3 style={{ margin: 0, fontSize: 15 }}>Proyectos Registrados ({projects.length})</h3>
            <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginTop: 3 }}>
              Cada proyecto vincula un repositorio, su vault Markdown/Obsidian, su índice híbrido y su política NDA.
            </div>
          </div>
          {hubRunning && (
            <button className="btn btn-sm btn-primary" onClick={() => setShowNewProject((v) => !v)}>
              <Plus size={13} /> {showNewProject ? 'Cancelar' : 'Registrar proyecto'}
            </button>
          )}
        </div>

        {!hubRunning ? (
          <div style={{ marginTop: 12, color: 'var(--text-muted)', fontSize: 13 }}>
            Inicia Context Kernel arriba para gestionar proyectos, vaults, ingesta, requisitos OpenSpec y sesiones unificadas.
          </div>
        ) : (
          <>
            {showNewProject && (
              <form
                onSubmit={handleCreateProject}
                style={{
                  marginTop: 14,
                  padding: 14,
                  borderRadius: 10,
                  background: 'var(--bg-surface)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <div className="form-grid">
                  <div className="field">
                    <label>Nombre del proyecto *</label>
                    <input
                      className="input"
                      required
                      placeholder="p. ej. pagos-core"
                      value={newProj.name}
                      onChange={(e) => setNewProj({ ...newProj, name: e.target.value })}
                    />
                  </div>
                  <div className="field">
                    <label>Carpeta del repositorio *</label>
                    <div style={{ display: 'flex', gap: 6 }}>
                      <input
                        className="input mono"
                        required
                        placeholder="/ruta/al/repositorio"
                        value={newProj.repo_path}
                        onChange={(e) => setNewProj({ ...newProj, repo_path: e.target.value })}
                      />
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={async () => {
                          const res = await api.pickFolder().catch(() => ({ path: null }))
                          if (res.path) setNewProj((p) => ({ ...p, repo_path: res.path || '' }))
                        }}
                        title="Elegir carpeta"
                      >
                        <FolderOpen size={13} />
                      </button>
                    </div>
                  </div>
                  <div className="field">
                    <label>Carpeta del vault (opcional)</label>
                    <input
                      className="input mono"
                      placeholder="<repo>/.context-kernel/vault"
                      value={newProj.vault_path}
                      onChange={(e) => setNewProj({ ...newProj, vault_path: e.target.value })}
                    />
                  </div>
                  <div className="field">
                    <label>Dominio (opcional)</label>
                    <input
                      className="input mono"
                      placeholder="slug automático"
                      value={newProj.domain}
                      onChange={(e) => setNewProj({ ...newProj, domain: e.target.value })}
                    />
                  </div>
                  <div className="field">
                    <label>Proveedor de embeddings</label>
                    <select
                      className="select"
                      value={newProj.confidential && !['hash', 'local'].includes(newProj.embeddings) ? 'hash' : newProj.embeddings}
                      onChange={(e) => setNewProj({ ...newProj, embeddings: e.target.value as CkEmbeddingProvider })}
                    >
                      {!newProj.confidential && <option value="auto">auto (nube o hash)</option>}
                      <option value="hash">hash (offline determinista — recomendado NDA)</option>
                      <option value="local">local (servidor embeddings en loopback)</option>
                      {!newProj.confidential && <option value="gemini">gemini</option>}
                      {!newProj.confidential && <option value="openrouter">openrouter</option>}
                      {!newProj.confidential && <option value="openai">openai</option>}
                    </select>
                  </div>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 12, flexWrap: 'wrap', gap: 10 }}>
                  <label style={{ display: 'inline-flex', alignItems: 'center', gap: 7, fontSize: 13 }}>
                    <input
                      type="checkbox"
                      checked={newProj.confidential}
                      onChange={(e) =>
                        setNewProj({
                          ...newProj,
                          confidential: e.target.checked,
                          embeddings: e.target.checked ? 'hash' : newProj.embeddings,
                        })
                      }
                    />
                    <Lock size={13} color="var(--emerald)" />
                    Proyecto confidencial (NDA): código aislado en local, solo motor confidencial y modelos privados
                  </label>
                  <button type="submit" className="btn btn-primary btn-sm" disabled={busy}>
                    <Plus size={13} /> Crear proyecto
                  </button>
                </div>
              </form>
            )}

            {projects.length === 0 ? (
              <div style={{ marginTop: 14, fontSize: 13, color: 'var(--text-muted)' }}>
                Aún no hay proyectos registrados en <span className="mono">ck-hub</span>. Pulsa «Registrar proyecto» para dar de alta un repositorio.
              </div>
            ) : (
              <div style={{ marginTop: 14, display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 10 }}>
                {projects.map((p) => {
                  const active = p.project_id === selectedId
                  return (
                    <div
                      key={p.project_id}
                      onClick={() => setSelectedId(p.project_id)}
                      style={{
                        padding: 12,
                        borderRadius: 10,
                        cursor: 'pointer',
                        background: active ? 'rgba(34, 211, 238, 0.09)' : 'var(--bg-surface)',
                        border: active ? '1px solid rgba(34, 211, 238, 0.45)' : '1px solid var(--border-subtle)',
                        display: 'flex',
                        flexDirection: 'column',
                        gap: 6,
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                        <strong style={{ fontSize: 13.5 }}>{p.name}</strong>
                        <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                          {p.confidential ? (
                            <span className="pill ok" style={{ fontSize: 11 }}>
                              <Lock size={10} /> NDA
                            </span>
                          ) : (
                            <span className="pill" style={{ fontSize: 11 }}>Normal</span>
                          )}
                          <button
                            type="button"
                            className="btn btn-sm"
                            style={{ padding: '2px 6px' }}
                            onClick={(ev) => {
                              ev.stopPropagation()
                              handleDeleteProject(p.project_id, p.name)
                            }}
                            title="Quitar del registro"
                          >
                            <Trash2 size={12} />
                          </button>
                        </div>
                      </div>
                      <div className="mono" style={{ fontSize: 11.5, color: 'var(--cyan)' }}>id: {p.project_id}</div>
                      <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {p.repo_path}
                      </div>
                      <div style={{ display: 'flex', gap: 8, fontSize: 11.5, color: 'var(--text-secondary)', flexWrap: 'wrap' }}>
                        <span>{p.vault_notes} notas</span>
                        <span>·</span>
                        <span>{p.session_count} chats</span>
                        <span>·</span>
                        <span className="mono">{p.embeddings}</span>
                      </div>
                    </div>
                  )
                })}
              </div>
            )}
          </>
        )}
      </div>

      {/* 3. Selected project detail panel */}
      {hubRunning && selectedProject && (
        <div className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 14 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <BookOpen size={16} color="var(--violet)" />
              <strong style={{ fontSize: 15 }}>{selectedProject.name}</strong>
              <span className="pill violet mono">{selectedProject.project_id}</span>
              {selectedProject.confidential && (
                <span className="pill ok">
                  <Lock size={11} /> Confidencial (NDA)
                </span>
              )}
            </div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              <button className={`btn btn-sm ${subTab === 'status' ? 'btn-primary' : ''}`} onClick={() => setSubTab('status')}>
                <Database size={13} /> Estado e Ingesta
              </button>
              <button className={`btn btn-sm ${subTab === 'vault' ? 'btn-primary' : ''}`} onClick={() => setSubTab('vault')}>
                <FileText size={13} /> Vault y Normas
              </button>
              <button className={`btn btn-sm ${subTab === 'requirements' ? 'btn-primary' : ''}`} onClick={() => setSubTab('requirements')}>
                <CheckCircle2 size={13} /> Requisitos (OpenSpec)
              </button>
              <button className={`btn btn-sm ${subTab === 'sessions' ? 'btn-primary' : ''}`} onClick={() => setSubTab('sessions')}>
                <MessageSquare size={13} /> Sesiones ({selectedProject.session_count})
              </button>
            </div>
          </div>

          {subTab === 'status' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div className="engine-grid">
                <div className="kpi-card">
                  <div className="kpi-label">Notas en Vault</div>
                  <div className="kpi-value">{projStatus?.vault?.total_notes ?? selectedProject.vault_notes}</div>
                  <div className="kpi-sub mono">{selectedProject.vault_path}</div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Índice SQLite / FTS5</div>
                  <div className="kpi-value">{projStatus?.index?.indexed_notes ?? (selectedProject.index_exists ? 'Listo' : '0')}</div>
                  <div className="kpi-sub">
                    Sin indexar: {projStatus?.index?.unindexed_count ?? 0} · Cambiadas: {projStatus?.index?.changed_count ?? 0}
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">Uso en Router</div>
                  <div className="mono" style={{ fontSize: 13 }}>
                    Proyecto: {selectedProject.project_id} ({selectedProject.confidential ? 'NDA' : 'normal'})
                  </div>
                  <div className="kpi-sub">
                    Asígnalo a cualquier cliente en la pestaña Router para inyectar contexto por turno.
                  </div>
                </div>
              </div>

              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                <button className="btn btn-primary btn-sm" disabled={activeJob?.status === 'running'} onClick={() => handleRunIngest('scan')}>
                  <Play size={13} /> Ingestar repositorio (scan)
                </button>
                <button className="btn btn-sm" disabled={activeJob?.status === 'running'} onClick={() => handleRunIngest('drift')}>
                  Detectar deriva (drift)
                </button>
                <button className="btn btn-sm" disabled={activeJob?.status === 'running'} onClick={() => handleRunIngest('queue')}>
                  Generar cola revisión
                </button>
                <button className="btn btn-sm" disabled={activeJob?.status === 'running'} onClick={handleRunReindex}>
                  <RefreshCw size={13} /> Reindexar motor
                </button>
              </div>

              {activeJob && (
                <div style={{ padding: 12, borderRadius: 8, background: '#070b13', border: '1px solid var(--border-subtle)' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6, fontSize: 12.5 }}>
                    <span className="mono">
                      Trabajo {activeJob.action} ({activeJob.job_id})
                    </span>
                    <span className={`pill ${activeJob.status === 'ok' ? 'ok' : activeJob.status === 'error' ? 'err' : 'info'}`}>
                      {activeJob.status}
                    </span>
                  </div>
                  <pre className="mono" style={{ margin: 0, maxHeight: 160, overflow: 'auto', fontSize: 11.5, color: 'var(--text-secondary)' }}>
                    {activeJob.output.length > 0 ? activeJob.output.join('\n') : 'Ejecutando...'}
                  </pre>
                </div>
              )}
            </div>
          )}

          {subTab === 'vault' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              {govInfo && (
                <div style={{ padding: 12, borderRadius: 10, background: 'var(--bg-surface)', border: '1px solid var(--border-subtle)', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
                  <div>
                    <div style={{ fontSize: 13, fontWeight: 600 }}>
                      Perfil técnico (<span className="mono">ck-standards.yml</span>):{' '}
                      {govInfo.rules.available ? (
                        <span className={`pill ${govInfo.rules.in_sync ? 'ok' : 'warn'}`}>
                          {govInfo.rules.profile?.status || 'disponible'} · {govInfo.rules.in_sync ? 'reglas sincronizadas' : 'con deriva'}
                        </span>
                      ) : (
                        <span className="pill">No configurado</span>
                      )}
                    </div>
                    {govInfo.rules.profile && govInfo.rules.profile.components && (
                      <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginTop: 4 }}>
                        Componentes: {govInfo.rules.profile.components.map((c) => `${c.id} (${c.language})`).join(', ') || 'ninguno'} · Reglas prohibidas: {govInfo.rules.profile.rules?.length || 0}
                      </div>
                    )}
                  </div>
                  {govInfo.rules.available && (
                    <button
                      className="btn btn-sm"
                      onClick={async () => {
                        try {
                          await api.syncCkProjectRules(selectedProject.project_id, false)
                          setGovInfo(await api.getCkProjectGovernance(selectedProject.project_id))
                          setNotice('Bloques de reglas sincronizados en AGENTS.md / CLAUDE.md.')
                        } catch (err) {
                          setError(errText(err))
                        }
                      }}
                    >
                      <RefreshCw size={12} /> Sincronizar reglas
                    </button>
                  )}
                </div>
              )}

              {vaultInfo && (
                <div className="two-col">
                  <div style={{ maxHeight: 360, overflow: 'auto', display: 'flex', flexDirection: 'column', gap: 6 }}>
                    <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                      Notas ({vaultInfo.total_notes}) · Pinned CAG: {vaultInfo.pinned_count} · En cola revisión: {vaultInfo.review_queue.length}
                    </div>
                    {vaultInfo.notes.slice(0, 120).map((n) => (
                      <button
                        key={n.id}
                        type="button"
                        className="btn btn-sm"
                        style={{ justifyContent: 'space-between', textAlign: 'left' }}
                        onClick={async () => {
                          try {
                            setSelectedNote(await api.getCkProjectVaultNote(selectedProject.project_id, n.id))
                          } catch (err) {
                            setError(errText(err))
                          }
                        }}
                      >
                        <span style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>{n.title || n.id}</span>
                        <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>{n.status}</span>
                      </button>
                    ))}
                  </div>
                  <div style={{ padding: 12, borderRadius: 10, background: '#070b13', border: '1px solid var(--border-subtle)', maxHeight: 360, overflow: 'auto' }}>
                    {selectedNote ? (
                      <>
                        <div style={{ fontWeight: 600, marginBottom: 4 }}>{selectedNote.title || selectedNote.id}</div>
                        <div className="mono" style={{ fontSize: 11, color: 'var(--cyan)', marginBottom: 8 }}>{selectedNote.rel_path}</div>
                        <pre className="mono" style={{ whiteSpace: 'pre-wrap', fontSize: 12, margin: 0, color: 'var(--text-primary)' }}>
                          {selectedNote.body}
                        </pre>
                      </>
                    ) : (
                      <div style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>Selecciona una nota del vault para inspeccionar su contenido.</div>
                    )}
                  </div>
                </div>
              )}
            </div>
          )}

          {subTab === 'requirements' && reqsInfo && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
                <span className={`pill ${reqsInfo.status === 'vigente' ? 'ok' : reqsInfo.status === 'no-valido' ? 'err' : ''}`}>
                  Estado: {reqsInfo.status}
                </span>
                <span className="pill mono">{reqsInfo.count} requisitos</span>
                {reqsInfo.digest && <span className="pill mono">huella: {reqsInfo.digest.slice(0, 12)}</span>}
              </div>

              {reqsInfo.errors.length > 0 && (
                <div style={{ color: '#fda4af', fontSize: 12.5 }}>
                  Errores de validación: {reqsInfo.errors.join(' · ')}
                </div>
              )}

              {reqsInfo.changes.length > 0 && (
                <div style={{ padding: 12, borderRadius: 10, background: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}>
                  <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 8 }}>Cambios propuestos en openspec/changes/</div>
                  <div style={{ display: 'flex', gap: 8, marginBottom: 8, alignItems: 'center' }}>
                    <input
                      className="input"
                      style={{ maxWidth: 240 }}
                      placeholder="Nombre de quien aprueba"
                      value={approverName}
                      onChange={(e) => setApproverName(e.target.value)}
                    />
                  </div>
                  {reqsInfo.changes.map((ch) => (
                    <div key={ch.id} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '8px 0', borderTop: '1px solid var(--border-subtle)', gap: 10 }}>
                      <div>
                        <strong className="mono">{ch.id}</strong>
                        <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>{ch.what || ch.why}</div>
                        {ch.errors.length > 0 && <div style={{ fontSize: 11.5, color: '#fda4af' }}>{ch.errors.join('; ')}</div>}
                      </div>
                      <button
                        className="btn btn-primary btn-sm"
                        disabled={!ch.approvable || !approverName.trim()}
                        onClick={async () => {
                          try {
                            const res = await api.approveCkRequirementsChange(selectedProject.project_id, ch.id, approverName.trim())
                            setReqsInfo(res.requirements)
                            setNotice(`Cambio «${ch.id}» aprobado y archivado con approval.yml.`)
                          } catch (err) {
                            setError(errText(err))
                          }
                        }}
                      >
                        Aprobar cambio
                      </button>
                    </div>
                  ))}
                </div>
              )}

              <div style={{ display: 'grid', gap: 10 }}>
                {reqsInfo.capabilities.map((cap) => (
                  <div key={cap.id} style={{ padding: 12, borderRadius: 10, background: 'var(--bg-surface)', border: '1px solid var(--border-subtle)' }}>
                    <div style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 6 }}>
                      <strong className="mono">{cap.id}</strong>
                      {cap.always && <span className="pill info" style={{ fontSize: 11 }}>transversal</span>}
                      <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>{cap.description || ''}</span>
                    </div>
                    {cap.requirements.map((r) => (
                      <div key={r.id} style={{ fontSize: 12.5, padding: '4px 0', color: 'var(--text-secondary)' }}>
                        <span className="mono" style={{ color: 'var(--text-primary)' }}>{r.id}</span> — {r.name} ({r.scenarios.length} escenarios)
                      </div>
                    ))}
                  </div>
                ))}
              </div>
            </div>
          )}

          {subTab === 'sessions' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                <input
                  className="input"
                  style={{ maxWidth: 320 }}
                  placeholder="Buscar en chats por FTS5..."
                  value={sessionQuery}
                  onChange={(e) => setSessionQuery(e.target.value)}
                />
                <button
                  className="btn btn-sm"
                  onClick={() => loadProjectSubView(selectedProject.project_id, 'sessions')}
                >
                  <Search size={13} /> Buscar
                </button>
                <button
                  className="btn btn-sm"
                  onClick={async () => {
                    try {
                      const res = await api.syncCkProjectSessions(selectedProject.project_id)
                      await loadProjects(true)
                      await loadProjectSubView(selectedProject.project_id, 'sessions')
                      setNotice(`Sincronizadas ${res.session_ids.length} sesiones locales.`)
                    } catch (err) {
                      setError(errText(err))
                    }
                  }}
                >
                  <RefreshCw size={13} /> Sincronizar sesiones locales
                </button>
              </div>

              {handoffBriefing && (
                <div style={{ padding: 12, borderRadius: 10, background: '#070b13', border: '1px solid rgba(34, 211, 238, 0.35)' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                    <strong style={{ fontSize: 12.5 }}>HandoffBundle generado (2000 tokens máx.)</strong>
                    <button
                      className="btn btn-sm"
                      onClick={() => navigator.clipboard?.writeText(handoffBriefing)}
                    >
                      <Copy size={12} /> Copiar relevo
                    </button>
                  </div>
                  <pre className="mono" style={{ margin: 0, whiteSpace: 'pre-wrap', maxHeight: 180, overflow: 'auto', fontSize: 11.5 }}>
                    {handoffBriefing}
                  </pre>
                </div>
              )}

              {sessions.length === 0 ? (
                <div style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>No hay sesiones indexadas para este proyecto.</div>
              ) : (
                <div style={{ display: 'grid', gap: 8 }}>
                  {sessions.map((s) => (
                    <div
                      key={s.session_id}
                      style={{
                        padding: '10px 12px',
                        borderRadius: 9,
                        background: 'var(--bg-surface)',
                        border: '1px solid var(--border-subtle)',
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        gap: 10,
                        flexWrap: 'wrap',
                      }}
                    >
                      <div>
                        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                          <span className="pill violet mono" style={{ fontSize: 11 }}>{s.agent}</span>
                          <strong style={{ fontSize: 13 }}>{s.title || s.session_id}</strong>
                          {s.phase && <span className="pill info" style={{ fontSize: 11 }}>{s.phase}</span>}
                        </div>
                        <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 3 }}>
                          {s.session_id} · {s.updated_at}
                        </div>
                      </div>
                      <button
                        className="btn btn-sm"
                        onClick={async () => {
                          try {
                            const h = await api.createCkSessionHandoff(selectedProject.project_id, s.session_id, 'opencode', 2000)
                            setHandoffBriefing(h.prompt_briefing || JSON.stringify(h, null, 2))
                          } catch (err) {
                            setError(errText(err))
                          }
                        }}
                      >
                        Generar relevo (Handoff)
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
