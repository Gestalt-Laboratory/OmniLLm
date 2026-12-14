import React, { useCallback, useEffect, useState } from 'react'
import { Copy, KeyRound, Lock, Network, Plus, RefreshCw, Save, Server, ShieldCheck, Trash2 } from 'lucide-react'
import { api } from '../api'
import {
  GatewayBackend,
  GatewayClient,
  GatewayClientCreated,
  GatewayPrivacy,
  GatewayRecentEntry,
  GatewayStatus,
} from '../types'

const EMPTY_BACKEND: GatewayBackend = {
  id: '',
  name: '',
  base_url: '',
  privacy: 'publico',
  api_key: '',
  models: [],
  enabled: true,
}

function errText(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

function PrivacyPill({ privacy }: { privacy: GatewayPrivacy | '' }) {
  if (!privacy) return <span className="pill">—</span>
  return privacy === 'privado' ? (
    <span className="pill ok" style={{ fontSize: 11.5 }}>
      <Lock size={11} /> Privado
    </span>
  ) : (
    <span className="pill warn" style={{ fontSize: 11.5 }}>
      Público
    </span>
  )
}

export const RouterPage: React.FC = () => {
  const [status, setStatus] = useState<GatewayStatus | null>(null)
  const [port, setPort] = useState(7870)
  const [backends, setBackends] = useState<GatewayBackend[]>([])
  const [clients, setClients] = useState<GatewayClient[]>([])
  const [recent, setRecent] = useState<GatewayRecentEntry[]>([])
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  const [draft, setDraft] = useState<GatewayBackend>(EMPTY_BACKEND)
  const [draftModels, setDraftModels] = useState('')
  const [editing, setEditing] = useState(false)

  const [newClient, setNewClient] = useState({ id: '', name: '', nda: false })
  const [createdKey, setCreatedKey] = useState<GatewayClientCreated | null>(null)

  const refresh = useCallback(async () => {
    try {
      const [st, bk, cl, rc] = await Promise.all([
        api.getGatewayStatus(),
        api.getGatewayBackends(),
        api.getGatewayClients(),
        api.getGatewayRecent(),
      ])
      setStatus(st)
      setPort(st.config.port)
      setBackends(bk)
      setClients(cl)
      setRecent([...rc].reverse())
    } catch (e) {
      setError(errText(e))
    }
  }, [])

  useEffect(() => {
    refresh()
  }, [refresh])

  const run = async (fn: () => Promise<unknown>) => {
    setBusy(true)
    setError('')
    try {
      await fn()
      await refresh()
    } catch (e) {
      setError(errText(e))
    } finally {
      setBusy(false)
    }
  }

  const toggleRouter = (enabled: boolean) =>
    run(() => api.setGatewayConfig({ enabled, host: '127.0.0.1', port }))

  const saveBackend = () =>
    run(async () => {
      const models = draftModels
        .split(/[,\n]/)
        .map((m) => m.trim())
        .filter(Boolean)
      await api.saveGatewayBackend({ ...draft, id: draft.id.trim().toLowerCase(), models })
      setDraft(EMPTY_BACKEND)
      setDraftModels('')
      setEditing(false)
    })

  const editBackend = (b: GatewayBackend) => {
    setDraft(b)
    setDraftModels(b.models.join(', '))
    setEditing(true)
  }

  const createClient = () =>
    run(async () => {
      const created = await api.createGatewayClient({ ...newClient, id: newClient.id.trim().toLowerCase() })
      setCreatedKey(created)
      setNewClient({ id: '', name: '', nda: false })
    })

  const routerUrl = status?.url || `http://127.0.0.1:${port}/v1`

  return (
    <>
      {/* ── Estado ─────────────────────────────────────────────────── */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">
              <Network size={16} color="var(--cyan)" />
              Router de modelos
            </h3>
            <p className="section-subtitle">
              Un único endpoint compatible con OpenAI para todos tus agentes (OpenCode, DeepSeek Harness, scripts…).
              Encamina cada petición al motor local o a una API externa. Las peticiones confidenciales (NDA) solo van a
              backends privados: nunca se reenvían a uno público.
            </p>
          </div>
          <button className="btn" type="button" onClick={refresh} disabled={busy}>
            <RefreshCw size={14} /> Actualizar
          </button>
        </div>

        {error && <div className="alert-banner" style={{ marginBottom: 12 }}>{error}</div>}

        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <label className="toggle-row">
            <span>
              Router activo{' '}
              {status?.running ? (
                <span className="pill ok" style={{ fontSize: 11.5, marginLeft: 6 }}>escuchando</span>
              ) : (
                <span className="pill" style={{ fontSize: 11.5, marginLeft: 6 }}>parado</span>
              )}
            </span>
            <input
              type="checkbox"
              checked={!!status?.config.enabled}
              disabled={busy}
              onChange={(e) => toggleRouter(e.target.checked)}
            />
          </label>

          <div style={{ display: 'flex', gap: 10, alignItems: 'flex-end', flexWrap: 'wrap' }}>
            <div className="field" style={{ width: 140 }}>
              <label>Puerto</label>
              <input
                className="input mono"
                type="number"
                min={1}
                max={65535}
                value={port}
                onChange={(e) => setPort(Number(e.target.value) || 7870)}
              />
            </div>
            <button
              className="btn"
              type="button"
              disabled={busy || port === status?.config.port}
              onClick={() => run(() => api.setGatewayConfig({ enabled: !!status?.config.enabled, host: '127.0.0.1', port }))}
            >
              <Save size={14} /> Guardar puerto
            </button>
            <button
              type="button"
              className="pill info mono"
              style={{ cursor: 'pointer', fontSize: 12 }}
              onClick={() => navigator.clipboard?.writeText(routerUrl)}
              title="Copiar URL del router"
            >
              {routerUrl} <Copy size={11} />
            </button>
          </div>

          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', fontSize: 12.5 }}>
            <span className="pill">
              <Lock size={12} /> Solo escucha en este equipo (127.0.0.1)
            </span>
            <span className={`pill ${status?.local_engine.running ? 'ok' : ''}`}>
              Motor local: {status?.local_engine.running ? status.local_engine.model : 'parado'}
            </span>
          </div>
          <p className="section-subtitle" style={{ margin: 0 }}>
            Modelos: <span className="mono">omnillm</span> = el motor que esté lanzado ahora ·{' '}
            <span className="mono">backend/modelo</span> = un backend concreto · <span className="mono">modelo</span> = el
            primer backend que lo declare, privados primero. Cabecera opcional{' '}
            <span className="mono">X-OmniLLm-Confidencial: 1</span> para marcar una petición como NDA.
          </p>
        </div>
      </div>

      {/* ── Backends ───────────────────────────────────────────────── */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">
              <Server size={16} color="var(--cyan)" />
              Backends
            </h3>
            <p className="section-subtitle">
              El motor local está siempre disponible como <span className="mono">local</span> (privado). Añade APIs
              compatibles con OpenAI: marca <strong>Privado</strong> solo los servidores bajo tu control (este equipo, tu
              LAN, tu empresa) y <strong>Público</strong> las APIs de terceros.
            </p>
          </div>
        </div>

        <div className="table-wrap" style={{ marginBottom: 14 }}>
          <table>
            <thead>
              <tr>
                <th>Id</th>
                <th>URL</th>
                <th>Privacidad</th>
                <th>Modelos</th>
                <th>Clave</th>
                <th style={{ textAlign: 'right' }}>Acción</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td className="mono">local</td>
                <td className="mono">motor de OmniLLm</td>
                <td>
                  <PrivacyPill privacy="privado" />
                </td>
                <td className="mono">{status?.local_engine.model || '—'}</td>
                <td>—</td>
                <td />
              </tr>
              {backends.map((b) => (
                <tr key={b.id} style={{ opacity: b.enabled ? 1 : 0.5 }}>
                  <td className="mono">
                    {b.id}
                    {b.name ? <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>{b.name}</div> : null}
                  </td>
                  <td className="mono" style={{ fontSize: 12 }}>{b.base_url}</td>
                  <td>
                    <PrivacyPill privacy={b.privacy} />
                  </td>
                  <td className="mono" style={{ fontSize: 12 }}>{b.models.join(', ') || '—'}</td>
                  <td className="mono" style={{ fontSize: 12 }}>{b.api_key || '—'}</td>
                  <td style={{ textAlign: 'right', whiteSpace: 'nowrap' }}>
                    <button className="btn btn-sm" type="button" onClick={() => editBackend(b)} disabled={busy}>
                      Editar
                    </button>{' '}
                    <button
                      className="btn btn-sm btn-danger"
                      type="button"
                      disabled={busy}
                      onClick={() => {
                        if (window.confirm(`¿Eliminar el backend «${b.id}»?`)) run(() => api.deleteGatewayBackend(b.id))
                      }}
                    >
                      <Trash2 size={12} />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="two-col">
          <div className="field">
            <label>Id (minúsculas, sin espacios)</label>
            <input
              className="input mono"
              placeholder="openrouter"
              value={draft.id}
              disabled={editing}
              onChange={(e) => setDraft((d) => ({ ...d, id: e.target.value }))}
            />
          </div>
          <div className="field">
            <label>Nombre</label>
            <input
              className="input"
              placeholder="OpenRouter"
              value={draft.name}
              onChange={(e) => setDraft((d) => ({ ...d, name: e.target.value }))}
            />
          </div>
          <div className="field">
            <label>URL base (compatible con OpenAI)</label>
            <input
              className="input mono"
              placeholder="https://openrouter.ai/api/v1"
              value={draft.base_url}
              onChange={(e) => setDraft((d) => ({ ...d, base_url: e.target.value }))}
            />
          </div>
          <div className="field">
            <label>Clave de API {editing ? '(vacía o enmascarada = conservar la actual)' : ''}</label>
            <input
              className="input mono"
              type="password"
              autoComplete="off"
              value={draft.api_key}
              onChange={(e) => setDraft((d) => ({ ...d, api_key: e.target.value }))}
            />
          </div>
          <div className="field">
            <label>Modelos que sirve (separados por comas)</label>
            <input
              className="input mono"
              placeholder="gpt-4o-mini, llama-3.3-70b"
              value={draftModels}
              onChange={(e) => setDraftModels(e.target.value)}
            />
          </div>
          <div className="field">
            <label>Privacidad</label>
            <select
              className="input"
              value={draft.privacy}
              onChange={(e) => setDraft((d) => ({ ...d, privacy: e.target.value as GatewayPrivacy }))}
            >
              <option value="publico">Público — API de terceros (nunca recibe peticiones NDA)</option>
              <option value="privado">Privado — servidor bajo mi control (admite NDA)</option>
            </select>
          </div>
        </div>
        <div style={{ display: 'flex', gap: 10, alignItems: 'center', marginTop: 10, flexWrap: 'wrap' }}>
          <label className="toggle-row" style={{ gap: 10 }}>
            <span>Activo</span>
            <input
              type="checkbox"
              checked={draft.enabled}
              onChange={(e) => setDraft((d) => ({ ...d, enabled: e.target.checked }))}
            />
          </label>
          <button
            className="btn btn-primary"
            type="button"
            disabled={busy || !draft.id.trim() || !draft.base_url.trim()}
            onClick={saveBackend}
          >
            {editing ? <Save size={14} /> : <Plus size={14} />} {editing ? 'Guardar backend' : 'Añadir backend'}
          </button>
          {editing && (
            <button
              className="btn"
              type="button"
              onClick={() => {
                setDraft(EMPTY_BACKEND)
                setDraftModels('')
                setEditing(false)
              }}
            >
              Cancelar
            </button>
          )}
        </div>
      </div>

      {/* ── Clientes ───────────────────────────────────────────────── */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">
              <KeyRound size={16} color="var(--cyan)" />
              Clientes
            </h3>
            <p className="section-subtitle">
              Cada agente usa su propia clave (<span className="mono">Authorization: Bearer omk_…</span>). Un cliente
              marcado <strong>NDA</strong> solo llega a backends privados, pida lo que pida. Los botones «Configurar en
              OpenCode / DeepSeek Harness» del Monitor crean su cliente automáticamente cuando el router está activo.
            </p>
          </div>
        </div>

        {createdKey && (
          <div
            style={{
              marginBottom: 12,
              padding: 12,
              borderRadius: 10,
              background: 'rgba(52, 211, 153, 0.08)',
              border: '1px solid rgba(52, 211, 153, 0.3)',
            }}
          >
            <div style={{ marginBottom: 6 }}>
              <strong>Clave de «{createdKey.id}»</strong> — guárdala ahora: no se volverá a mostrar.
            </div>
            <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
              <span className="pill info mono" style={{ fontSize: 12 }}>{createdKey.key}</span>
              <button className="btn btn-sm" type="button" onClick={() => navigator.clipboard?.writeText(createdKey.key)}>
                <Copy size={12} /> Copiar
              </button>
              <button className="btn btn-sm" type="button" onClick={() => setCreatedKey(null)}>
                Hecho
              </button>
            </div>
          </div>
        )}

        <div className="table-wrap" style={{ marginBottom: 14 }}>
          <table>
            <thead>
              <tr>
                <th>Id</th>
                <th>Nombre</th>
                <th>Clave</th>
                <th>NDA</th>
                <th style={{ textAlign: 'right' }}>Acción</th>
              </tr>
            </thead>
            <tbody>
              {clients.length === 0 && (
                <tr>
                  <td colSpan={5} style={{ color: 'var(--text-muted)' }}>
                    Ningún cliente todavía: sin clave, el router rechaza todas las peticiones.
                  </td>
                </tr>
              )}
              {clients.map((c) => (
                <tr key={c.id}>
                  <td className="mono">{c.id}</td>
                  <td>{c.name || '—'}</td>
                  <td className="mono" style={{ fontSize: 12 }}>{c.key_hint}</td>
                  <td>
                    <label style={{ display: 'inline-flex', gap: 6, alignItems: 'center', cursor: 'pointer' }}>
                      <input
                        type="checkbox"
                        checked={c.nda}
                        disabled={busy}
                        onChange={(e) => run(() => api.updateGatewayClient(c.id, { nda: e.target.checked }))}
                      />
                      {c.nda && <ShieldCheck size={14} color="#6ee7b7" />}
                    </label>
                  </td>
                  <td style={{ textAlign: 'right' }}>
                    <button
                      className="btn btn-sm btn-danger"
                      type="button"
                      disabled={busy}
                      onClick={() => {
                        if (window.confirm(`¿Revocar la clave de «${c.id}»? El agente dejará de poder usar el router.`))
                          run(() => api.deleteGatewayClient(c.id))
                      }}
                    >
                      <Trash2 size={12} /> Revocar
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div style={{ display: 'flex', gap: 10, alignItems: 'flex-end', flexWrap: 'wrap' }}>
          <div className="field" style={{ minWidth: 160 }}>
            <label>Id</label>
            <input
              className="input mono"
              placeholder="mi-script"
              value={newClient.id}
              onChange={(e) => setNewClient((c) => ({ ...c, id: e.target.value }))}
            />
          </div>
          <div className="field" style={{ minWidth: 200 }}>
            <label>Nombre</label>
            <input
              className="input"
              value={newClient.name}
              onChange={(e) => setNewClient((c) => ({ ...c, name: e.target.value }))}
            />
          </div>
          <label className="toggle-row" style={{ gap: 10 }}>
            <span>NDA (solo backends privados)</span>
            <input
              type="checkbox"
              checked={newClient.nda}
              onChange={(e) => setNewClient((c) => ({ ...c, nda: e.target.checked }))}
            />
          </label>
          <button className="btn btn-primary" type="button" disabled={busy || !newClient.id.trim()} onClick={createClient}>
            <Plus size={14} /> Crear cliente
          </button>
        </div>
      </div>

      {/* ── Actividad ──────────────────────────────────────────────── */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">Actividad reciente</h3>
            <p className="section-subtitle">
              Últimas 200 peticiones: solo metadatos. El contenido de los prompts y las respuestas nunca se guarda.
            </p>
          </div>
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Hora</th>
                <th>Cliente</th>
                <th>Modelo pedido</th>
                <th>Backend</th>
                <th>NDA</th>
                <th>Estado</th>
                <th style={{ textAlign: 'right' }}>ms</th>
              </tr>
            </thead>
            <tbody>
              {recent.length === 0 && (
                <tr>
                  <td colSpan={7} style={{ color: 'var(--text-muted)' }}>
                    Sin peticiones todavía.
                  </td>
                </tr>
              )}
              {recent.map((r, i) => (
                <tr key={`${r.ts}-${i}`}>
                  <td className="mono" style={{ fontSize: 12 }}>{new Date(r.ts * 1000).toLocaleTimeString()}</td>
                  <td className="mono">{r.client}</td>
                  <td className="mono" style={{ fontSize: 12 }}>{r.model || '—'}</td>
                  <td>
                    <span className="mono" style={{ marginRight: 6 }}>{r.backend || '—'}</span>
                    {r.backend && <PrivacyPill privacy={r.privacy} />}
                  </td>
                  <td>{r.confidential ? <ShieldCheck size={14} color="#6ee7b7" /> : '—'}</td>
                  <td>
                    <span className={`pill ${r.status < 400 ? 'ok' : 'err'}`} style={{ fontSize: 11.5 }}>
                      {r.status}
                    </span>
                  </td>
                  <td className="mono" style={{ textAlign: 'right', fontSize: 12 }}>{r.ms}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </>
  )
}
