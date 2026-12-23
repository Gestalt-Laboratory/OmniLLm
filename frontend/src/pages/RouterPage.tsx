import React, { useCallback, useEffect, useState } from 'react'
import { BookOpen, Copy, KeyRound, Lock, Network, Plus, RefreshCw, Save, Server, ShieldCheck, Trash2 } from 'lucide-react'
import { api } from '../api'
import {
  GatewayApiFormat,
  GatewayCkEngine,
  GatewayContextSettings,
  GatewayContextTest,
  GatewayBackend,
  GatewayCatalogEntry,
  GatewayClient,
  GatewayClientCreated,
  GatewayPrivacy,
  GatewayRecentEntry,
  GatewayStatus,
} from '../types'
import { EMPTY_TARIFF, TariffFields, UsageCard, formatCost } from './RouterUsage'
import { UsersCard, isUser } from './RouterUsers'
import { ProviderPicker } from './ProviderPicker'
import { RoutesCard } from './RouterRoutes'
import { SERVICE_ROUTER_NOTE } from '../serviceMode'

const EMPTY_BACKEND: GatewayBackend = {
  id: '',
  name: '',
  base_url: '',
  api_format: 'openai',
  privacy: 'publico',
  api_key: '',
  models: [],
  extra_headers: {},
  provider: '',
  context_window: null,
  reasoning_content_echo: false,
  tariff: EMPTY_TARIFF,
  enabled: true,
}

const FORMAT_LABEL: Record<GatewayApiFormat, string> = { openai: 'OpenAI', anthropic: 'Anthropic' }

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

/** The Context Kernel project a client gets its context from (edited in place). */
function ClientContextCell({
  client,
  busy,
  onSave,
}: {
  client: GatewayClient
  busy: boolean
  onSave: (body: { ck_project: string; ck_engine: GatewayCkEngine; ck_specs: boolean; ck_projects: string[] }) => void
}) {
  const allowedText = (client.ck_projects || []).join(', ')
  const [project, setProject] = useState(client.ck_project)
  const [engine, setEngine] = useState<GatewayCkEngine>(client.ck_engine)
  const [specs, setSpecs] = useState(client.ck_specs)
  const [allowed, setAllowed] = useState(allowedText)
  useEffect(() => {
    setProject(client.ck_project)
    setEngine(client.ck_engine)
    setSpecs(client.ck_specs)
    setAllowed(allowedText)
  }, [client.ck_project, client.ck_engine, client.ck_specs, allowedText])
  const allowedList = allowed
    .split(/[,\s]+/)
    .map((p) => p.trim())
    .filter(Boolean)
  const dirty =
    project !== client.ck_project ||
    engine !== client.ck_engine ||
    specs !== client.ck_specs ||
    allowedList.join(', ') !== allowedText
  return (
    <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
      <input
        className="input mono"
        style={{ width: 130, padding: '4px 8px', fontSize: 12 }}
        placeholder="sin proyecto"
        value={project}
        onChange={(e) => setProject(e.target.value)}
        title="Id del proyecto en el registro de Context Kernel"
      />
      <select
        className="input"
        style={{ width: 'auto', padding: '4px 6px', fontSize: 12 }}
        value={engine}
        onChange={(e) => setEngine(e.target.value as GatewayCkEngine)}
        title="Motor: normal, o confidencial para un proyecto NDA (solo clientes NDA)"
      >
        <option value="normal">normal</option>
        <option value="confidencial">NDA</option>
      </select>
      <label
        style={{ display: 'inline-flex', gap: 4, alignItems: 'center', fontSize: 12 }}
        title="Modo por defecto si el cliente no lo dice: con specs = estricto (requisitos y perfil técnico), sin = ligero"
      >
        <input type="checkbox" checked={specs} onChange={(e) => setSpecs(e.target.checked)} /> specs
      </label>
      <input
        className="input mono"
        style={{ width: 170, padding: '4px 8px', fontSize: 12 }}
        placeholder="proyectos que puede pedir"
        value={allowed}
        onChange={(e) => setAllowed(e.target.value)}
        title="Proyectos que esta clave puede elegir en cada petición (X-OmniLLm-Project), separados por comas; * = todos. El router inyecta su contexto desde el servidor."
      />
      {dirty && (
        <button
          className="btn btn-sm"
          type="button"
          disabled={busy}
          onClick={() => onSave({ ck_project: project.trim(), ck_engine: engine, ck_specs: specs, ck_projects: allowedList })}
        >
          <Save size={12} />
        </button>
      )}
    </div>
  )
}

/** Where the Context Kernel engines listen. */
function ContextCard({ onError }: { onError: (msg: string) => void }) {
  const [settings, setSettings] = useState<GatewayContextSettings | null>(null)
  const [draft, setDraft] = useState({ normal_url: '', confidential_url: '', normal_token: '', confidential_token: '' })
  const [testProject, setTestProject] = useState('')
  const [testEngine, setTestEngine] = useState<GatewayCkEngine>('normal')
  const [testResult, setTestResult] = useState<GatewayContextTest | null>(null)
  const [saving, setSaving] = useState(false)

  const load = useCallback(async () => {
    try {
      const s = await api.getGatewayContext()
      setSettings(s)
      setDraft({
        normal_url: s.normal_url,
        confidential_url: s.confidential_url,
        normal_token: s.normal_token,
        confidential_token: s.confidential_token,
      })
    } catch (e) {
      onError(errText(e))
    }
  }, [onError])

  useEffect(() => {
    load()
  }, [load])

  const save = async () => {
    setSaving(true)
    try {
      await api.saveGatewayContext(draft)
      await load()
    } catch (e) {
      onError(errText(e))
    } finally {
      setSaving(false)
    }
  }

  const test = async () => {
    setTestResult(null)
    try {
      setTestResult(await api.testGatewayContext(testEngine, testProject.trim()))
    } catch (e) {
      onError(errText(e))
    }
  }

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h3 className="card-title">
            <BookOpen size={16} color="var(--cyan)" />
            Contexto del proyecto (Context Kernel)
          </h3>
          <p className="section-subtitle">
            Para los clientes con un proyecto asignado, el router añade al mensaje del usuario, una vez por turno, el
            contexto del proyecto (con los avisos de cada nota) y, si se pide, sus requisitos y su perfil técnico. Nunca
            toca el mensaje de sistema. Arranca el motor con{' '}
            <span className="mono">context-kernel --project multi --transport streamable-http --read-only</span> y{' '}
            <span className="mono">CK_HTTP_TOKEN</span>. Los proyectos NDA van a un segundo motor confidencial (
            <span className="mono">CK_CONFIDENTIAL=1</span>,{' '}
            <span className="mono">CK_CONFIDENTIAL_CLIENTS={settings?.client_name || 'omnillm-router'}</span>) y
            solo a clientes NDA con backends privados.
          </p>
          {settings?.managed_externally && (
            <p className="section-subtitle" style={{ color: 'var(--amber, #a66b00)' }}>
              Los motores los gestiona quien arrancó OmniLLm (la plataforma, con las variables{' '}
              <span className="mono">OMNILLM_CK_*</span>): aquí sólo se muestran y se prueban.
            </p>
          )}
        </div>
      </div>
      <div className="two-col">
        <div className="field">
          <label>Motor normal (URL MCP)</label>
          <input
            className="input mono"
            disabled={!!settings?.managed_externally}
            placeholder="http://127.0.0.1:8766/mcp"
            value={draft.normal_url}
            onChange={(e) => setDraft((d) => ({ ...d, normal_url: e.target.value }))}
          />
        </div>
        <div className="field">
          <label>Token del motor normal (CK_HTTP_TOKEN)</label>
          <input
            className="input mono"
            disabled={!!settings?.managed_externally}
            type="password"
            autoComplete="off"
            value={draft.normal_token}
            onChange={(e) => setDraft((d) => ({ ...d, normal_token: e.target.value }))}
          />
        </div>
        <div className="field">
          <label>Motor confidencial para proyectos NDA (URL MCP, opcional)</label>
          <input
            className="input mono"
            disabled={!!settings?.managed_externally}
            placeholder="http://127.0.0.1:8767/mcp"
            value={draft.confidential_url}
            onChange={(e) => setDraft((d) => ({ ...d, confidential_url: e.target.value }))}
          />
        </div>
        <div className="field">
          <label>Token del motor confidencial</label>
          <input
            className="input mono"
            disabled={!!settings?.managed_externally}
            type="password"
            autoComplete="off"
            value={draft.confidential_token}
            onChange={(e) => setDraft((d) => ({ ...d, confidential_token: e.target.value }))}
          />
        </div>
      </div>
      <div style={{ display: 'flex', gap: 10, alignItems: 'flex-end', flexWrap: 'wrap', marginTop: 10 }}>
        <button className="btn btn-primary" type="button" disabled={saving || !!settings?.managed_externally} onClick={save}>
          <Save size={14} /> Guardar motores
        </button>
        <div className="field" style={{ minWidth: 160 }}>
          <label>Probar con el proyecto</label>
          <input className="input mono" placeholder="demo-pagos" value={testProject} onChange={(e) => setTestProject(e.target.value)} />
        </div>
        <select className="input" style={{ width: 'auto' }} value={testEngine} onChange={(e) => setTestEngine(e.target.value as GatewayCkEngine)}>
          <option value="normal">motor normal</option>
          <option value="confidencial">motor confidencial</option>
        </select>
        <button className="btn" type="button" disabled={!testProject.trim()} onClick={test}>
          Probar
        </button>
        {testResult &&
          (testResult.ok ? (
            <span className="pill ok" style={{ fontSize: 12 }}>
              Conectado · {testResult.notes} notas · requisitos: {testResult.requirements_status} ({testResult.requirements})
              {testResult.confidential_notice ? ` · ${testResult.confidential_notice}` : ''}
            </span>
          ) : (
            <span className={`pill ${testResult.confidential ? 'warn' : 'err'}`} style={{ fontSize: 12 }}>
              {testResult.error}
            </span>
          ))}
      </div>
    </div>
  )
}

function PersonCell({
  client,
  busy,
  onSave,
}: {
  client: GatewayClient
  busy: boolean
  onSave: (person: string) => void
}) {
  const [person, setPerson] = useState(client.person || '')
  useEffect(() => setPerson(client.person || ''), [client.person])
  const dirty = person.trim() !== (client.person || '')
  return (
    <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
      <input
        className="input"
        style={{ minWidth: 120 }}
        placeholder="(la clave)"
        maxLength={80}
        value={person}
        onChange={(e) => setPerson(e.target.value)}
      />
      {dirty && (
        <button className="btn btn-sm" type="button" disabled={busy} onClick={() => onSave(person.trim())}>
          <Save size={12} />
        </button>
      )}
    </div>
  )
}

/** `providers`: the router and its backends (API endpoints); `users`: one key per person and the projects
 * published to each; `all` (standalone OmniLLm): everything, with the usage ledger at the bottom. */
export type RouterView = 'all' | 'providers' | 'users'

/** `serviceMode` (OmniLLm as a service of the Plataforma): the router is internal (127.0.0.1, its port and names are
 * not shown nor changed) and accounts and their keys are managed in the Plataforma, so no program keys here. */
export const RouterPage: React.FC<{ showUsage?: boolean; view?: RouterView; serviceMode?: boolean }> = ({
  showUsage = true,
  view = 'all',
  serviceMode = false,
}) => {
  const showProviders = view !== 'users'
  const showUsers = view !== 'providers'
  const [status, setStatus] = useState<GatewayStatus | null>(null)
  const [port, setPort] = useState(7870)
  const [lan, setLan] = useState(false)
  const [allowedHosts, setAllowedHosts] = useState('')
  const [backends, setBackends] = useState<GatewayBackend[]>([])
  const [catalog, setCatalog] = useState<GatewayCatalogEntry[]>([])
  const [keyPlaceholder, setKeyPlaceholder] = useState('')
  // An endpoint that isn't in the catalog: every field by hand.
  const [custom, setCustom] = useState(false)
  // The chosen template asks for a key: «Añadir» waits for it.
  const [needsKey, setNeedsKey] = useState(false)
  const [clients, setClients] = useState<GatewayClient[]>([])
  const [recent, setRecent] = useState<GatewayRecentEntry[]>([])
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  const [draft, setDraft] = useState<GatewayBackend>(EMPTY_BACKEND)
  const [draftModels, setDraftModels] = useState('')
  const [editing, setEditing] = useState(false)

  const [newClient, setNewClient] = useState({ id: '', name: '', nda: false, person: '' })
  const [currency, setCurrency] = useState('EUR')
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
      setLan(!['127.0.0.1', 'localhost', '::1'].includes(st.config.host))
      setAllowedHosts((st.config.allowed_hosts || []).join(', '))
      setBackends(bk)
      setClients(cl)
      setRecent([...rc].reverse())
    } catch (e) {
      setError(errText(e))
    }
  }, [])

  useEffect(() => {
    refresh()
    api.getGatewayCatalog().then(setCatalog).catch(() => {})
    api
      .getGatewayUsageSettings()
      .then((s) => setCurrency(s.currency))
      .catch(() => {})
  }, [refresh])

  const applyTemplate = (provider: string) => {
    const tpl = catalog.find((c) => c.provider === provider)
    if (!tpl) return
    const used = new Set(backends.map((b) => b.id))
    let id = tpl.provider.replace(/_/g, '-')
    for (let n = 2; used.has(id); n++) id = `${tpl.provider.replace(/_/g, '-')}-${n}`
    setDraft({
      ...EMPTY_BACKEND,
      id,
      name: tpl.name,
      base_url: tpl.base_url,
      api_format: tpl.api_format,
      privacy: tpl.privacy,
      extra_headers: tpl.extra_headers,
      provider: tpl.provider,
      context_window: tpl.context_window,
      reasoning_content_echo: tpl.requires_reasoning_content_echo,
      // How its key is sent (OpenCode's Anthropic endpoint wants a bearer key, not x-api-key).
      auth: tpl.api_format === 'anthropic' && tpl.auth === 'bearer' ? 'bearer' : null,
    })
    setDraftModels(tpl.models.map((m) => m.id).join(', '))
    setKeyPlaceholder(tpl.requires_api_key ? 'Pega aquí la clave de API' : '(opcional)')
    setNeedsKey(tpl.requires_api_key)
    setCustom(false)
    setEditing(false)
  }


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

  const listenConfig = () => ({
    host: lan ? '0.0.0.0' : '127.0.0.1',
    port,
    allowed_hosts: allowedHosts
      .split(/[,\s]+/)
      .map((h) => h.trim())
      .filter(Boolean),
  })
  // Service mode: only on/off (its port as saved); `api` sends it on 127.0.0.1 with no names, as it must be there.
  const toggleRouter = (enabled: boolean) => run(() => api.setGatewayConfig({ enabled, ...listenConfig() }))
  const savedLan = !!status && !['127.0.0.1', 'localhost', '::1'].includes(status.config.host)
  const listenChanged =
    !!status &&
    (port !== status.config.port || lan !== savedLan || allowedHosts !== (status.config.allowed_hosts || []).join(', '))

  const saveBackend = () =>
    run(async () => {
      const models = draftModels
        .split(/[,\n]/)
        .map((m) => m.trim())
        .filter(Boolean)
      await api.saveGatewayBackend({ ...draft, id: draft.id.trim().toLowerCase(), api_key: draft.api_key.trim(), models })
      resetForm()
    })

  const chosen = editing || custom || Boolean(draft.provider)
  const resetForm = () => {
    setDraft(EMPTY_BACKEND)
    setDraftModels('')
    setEditing(false)
    setCustom(false)
    setNeedsKey(false)
  }

  const editBackend = (b: GatewayBackend) => {
    setDraft({ ...b, api_key: '', tariff: b.tariff ?? EMPTY_TARIFF })
    setKeyPlaceholder(b.api_key ? `Guardada: ${b.api_key} (vacía = conservar la actual)` : 'Pega aquí la clave de API')
    setDraftModels(b.models.join(', '))
    setEditing(true)
  }

  const createClient = () =>
    run(async () => {
      const created = await api.createGatewayClient({ ...newClient, id: newClient.id.trim().toLowerCase() })
      setCreatedKey(created)
      setNewClient({ id: '', name: '', nda: false, person: '' })
    })

  const routerUrl = status?.url || `http://127.0.0.1:${port}/v1`
  const apps = clients.filter((c) => !isUser(c))

  return (
    <>
      {showProviders && (<>
      {/* ── Estado ─────────────────────────────────────────────────── */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">
              <Network size={16} color="var(--cyan)" />
              Router de modelos
            </h3>
            <p className="section-subtitle">
              Un único endpoint para todos tus agentes: habla la API de OpenAI (
              <span className="mono">/v1/chat/completions</span>) y la de Anthropic (
              <span className="mono">/v1/messages</span>, la que usa Claude Code), y traduce entre ellas según el
              backend. Encamina cada petición al motor local o a una API externa. Las peticiones confidenciales (NDA) solo van a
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

          {serviceMode ? (
            <div style={{ display: 'flex', gap: 8, alignItems: 'center', fontSize: 12.5, color: 'var(--text-secondary)' }}>
              <Lock size={13} style={{ flexShrink: 0 }} />
              <span>{SERVICE_ROUTER_NOTE}.</span>
            </div>
          ) : (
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
            <div className="field" style={{ width: 230 }}>
              <label>Dónde escucha</label>
              <select className="input" value={lan ? 'lan' : 'local'} onChange={(e) => setLan(e.target.value === 'lan')}>
                <option value="local">Solo este equipo (127.0.0.1)</option>
                <option value="lan">Red local (otros equipos)</option>
              </select>
            </div>
            {lan && (
              <div className="field" style={{ minWidth: 260, flex: 1 }}>
                <label title="Las IPs de este equipo se aceptan siempre. Añade aquí solo los nombres con que lo llamen (su nombre de equipo, un alias DNS). No es una lista de equipos cliente: quién entra lo deciden el cortafuegos y la clave de cada uno.">
                  Nombres de este equipo (opcional; sus IPs ya valen)
                </label>
                <input
                  className="input mono"
                  placeholder="mi-pc, ia.empresa.lan"
                  value={allowedHosts}
                  onChange={(e) => setAllowedHosts(e.target.value)}
                />
              </div>
            )}
            <button
              className="btn"
              type="button"
              disabled={busy || !listenChanged}
              onClick={() => run(() => api.setGatewayConfig({ enabled: !!status?.config.enabled, ...listenConfig() }))}
            >
              <Save size={14} /> Guardar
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
          )}

          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', fontSize: 12.5 }}>
            {serviceMode ? null : savedLan ? (
              <span className="pill warn" title="Cualquier equipo de la red puede llamarlo, pero cada uno necesita su clave. Las peticiones viajan sin cifrar por la red local: úsalo sólo entre equipos de la compañía.">
                <Network size={12} /> Red local · los otros equipos lo llaman por: {(status?.lan_hosts || []).join(', ') || 'la IP de este equipo'}
              </span>
            ) : (
              <span className="pill">
                <Lock size={12} /> Solo escucha en este equipo (127.0.0.1)
              </span>
            )}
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
              compatibles con OpenAI o con Anthropic: marca <strong>Privado</strong> solo los servidores bajo tu control (este equipo, tu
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
                <th>API</th>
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
                <td>OpenAI</td>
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
                  <td>{FORMAT_LABEL[b.api_format]}</td>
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

        {catalog.some((c) => c.featured) && (
          <div className="field" style={{ marginBottom: 10 }}>
            <label>1. Elige el proveedor</label>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {catalog
                .filter((c) => c.featured)
                .map((c) => (
                  <button
                    key={c.provider}
                    type="button"
                    className={`btn btn-sm ${backends.some((b) => b.provider === c.provider) ? 'btn-primary' : ''}`}
                    disabled={editing}
                    title={`${c.base_url} · API ${FORMAT_LABEL[c.api_format]}${backends.some((b) => b.provider === c.provider) ? ' · ya añadido' : ''}`}
                    onClick={() => {
                      // Already added: open it to change its key instead of adding a copy.
                      const existing = backends.find((b) => b.provider === c.provider)
                      if (existing) editBackend(existing)
                      else applyTemplate(c.provider)
                    }}
                  >
                    {c.name}
                  </button>
                ))}
            </div>
          </div>
        )}

        <div className="field" style={{ marginBottom: 10 }}>
          <label>
            Otro proveedor ({catalog.length} en el catálogo, también servidores de tu red) o{' '}
            <button
              type="button"
              className="link-button"
              disabled={editing}
              onClick={() => {
                setDraft(EMPTY_BACKEND)
                setDraftModels('')
                setKeyPlaceholder('(si la pide)')
                setCustom(true)
              }}
              style={{ background: 'none', border: 'none', color: 'var(--cyan)', cursor: 'pointer', padding: 0, font: 'inherit' }}
            >
              un endpoint que no está en la lista
            </button>
          </label>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <ProviderPicker catalog={catalog} disabled={editing} onPick={applyTemplate} />
          </div>
        </div>

        {chosen && (
        <div
          style={{
            padding: 14,
            borderRadius: 12,
            border: '1px solid var(--border-strong, rgba(255,255,255,0.16))',
            background: 'rgba(34, 211, 238, 0.04)',
            marginBottom: 10,
          }}
        >
          <div style={{ display: 'flex', gap: 10, alignItems: 'baseline', flexWrap: 'wrap', marginBottom: 10 }}>
            <strong>{draft.name || draft.id || 'Endpoint propio'}</strong>
            {draft.base_url && <span className="mono" style={{ fontSize: 12, color: 'var(--text-muted)' }}>{draft.base_url}</span>}
            {draft.base_url && <PrivacyPill privacy={draft.privacy} />}
          </div>
          <div style={{ display: 'flex', gap: 10, alignItems: 'flex-end', flexWrap: 'wrap' }}>
            <div className="field" style={{ flex: 1, minWidth: 280, marginBottom: 0 }}>
              <label>2. Su clave de API {editing ? '(vacía = conservar la actual, si no cambias de servidor)' : ''}</label>
              <input
                className="input mono"
                type="password"
                autoComplete="off"
                placeholder={keyPlaceholder}
                value={draft.api_key}
                onChange={(e) => setDraft((d) => ({ ...d, api_key: e.target.value }))}
              />
            </div>
            <button
              className="btn btn-primary"
              type="button"
              disabled={busy || !draft.id.trim() || !draft.base_url.trim() || (needsKey && !editing && !draft.api_key.trim())}
              title={
                !draft.id.trim() || !draft.base_url.trim()
                  ? 'Falta el id o la URL (en Opciones avanzadas)'
                  : needsKey && !editing && !draft.api_key.trim()
                    ? 'Este proveedor necesita su clave de API'
                    : undefined
              }
              onClick={saveBackend}
            >
              {editing ? <Save size={14} /> : <Plus size={14} />} {editing ? 'Guardar' : '3. Añadir'}
            </button>
            <button className="btn" type="button" onClick={resetForm}>
              Cancelar
            </button>
          </div>

        <details open={custom || undefined} style={{ marginTop: 12 }}>
          <summary style={{ cursor: 'pointer', color: 'var(--text-secondary)', fontSize: 13 }}>
            Opciones avanzadas: id, URL, modelos, formato, privacidad, tarifa…
          </summary>
          <div style={{ marginTop: 10 }}>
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
            <label>URL base de la API</label>
            <input
              className="input mono"
              placeholder="https://openrouter.ai/api/v1"
              value={draft.base_url}
              onChange={(e) => setDraft((d) => ({ ...d, base_url: e.target.value }))}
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
            <label>Ventana de contexto de sus modelos (tokens; vacío = 32k)</label>
            <input
              className="input mono"
              type="number"
              min={1024}
              placeholder="32768"
              value={draft.context_window ?? ''}
              onChange={(e) => setDraft((d) => ({ ...d, context_window: e.target.value ? Number(e.target.value) : null }))}
            />
          </div>
          <div className="field">
            <label>Formato de la API</label>
            <select
              className="input"
              value={draft.api_format}
              onChange={(e) => setDraft((d) => ({ ...d, api_format: e.target.value as GatewayApiFormat }))}
            >
              <option value="openai">OpenAI (chat/completions) — la mayoría de proveedores y servidores locales</option>
              <option value="anthropic">Anthropic (Messages API)</option>
            </select>
          </div>
          <div className="field">
            <label>Privacidad</label>
            <select
              className="input"
              value={draft.privacy}
              onChange={(e) => setDraft((d) => ({ ...d, privacy: e.target.value as GatewayPrivacy }))}
            >
              <option value="publico">Público — API de terceros (nunca recibe peticiones NDA)</option>
              <option value="privado">Privado — servidor propio que no reenvía a la nube (admite NDA)</option>
            </select>
          </div>
        </div>
        <div style={{ marginTop: 10 }}>
          <div className="section-subtitle" style={{ marginBottom: 6 }}>
            Tarifa, para el registro de consumo (su precio de lista; todo a 0 = gratis)
          </div>
          <TariffFields
            tariff={draft.tariff ?? EMPTY_TARIFF}
            currency={currency}
            onChange={(tariff) => setDraft((d) => ({ ...d, tariff }))}
          />
        </div>
        <div style={{ display: 'flex', gap: 10, alignItems: 'center', marginTop: 10, flexWrap: 'wrap' }}>
          <label
            className="toggle-row"
            style={{ gap: 10 }}
            title="Modos de razonamiento (DeepSeek, Kimi…) que exigen reenviar reasoning_content en los turnos con herramientas"
          >
            <span>Reenviar reasoning_content</span>
            <input
              type="checkbox"
              checked={draft.reasoning_content_echo}
              onChange={(e) => setDraft((d) => ({ ...d, reasoning_content_echo: e.target.checked }))}
            />
          </label>
          <label className="toggle-row" style={{ gap: 10 }}>
            <span>Activo</span>
            <input
              type="checkbox"
              checked={draft.enabled}
              onChange={(e) => setDraft((d) => ({ ...d, enabled: e.target.checked }))}
            />
          </label>
        </div>
          </div>
        </details>
        </div>
        )}
      </div>

      <RoutesCard backends={backends} localModel={status?.local_engine.running ? status.local_engine.model : ''} onError={setError} />

      <ContextCard onError={setError} />
      </>)}

      {showUsers && <UsersCard clients={clients} onChanged={refresh} onError={setError} serviceMode={serviceMode} />}

      {/* ── Agentes y aplicaciones (claves sin persona; in service mode they are legacy keys, listed above) ── */}
      {showUsers && !serviceMode && (
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">
              <KeyRound size={16} color="var(--cyan)" />
              Agentes y aplicaciones
            </h3>
            <p className="section-subtitle">
              Claves de programas, no de personas: el agente de la plataforma, scripts o los clientes que crean los
              botones «Configurar en OpenCode / DeepSeek Harness» del Monitor
              (<span className="mono">Authorization: Bearer omk_…</span>). Una clave <strong>NDA</strong> solo llega a
              backends privados, pida lo que pida. Las de las personas están en «Usuarios».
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
                <th>Persona</th>
                <th>Clave</th>
                <th>NDA</th>
                <th>Proyecto (contexto)</th>
                <th style={{ textAlign: 'right' }}>Acción</th>
              </tr>
            </thead>
            <tbody>
              {apps.length === 0 && (
                <tr>
                  <td colSpan={7} style={{ color: 'var(--text-muted)' }}>
                    Ninguna clave de programa todavía.
                  </td>
                </tr>
              )}
              {apps.map((c) => (
                <tr key={c.id}>
                  <td className="mono">{c.id}</td>
                  <td>{c.name || '—'}</td>
                  <td>
                    <PersonCell client={c} busy={busy} onSave={(person) => run(() => api.updateGatewayClient(c.id, { person }))} />
                  </td>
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
                  <td>
                    <ClientContextCell client={c} busy={busy} onSave={(b) => run(() => api.updateGatewayClient(c.id, b))} />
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
          <div className="field" style={{ minWidth: 160 }} title="A quién se atribuye su consumo">
            <label>Persona</label>
            <input
              className="input"
              maxLength={80}
              value={newClient.person}
              onChange={(e) => setNewClient((c) => ({ ...c, person: e.target.value }))}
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

      )}

      {/* ── Actividad ──────────────────────────────────────────────── */}
      {showProviders && (
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">Actividad reciente</h3>
            <p className="section-subtitle">
              Últimas 200 peticiones: solo metadatos, tokens y coste. El contenido de los prompts y las respuestas nunca
              se guarda.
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
                <th>API</th>
                <th>Contexto</th>
                <th>NDA</th>
                <th>Estado</th>
                <th style={{ textAlign: 'right' }}>ms</th>
                <th style={{ textAlign: 'right' }}>Tokens (entrada / salida)</th>
                <th style={{ textAlign: 'right' }}>Coste</th>
              </tr>
            </thead>
            <tbody>
              {recent.length === 0 && (
                <tr>
                  <td colSpan={11} style={{ color: 'var(--text-muted)' }}>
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
                  <td className="mono" style={{ fontSize: 12 }}>{r.api || '—'}</td>
                  <td style={{ fontSize: 12 }}>{r.context || '—'}</td>
                  <td>{r.confidential ? <ShieldCheck size={14} color="#6ee7b7" /> : '—'}</td>
                  <td>
                    <span className={`pill ${r.status < 400 ? 'ok' : 'err'}`} style={{ fontSize: 11.5 }}>
                      {r.status}
                    </span>
                  </td>
                  <td className="mono" style={{ textAlign: 'right', fontSize: 12 }}>{r.ms}</td>
                  <td
                    className="mono"
                    style={{ textAlign: 'right', fontSize: 12 }}
                    title={r.estimated ? 'El backend no informó del uso: estimado' : undefined}
                  >
                    {r.prompt_tokens || r.output_tokens ? `${r.prompt_tokens ?? 0} / ${r.output_tokens ?? 0}${r.estimated ? ' ~' : ''}` : '—'}
                  </td>
                  <td className="mono" style={{ textAlign: 'right', fontSize: 12 }}>
                    {formatCost(r.cost, r.currency || currency)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      )}

      {showUsage && <UsageCard onError={setError} />}
    </>
  )
}
