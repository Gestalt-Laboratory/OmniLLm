import React, { useCallback, useEffect, useState } from 'react'
import { Copy, KeyRound, Plus, RefreshCw, ShieldCheck, Trash2, UserRound } from 'lucide-react'
import { api } from '../api'
import { LEGACY_KEYS_NOTE, SERVICE_ACCOUNTS_NOTE, legacyRouterKeys } from '../serviceMode'
import type { GatewayClient, GatewayClientCreated, GatewayHubProject } from '../types'

function slug(name: string): string {
  const base = name
    .normalize('NFD')
    .replace(/[̀-ͯ]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 40)
  return base || 'usuario'
}

/** A user is a key with a person: one key each (SSO will replace the key one day). */
export function isUser(c: GatewayClient): boolean {
  return Boolean((c.person || '').trim())
}

function ProjectsCell({
  user,
  projects,
  busy,
  onSave,
}: {
  user: GatewayClient
  projects: GatewayHubProject[] | null
  busy: boolean
  onSave: (ck_projects: string[]) => void
}) {
  const current = user.ck_projects || []
  const all = current.includes('*')
  const toggle = (id: string) =>
    onSave(current.includes(id) ? current.filter((p) => p !== id) : [...current.filter((p) => p !== '*'), id])
  if (projects === null) {
    return <span className="mono" style={{ fontSize: 12 }}>{current.join(', ') || '—'}</span>
  }
  return (
    <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
      <label style={{ display: 'inline-flex', gap: 4, alignItems: 'center', fontSize: 12 }} title="Todos los proyectos, también los que se den de alta después">
        <input type="checkbox" checked={all} disabled={busy} onChange={() => onSave(all ? [] : ['*'])} /> Todos
      </label>
      {projects.map((p) => (
        <label
          key={p.project_id}
          style={{ display: 'inline-flex', gap: 4, alignItems: 'center', fontSize: 12, opacity: all ? 0.5 : 1 }}
          title={p.confidential ? 'Proyecto NDA: sólo llega a un usuario NDA y a backends privados' : p.project_id}
        >
          <input
            type="checkbox"
            checked={all || current.includes(p.project_id)}
            disabled={busy || all}
            onChange={() => toggle(p.project_id)}
          />
          {p.name}
          {p.confidential && <ShieldCheck size={12} color="#6ee7b7" />}
        </label>
      ))}
      {projects.length === 0 && <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>No hay proyectos en el hub.</span>}
    </div>
  )
}

function createdOn(ts: number): string {
  return ts > 0 ? new Date(ts * 1000).toLocaleDateString('es-ES') : '—'
}

/**
 * Usuarios. Standalone: one key per person (below). As a service of the Plataforma (`serviceMode`): accounts and
 * their keys are managed there, and the router's own keys are only listed, read-only, as legacy keys.
 */
export function UsersCard({
  clients,
  onChanged,
  onError,
  serviceMode = false,
}: {
  clients: GatewayClient[]
  onChanged: () => void
  onError: (msg: string) => void
  serviceMode?: boolean
}) {
  // Two components, not an early return: the mode may become known after the first render.
  return serviceMode ? (
    <LegacyKeysCard clients={clients} />
  ) : (
    <ManagedUsersCard clients={clients} onChanged={onChanged} onError={onError} />
  )
}

/** Service mode: where accounts live, and the router's legacy keys (all but the Plataforma's own), read-only. */
function LegacyKeysCard({ clients }: { clients: GatewayClient[] }) {
  const keys = legacyRouterKeys(clients)
  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h3 className="card-title">
            <UserRound size={16} color="var(--cyan)" />
            Cuentas
          </h3>
          <p className="section-subtitle">{SERVICE_ACCOUNTS_NOTE}.</p>
        </div>
      </div>

      <div style={{ fontSize: 13, fontWeight: 600 }}>Claves antiguas del router (solo lectura)</div>
      <p className="section-subtitle" style={{ marginBottom: 10 }}>
        {LEGACY_KEYS_NOTE}
      </p>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Id</th>
              <th>Nombre</th>
              <th>Persona</th>
              <th>Clave</th>
              <th>NDA</th>
              <th>Proyectos</th>
              <th>Creada</th>
            </tr>
          </thead>
          <tbody>
            {keys.length === 0 && (
              <tr>
                <td colSpan={7} style={{ color: 'var(--text-muted)' }}>
                  No hay claves antiguas.
                </td>
              </tr>
            )}
            {keys.map((c) => (
              <tr key={c.id}>
                <td className="mono">{c.id}</td>
                <td>{c.name || '—'}</td>
                <td>{c.person || '—'}</td>
                <td className="mono" style={{ fontSize: 12 }}>{c.key_hint}</td>
                <td>{c.nda ? <ShieldCheck size={14} color="#6ee7b7" aria-label="NDA" /> : '—'}</td>
                <td className="mono" style={{ fontSize: 12 }}>{(c.ck_projects || []).join(', ') || '—'}</td>
                <td style={{ fontSize: 12 }}>{createdOn(c.created_at)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

/**
 * Usuarios: una clave por persona, y los proyectos cuyo contexto le publica el administrador (el router lo inyecta
 * cuando su agente los pide). Las claves sin persona (agentes y aplicaciones) se gestionan en «Agentes y
 * aplicaciones», debajo.
 */
function ManagedUsersCard({
  clients,
  onChanged,
  onError,
}: {
  clients: GatewayClient[]
  onChanged: () => void
  onError: (msg: string) => void
}) {
  const [projects, setProjects] = useState<GatewayHubProject[] | null>(null)
  const [projectsError, setProjectsError] = useState('')
  const [name, setName] = useState('')
  const [nda, setNda] = useState(false)
  const [busy, setBusy] = useState(false)
  const [shown, setShown] = useState<GatewayClientCreated | null>(null)

  const loadProjects = useCallback(() => {
    api
      .getGatewayHubProjects()
      .then((p) => {
        setProjects(p)
        setProjectsError('')
      })
      .catch((e) => {
        setProjects(null)
        setProjectsError(e instanceof Error ? e.message : String(e))
      })
  }, [])
  useEffect(loadProjects, [loadProjects])

  const users = clients.filter(isUser).sort((a, b) => (a.person || '').localeCompare(b.person || ''))
  const taken = new Set(users.map((u) => (u.person || '').trim().toLowerCase()))
  const run = async (fn: () => Promise<unknown>) => {
    setBusy(true)
    try {
      await fn()
      onChanged()
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const create = () =>
    run(async () => {
      const person = name.trim()
      const ids = new Set(clients.map((c) => c.id))
      let id = slug(person)
      for (let n = 2; ids.has(id); n++) id = `${slug(person).slice(0, 36)}-${n}`
      const created = await api.createGatewayClient({ id, name: person, nda, person })
      setShown(created)
      setName('')
      setNda(false)
    })

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h3 className="card-title">
            <UserRound size={16} color="var(--cyan)" />
            Usuarios
          </h3>
          <p className="section-subtitle">
            Cada persona tiene <strong>una clave</strong> (<span className="mono">omk_…</span>) para usar este servidor
            desde su agente, y tú decides qué proyectos le publicas: el router le inyecta su contexto cuando trabaja en
            ellos. Un usuario <strong>NDA</strong> sólo llega a backends privados; los proyectos NDA sólo se publican a
            usuarios NDA. Más adelante la clave podrá sustituirse por un inicio de sesión (SSO).
          </p>
        </div>
        <button className="btn" type="button" onClick={loadProjects} disabled={busy} title="Volver a leer los proyectos del hub">
          <RefreshCw size={14} /> Proyectos
        </button>
      </div>

      {shown && (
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
            <strong>Clave de {shown.person || shown.id}</strong> — dásela ahora: no se volverá a mostrar.
          </div>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
            <span className="pill info mono" style={{ fontSize: 12 }}>{shown.key}</span>
            <button className="btn btn-sm" type="button" onClick={() => navigator.clipboard?.writeText(shown.key)}>
              <Copy size={12} /> Copiar
            </button>
            <button className="btn btn-sm" type="button" onClick={() => setShown(null)}>
              Hecho
            </button>
          </div>
        </div>
      )}
      {projectsError && (
        <div className="alert-banner" style={{ marginBottom: 12 }}>
          No se pudieron leer los proyectos del hub ({projectsError}): se muestran los ids publicados.
        </div>
      )}

      <div className="table-wrap" style={{ marginBottom: 14 }}>
        <table>
          <thead>
            <tr>
              <th>Usuario</th>
              <th>NDA</th>
              <th>Proyectos publicados</th>
              <th>Clave</th>
              <th style={{ textAlign: 'right' }}>Acción</th>
            </tr>
          </thead>
          <tbody>
            {users.length === 0 && (
              <tr>
                <td colSpan={5} style={{ color: 'var(--text-muted)' }}>
                  Ningún usuario todavía: crea uno por persona del equipo.
                </td>
              </tr>
            )}
            {users.map((u) => (
              <tr key={u.id}>
                <td>
                  <div>{u.person}</div>
                  <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>{u.id}</div>
                </td>
                <td>
                  <input
                    type="checkbox"
                    checked={u.nda}
                    disabled={busy}
                    title="Sólo backends privados, pida lo que pida"
                    onChange={(e) => run(() => api.updateGatewayClient(u.id, { nda: e.target.checked }))}
                  />
                </td>
                <td>
                  <ProjectsCell
                    user={u}
                    projects={projects}
                    busy={busy}
                    onSave={(ck_projects) => run(() => api.updateGatewayClient(u.id, { ck_projects }))}
                  />
                </td>
                <td className="mono" style={{ fontSize: 12 }}>{u.key_hint}</td>
                <td style={{ textAlign: 'right', whiteSpace: 'nowrap' }}>
                  <button
                    className="btn btn-sm"
                    type="button"
                    disabled={busy}
                    title="Una clave nueva; la actual deja de funcionar"
                    onClick={() => {
                      if (window.confirm(`¿Renovar la clave de ${u.person}? La actual dejará de funcionar.`))
                        run(async () => setShown(await api.rotateGatewayClient(u.id)))
                    }}
                  >
                    <KeyRound size={12} /> Renovar
                  </button>{' '}
                  <button
                    className="btn btn-sm btn-danger"
                    type="button"
                    disabled={busy}
                    onClick={() => {
                      if (window.confirm(`¿Quitar a ${u.person}? Su clave dejará de funcionar.`))
                        run(() => api.deleteGatewayClient(u.id))
                    }}
                  >
                    <Trash2 size={12} /> Quitar
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div style={{ display: 'flex', gap: 10, alignItems: 'flex-end', flexWrap: 'wrap' }}>
        <div className="field" style={{ minWidth: 240 }}>
          <label>Nombre</label>
          <input className="input" maxLength={80} placeholder="Nombre y apellido" value={name} onChange={(e) => setName(e.target.value)} />
        </div>
        <label className="toggle-row" style={{ gap: 10 }}>
          <span>NDA (sólo backends privados)</span>
          <input type="checkbox" checked={nda} onChange={(e) => setNda(e.target.checked)} />
        </label>
        <button
          className="btn btn-primary"
          type="button"
          disabled={busy || !name.trim() || taken.has(name.trim().toLowerCase())}
          title={taken.has(name.trim().toLowerCase()) ? 'Ese usuario ya tiene su clave: renuévala si hace falta' : undefined}
          onClick={create}
        >
          <Plus size={14} /> Crear usuario y su clave
        </button>
      </div>
    </div>
  )
}
