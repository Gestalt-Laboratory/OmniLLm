import React, { useCallback, useEffect, useState } from 'react'
import { GitMerge, Lock, Plus, Save, Trash2 } from 'lucide-react'
import { api } from '../api'
import { GatewayBackend, GatewayFusionMode, GatewayRoute, GatewayRouteKind, GatewayRouteView } from '../types'

const EMPTY_ROUTE: GatewayRoute = {
  id: '',
  kind: 'fallback',
  description: '',
  models: [],
  synthesizer: '',
  panel_max_tokens: null,
  mode: 'revision',
  every_turn: false,
  enabled: true,
}

const MODE_LABEL: Record<GatewayFusionMode, string> = {
  revision: 'Revisión: el primero resuelve, los demás revisan',
  sintesis: 'Síntesis: todos responden, uno combina',
}

const KIND_LABEL: Record<GatewayRouteKind, string> = {
  fallback: 'Fallback ordenado',
  fusion: 'Fusion (panel + sintetizador)',
}

function errText(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

/** Composite routes the administrator saves: every client sees them in /v1/models as `fusion/<id>` / `fallback/<id>`. */
export function RoutesCard({
  backends,
  localModel,
  onError,
}: {
  backends: GatewayBackend[]
  localModel: string
  onError: (msg: string) => void
}) {
  const [routes, setRoutes] = useState<GatewayRouteView[]>([])
  const [draft, setDraft] = useState<GatewayRoute>(EMPTY_ROUTE)
  const [draftModels, setDraftModels] = useState('')
  const [editing, setEditing] = useState(false)
  const [saving, setSaving] = useState(false)

  const load = useCallback(async () => {
    try {
      setRoutes(await api.getGatewayRoutes())
    } catch (e) {
      onError(errText(e))
    }
  }, [onError])

  useEffect(() => {
    load()
  }, [load])

  const options = [
    ...(localModel ? [`local/${localModel}`] : []),
    ...backends.filter((b) => b.enabled).flatMap((b) => b.models.map((m) => `${b.id}/${m}`)),
  ]
  const models = draftModels
    .split('\n')
    .map((m) => m.trim())
    .filter(Boolean)

  const reset = () => {
    setDraft(EMPTY_ROUTE)
    setDraftModels('')
    setEditing(false)
  }

  const edit = (r: GatewayRouteView) => {
    setDraft({
      id: r.id,
      kind: r.kind,
      description: r.description,
      models: r.models,
      synthesizer: r.synthesizer,
      panel_max_tokens: r.panel_max_tokens,
      mode: r.mode ?? 'sintesis',
      every_turn: r.every_turn ?? false,
      enabled: r.enabled,
    })
    setDraftModels(r.models.join('\n'))
    setEditing(true)
  }

  const save = async () => {
    setSaving(true)
    try {
      const fusion = draft.kind === 'fusion'
      await api.saveGatewayRoute({
        ...draft,
        id: draft.id.trim().toLowerCase(),
        models,
        synthesizer: fusion ? draft.synthesizer : '',
        panel_max_tokens: fusion ? draft.panel_max_tokens : null,
        mode: fusion ? draft.mode : 'sintesis',
        every_turn: fusion && draft.mode === 'sintesis' ? draft.every_turn : false,
      })
      reset()
      await load()
    } catch (e) {
      onError(errText(e))
    } finally {
      setSaving(false)
    }
  }

  const remove = async (id: string) => {
    try {
      await api.deleteGatewayRoute(id)
      if (draft.id === id) reset()
      await load()
    } catch (e) {
      onError(errText(e))
    }
  }

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h3 className="card-title">
            <GitMerge size={16} color="var(--cyan)" />
            Rutas compuestas
          </h3>
          <p className="section-subtitle">
            Cada ruta aparece en <span className="mono">/v1/models</span> como un modelo más (
            <span className="mono">fallback/&lt;id&gt;</span> o <span className="mono">fusion/&lt;id&gt;</span>), así que
            cualquier agente la usa sin cambiar nada. <b>Fallback</b> prueba los modelos en orden hasta que uno responde
            (antes de enviar nada al cliente). <b>Fusion</b> hace que todos respondan y el sintetizador escriba la
            respuesta final. Solo se ofrece a los clientes NDA si todos sus modelos son privados.
          </p>
        </div>
      </div>

      {routes.length > 0 && (
        <div className="table-wrap" style={{ marginBottom: 14 }}>
          <table>
            <thead>
              <tr>
                <th>Modelo</th>
                <th>Tipo</th>
                <th>Modelos</th>
                <th>Privacidad</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {routes.map((r) => (
                <tr key={r.id} style={{ opacity: r.enabled ? 1 : 0.55 }}>
                  <td>
                    <span className="mono">{r.name}</span>
                    {r.description && <div className="section-subtitle">{r.description}</div>}
                  </td>
                  <td>
                    {KIND_LABEL[r.kind]}
                    {r.kind === 'fusion' && (
                      <div className="section-subtitle">
                        {r.mode === 'revision' ? 'revisión' : 'síntesis'}
                        {r.every_turn ? ' · cada turno' : ''}
                      </div>
                    )}
                  </td>
                  <td className="mono" style={{ fontSize: 12 }}>
                    {r.models.map((m, i) => (
                      <div key={`${i}-${m}`}>
                        {r.kind === 'fallback' ? `${i + 1}. ` : ''}
                        {m}
                        {r.kind === 'fusion' && r.mode === 'revision' && i === 0 ? ' · resuelve' : ''}
                        {r.kind === 'fusion' && r.mode === 'revision' && i > 0 ? ' · revisa' : ''}
                        {r.kind === 'fusion' && r.mode !== 'revision' && (r.synthesizer || r.models[0]) === m ? ' · sintetiza' : ''}
                      </div>
                    ))}
                    {r.kind === 'fusion' && r.synthesizer && !r.models.includes(r.synthesizer) && (
                      <div>
                        {r.synthesizer} · {r.mode === 'revision' ? 'corrige' : 'sintetiza'}
                      </div>
                    )}
                    {r.unavailable.map((u) => (
                      <div key={u.model} style={{ color: 'var(--amber, #a66b00)' }} title={u.reason}>
                        {u.model}: no disponible ahora
                      </div>
                    ))}
                  </td>
                  <td>
                    {r.privacy === 'privado' ? (
                      <span className="pill ok" style={{ fontSize: 11.5 }}>
                        <Lock size={11} /> Privado
                      </span>
                    ) : r.privacy === 'publico' ? (
                      <span className="pill warn" style={{ fontSize: 11.5 }}>
                        Público
                      </span>
                    ) : (
                      <span className="pill err" style={{ fontSize: 11.5 }}>
                        Sin modelos
                      </span>
                    )}
                  </td>
                  <td style={{ whiteSpace: 'nowrap' }}>
                    <button className="btn" type="button" onClick={() => edit(r)}>
                      Editar
                    </button>{' '}
                    <button className="btn" type="button" title="Borrar" onClick={() => remove(r.id)}>
                      <Trash2 size={14} />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="two-col">
        <div className="field">
          <label>Tipo</label>
          <select
            className="input"
            value={draft.kind}
            disabled={editing}
            onChange={(e) => setDraft((d) => ({ ...d, kind: e.target.value as GatewayRouteKind }))}
          >
            <option value="fallback">{KIND_LABEL.fallback}</option>
            <option value="fusion">{KIND_LABEL.fusion}</option>
          </select>
        </div>
        <div className="field">
          <label>Id (los clientes piden {draft.kind}/{draft.id.trim().toLowerCase() || '<id>'})</label>
          <input
            className="input mono"
            placeholder={draft.kind === 'fusion' ? 'consejo' : 'robusto'}
            value={draft.id}
            disabled={editing}
            onChange={(e) => setDraft((d) => ({ ...d, id: e.target.value }))}
          />
        </div>
        <div className="field">
          <label>Modelos, uno por línea{draft.kind === 'fallback' ? ' (en el orden en que se prueban)' : ''}</label>
          <textarea
            className="input mono"
            rows={4}
            placeholder={options.slice(0, 3).join('\n') || 'local/mi-modelo\nempresa/llama-70b'}
            value={draftModels}
            onChange={(e) => setDraftModels(e.target.value)}
          />
          {options.length > 0 && (
            <div className="section-subtitle" style={{ marginTop: 4 }}>
              Disponibles:{' '}
              {options.map((o) => (
                <button
                  key={o}
                  type="button"
                  className="pill mono"
                  style={{ fontSize: 11, cursor: 'pointer', marginRight: 4, border: 'none' }}
                  onClick={() => !models.includes(o) && setDraftModels((t) => (t.trim() ? `${t.trim()}\n${o}` : o))}
                >
                  + {o}
                </button>
              ))}
            </div>
          )}
        </div>
        <div className="field">
          <label>Descripción (la ven los clientes en /v1/models)</label>
          <input
            className="input"
            value={draft.description}
            onChange={(e) => setDraft((d) => ({ ...d, description: e.target.value }))}
          />
          {draft.kind === 'fusion' && (
            <>
              <label style={{ marginTop: 8 }}>Modo</label>
              <select
                className="input"
                value={draft.mode ?? 'sintesis'}
                onChange={(e) => setDraft((d) => ({ ...d, mode: e.target.value as GatewayFusionMode }))}
              >
                <option value="revision">{MODE_LABEL.revision}</option>
                <option value="sintesis">{MODE_LABEL.sintesis}</option>
              </select>
              <div className="section-subtitle" style={{ marginTop: 4 }}>
                {draft.mode === 'revision'
                  ? 'Si el revisor aprueba, la respuesta cuesta dos llamadas; si no, el que resolvió corrige. Los pasos con herramientas no se revisan.'
                  : 'Todos los modelos responden por separado y el sintetizador escribe la respuesta final. Por defecto solo en los turnos del usuario.'}
              </div>
              {draft.mode !== 'revision' && (
                <label className="toggle-row" style={{ gap: 10, marginTop: 6 }}>
                  <span>Panel también en los turnos con resultados de herramientas</span>
                  <input
                    type="checkbox"
                    checked={!!draft.every_turn}
                    onChange={(e) => setDraft((d) => ({ ...d, every_turn: e.target.checked }))}
                  />
                </label>
              )}
              <label style={{ marginTop: 8 }}>{draft.mode === 'revision' ? 'Quién corrige' : 'Sintetizador'}</label>
              <select
                className="input mono"
                value={draft.synthesizer}
                onChange={(e) => setDraft((d) => ({ ...d, synthesizer: e.target.value }))}
              >
                <option value="">{draft.mode === 'revision' ? 'El que resolvió' : 'El primero de la lista'}</option>
                {Array.from(new Set([...models, ...options])).map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
              <label style={{ marginTop: 8 }}>
                {draft.mode === 'revision' ? 'Máx. tokens por revisión (opcional, 1024 por defecto)' : 'Máx. tokens por borrador del panel (opcional)'}
              </label>
              <input
                className="input mono"
                type="number"
                min={1}
                value={draft.panel_max_tokens ?? ''}
                onChange={(e) =>
                  setDraft((d) => ({ ...d, panel_max_tokens: e.target.value ? Math.max(1, Number(e.target.value)) : null }))
                }
              />
            </>
          )}
        </div>
      </div>
      <div style={{ display: 'flex', gap: 10, alignItems: 'center', marginTop: 10, flexWrap: 'wrap' }}>
        <button
          className="btn btn-primary"
          type="button"
          disabled={saving || !draft.id.trim() || models.length < 2 || models.length > 8}
          onClick={save}
        >
          {editing ? <Save size={14} /> : <Plus size={14} />} {editing ? 'Guardar ruta' : 'Añadir ruta'}
        </button>
        {editing && (
          <button className="btn" type="button" onClick={reset}>
            Cancelar
          </button>
        )}
        <label className="toggle-row" style={{ gap: 10 }}>
          <span>Activa</span>
          <input type="checkbox" checked={draft.enabled} onChange={(e) => setDraft((d) => ({ ...d, enabled: e.target.checked }))} />
        </label>
        <span className="section-subtitle">Entre 2 y 8 modelos.</span>
      </div>
    </div>
  )
}
