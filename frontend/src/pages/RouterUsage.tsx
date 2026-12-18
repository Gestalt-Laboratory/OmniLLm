import React, { useCallback, useEffect, useState } from 'react'
import { Download, Receipt, RefreshCw, Save } from 'lucide-react'
import { api } from '../api'
import type { GatewayTariff, GatewayUsageGroup, GatewayUsageSettings, GatewayUsageSummary } from '../types'

export const EMPTY_TARIFF: GatewayTariff = { input_mtok: 0, cached_mtok: null, output_mtok: 0, hour: 0 }

const GROUP_LABEL: Record<GatewayUsageGroup, string> = {
  person: 'Persona',
  project: 'Proyecto',
  client: 'Clave',
  model: 'Modelo',
  backend: 'Backend',
  day: 'Día',
  month: 'Mes',
}

const NUMBER = new Intl.NumberFormat('es-ES')

export function formatCost(value: number | undefined, currency: string): string {
  if (!value) return '—'
  const digits = value < 0.01 ? 4 : 2
  try {
    return new Intl.NumberFormat('es-ES', {
      style: 'currency',
      currency,
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    }).format(value)
  } catch {
    return `${value.toFixed(digits)} ${currency}`
  }
}

function num(value: string): number {
  const n = Number(value.replace(',', '.'))
  return Number.isFinite(n) && n >= 0 ? n : 0
}

/** The four prices of a tariff, as inputs. */
export function TariffFields({
  tariff,
  currency,
  onChange,
}: {
  tariff: GatewayTariff
  currency: string
  onChange: (t: GatewayTariff) => void
}) {
  const field = (key: keyof GatewayTariff, label: string, title: string, nullable = false) => (
    <div className="field" style={{ minWidth: 140 }} title={title}>
      <label>{label}</label>
      <input
        className="input mono"
        inputMode="decimal"
        placeholder={nullable ? 'igual que entrada' : '0'}
        value={tariff[key] ?? ''}
        onChange={(e) =>
          onChange({ ...tariff, [key]: nullable && e.target.value.trim() === '' ? null : num(e.target.value) })
        }
      />
    </div>
  )
  return (
    <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
      {field('input_mtok', `Entrada (${currency}/M tokens)`, 'Por millón de tokens de entrada no leídos de la caché')}
      {field('cached_mtok', `Caché (${currency}/M tokens)`, 'Por millón de tokens de entrada leídos de la caché', true)}
      {field('output_mtok', `Salida (${currency}/M tokens)`, 'Por millón de tokens de salida')}
      {field('hour', `Hora de uso (${currency})`, 'Por hora que el backend pasa respondiendo (p. ej. el coste de una GPU)')}
    </div>
  )
}

/** Usage per person, project, model…: tokens and cost from the router's ledger, never the text. */
export function UsageCard({ onError }: { onError: (msg: string) => void }) {
  const [groupBy, setGroupBy] = useState<GatewayUsageGroup[]>(['person', 'project'])
  const [since, setSince] = useState('')
  const [until, setUntil] = useState('')
  const [summary, setSummary] = useState<GatewayUsageSummary | null>(null)
  const [settings, setSettings] = useState<GatewayUsageSettings | null>(null)
  const [savedSettings, setSavedSettings] = useState('')
  const [busy, setBusy] = useState(false)

  const load = useCallback(async () => {
    try {
      const [s, cfg] = await Promise.all([
        api.getGatewayUsage(groupBy, { since, until }),
        settings ? Promise.resolve(settings) : api.getGatewayUsageSettings(),
      ])
      setSummary(s)
      if (!settings) {
        setSettings(cfg)
        setSavedSettings(JSON.stringify(cfg))
      }
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e))
    }
    // settings is loaded once; reloading the table must not drop unsaved edits
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [groupBy, since, until, onError])

  useEffect(() => {
    load()
  }, [load])

  const toggleGroup = (g: GatewayUsageGroup) =>
    setGroupBy((cur) => (cur.includes(g) ? (cur.length > 1 ? cur.filter((x) => x !== g) : cur) : [...cur, g]))

  const saveSettings = async () => {
    if (!settings) return
    setBusy(true)
    try {
      const saved = await api.setGatewayUsageSettings({ ...settings, currency: settings.currency.trim().toUpperCase() })
      setSettings(saved)
      setSavedSettings(JSON.stringify(saved))
      await load()
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const currency = summary?.currency || settings?.currency || 'EUR'
  const totals = summary?.totals

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h3 className="card-title">
            <Receipt size={16} color="var(--cyan)" />
            Consumo
          </h3>
          <p className="section-subtitle">
            Cada petición deja una fila con la clave, su persona, el proyecto, el modelo, el backend, los tokens y su
            coste según la tarifa del backend en ese momento. Nunca el texto. El proyecto es el de la clave o, si no
            tiene, el que el agente indique en la cabecera <span className="mono">X-OmniLLm-Project</span>.
          </p>
        </div>
        <button className="btn" type="button" onClick={load} disabled={busy}>
          <RefreshCw size={14} /> Actualizar
        </button>
      </div>

      <div style={{ display: 'flex', gap: 10, alignItems: 'flex-end', flexWrap: 'wrap', marginBottom: 12 }}>
        <div className="field">
          <label>Agrupar por</label>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            {(Object.keys(GROUP_LABEL) as GatewayUsageGroup[]).map((g) => (
              <button
                key={g}
                type="button"
                className={`btn btn-sm ${groupBy.includes(g) ? 'btn-primary' : ''}`}
                aria-pressed={groupBy.includes(g)}
                onClick={() => toggleGroup(g)}
              >
                {GROUP_LABEL[g]}
              </button>
            ))}
          </div>
        </div>
        <div className="field">
          <label>Desde</label>
          <input className="input" type="date" value={since} onChange={(e) => setSince(e.target.value)} />
        </div>
        <div className="field">
          <label>Hasta</label>
          <input className="input" type="date" value={until} onChange={(e) => setUntil(e.target.value)} />
        </div>
        <a className="btn" href={api.gatewayUsageCsvUrl({ since, until })} download="omnillm-uso.csv">
          <Download size={14} /> CSV (una fila por petición)
        </a>
      </div>

      {totals && (
        <div style={{ display: 'flex', gap: 18, flexWrap: 'wrap', marginBottom: 12 }}>
          <span>
            <strong>{NUMBER.format(totals.requests)}</strong> peticiones
            {totals.errors ? ` (${NUMBER.format(totals.errors)} con error)` : ''}
          </span>
          <span>
            <strong>{NUMBER.format(totals.prompt_tokens)}</strong> tokens de entrada ·{' '}
            <strong>{NUMBER.format(totals.output_tokens)}</strong> de salida
          </span>
          <span>
            Coste: <strong>{formatCost(totals.cost, currency)}</strong>
          </span>
        </div>
      )}

      <div className="table-wrap" style={{ marginBottom: 14 }}>
        <table>
          <thead>
            <tr>
              {(summary?.group_by || groupBy).map((g) => (
                <th key={g}>{GROUP_LABEL[g]}</th>
              ))}
              <th style={{ textAlign: 'right' }}>Peticiones</th>
              <th style={{ textAlign: 'right' }}>Entrada</th>
              <th style={{ textAlign: 'right' }}>Caché</th>
              <th style={{ textAlign: 'right' }}>Salida</th>
              <th style={{ textAlign: 'right' }}>Tiempo (s)</th>
              <th style={{ textAlign: 'right' }}>Coste</th>
            </tr>
          </thead>
          <tbody>
            {summary && summary.rows.length === 0 && (
              <tr>
                <td colSpan={summary.group_by.length + 6} style={{ color: 'var(--text-muted)' }}>
                  Sin peticiones en ese periodo.
                </td>
              </tr>
            )}
            {summary?.rows.map((r, i) => (
              <tr key={i}>
                {summary.group_by.map((g) => (
                  <td key={g} className={g === 'model' || g === 'client' ? 'mono' : ''}>
                    {r[g] || <span style={{ color: 'var(--text-muted)' }}>sin {GROUP_LABEL[g].toLowerCase()}</span>}
                  </td>
                ))}
                <td className="mono" style={{ textAlign: 'right' }}>
                  {NUMBER.format(r.requests)}
                  {r.errors ? <span style={{ color: 'var(--text-muted)' }}> ({r.errors} err.)</span> : null}
                </td>
                <td
                  className="mono"
                  style={{ textAlign: 'right' }}
                  title={r.estimated ? `${r.estimated} peticiones sin uso informado: estimado` : undefined}
                >
                  {NUMBER.format(r.prompt_tokens)}
                  {r.estimated ? ' ~' : ''}
                </td>
                <td className="mono" style={{ textAlign: 'right' }}>{NUMBER.format(r.cache_read_tokens)}</td>
                <td className="mono" style={{ textAlign: 'right' }}>{NUMBER.format(r.output_tokens)}</td>
                <td className="mono" style={{ textAlign: 'right' }}>{NUMBER.format(r.seconds)}</td>
                <td className="mono" style={{ textAlign: 'right' }}>
                  {r.currencies.length > 1 ? `${formatCost(r.cost, currency)} (varias monedas)` : formatCost(r.cost, r.currencies[0] || currency)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {settings && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div className="section-subtitle">
            Tarifa del motor local de OmniLLm: un coste interno (la hora de su GPU o un precio por token) para comparar
            su uso con el de las APIs de pago. Cada backend externo lleva su tarifa en su ficha. Cambiarlas no recalcula
            las peticiones pasadas.
          </div>
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'flex-end' }}>
            <div className="field" style={{ width: 100 }}>
              <label>Moneda</label>
              <input
                className="input mono"
                maxLength={8}
                value={settings.currency}
                onChange={(e) => setSettings({ ...settings, currency: e.target.value })}
              />
            </div>
            <TariffFields
              tariff={settings.local}
              currency={settings.currency || 'EUR'}
              onChange={(local) => setSettings({ ...settings, local })}
            />
            <button
              className="btn btn-primary"
              type="button"
              disabled={busy || JSON.stringify(settings) === savedSettings || !settings.currency.trim()}
              onClick={saveSettings}
            >
              <Save size={14} /> Guardar tarifa local
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
