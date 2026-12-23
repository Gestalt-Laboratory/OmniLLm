import { useCallback, useEffect, useMemo, useState } from 'react'
import { ArrowDown, ArrowUp, Clock, Coins, Download, Hash, Layers, Receipt, RefreshCw, Save } from 'lucide-react'
import { api, formatCompactNumber } from '../api'
import type { GatewayTariff, GatewayUsageGroup, GatewayUsageRow, GatewayUsageSettings, GatewayUsageSummary } from '../types'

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

type SortKey = 'requests' | 'prompt_tokens' | 'cache_read_tokens' | 'output_tokens' | 'seconds' | 'cost'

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

function isoDate(d: Date): string {
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
}

function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds || 0))
  if (s < 60) return `${s} s`
  const m = Math.floor(s / 60)
  if (m < 60) return `${m} min ${s % 60} s`
  const h = Math.floor(m / 60)
  return `${h} h ${m % 60} min`
}

function num(value: string): number {
  const n = Number(value.replace(',', '.'))
  return Number.isFinite(n) && n >= 0 ? n : 0
}

function getDatePresets() {
  const now = new Date()
  const today = isoDate(now)
  const d7 = new Date(now)
  d7.setDate(now.getDate() - 6)
  const d30 = new Date(now)
  d30.setDate(now.getDate() - 29)
  const monthStart = isoDate(new Date(now.getFullYear(), now.getMonth(), 1))
  return [
    { id: 'today', label: 'Hoy', since: today, until: today },
    { id: '7d', label: '7 días', since: isoDate(d7), until: today },
    { id: '30d', label: '30 días', since: isoDate(d30), until: today },
    { id: 'month', label: 'Este mes', since: monthStart, until: today },
    { id: 'all', label: 'Todo', since: '', until: '' },
  ]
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
  const [sortKey, setSortKey] = useState<SortKey>('cost')
  const [sortDir, setSortDir] = useState<'desc' | 'asc'>('desc')
  const [summary, setSummary] = useState<GatewayUsageSummary | null>(null)
  const [settings, setSettings] = useState<GatewayUsageSettings | null>(null)
  const [savedSettings, setSavedSettings] = useState('')
  const [busy, setBusy] = useState(false)

  const presets = useMemo(() => getDatePresets(), [])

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

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortDir((d) => (d === 'desc' ? 'asc' : 'desc'))
    } else {
      setSortKey(key)
      setSortDir('desc')
    }
  }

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
  const totalTokens = totals ? totals.prompt_tokens + totals.output_tokens : 0
  const cachePct =
    totals && totals.prompt_tokens + totals.cache_read_tokens > 0
      ? (totals.cache_read_tokens / (totals.prompt_tokens + totals.cache_read_tokens)) * 100
      : 0
  const errorPct = totals && totals.requests > 0 ? (totals.errors / totals.requests) * 100 : 0
  const useCostForBar = Boolean(totals && totals.cost > 0)

  const sortedRows = useMemo(() => {
    const rows = [...(summary?.rows ?? [])]
    rows.sort((a, b) => {
      const diff = (a[sortKey] || 0) - (b[sortKey] || 0)
      if (diff !== 0) return sortDir === 'desc' ? -diff : diff
      return (b.requests || 0) - (a.requests || 0)
    })
    return rows
  }, [summary?.rows, sortKey, sortDir])

  const rowShare = (r: GatewayUsageRow) => {
    if (!totals) return 0
    if (useCostForBar) return totals.cost > 0 ? (r.cost / totals.cost) * 100 : 0
    const rowTok = r.prompt_tokens + r.output_tokens
    return totalTokens > 0 ? (rowTok / totalTokens) * 100 : 0
  }

  const renderSortHeader = (key: SortKey, label: string) => {
    const active = sortKey === key
    return (
      <th style={{ textAlign: 'right' }}>
        <button
          type="button"
          className={`th-sort ${active ? 'active' : ''}`}
          onClick={() => toggleSort(key)}
        >
          <span>{label}</span>
          {active ? (sortDir === 'desc' ? <ArrowDown size={12} /> : <ArrowUp size={12} />) : null}
        </button>
      </th>
    )
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {totals && (
        <div className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-label">
              <span>Peticiones</span>
              <Hash size={15} color="var(--cyan)" />
            </div>
            <div className="kpi-value mono" style={{ color: 'var(--cyan)' }}>
              {NUMBER.format(totals.requests)}
            </div>
            <div className="kpi-sub mono">
              {totals.errors
                ? `${NUMBER.format(totals.errors)} con error (${errorPct.toFixed(1)}%)`
                : 'Sin errores en el periodo'}
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-label">
              <span>Tokens totales</span>
              <Layers size={15} color="var(--violet)" />
            </div>
            <div className="kpi-value mono" style={{ color: 'var(--violet)' }}>
              {formatCompactNumber(totalTokens)}
            </div>
            <div className="kpi-sub mono">
              Entrada: {formatCompactNumber(totals.prompt_tokens)} · Salida: {formatCompactNumber(totals.output_tokens)}
              {totals.cache_read_tokens > 0 ? ` · Caché ${cachePct.toFixed(0)}%` : ''}
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-label">
              <span>Tiempo de inferencia</span>
              <Clock size={15} color="var(--emerald)" />
            </div>
            <div className="kpi-value mono" style={{ color: 'var(--emerald)' }}>
              {formatDuration(totals.seconds)}
            </div>
            <div className="kpi-sub mono">
              {totals.requests > 0
                ? `Media: ${(totals.seconds / totals.requests).toFixed(2)} s / petición`
                : 'Sin peticiones'}
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-label">
              <span>Coste estimado</span>
              <Coins size={15} color="var(--amber)" />
            </div>
            <div className="kpi-value mono" style={{ color: 'var(--amber)' }}>
              {formatCost(totals.cost, currency)}
            </div>
            <div className="kpi-sub mono">
              Moneda {currency}
              {totals.estimated > 0 ? ` · ${NUMBER.format(totals.estimated)} estim.` : ''}
            </div>
          </div>
        </div>
      )}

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
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <a className="btn" href={api.gatewayUsageCsvUrl({ since, until })} download="omnillm-uso.csv">
              <Download size={14} /> CSV
            </a>
            <button className="btn" type="button" onClick={load} disabled={busy}>
              <RefreshCw size={14} /> Actualizar
            </button>
          </div>
        </div>

        <div className="usage-toolbar">
          <div className="field">
            <label>Agrupar por</label>
            <div className="chip-row">
              {(Object.keys(GROUP_LABEL) as GatewayUsageGroup[]).map((g) => (
                <button
                  key={g}
                  type="button"
                  className={`chip ${groupBy.includes(g) ? 'active' : ''}`}
                  aria-pressed={groupBy.includes(g)}
                  onClick={() => toggleGroup(g)}
                >
                  {GROUP_LABEL[g]}
                </button>
              ))}
            </div>
          </div>

          <div className="usage-dates">
            <div className="field">
              <label>Periodo</label>
              <div className="chip-row usage-presets">
                {presets.map((p) => {
                  const active = since === p.since && until === p.until
                  return (
                    <button
                      key={p.id}
                      type="button"
                      className={`chip ${active ? 'active' : ''}`}
                      onClick={() => {
                        setSince(p.since)
                        setUntil(p.until)
                      }}
                    >
                      {p.label}
                    </button>
                  )
                })}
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
          </div>
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                {(summary?.group_by || groupBy).map((g) => (
                  <th key={g}>{GROUP_LABEL[g]}</th>
                ))}
                {renderSortHeader('requests', 'Peticiones')}
                {renderSortHeader('prompt_tokens', 'Entrada')}
                {renderSortHeader('cache_read_tokens', 'Caché')}
                {renderSortHeader('output_tokens', 'Salida')}
                {renderSortHeader('seconds', 'Tiempo (s)')}
                {renderSortHeader('cost', 'Coste')}
                <th style={{ minWidth: 130, textAlign: 'right' }}>
                  {useCostForBar ? 'Peso (coste)' : 'Peso (tokens)'}
                </th>
              </tr>
            </thead>
            <tbody>
              {summary && sortedRows.length === 0 && (
                <tr>
                  <td colSpan={summary.group_by.length + 7} style={{ color: 'var(--text-muted)' }}>
                    Sin peticiones en ese periodo.
                  </td>
                </tr>
              )}
              {sortedRows.map((r, i) => {
                const pct = rowShare(r)
                return (
                  <tr key={i}>
                    {(summary?.group_by || groupBy).map((g) => (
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
                      {r.currencies.length > 1
                        ? `${formatCost(r.cost, currency)} (varias monedas)`
                        : formatCost(r.cost, r.currencies[0] || currency)}
                    </td>
                    <td className="usage-bar-cell">
                      <div className="usage-bar-track">
                        <div className="usage-bar-fill" style={{ width: `${Math.min(100, pct)}%` }} />
                      </div>
                      <span className="mono">{pct.toFixed(1)}%</span>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>

      {settings && (
        <details className="usage-tariff-details card">
          <summary>
            <span style={{ fontWeight: 600 }}>Tarifa del motor local</span>
            <span className="pill mono" style={{ fontSize: 11.5 }}>
              {settings.currency || 'EUR'} · {settings.local.input_mtok}/{settings.local.output_mtok} /M tok · {settings.local.hour} /h
            </span>
          </summary>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12, marginTop: 12 }}>
            <div className="section-subtitle">
              Un coste interno (la hora de su GPU o un precio por token) para comparar el uso local con el de las APIs de
              pago. Cada backend externo lleva su tarifa en su ficha. Cambiarlas no recalcula las peticiones pasadas.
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
            </div>
          <div className="section-subtitle">
            Gasto máximo al día: al llegar a él, el router rechaza las peticiones siguientes hasta la medianoche. Cuenta
            las que ya han acabado, así que puede pasarse por las que estén en marcha. Vacío: sin límite.
          </div>
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'flex-end' }}>
            {(
              [
                ['daily_cost_per_account', 'Por cuenta'],
                ['daily_cost_total', 'Todo el router'],
              ] as const
            ).map(([key, label]) => (
              <div className="field" style={{ width: 160 }} key={key}>
                <label htmlFor={`usage-${key}`}>
                  {label} ({settings.currency || 'EUR'})
                </label>
                <input
                  id={`usage-${key}`}
                  className="input mono"
                  type="number"
                  min={0}
                  step="any"
                  placeholder="sin límite"
                  value={settings[key] || ''}
                  onChange={(e) => setSettings({ ...settings, [key]: num(e.target.value) })}
                />
              </div>
            ))}
            <button
              className="btn btn-primary"
              type="button"
              disabled={busy || JSON.stringify(settings) === savedSettings || !settings.currency.trim()}
              onClick={saveSettings}
            >
              <Save size={14} /> Guardar tarifa y límites
            </button>
          </div>
          </div>
        </details>
      )}
    </div>
  )
}
