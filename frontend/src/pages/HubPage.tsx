import React, { useEffect, useState } from 'react'
import {
  CloudDownload,
  Cpu,
  Eye,
  Flame,
  Package,
  RotateCcw,
  Search,
  Sparkles,
  XCircle,
} from 'lucide-react'
import { api, formatBytes, formatCompactNumber } from '../api'
import { DownloadTask, HFQuantOption, HFSearchResult, ModelFolder } from '../types'

const STATUS_LABEL: Record<string, string> = {
  queued: 'en cola',
  downloading: 'descargando',
  completed: 'completada',
  failed: 'fallida',
  cancelled: 'cancelada',
}

function formatEta(seconds: number): string {
  if (seconds < 60) return `${seconds} s`
  const m = Math.floor(seconds / 60)
  if (m < 60) return `${m} min ${seconds % 60} s`
  return `${Math.floor(m / 60)} h ${m % 60} min`
}

interface HubPageProps {
  folders: ModelFolder[]
  defaultDownloadDir: string
  onDownloadCompleted: () => Promise<void>
}

const ENGINE_FILTERS = [
  { id: 'all', label: 'Todos los motores' },
  { id: 'basalt', label: 'Basalt (.basalt)' },
  { id: 'llamacpp', label: 'llama.cpp (GGUF)' },
  { id: 'strata', label: 'Strata (GGUF)' },
  { id: 'vllm', label: 'vLLM (Safetensors/FP8)' },
  { id: 'ollama', label: 'Ollama (GGUF)' },
]

const VARIANT_TABS = [
  { id: 'all', label: 'Todos' },
  { id: 'unsloth', label: 'Unsloth' },
  { id: 'openuncensored', label: 'OpenUncensored / Abliterated' },
  { id: 'basalt', label: 'Basalt Packs' },
  { id: 'official', label: 'Oficiales' },
]

export const HubPage: React.FC<HubPageProps> = ({
  folders,
  defaultDownloadDir,
  onDownloadCompleted,
}) => {
  const [query, setQuery] = useState('')
  const [engine, setEngine] = useState('all')
  const [variant, setVariant] = useState('all')
  const [results, setResults] = useState<HFSearchResult[]>([])
  const [searching, setSearching] = useState(false)
  const [searchError, setSearchError] = useState('')

  const [selectedRepo, setSelectedRepo] = useState<HFSearchResult | null>(null)
  const [quants, setQuants] = useState<HFQuantOption[]>([])
  const [loadingQuants, setLoadingQuants] = useState(false)
  const [quantError, setQuantError] = useState('')
  const [targetDir, setTargetDir] = useState(defaultDownloadDir || folders[0]?.path || '')
  const [includeMmproj, setIncludeMmproj] = useState(true)

  const [downloads, setDownloads] = useState<DownloadTask[]>([])

  useEffect(() => {
    if (!targetDir && (defaultDownloadDir || folders[0]?.path)) {
      setTargetDir(defaultDownloadDir || folders[0]?.path || '')
    }
  }, [defaultDownloadDir, folders, targetDir])

  const runSearch = async (qStr = query, eng = engine, varStr = variant) => {
    setSearching(true)
    setSearchError('')
    try {
      const data = await api.searchHF(qStr, eng, varStr, 24)
      setResults(data)
    } catch (e) {
      setSearchError(e instanceof Error ? e.message : 'Error buscando en Hugging Face')
      setResults([])
    } finally {
      setSearching(false)
    }
  }

  useEffect(() => {
    runSearch(query, engine, variant)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [engine, variant])

  const handleEngineChange = (nextEngine: string) => {
    setEngine(nextEngine)
    if (nextEngine !== 'all' && nextEngine !== 'basalt' && variant === 'basalt') {
      setVariant('all')
    }
  }

  const handleVariantChange = (nextVariant: string) => {
    setVariant(nextVariant)
    if (nextVariant === 'basalt' && engine !== 'all' && engine !== 'basalt') {
      setEngine('basalt')
    }
  }

  const resetFilters = () => {
    setQuery('')
    setEngine('all')
    setVariant('all')
    runSearch('', 'all', 'all')
  }

  // Poll active downloads
  useEffect(() => {
    let prevActive = 0
    const poll = async () => {
      try {
        const list = await api.getHFDownloads()
        setDownloads(list)
        const nowActive = list.filter((d) => d.status === 'downloading' || d.status === 'queued').length
        if (prevActive > 0 && nowActive === 0) {
          await onDownloadCompleted()
        }
        prevActive = nowActive
      } catch {
        /* ignore */
      }
    }
    poll()
    const id = setInterval(poll, 1200)
    return () => clearInterval(id)
  }, [onDownloadCompleted])

  const openRepo = async (repo: HFSearchResult) => {
    setSelectedRepo(repo)
    setQuants([])
    setQuantError('')
    setLoadingQuants(true)
    try {
      const opts = await api.getHFRepoFiles(repo.repo_id)
      setQuants(opts)
    } catch (e) {
      setQuantError(e instanceof Error ? e.message : 'Error consultando archivos')
    } finally {
      setLoadingQuants(false)
    }
  }

  const handleDownload = async (opt: HFQuantOption) => {
    if (!selectedRepo) return
    await api.startHFDownload({
      repo_id: selectedRepo.repo_id,
      files: opt.files,
      target_dir: targetDir || defaultDownloadDir,
      quant_label: opt.quantization || opt.label,
      include_mmproj: includeMmproj,
      mmproj_files: opt.mmproj_files,
      total_bytes: opt.total_bytes,
    })
    const list = await api.getHFDownloads()
    setDownloads(list)
  }

  const fitBadge = (fit: HFQuantOption['fit_status']) => {
    if (fit === 'vram_fit') return 'pill ok'
    if (fit === 'hybrid_fit') return 'pill info'
    if (fit === 'tight') return 'pill warn'
    if (fit === 'too_large') return 'pill err'
    return 'pill'
  }

  return (
    <>
      {/* Search & Variant Filters */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">
              <Sparkles size={16} color="var(--cyan)" />
              Hugging Face Hub — Unsloth, OpenUncensored y Cuantizaciones
            </h3>
            <p className="section-subtitle">
              Busca modelos compatibles con cada motor, inspecciona todas las cuantizaciones y descarga directo a cualquier carpeta.
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>Guardar en:</span>
            <select
              className="select"
              style={{ width: 230 }}
              value={targetDir}
              onChange={(e) => setTargetDir(e.target.value)}
            >
              {folders.map((f) => (
                <option key={f.path} value={f.path}>
                  {f.label || f.path} ({f.path})
                </option>
              ))}
            </select>
          </div>
        </div>

        <div style={{ display: 'flex', gap: 10, marginBottom: 12, flexWrap: 'wrap' }}>
          <div style={{ position: 'relative', flex: '1 1 280px' }}>
            <Search size={14} style={{ position: 'absolute', left: 11, top: 11, color: 'var(--text-muted)' }} />
            <input
              className="input"
              style={{ paddingLeft: 32 }}
              placeholder="Buscar modelo en Hugging Face (ej: Qwen3, Gemma 4, DeepSeek, Llama-3.3)..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && runSearch()}
            />
          </div>
          <select
            className="select"
            style={{ width: 210 }}
            value={engine}
            onChange={(e) => handleEngineChange(e.target.value)}
          >
            {ENGINE_FILTERS.map((f) => (
              <option key={f.id} value={f.id}>
                {f.label}
              </option>
            ))}
          </select>
          <button className="btn btn-primary" type="button" onClick={() => runSearch()} disabled={searching}>
            <Search size={14} />
            {searching ? 'Buscando...' : 'Buscar'}
          </button>
        </div>

        <div className="chip-row">
          {VARIANT_TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              className={`chip ${variant === t.id ? 'active' : ''}`}
              style={{ padding: '6px 12px', fontSize: 12.5 }}
              onClick={() => handleVariantChange(t.id)}
            >
              {t.id === 'openuncensored' && <Flame size={12} style={{ marginRight: 4, verticalAlign: '-2px' }} />}
              {t.label}
            </button>
          ))}
        </div>
      </div>

      {/* Results + Quantization Inspector */}
      <div className="two-col">
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Repositorios ({results.length})</h3>
          </div>
          {searchError && (
            <div className="alert-banner" style={{ marginBottom: 10 }}>
              {searchError}
            </div>
          )}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10, maxHeight: 540, overflowY: 'auto', paddingRight: 4 }}>
            {searching ? (
              <div style={{ color: 'var(--cyan)', padding: 20, textAlign: 'center' }}>
                Buscando modelos en Hugging Face...
              </div>
            ) : results.length === 0 ? (
              <div style={{ color: 'var(--text-muted)', padding: '28px 12px', textAlign: 'center', display: 'flex', flexDirection: 'column', gap: 10, alignItems: 'center' }}>
                <span>No se encontraron modelos con esos filtros ({engine} · {variant}).</span>
                <button className="btn btn-sm" type="button" onClick={resetFilters}>
                  Limpiar filtros
                </button>
              </div>
            ) : (
              results.map((r) => {
              const isSel = selectedRepo?.repo_id === r.repo_id
              return (
                <button
                  key={r.repo_id}
                  type="button"
                  onClick={() => openRepo(r)}
                  className={`engine-card ${isSel ? 'selected' : ''}`}
                  style={{ color: isSel ? 'var(--cyan)' : 'var(--text-primary)' }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                    <strong className="mono" style={{ fontSize: 13.5 }}>
                      {r.repo_id}
                    </strong>
                    <div style={{ display: 'flex', gap: 6 }}>
                      {r.curated && <span className="pill ok" style={{ fontSize: 10.5, padding: '2px 7px' }}>Recomendado</span>}
                      <span
                        className={`pill ${r.variant === 'openuncensored' ? 'err' : r.variant === 'unsloth' ? 'violet' : 'info'}`}
                        style={{ fontSize: 10.5, padding: '2px 7px' }}
                      >
                        {r.variant}
                      </span>
                    </div>
                  </div>
                  {r.description && (
                    <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>{r.description}</div>
                  )}
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 11.5, color: 'var(--text-muted)' }}>
                    <div className="chip-row">
                      {r.compatible_engines.map((e) => (
                        <span key={e} className="chip">
                          {e}
                        </span>
                      ))}
                    </div>
                    {r.downloads > 0 && (
                      <span className="mono">
                        ↓ {formatCompactNumber(r.downloads)} · ♥ {formatCompactNumber(r.likes)}
                      </span>
                    )}
                  </div>
                </button>
              )
            })
            )}
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              <Package size={16} color="var(--violet)" />
              {selectedRepo ? selectedRepo.repo_id : 'Selecciona un repositorio'}
            </h3>
            {quants.some((q) => q.mmproj_files.length > 0) && (
              <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, color: 'var(--text-secondary)' }}>
                <input
                  type="checkbox"
                  checked={includeMmproj}
                  onChange={(e) => setIncludeMmproj(e.target.checked)}
                />
                <Eye size={13} /> Incluir mmproj (Visión)
              </label>
            )}
          </div>

          {!selectedRepo && (
            <div style={{ color: 'var(--text-muted)', padding: '30px 10px', textAlign: 'center' }}>
              Haz clic en cualquier modelo de la izquierda para listar sus cuantizaciones (UD-Q4_K_XL, IQ, NVFP4, FP8...), tamaños exactos y compatibilidad con tu RTX 5070 + RAM.
            </div>
          )}

          {loadingQuants && (
            <div style={{ color: 'var(--cyan)', padding: 20 }}>Consultando archivos en Hugging Face...</div>
          )}

          {quantError && <div className="alert-banner">{quantError}</div>}

          <div style={{ display: 'flex', flexDirection: 'column', gap: 10, maxHeight: 500, overflowY: 'auto' }}>
            {quants.map((q) => (
              <div
                key={q.id}
                style={{
                  padding: 12,
                  borderRadius: 11,
                  background: '#090d16',
                  border: '1px solid var(--border-subtle)',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 8,
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                  <div>
                    <div className="mono" style={{ fontWeight: 600, fontSize: 13 }}>
                      {q.quantization}
                    </div>
                    <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>{q.label}</div>
                  </div>
                  <button className="btn btn-sm btn-primary" type="button" onClick={() => handleDownload(q)}>
                    <CloudDownload size={14} />
                    Descargar
                  </button>
                </div>

                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 6 }}>
                  <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                    <span className="pill mono">{formatBytes(q.total_bytes)}</span>
                    <span className="pill violet mono">{q.format.toUpperCase()}</span>
                  </div>
                  <span className={fitBadge(q.fit_status)} style={{ fontSize: 11 }}>
                    <Cpu size={11} /> {q.fit_note}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Download Manager */}
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">
            <CloudDownload size={16} color="var(--emerald)" />
            Gestor de descargas ({downloads.length})
          </h3>
        </div>
        {downloads.length === 0 ? (
          <div style={{ color: 'var(--text-muted)', fontSize: 13 }}>
            No hay descargas iniciadas en esta sesión.
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            {downloads.map((d) => (
              <div
                key={d.id}
                style={{
                  padding: 12,
                  borderRadius: 11,
                  background: '#090d16',
                  border: '1px solid var(--border-subtle)',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 8,
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10 }}>
                  <div>
                    <strong className="mono">{d.repo_id}</strong>{' '}
                    <span className="pill violet mono" style={{ marginLeft: 6 }}>
                      {d.quant_label}
                    </span>
                    <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 3 }}>
                      Destino: {d.target_dir}
                    </div>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                    <span
                      className={`pill ${
                        d.status === 'completed'
                          ? 'ok'
                          : d.status === 'failed' || d.status === 'cancelled'
                            ? 'err'
                            : 'info'
                      }`}
                    >
                      {d.phase || STATUS_LABEL[d.status] || d.status}
                    </span>
                    {(d.status === 'downloading' || d.status === 'queued') && (
                      <button
                        className="btn btn-sm btn-danger"
                        type="button"
                        onClick={() => api.cancelHFDownload(d.id)}
                      >
                        <XCircle size={13} /> Cancelar
                      </button>
                    )}
                    {(d.status === 'failed' || d.status === 'cancelled') && (
                      <button className="btn btn-sm" type="button" onClick={() => api.retryHFDownload(d.id)}>
                        <RotateCcw size={13} /> {d.status === 'failed' ? 'Reintentar' : 'Volver a descargar'}
                      </button>
                    )}
                  </div>
                </div>

                <div className="progress-track">
                  <div className="progress-fill" style={{ width: `${d.percent}%` }} />
                </div>

                <div className="mono" style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, color: 'var(--text-secondary)' }}>
                  <span>
                    {formatBytes(d.downloaded_bytes)} / {formatBytes(d.total_bytes)} ({d.percent.toFixed(1)}%)
                  </span>
                  <span>
                    {d.speed_mbps > 0 ? `${d.speed_mbps.toFixed(2)} MB/s` : ''}
                    {d.eta_seconds ? ` · quedan ${formatEta(d.eta_seconds)}` : ''}
                    {d.error ? ` · ${d.error}` : ''}
                  </span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </>
  )
}
