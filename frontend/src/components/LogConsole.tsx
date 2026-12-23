import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Check, Copy, Maximize2, Minimize2, Search, Terminal, Trash2 } from 'lucide-react'

interface LogConsoleProps {
  lines: string[]
  onClear: () => void
}

type LogLevel = 'all' | 'err' | 'warn'

function lineLevel(line: string): 'err' | 'warn' | 'ok' | 'info' {
  const low = line.toLowerCase()
  if (low.includes('error') || low.includes('bloqueó') || low.includes('traceback') || low.includes('failed')) {
    return 'err'
  }
  if (low.includes('warn') || low.includes('aviso')) return 'warn'
  if (low.includes('ready') || low.includes('weights  loaded') || low.includes('listening')) return 'ok'
  return 'info'
}

export const LogConsole: React.FC<LogConsoleProps> = ({ lines, onClear }) => {
  const [filter, setFilter] = useState('')
  const [level, setLevel] = useState<LogLevel>('all')
  const [autoScroll, setAutoScroll] = useState(true)
  const [expanded, setExpanded] = useState(false)
  const [copied, setCopied] = useState(false)
  const boxRef = useRef<HTMLDivElement>(null)

  const counts = useMemo(() => {
    let err = 0
    let warn = 0
    for (const l of lines) {
      const lv = lineLevel(l)
      if (lv === 'err') err++
      else if (lv === 'warn') warn++
    }
    return { err, warn }
  }, [lines])

  const filtered = useMemo(() => {
    const q = filter.trim().toLowerCase()
    return lines.filter((l) => {
      if (level !== 'all' && lineLevel(l) !== level) return false
      if (q && !l.toLowerCase().includes(q)) return false
      return true
    })
  }, [lines, filter, level])

  useEffect(() => {
    if (autoScroll && boxRef.current) {
      boxRef.current.scrollTop = boxRef.current.scrollHeight
    }
  }, [filtered, autoScroll])

  const handleCopy = () => {
    const text = filtered.join('\n')
    const p = navigator.clipboard?.writeText(text)
    if (p) {
      p.then(() => {
        setCopied(true)
        window.setTimeout(() => setCopied(false), 1800)
      }).catch(() => {})
    }
  }

  const classify = (line: string) => {
    const lv = lineLevel(line)
    if (lv === 'err') return 'log-line err'
    if (lv === 'warn') return 'log-line warn'
    if (lv === 'ok') return 'log-line ok'
    return 'log-line'
  }

  return (
    <div className="card">
      <div className="card-header" style={{ flexWrap: 'wrap', gap: 10 }}>
        <h3 className="card-title">
          <Terminal size={16} color="var(--cyan)" />
          Consola en vivo del motor
          <span className="pill mono">{lines.length} líneas</span>
        </h3>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <div className="chip-row">
            <button type="button" className={`chip ${level === 'all' ? 'active' : ''}`} onClick={() => setLevel('all')}>
              Todos ({lines.length})
            </button>
            <button
              type="button"
              className={`chip ${level === 'err' ? 'active' : ''}`}
              style={counts.err > 0 ? { color: '#fda4af' } : undefined}
              onClick={() => setLevel('err')}
            >
              Errores ({counts.err})
            </button>
            <button
              type="button"
              className={`chip ${level === 'warn' ? 'active' : ''}`}
              style={counts.warn > 0 ? { color: '#fcd34d' } : undefined}
              onClick={() => setLevel('warn')}
            >
              Avisos ({counts.warn})
            </button>
          </div>
          <div style={{ position: 'relative', width: 190 }}>
            <Search
              size={13}
              style={{ position: 'absolute', left: 9, top: 10, color: 'var(--text-muted)' }}
            />
            <input
              className="input"
              style={{ paddingLeft: 28, paddingTop: 6, paddingBottom: 6, fontSize: 12 }}
              placeholder="Filtrar logs..."
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            />
          </div>
          <button
            type="button"
            className={`btn btn-sm ${autoScroll ? 'chip active' : ''}`}
            onClick={() => setAutoScroll((v) => !v)}
          >
            Auto-scroll
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setExpanded((v) => !v)}
            title={expanded ? 'Compactar consola' : 'Expandir consola'}
          >
            {expanded ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
          </button>
          <button
            type="button"
            className={`btn btn-sm ${copied ? 'copied' : ''}`}
            onClick={handleCopy}
            title="Copiar logs"
          >
            {copied ? <Check size={13} /> : <Copy size={13} />}
          </button>
          <button type="button" className="btn btn-sm" onClick={onClear} title="Limpiar consola">
            <Trash2 size={13} />
          </button>
        </div>
      </div>

      <div className={`console-box ${expanded ? 'expanded' : ''}`} ref={boxRef}>
        {filtered.length === 0 ? (
          <div style={{ color: 'var(--text-muted)' }}>
            {lines.length === 0
              ? 'Sin registros todavía. Lanza un servidor desde «Lanzar modelo» para ver su salida aquí.'
              : 'Ninguna línea coincide con el filtro actual.'}
          </div>
        ) : (
          filtered.map((line, i) => (
            <div key={i} className={classify(line)}>
              {line}
            </div>
          ))
        )}
      </div>
    </div>
  )
}
