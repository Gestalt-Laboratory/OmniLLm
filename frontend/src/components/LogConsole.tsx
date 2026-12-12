import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Copy, Search, Terminal, Trash2 } from 'lucide-react'

interface LogConsoleProps {
  lines: string[]
  onClear: () => void
}

export const LogConsole: React.FC<LogConsoleProps> = ({ lines, onClear }) => {
  const [filter, setFilter] = useState('')
  const [autoScroll, setAutoScroll] = useState(true)
  const boxRef = useRef<HTMLDivElement>(null)

  const filtered = useMemo(() => {
    const q = filter.trim().toLowerCase()
    if (!q) return lines
    return lines.filter((l) => l.toLowerCase().includes(q))
  }, [lines, filter])

  useEffect(() => {
    if (autoScroll && boxRef.current) {
      boxRef.current.scrollTop = boxRef.current.scrollHeight
    }
  }, [filtered, autoScroll])

  const classify = (line: string) => {
    const low = line.toLowerCase()
    if (low.includes('error') || low.includes('bloqueó') || low.includes('traceback') || low.includes('failed')) {
      return 'log-line err'
    }
    if (low.includes('warn') || low.includes('aviso')) return 'log-line warn'
    if (low.includes('ready') || low.includes('weights  loaded') || low.includes('listening')) {
      return 'log-line ok'
    }
    return 'log-line'
  }

  return (
    <div className="card">
      <div className="card-header">
        <h3 className="card-title">
          <Terminal size={16} color="var(--cyan)" />
          Consola en vivo del motor
          <span className="pill mono">{lines.length} líneas</span>
        </h3>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <div style={{ position: 'relative', width: 200 }}>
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
            className={`btn btn-sm ${autoScroll ? 'chip active' : ''}`}
            onClick={() => setAutoScroll((v) => !v)}
          >
            Auto-scroll
          </button>
          <button
            className="btn btn-sm"
            onClick={() => navigator.clipboard?.writeText(filtered.join('\n'))}
            title="Copiar logs"
          >
            <Copy size={13} />
          </button>
          <button className="btn btn-sm" onClick={onClear} title="Limpiar consola">
            <Trash2 size={13} />
          </button>
        </div>
      </div>

      <div className="console-box" ref={boxRef}>
        {filtered.length === 0 ? (
          <div style={{ color: 'var(--text-muted)' }}>
            Sin registros todavía. Lanza un servidor desde la pestaña Lanzador para ver su salida aquí.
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
