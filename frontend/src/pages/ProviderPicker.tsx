import React, { useEffect, useMemo, useRef, useState } from 'react'
import { ChevronDown, Search } from 'lucide-react'
import type { GatewayCatalogEntry } from '../types'

const FORMAT: Record<string, string> = { openai: 'OpenAI', anthropic: 'Anthropic' }

/** Whether `entry` matches every word of `query` (name, id or one of its models). */
export function matchesProvider(entry: GatewayCatalogEntry, query: string): boolean {
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean)
  if (!words.length) return true
  const haystack = [entry.provider, entry.name, ...entry.models.map((m) => m.id)].join(' ').toLowerCase()
  return words.every((w) => haystack.includes(w))
}

/** 0: name or id starts with the query; 1: contains it; 2: only one of its models does. */
export function providerScore(entry: GatewayCatalogEntry, query: string): number {
  const q = query.trim().toLowerCase()
  if (!q) return 0
  const names = [entry.name.toLowerCase(), entry.provider.toLowerCase()]
  if (names.some((n) => n.startsWith(q))) return 0
  if (names.some((n) => n.includes(q))) return 1
  return 2
}

/**
 * A dropdown with its own search box: type to filter the catalog (by provider or model), pick with the mouse or
 * the arrow keys and Enter. Local servers first, then the cloud APIs.
 */
export function ProviderPicker({
  catalog,
  disabled,
  onPick,
}: {
  catalog: GatewayCatalogEntry[]
  disabled?: boolean
  onPick: (provider: string) => void
}) {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const [active, setActive] = useState(0)
  const box = useRef<HTMLDivElement>(null)
  const search = useRef<HTMLInputElement>(null)
  const list = useRef<HTMLDivElement>(null)

  const matches = useMemo(() => {
    const found = catalog.filter((c) => matchesProvider(c, query))
    // By name first (DeepSeek before the aggregators that merely serve deepseek-* models), then the main providers.
    const byRelevance = (a: GatewayCatalogEntry, b: GatewayCatalogEntry) =>
      providerScore(a, query) - providerScore(b, query) || Number(Boolean(b.featured)) - Number(Boolean(a.featured))
    return [
      ...found.filter((c) => c.category === 'local').sort(byRelevance),
      ...found.filter((c) => c.category !== 'local').sort(byRelevance),
    ]
  }, [catalog, query])

  useEffect(() => setActive(0), [query, open])
  useEffect(() => {
    if (open) search.current?.focus()
  }, [open])
  useEffect(() => {
    if (!open) return
    const close = (e: MouseEvent) => {
      if (box.current && !box.current.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [open])
  useEffect(() => {
    list.current?.querySelector<HTMLElement>(`[data-index="${active}"]`)?.scrollIntoView({ block: 'nearest' })
  }, [active])

  const pick = (c: GatewayCatalogEntry) => {
    onPick(c.provider)
    setOpen(false)
    setQuery('')
  }

  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault()
      setActive((i) => Math.min(i + 1, matches.length - 1))
    } else if (e.key === 'ArrowUp') {
      e.preventDefault()
      setActive((i) => Math.max(i - 1, 0))
    } else if (e.key === 'Enter') {
      e.preventDefault()
      if (matches[active]) pick(matches[active])
    } else if (e.key === 'Escape') {
      setOpen(false)
    }
  }

  let lastGroup = ''
  return (
    <div ref={box} style={{ position: 'relative', flex: 1, minWidth: 260 }}>
      <button
        type="button"
        className="input"
        disabled={disabled}
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', cursor: 'pointer', textAlign: 'left' }}
      >
        <span style={{ color: 'var(--text-muted)' }}>Elegir proveedor ({catalog.length})…</span>
        <ChevronDown size={14} />
      </button>
      {open && (
        <div
          style={{
            position: 'absolute',
            zIndex: 20,
            top: 'calc(100% + 4px)',
            left: 0,
            right: 0,
            background: 'var(--bg-elevated, #141b2b)',
            border: '1px solid var(--border-strong, rgba(255,255,255,0.16))',
            borderRadius: 10,
            boxShadow: '0 12px 32px rgba(0,0,0,0.45)',
            overflow: 'hidden',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, padding: 8, borderBottom: '1px solid var(--border-subtle, rgba(255,255,255,0.08))' }}>
            <Search size={14} color="var(--text-muted)" />
            <input
              ref={search}
              className="input"
              style={{ border: 'none', background: 'transparent', padding: '4px 2px' }}
              placeholder="Buscar proveedor o modelo…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={onKey}
              aria-label="Buscar proveedor o modelo"
            />
            <span style={{ fontSize: 11.5, color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>{matches.length}</span>
          </div>
          <div ref={list} role="listbox" style={{ maxHeight: 320, overflowY: 'auto', padding: 4 }}>
            {matches.length === 0 && (
              <div style={{ padding: 10, fontSize: 13, color: 'var(--text-muted)' }}>Ningún proveedor coincide.</div>
            )}
            {matches.map((c, i) => {
              const group = c.category === 'local' ? 'Servidores locales (privados)' : 'En la nube (públicos)'
              const header = group !== lastGroup
              lastGroup = group
              return (
                <React.Fragment key={c.provider}>
                  {header && (
                    <div style={{ padding: '6px 8px 2px', fontSize: 11, textTransform: 'uppercase', letterSpacing: 0.5, color: 'var(--text-muted)' }}>
                      {group}
                    </div>
                  )}
                  <div
                    role="option"
                    aria-selected={i === active}
                    data-index={i}
                    onMouseEnter={() => setActive(i)}
                    onMouseDown={(e) => {
                      e.preventDefault()
                      pick(c)
                    }}
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      gap: 10,
                      padding: '6px 8px',
                      borderRadius: 6,
                      cursor: 'pointer',
                      background: i === active ? 'rgba(34, 211, 238, 0.12)' : 'transparent',
                    }}
                  >
                    <span>
                      {c.name}
                      {c.featured ? <span style={{ marginLeft: 6, fontSize: 11, color: 'var(--cyan)' }}>principal</span> : null}
                    </span>
                    <span style={{ fontSize: 11.5, color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>
                      {FORMAT[c.api_format] || c.api_format}
                      {c.models.length ? ` · ${c.models.length} modelos` : ''}
                    </span>
                  </div>
                </React.Fragment>
              )
            })}
          </div>
        </div>
      )}
    </div>
  )
}
