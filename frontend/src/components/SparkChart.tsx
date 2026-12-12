import React, { useId } from 'react'

export interface ChartSeries {
  label: string
  color: string
  values: number[]
}

interface SparkChartProps {
  title: string
  unit?: string
  maxVal?: number
  series: ChartSeries[]
  height?: number
}

export const SparkChart: React.FC<SparkChartProps> = ({
  title,
  unit = '',
  maxVal,
  series,
  height = 132,
}) => {
  const uid = useId().replace(/:/g, '')
  const width = 420
  const padTop = 10
  const padBottom = 10
  const innerH = height - padTop - padBottom

  const allVals = series.flatMap((s) => s.values)
  const peak = Math.max(1, maxVal ?? Math.max(...allVals, 1) * 1.15)

  const buildPath = (vals: number[]) => {
    if (vals.length === 0) return { line: '', area: '' }
    const step = vals.length > 1 ? width / (vals.length - 1) : width
    const pts = vals.map((v, i) => {
      const x = Number((i * step).toFixed(1))
      const clamped = Math.max(0, Math.min(peak, v))
      const y = Number((padTop + innerH - (clamped / peak) * innerH).toFixed(1))
      return { x, y }
    })
    const line = pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x} ${p.y}`).join(' ')
    const area = `${line} L ${pts[pts.length - 1].x} ${height} L ${pts[0].x} ${height} Z`
    return { line, area }
  }

  return (
    <div className="card" style={{ padding: '14px 16px' }}>
      <div className="card-header" style={{ marginBottom: 8 }}>
        <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-secondary)' }}>{title}</span>
        <div style={{ display: 'flex', gap: 12, alignItems: 'center' }}>
          {series.map((s) => {
            const last = s.values[s.values.length - 1] ?? 0
            return (
              <span key={s.label} className="mono" style={{ fontSize: 12, color: s.color }}>
                {s.label}: {last.toFixed(1)}
                {unit}
              </span>
            )
          })}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: '100%', height: `${height}px`, display: 'block', overflow: 'visible' }}
      >
        <defs>
          {series.map((s, idx) => (
            <linearGradient key={s.label} id={`grad-${uid}-${idx}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={s.color} stopOpacity="0.32" />
              <stop offset="100%" stopColor={s.color} stopOpacity="0.01" />
            </linearGradient>
          ))}
        </defs>

        {[0.25, 0.5, 0.75].map((f) => {
          const y = padTop + innerH * f
          return (
            <line
              key={f}
              x1={0}
              x2={width}
              y1={y}
              y2={y}
              stroke="rgba(255,255,255,0.06)"
              strokeDasharray="4 4"
            />
          )
        })}

        {series.map((s, idx) => {
          const { line, area } = buildPath(s.values)
          if (!line) return null
          return (
            <g key={s.label}>
              <path d={area} fill={`url(#grad-${uid}-${idx})`} />
              <path d={line} fill="none" stroke={s.color} strokeWidth={2.2} strokeLinejoin="round" />
            </g>
          )
        })}
      </svg>
    </div>
  )
}
