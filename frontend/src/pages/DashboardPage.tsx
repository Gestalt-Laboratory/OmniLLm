import React from 'react'
import { Activity, CheckCircle2, Copy, Cpu, Flame, Gauge, Globe, HardDrive, Lock, Plug, RotateCcw, Zap } from 'lucide-react'
import { api, formatBytes, formatCompactNumber } from '../api'
import { LogConsole } from '../components/LogConsole'
import { SparkChart } from '../components/SparkChart'
import {
  ClientConfigResult,
  ClientsStatus,
  ExternalClientId,
  ServerState,
  TelemetrySnapshot,
} from '../types'

interface DashboardPageProps {
  history: TelemetrySnapshot[]
  latest: TelemetrySnapshot
  serverState: ServerState
  /** OmniLLm as a service of the Plataforma: no «Conectar clientes externos» (agents use their account's key). */
  serviceMode?: boolean
  logs: string[]
  clientsStatus: ClientsStatus | null
  clientBusy: ExternalClientId | null
  clientResult: ClientConfigResult | null
  clientError: string
  onConfigureClient: (client: ExternalClientId) => Promise<void>
  onClearLogs: () => void
  onResetTokens: () => void
}

export const DashboardPage: React.FC<DashboardPageProps> = ({
  history,
  latest,
  serverState,
  serviceMode = false,
  logs,
  clientsStatus,
  clientBusy,
  clientResult,
  clientError,
  onConfigureClient,
  onClearLogs,
  onResetTokens,
}) => {
  const gpu = latest.gpus[0]
  const vramPct = gpu && gpu.vram_total_mib > 0 ? (gpu.vram_used_mib / gpu.vram_total_mib) * 100 : 0

  const tpsSeries = history.map((h) => h.decode_tps)
  const prefillSeries = history.map((h) => h.prefill_tps)
  const gpuUtilSeries = history.map((h) => h.gpus[0]?.util_gpu ?? 0)
  const vramSeries = history.map((h) => {
    const g = h.gpus[0]
    return g && g.vram_total_mib > 0 ? (g.vram_used_mib / g.vram_total_mib) * 100 : 0
  })
  const cpuSeries = history.map((h) => h.cpu_percent)
  const ramSeries = history.map((h) => h.ram_percent)

  return (
    <>
      {serverState.status === 'error' && serverState.error && (
        <div className="alert-banner">
          <div>
            <strong>Error del servidor ({serverState.engine}):</strong> {serverState.error}
          </div>
          <button className="btn btn-sm btn-danger" onClick={() => api.stopEngine()}>
            Limpiar estado
          </button>
        </div>
      )}

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">
            <span>Velocidad decode</span>
            <Zap size={15} color="var(--cyan)" />
          </div>
          <div className="kpi-value mono" style={{ color: 'var(--cyan)' }}>
            {latest.decode_tps.toFixed(1)} <span style={{ fontSize: 13, fontWeight: 500 }}>tok/s</span>
          </div>
          <div className="kpi-sub mono">
            Pico: {latest.peak_tps.toFixed(1)} tok/s · TTFT: {latest.last_ttft_ms.toFixed(0)} ms
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>Total tokens</span>
            <button
              className="chip"
              onClick={onResetTokens}
              title="Reiniciar contadores de sesión"
              style={{ padding: '2px 6px', display: 'inline-flex', alignItems: 'center', gap: 4 }}
            >
              <RotateCcw size={11} /> Reset
            </button>
          </div>
          <div className="kpi-value mono" style={{ color: 'var(--violet)' }}>
            {formatCompactNumber(latest.total_tokens)}
          </div>
          <div className="kpi-sub mono">
            Prompt: {formatCompactNumber(latest.total_prompt_tokens)} · Salida:{' '}
            {formatCompactNumber(latest.total_output_tokens)}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>GPU Uso & Térmica</span>
            <Flame size={15} color="var(--amber)" />
          </div>
          <div className="kpi-value mono" style={{ color: 'var(--amber)' }}>
            {gpu ? `${gpu.util_gpu.toFixed(0)}%` : 'N/A'}
          </div>
          <div className="kpi-sub mono">
            {gpu
              ? `${gpu.temp_c.toFixed(0)}°C · ${gpu.power_w.toFixed(0)}W / ${gpu.power_limit_w.toFixed(0)}W · ${gpu.sm_clock_mhz.toFixed(0)} MHz`
              : 'Sin GPU NVIDIA detectada'}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>VRAM GPU</span>
            <Gauge size={15} color="var(--emerald)" />
          </div>
          <div className="kpi-value mono" style={{ color: 'var(--emerald)' }}>
            {gpu ? `${(gpu.vram_used_mib / 1024).toFixed(2)} GiB` : '0 GiB'}
          </div>
          <div className="progress-track" style={{ height: 6 }}>
            <div className="progress-fill" style={{ width: `${Math.min(100, vramPct)}%` }} />
          </div>
          <div className="kpi-sub mono">
            {gpu
              ? `${vramPct.toFixed(1)}% de ${(gpu.vram_total_mib / 1024).toFixed(2)} GiB · ${gpu.name}`
              : 'Sin VRAM'}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>RAM Sistema</span>
            <HardDrive size={15} color="var(--pink)" />
          </div>
          <div className="kpi-value mono" style={{ color: 'var(--pink)' }}>
            {formatBytes(latest.ram_used_bytes)}
          </div>
          <div className="kpi-sub mono">
            {latest.ram_percent.toFixed(1)}% de {formatBytes(latest.ram_total_bytes)}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <span>CPU Uso</span>
            <Cpu size={15} color="#60a5fa" />
          </div>
          <div className="kpi-value mono" style={{ color: '#60a5fa' }}>
            {latest.cpu_percent.toFixed(1)}%
          </div>
          <div className="kpi-sub mono">
            {latest.cpu_per_core.length} hilos lógicos · Slots activos: {latest.active_slots}
          </div>
        </div>
      </div>

      {/* Conectar Clientes Externos (not in service mode: there the engine is internal) */}
      {!serviceMode && (
      <div className="card" style={{ padding: '14px 18px' }}>
        <div className="card-header" style={{ marginBottom: 10 }}>
          <div>
            <h3 className="card-title">
              <Plug size={16} color="var(--cyan)" />
              Conectar Clientes Externos
            </h3>
            <p className="section-subtitle">
              {serverState.status === 'running'
                ? `Escribe automáticamente la configuración del servidor activo (${serverState.api_url}/v1 · ${serverState.model_name}) conservando tus ajustes previos. Con el Router activo, el cliente apunta al router con su propia clave y el modelo «omnillm», que sigue al motor que lances.`
                : 'Levanta primero un servidor en Lanzador para habilitar la configuración automática en 1 clic.'}
            </p>
          </div>
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
            <button
              type="button"
              className="btn btn-primary"
              disabled={serverState.status !== 'running' || clientBusy !== null}
              onClick={() => onConfigureClient('opencode')}
              title={clientsStatus?.opencode?.config_path || '~/.config/opencode/opencode.jsonc'}
            >
              <Plug size={14} />
              {clientBusy === 'opencode' ? 'Configurando...' : 'Configurar en OpenCode'}
            </button>
            <button
              type="button"
              className="btn btn-primary"
              disabled={serverState.status !== 'running' || clientBusy !== null}
              onClick={() => onConfigureClient('deepseek-harness')}
              title={clientsStatus?.['deepseek-harness']?.config_path || '~/.dsh/profiles/desktop/cordis.patch.yml'}
            >
              <Plug size={14} />
              {clientBusy === 'deepseek-harness' ? 'Configurando...' : 'Configurar en DeepSeek Harness'}
            </button>
          </div>
        </div>

        {serverState.status === 'running' && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', marginBottom: 10 }}>
            {serverState.external_access ? (
              <>
                <span className="pill ok" style={{ fontSize: 11.5 }}>
                  <Globe size={12} /> Accesible en red local (LAN)
                </span>
                {(serverState.external_urls || []).map((u) => (
                  <button
                    key={u}
                    type="button"
                    className="pill info mono"
                    style={{ cursor: 'pointer', fontSize: 11.5 }}
                    onClick={() => navigator.clipboard?.writeText(`${u}/v1`)}
                    title="Copiar URL externa"
                  >
                    {u}/v1 <Copy size={11} />
                  </button>
                ))}
              </>
            ) : (
              <span className="pill" style={{ fontSize: 11.5 }}>
                <Lock size={12} /> Solo accesible desde este equipo (127.0.0.1)
              </span>
            )}
          </div>
        )}

        {clientsStatus && (
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginBottom: clientResult || clientError ? 10 : 0 }}>
            {(['opencode', 'deepseek-harness'] as ExternalClientId[]).map((cid) => {
              const info = clientsStatus[cid]
              if (!info) return null
              return (
                <span key={cid} className={`pill ${info.exists ? 'ok' : 'warn'}`} style={{ fontSize: 11.5 }}>
                  <strong>{info.title}:</strong>
                  <span className="mono">{info.config_path}</span>
                </span>
              )
            })}
          </div>
        )}

        {clientError && (
          <div className="alert-banner" style={{ marginTop: 6 }}>
            {clientError}
          </div>
        )}

        {clientResult && (
          <div
            style={{
              marginTop: 8,
              padding: 12,
              borderRadius: 10,
              background: 'rgba(52, 211, 153, 0.08)',
              border: '1px solid rgba(52, 211, 153, 0.3)',
              display: 'flex',
              flexDirection: 'column',
              gap: 8,
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: '#6ee7b7' }}>
                <CheckCircle2 size={16} />
                <strong>{clientResult.title} configurado correctamente</strong>
                <span className="pill mono">{clientResult.provider} / {clientResult.model_id}</span>
                {clientResult.via === 'router' ? (
                  <span className="pill info" style={{ fontSize: 11.5 }}>vía router · clave propia</span>
                ) : (
                  <span className="pill" style={{ fontSize: 11.5 }}>directo al motor</span>
                )}
              </div>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => navigator.clipboard?.writeText(clientResult.preview)}
              >
                <Copy size={12} /> Copiar config
              </button>
            </div>
            <div className="mono" style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
              Archivo: {clientResult.path}
              {clientResult.backup_path ? ` · Copia de seguridad: ${clientResult.backup_path}` : ''}
            </div>
            <details>
              <summary style={{ cursor: 'pointer', fontSize: 12, color: 'var(--cyan)' }}>
                Ver configuración escrita ({clientResult.base_url})
              </summary>
              <pre
                className="mono"
                style={{
                  marginTop: 8,
                  padding: 10,
                  borderRadius: 8,
                  background: '#06080d',
                  overflowX: 'auto',
                  fontSize: 11.5,
                  maxHeight: 220,
                }}
              >
                {clientResult.preview}
              </pre>
            </details>
          </div>
        )}
      </div>
      )}

      <div className="charts-grid">
        <SparkChart
          title="Rendimiento de Inferencia"
          unit=" t/s"
          series={[
            { label: 'Decode', color: '#22d3ee', values: tpsSeries },
            { label: 'Prefill', color: '#a78bfa', values: prefillSeries },
          ]}
        />
        <SparkChart
          title="GPU Compute y VRAM"
          unit="%"
          maxVal={100}
          series={[
            { label: 'GPU', color: '#f59e0b', values: gpuUtilSeries },
            { label: 'VRAM', color: '#34d399', values: vramSeries },
          ]}
        />
        <SparkChart
          title="CPU y Memoria RAM"
          unit="%"
          maxVal={100}
          series={[
            { label: 'CPU', color: '#60a5fa', values: cpuSeries },
            { label: 'RAM', color: '#f472b6', values: ramSeries },
          ]}
        />
      </div>

      {(latest.gpus.length > 0 || latest.cpu_per_core.length > 0 || latest.kv_used_pct > 0 || latest.active_slots > 0) && (
        <div className="hw-grid">
          <div className="card" style={{ padding: '14px 18px', display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div className="card-header" style={{ marginBottom: 0 }}>
              <h3 className="card-title">
                <Activity size={16} color="var(--emerald)" />
                GPUs y memoria KV
              </h3>
              <span className="pill mono">Slots activos: {latest.active_slots} · Peticiones: {latest.total_requests}</span>
            </div>

            <div className="kv-box">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 12.5 }}>
                <span style={{ color: 'var(--text-secondary)', fontWeight: 500 }}>KV cache usada</span>
                <span className="mono" style={{ color: latest.kv_used_pct > 85 ? 'var(--rose)' : 'var(--cyan)' }}>
                  {latest.kv_used_pct.toFixed(1)}%
                </span>
              </div>
              <div className="progress-track" style={{ height: 7 }}>
                <div
                  className="progress-fill"
                  style={{
                    width: `${Math.min(100, Math.max(0, latest.kv_used_pct))}%`,
                    background:
                      latest.kv_used_pct > 85
                        ? 'var(--rose)'
                        : latest.kv_used_pct > 65
                          ? 'var(--amber)'
                          : 'linear-gradient(90deg, var(--cyan), var(--violet))',
                  }}
                />
              </div>
            </div>

            {latest.gpus.length > 0 ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                {latest.gpus.map((g) => {
                  const pct = g.vram_total_mib > 0 ? (g.vram_used_mib / g.vram_total_mib) * 100 : 0
                  return (
                    <div key={g.index} className="gpu-item">
                      <div className="gpu-item-head">
                        <div>
                          <div style={{ fontWeight: 600 }}>
                            GPU {g.index}: {g.name}
                          </div>
                          <div className="mono" style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                            SM {g.sm_clock_mhz.toFixed(0)} MHz · Mem {g.mem_clock_mhz.toFixed(0)} MHz
                          </div>
                        </div>
                        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                          <span className="pill warn mono" style={{ fontSize: 11.5 }}>
                            {g.temp_c.toFixed(0)}°C
                          </span>
                          <span className="pill mono" style={{ fontSize: 11.5 }}>
                            {g.power_w.toFixed(0)}/{g.power_limit_w.toFixed(0)} W
                          </span>
                        </div>
                      </div>
                      <div className="gpu-bars">
                        <div className="gpu-bar-row">
                          <span className="gpu-bar-label">VRAM</span>
                          <div className="progress-track" style={{ height: 7 }}>
                            <div className="progress-fill" style={{ width: `${Math.min(100, pct)}%` }} />
                          </div>
                          <span className="mono gpu-bar-val">
                            {(g.vram_used_mib / 1024).toFixed(2)} / {(g.vram_total_mib / 1024).toFixed(2)} GiB ({pct.toFixed(0)}%)
                          </span>
                        </div>
                        <div className="gpu-bar-row">
                          <span className="gpu-bar-label">Compute</span>
                          <div className="progress-track" style={{ height: 7 }}>
                            <div
                              className="progress-fill"
                              style={{
                                width: `${Math.min(100, Math.max(0, g.util_gpu))}%`,
                                background: 'var(--amber)',
                              }}
                            />
                          </div>
                          <span className="mono gpu-bar-val">{g.util_gpu.toFixed(0)}%</span>
                        </div>
                      </div>
                    </div>
                  )
                })}
              </div>
            ) : (
              <div style={{ color: 'var(--text-muted)', fontSize: 12.5 }}>Sin GPU NVIDIA detectada.</div>
            )}
          </div>

          {latest.cpu_per_core.length > 0 && (
            <div className="card" style={{ padding: '14px 18px', display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div className="card-header" style={{ marginBottom: 0 }}>
                <h3 className="card-title">
                  <Cpu size={16} color="#60a5fa" />
                  CPU por hilo
                </h3>
                <span className="pill mono">{latest.cpu_per_core.length} hilos</span>
              </div>
              <div className="core-grid">
                {latest.cpu_per_core.map((pct, i) => {
                  const color = pct > 85 ? 'var(--rose)' : pct > 60 ? 'var(--amber)' : '#60a5fa'
                  return (
                    <div key={i} className="core-cell">
                      <span className="mono core-idx">#{i}</span>
                      <div className="core-bar-track">
                        <div
                          className="core-bar-fill"
                          style={{ width: `${Math.min(100, Math.max(0, pct))}%`, background: color }}
                        />
                      </div>
                      <span className="mono core-pct">{pct.toFixed(0)}%</span>
                    </div>
                  )
                })}
              </div>
            </div>
          )}
        </div>
      )}

      <LogConsole lines={logs} onClear={onClearLogs} />
    </>
  )
}
