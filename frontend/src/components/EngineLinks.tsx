import React from 'react'
import { Copy, Globe, Lock, Plug } from 'lucide-react'
import type { ExternalClientId, ServerState } from '../types'

interface EngineLinksProps {
  serverState: ServerState
  /** OmniLLm as a service of the Plataforma: the engine is internal, so none of this is shown. */
  serviceMode: boolean
  clientBusy: ExternalClientId | null
  onConfigureClient: (client: ExternalClientId) => void
}

/**
 * Top bar, while an engine runs: its URL (to copy), whether the LAN reaches it, and the «Configurar» shortcuts. None
 * of it in service mode: there the engine only listens on this machine with an internal key, and agents connect
 * through the Plataforma's gateway with their account's key.
 */
export const EngineLinks: React.FC<EngineLinksProps> = ({ serverState, serviceMode, clientBusy, onConfigureClient }) => {
  if (serviceMode || !serverState.api_url || serverState.status !== 'running') return null
  return (
    <>
      <button
        className="pill info mono"
        style={{ cursor: 'pointer' }}
        onClick={() => navigator.clipboard?.writeText(`${serverState.api_url}/v1`)}
        title="Copiar URL API OpenAI"
      >
        {serverState.api_url}/v1 <Copy size={11} />
      </button>
      {serverState.external_access ? (
        serverState.external_urls && serverState.external_urls.length > 0 ? (
          <button
            className="pill ok mono"
            style={{ cursor: 'pointer' }}
            onClick={() => navigator.clipboard?.writeText(`${serverState.external_urls![0]}/v1`)}
            title="Servidor accesible en red local — clic para copiar URL LAN"
          >
            <Globe size={11} /> LAN · {serverState.external_urls[0]}/v1 <Copy size={11} />
          </button>
        ) : (
          <span className="pill ok" title="Escuchando conexiones externas en la red local">
            <Globe size={11} /> LAN ({serverState.bind_host || '0.0.0.0'})
          </span>
        )
      ) : (
        <span className="pill" title="Solo accesible desde este equipo (127.0.0.1)">
          <Lock size={11} /> Solo local
        </span>
      )}
      <button
        className="btn btn-sm"
        disabled={clientBusy !== null}
        onClick={() => onConfigureClient('opencode')}
        title="Configurar OpenCode para usar el modelo activo"
      >
        <Plug size={12} color="var(--cyan)" />
        {clientBusy === 'opencode' ? 'Configurando...' : 'Configurar OpenCode'}
      </button>
      <button
        className="btn btn-sm"
        disabled={clientBusy !== null}
        onClick={() => onConfigureClient('deepseek-harness')}
        title="Configurar DeepSeek Harness para usar el modelo activo"
      >
        <Plug size={12} color="var(--violet)" />
        {clientBusy === 'deepseek-harness' ? 'Configurando...' : 'Configurar DeepSeek Harness'}
      </button>
    </>
  )
}
