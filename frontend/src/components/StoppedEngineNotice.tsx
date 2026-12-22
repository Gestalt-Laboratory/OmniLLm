import React from 'react'
import { ShieldAlert } from 'lucide-react'
import { stoppedNetworkEngine } from '../serviceMode'
import type { ServerState } from '../types'

/** Service mode, after a restart: OmniLLm stopped the engine left listening on the network, and says so in `error`.
 * Shown above every page until the next launch (nothing to clear: the engine is already stopped). */
export const StoppedEngineNotice: React.FC<{ serverState: ServerState }> = ({ serverState }) =>
  stoppedNetworkEngine(serverState) ? (
    <div className="alert-banner warn" role="status" style={{ marginBottom: 12, justifyContent: 'flex-start' }}>
      <ShieldAlert size={15} style={{ flexShrink: 0 }} />
      <span>{serverState.error}</span>
    </div>
  ) : null
