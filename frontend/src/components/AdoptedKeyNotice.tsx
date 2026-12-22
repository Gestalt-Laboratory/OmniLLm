import React from 'react'
import { KeyRound } from 'lucide-react'
import { ADOPTED_KEY_NOTICE, needsInternalKey } from '../serviceMode'
import type { ServerState } from '../types'

/** Service mode: the engine running now was adopted with a key of its own (`key_managed` false), or OmniLLm couldn't
 * get its internal key back (it says so in `error`). Shown above every page until it is relaunched. Nothing when the
 * backend says neither. */
export const AdoptedKeyNotice: React.FC<{ serverState: ServerState; serviceMode: boolean }> = ({
  serverState,
  serviceMode,
}) =>
  needsInternalKey(serverState, serviceMode) ? (
    <div className="alert-banner warn" role="status" style={{ marginBottom: 12, justifyContent: 'flex-start' }}>
      <KeyRound size={15} style={{ flexShrink: 0 }} />
      <span>{ADOPTED_KEY_NOTICE}</span>
    </div>
  ) : null
