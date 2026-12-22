// OmniLLm as a service of the Plataforma (`/api/app/mode` → `service: true`). There the router and the engines only
// listen on this machine (127.0.0.1), the engine's key is internal, and accounts and their keys live in the
// Plataforma: programs and other machines come in through its gateway with their account's key. So the UI shows no
// URL, port, network access or engine key, offers no «Configurar» shortcut and never asks for more than this machine.
//
// The mode is kept here, as /api/app/mode says it (`api.getAppMode`). The pages hide according to it (their
// `serviceMode` prop, from App) and `api` sends launches, previews, presets and the router's settings according to
// it. Both act as in service mode until it is known. Tests: serviceMode.test.mjs.
import type { GatewayClient, GatewayConfig, LaunchConfig, ServerState } from './types'

const LOOPBACK = '127.0.0.1'

// ── The mode ─────────────────────────────────────────────────────────────────

let known: boolean | null = null
const listeners = new Set<() => void>()

/** OmniLLm's mode as /api/app/mode last said it (`service`); null until it answers. */
export function knownServiceMode(): boolean | null {
  return known
}

/** Keeps the mode (`api.getAppMode` does it with each answer) and tells whoever subscribed. */
export function setKnownServiceMode(mode: boolean | null): void {
  if (mode === known) return
  known = mode
  for (const listener of [...listeners]) listener()
}

/** For `useSyncExternalStore`: `listener` runs each time the mode changes. */
export function subscribeServiceMode(listener: () => void): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

/**
 * Whether the UI acts as in service mode: when it is one, and also while the mode isn't known (not answered yet, or
 * failed and asked again). So inside the Plataforma an internal URL or a network setting never shows, not even for a
 * moment, and nothing it would refuse is sent. Only a known standalone OmniLLm (false) shows and sends everything.
 */
export function actsAsService(mode: boolean | null): boolean {
  return mode !== false
}

/**
 * Calls `ask` until it answers: at once and, after each failure, again 1, 2, 4… seconds later (30 at most).
 * `onAnswer` gets the answer; `onFailure` runs after each failure. Returns what stops it.
 */
export function askUntilAnswered<T>(
  ask: () => Promise<T>,
  onAnswer: (answer: T) => void,
  onFailure: () => void = () => {},
): () => void {
  let stopped = false
  let failures = 0
  let timer: ReturnType<typeof setTimeout> | undefined
  const attempt = () => {
    ask().then(
      (answer) => {
        if (!stopped) onAnswer(answer)
      },
      () => {
        if (stopped) return
        failures += 1
        onFailure()
        timer = setTimeout(attempt, Math.min(30_000, 1_000 * 2 ** (failures - 1)))
      },
    )
  }
  attempt()
  return () => {
    stopped = true
    clearTimeout(timer)
  }
}

// ── Texts ────────────────────────────────────────────────────────────────────

/** Router clients the Plataforma creates for itself (by id, not by person): never shown as legacy keys. */
export const ROUTER_INTERNAL_CLIENTS: readonly string[] = ['microharness', 'asesor']

export const SERVICE_ROUTER_NOTE =
  'Router interno: los programas y los demás equipos entran por la pasarela de la Plataforma con la clave de su cuenta'
export const SERVICE_ACCOUNTS_NOTE = 'Las cuentas y sus claves se gestionan en la Plataforma → Cuentas'
export const LEGACY_KEYS_NOTE =
  'Ya no sirven para entrar por la pasarela; solo para programas de este PC que llamen al router directamente.'
export const ADOPTED_KEY_NOTICE =
  'Motor adoptado de un arranque anterior: relánzalo desde el Lanzador para que su clave sea interna.'

/** What OmniLLm leaves in the engine's `error` at startup in service mode (design §3; process_manager.py). */
export const RELAUNCH_FOR_INTERNAL_KEY = 'Relánzalo para que su clave sea interna'
export const STOPPED_NETWORK_ENGINE =
  'Se ha parado el motor anterior: escuchaba en la red. Vuelve a lanzarlo desde el Lanzador.'

// ── What is sent ─────────────────────────────────────────────────────────────

/**
 * A launch (or its preview, or a preset saved from it) as sent in service mode: this machine only, no external
 * access and no key from the browser, not even a preset's stored one (OmniLLm makes an internal key). A Strata
 * preset's own access and listen address don't apply there either.
 */
export function serviceLaunchConfig(config: LaunchConfig): LaunchConfig {
  return {
    ...config,
    host: LOOPBACK,
    allow_external: false,
    allow_unauthenticated_external: false,
    api_key: '',
    preset_id: '',
    strata_preset_access: '',
    strata_preset_listen: '',
  }
}

/** `config` as the UI sends it: forced to this machine in service mode, untouched otherwise. */
export function launchConfigFor(config: LaunchConfig, serviceMode: boolean): LaunchConfig {
  return serviceMode ? serviceLaunchConfig(config) : config
}

/** The router's listening settings in service mode: this machine only and no names; only on/off and its port. */
export function serviceGatewayConfig(config: GatewayConfig): GatewayConfig {
  return { ...config, host: LOOPBACK, allowed_hosts: [] }
}

/** `config` as the UI sends it: forced to this machine in service mode, untouched otherwise. */
export function gatewayConfigFor(config: GatewayConfig, serviceMode: boolean): GatewayConfig {
  return serviceMode ? serviceGatewayConfig(config) : config
}

/** Legacy router keys: every client but the Plataforma's own, sorted by id. */
export function legacyRouterKeys(clients: readonly GatewayClient[]): GatewayClient[] {
  return clients.filter((c) => !ROUTER_INTERNAL_CLIENTS.includes(c.id)).sort((a, b) => a.id.localeCompare(b.id))
}

// ── What the engine's state says ─────────────────────────────────────────────

const UP: readonly ServerState['status'][] = ['starting', 'loading', 'running']

/**
 * An engine up in service mode whose key OmniLLm doesn't manage: adopted from an earlier start with a key of its own
 * (`key_managed` false), or one whose internal key OmniLLm couldn't get back (it says so in `error`). Ollama takes no
 * key, so relaunching it would change nothing. Neither of them (an older backend): false.
 */
export function needsInternalKey(state: ServerState, serviceMode: boolean): boolean {
  return (
    serviceMode &&
    state.engine !== 'ollama' &&
    UP.includes(state.status) &&
    (state.key_managed === false || (state.error || '').includes(RELAUNCH_FOR_INTERNAL_KEY))
  )
}

/**
 * Service mode, at startup: the engine left running listened beyond this machine, so OmniLLm stopped it. It says so
 * in `error` until the next launch. Only that text: stopping an engine doesn't clear `error`, so any other one left
 * in a stopped state is old.
 */
export function stoppedNetworkEngine(state: ServerState): boolean {
  return state.status === 'stopped' && (state.error || '').includes(STOPPED_NETWORK_ENGINE)
}
