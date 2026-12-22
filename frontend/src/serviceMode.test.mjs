// OmniLLm as a service of the Plataforma: what the UI hides and what it sends (design «una sola puerta», §3).
//
// This package has no test runner: the test is bundled with esbuild (already here, through vite) and run with
// Node's own runner. From frontend/, with <tmp> any scratch folder (never dist/):
//
//   npx esbuild src/serviceMode.test.mjs --bundle --platform=node --format=cjs --jsx=automatic \
//     --log-level=warning --outfile=<tmp>/serviceMode.test.cjs && node --test <tmp>/serviceMode.test.cjs
//
// What is sent is checked on the requests themselves: `api` called with a fake `fetch`, with the mode as
// /api/app/mode answers it. Pages, and App, are rendered to static markup: no effect runs (so no request is made) and
// nothing is clicked, so App is seen at its first render, with the mode known or not. Effects and clicks would need a
// DOM, which this package doesn't have. Plain JavaScript on purpose: `tsc -b` and `vite build` leave it out.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createElement as h } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { App } from './App.tsx'
import { DEFAULT_LAUNCH_CONFIG, api } from './api.ts'
import { AdoptedKeyNotice } from './components/AdoptedKeyNotice.tsx'
import { EngineLinks } from './components/EngineLinks.tsx'
import { StoppedEngineNotice } from './components/StoppedEngineNotice.tsx'
import { DashboardPage } from './pages/DashboardPage.tsx'
import { LauncherPage } from './pages/LauncherPage.tsx'
import { RouterPage } from './pages/RouterPage.tsx'
import { UsersCard } from './pages/RouterUsers.tsx'
import {
  ADOPTED_KEY_NOTICE,
  LEGACY_KEYS_NOTE,
  RELAUNCH_FOR_INTERNAL_KEY,
  ROUTER_INTERNAL_CLIENTS,
  SERVICE_ACCOUNTS_NOTE,
  SERVICE_ROUTER_NOTE,
  STOPPED_NETWORK_ENGINE,
  actsAsService,
  askUntilAnswered,
  knownServiceMode,
  legacyRouterKeys,
  needsInternalKey,
  setKnownServiceMode,
  stoppedNetworkEngine,
  subscribeServiceMode,
} from './serviceMode.ts'

const noop = () => {}
const asyncNoop = async () => {}
/** Lets pending promise callbacks run (timers are mocked, `setImmediate` is not). */
const flush = () => new Promise((resolve) => setImmediate(resolve))

/** A config as a LAN preset (with its own key) would leave it in the form. */
const LAN_CONFIG = {
  ...DEFAULT_LAUNCH_CONFIG,
  engine: 'strata',
  model_path: '/modelos/qwen.strata',
  model_name: 'qwen',
  strata_preset: 'equipo',
  strata_preset_access: 'lan',
  strata_preset_listen: '0.0.0.0',
  host: '0.0.0.0',
  allow_external: true,
  allow_unauthenticated_external: true,
  port: 8081,
  api_key: 'clave-del-navegador',
  preset_id: 'preset-lan',
  extra_args: '--threads 8',
}

/** The same launch as service mode sends it: this machine only, no external access, no key nor preset key, no Strata
 * preset access or listen address; the rest as the user chose it. */
const LAN_CONFIG_IN_SERVICE = {
  ...LAN_CONFIG,
  host: '127.0.0.1',
  allow_external: false,
  allow_unauthenticated_external: false,
  api_key: '',
  preset_id: '',
  strata_preset_access: '',
  strata_preset_listen: '',
}

function serverState(overrides = {}) {
  return {
    status: 'stopped',
    engine: null,
    model_name: '',
    model_path: '',
    pid: null,
    api_url: '',
    health_url: '',
    preview_cmd: '',
    started_at: null,
    error: '',
    config: null,
    ...overrides,
  }
}

const RUNNING_LAN = serverState({
  status: 'running',
  engine: 'strata',
  model_name: 'qwen',
  api_url: 'http://127.0.0.1:8080',
  bind_host: '0.0.0.0',
  external_access: true,
  external_urls: ['http://192.168.50.130:8080'],
})

const TELEMETRY = {
  timestamp: 0,
  cpu_percent: 0,
  cpu_per_core: [],
  ram_used_bytes: 0,
  ram_total_bytes: 0,
  ram_percent: 0,
  gpus: [],
  decode_tps: 0,
  prefill_tps: 0,
  total_prompt_tokens: 0,
  total_output_tokens: 0,
  total_tokens: 0,
  total_requests: 0,
  last_ttft_ms: 0,
  peak_tps: 0,
  active_slots: 0,
  kv_used_pct: 0,
}

function client(id, person = '', extra = {}) {
  return {
    id,
    name: id,
    nda: false,
    key_hint: `omk_…${id.slice(0, 4).padEnd(4, 'x')}`,
    created_at: 1766400000,
    person,
    ck_project: '',
    ck_engine: 'normal',
    ck_specs: false,
    ck_projects: [],
    ...extra,
  }
}

const CLIENTS = [
  client('microharness'),
  client('asesor', 'Asesor'),
  client('ana', 'Ana', { nda: true, ck_projects: ['demo-pagos'] }),
  client('backup-script'),
]

/**
 * Runs `call` with a fake `fetch` that answers every request with `answer` (as JSON) or, if it is a number, with
 * that HTTP status. Returns the requests made (url, method, parsed body) and what `call` gave or threw.
 */
async function withFetch(answer, call) {
  const requests = []
  const realFetch = globalThis.fetch
  globalThis.fetch = async (url, init = {}) => {
    requests.push({
      url: String(url),
      method: init.method || 'GET',
      body: init.body === undefined ? undefined : JSON.parse(init.body),
    })
    const json = { 'Content-Type': 'application/json' }
    return typeof answer === 'number'
      ? new Response(JSON.stringify({ detail: 'No disponible' }), { status: answer, headers: json })
      : new Response(JSON.stringify(answer), { status: 200, headers: json })
  }
  try {
    return { requests, result: await call() }
  } catch (error) {
    return { requests, error }
  } finally {
    globalThis.fetch = realFetch
  }
}

/** OmniLLm answers /api/app/mode, asked as App asks it at startup (`api.getAppMode`). */
async function answerMode(service) {
  const { requests, error } = await withFetch({ mode: 'omnillm', name: 'OmniLLm', version: '1.0.4', service }, () =>
    api.getAppMode(),
  )
  assert.equal(error, undefined)
  assert.deepEqual(
    requests.map((r) => r.url),
    ['/api/app/mode'],
  )
}

/** The one request `call` makes: [url, method, body]. */
async function sent(call) {
  const { requests, error } = await withFetch({}, call)
  assert.equal(error, undefined)
  assert.equal(requests.length, 1)
  return [requests[0].url, requests[0].method, requests[0].body]
}

function render(component, props) {
  return renderToStaticMarkup(h(component, props))
}

function launcher(serviceMode, config = DEFAULT_LAUNCH_CONFIG) {
  return render(LauncherPage, {
    engines: [],
    localModels: [],
    presets: [],
    config,
    setConfig: noop,
    serverState: serverState(),
    serviceMode,
    lanIps: ['192.168.50.130'],
    onStart: asyncNoop,
    onStop: asyncNoop,
    onPresetsChanged: asyncNoop,
    onEnginesChanged: asyncNoop,
  })
}

function dashboard(serviceMode) {
  return render(DashboardPage, {
    history: [],
    latest: TELEMETRY,
    serverState: RUNNING_LAN,
    serviceMode,
    logs: [],
    clientsStatus: null,
    clientBusy: null,
    clientResult: null,
    clientError: '',
    onConfigureClient: asyncNoop,
    onClearLogs: noop,
    onResetTokens: noop,
  })
}

// ── The mode ─────────────────────────────────────────────────────────────────

test('the mode is what /api/app/mode answers; unknown, and after a failure, the UI acts as in service mode', async () => {
  setKnownServiceMode(null)
  assert.equal(actsAsService(knownServiceMode()), true)
  // A failure (OmniLLm restarting, a 5xx from the Plataforma's proxy) never makes it standalone.
  const failed = await withFetch(502, () => api.getAppMode())
  assert.ok(failed.error)
  assert.equal(knownServiceMode(), null)
  assert.equal(actsAsService(knownServiceMode()), true)

  await answerMode(false)
  assert.equal(knownServiceMode(), false)
  assert.equal(actsAsService(knownServiceMode()), false)
  await answerMode(true)
  assert.equal(knownServiceMode(), true)
  assert.equal(actsAsService(knownServiceMode()), true)
  // A later failure keeps what it answered.
  await withFetch(503, () => api.getAppMode())
  assert.equal(knownServiceMode(), true)
  // A backend without the field had no service mode: standalone.
  await withFetch({ mode: 'omnillm', name: 'OmniLLm', version: '1.0.0' }, () => api.getAppMode())
  assert.equal(knownServiceMode(), false)
})

test('whoever subscribes to the mode hears each change once, until it unsubscribes', () => {
  setKnownServiceMode(null)
  const heard = []
  const unsubscribe = subscribeServiceMode(() => heard.push(knownServiceMode()))
  setKnownServiceMode(true)
  setKnownServiceMode(true)
  setKnownServiceMode(false)
  unsubscribe()
  setKnownServiceMode(true)
  assert.deepEqual(heard, [true, false])
})

test('App gives the pages the mode /api/app/mode answered, and the service-mode view until it answers', async () => {
  const app = () => renderToStaticMarkup(h(App))
  setKnownServiceMode(null)
  let page = app()
  assert.ok(page.includes('Velocidad decode'), 'the Monitor is shown')
  assert.ok(!page.includes('Conectar Clientes Externos'))

  await answerMode(true)
  page = app()
  assert.ok(!page.includes('Conectar Clientes Externos'))
  assert.ok(!page.includes('MicroHarness'), 'no embedded MicroHarness in service mode')

  await answerMode(false)
  page = app()
  assert.ok(page.includes('Conectar Clientes Externos'))
  assert.ok(page.includes('MicroHarness'))
})

test('askUntilAnswered asks again after each failure, 1, 2, 4… seconds later (30 at most), until it answers', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const delays = [1_000, 2_000, 4_000, 8_000, 16_000, 30_000, 30_000]
  let asked = 0
  let failed = 0
  const answers = []
  const stop = askUntilAnswered(
    async () => {
      asked += 1
      if (asked <= delays.length) throw new Error('No disponible')
      return { service: true }
    },
    (answer) => answers.push(answer),
    () => {
      failed += 1
    },
  )
  await flush()
  for (const [i, delay] of delays.entries()) {
    assert.equal(asked, i + 1)
    assert.equal(failed, i + 1)
    t.mock.timers.tick(delay - 1)
    await flush()
    assert.equal(asked, i + 1, `not before ${delay} ms`)
    t.mock.timers.tick(1)
    await flush()
  }
  assert.equal(asked, delays.length + 1)
  assert.deepEqual(answers, [{ service: true }])
  // Answered: no more asking.
  t.mock.timers.tick(120_000)
  await flush()
  assert.equal(asked, delays.length + 1)
  stop()
})

test('askUntilAnswered stops when told (App leaving): no more asking, and a late answer is ignored', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  let asked = 0
  const answers = []
  const stop = askUntilAnswered(
    async () => {
      asked += 1
      throw new Error('No disponible')
    },
    (answer) => answers.push(answer),
  )
  await flush()
  stop()
  t.mock.timers.tick(120_000)
  await flush()
  assert.equal(asked, 1)

  let answerNow
  const stopLate = askUntilAnswered(
    () => new Promise((resolve) => (answerNow = resolve)),
    (answer) => answers.push(answer),
  )
  stopLate()
  answerNow({ service: true })
  await flush()
  assert.deepEqual(answers, [])
})

// ── What is sent ─────────────────────────────────────────────────────────────

test('api sends launches, previews and saved presets on 127.0.0.1, without external access nor a key, unless standalone', async () => {
  // Service mode, as /api/app/mode answers it, and a mode not known yet.
  for (const known of [async () => answerMode(true), async () => setKnownServiceMode(null)]) {
    await known()
    assert.deepEqual(await sent(() => api.startEngine(LAN_CONFIG)), ['/api/engines/start', 'POST', LAN_CONFIG_IN_SERVICE])
    assert.deepEqual(await sent(() => api.previewEngine(LAN_CONFIG)), [
      '/api/engines/preview',
      'POST',
      LAN_CONFIG_IN_SERVICE,
    ])
    assert.deepEqual(await sent(() => api.savePreset('equipo', LAN_CONFIG, 'p1')), [
      '/api/presets',
      'POST',
      { id: 'p1', name: 'equipo', config: LAN_CONFIG_IN_SERVICE },
    ])
  }
  // The form keeps its own values.
  assert.equal(LAN_CONFIG.host, '0.0.0.0')
  assert.equal(LAN_CONFIG.api_key, 'clave-del-navegador')

  // Standalone: as the form says.
  await answerMode(false)
  assert.deepEqual(await sent(() => api.startEngine(LAN_CONFIG)), ['/api/engines/start', 'POST', LAN_CONFIG])
  assert.deepEqual(await sent(() => api.previewEngine(LAN_CONFIG)), ['/api/engines/preview', 'POST', LAN_CONFIG])
  assert.deepEqual(await sent(() => api.savePreset('equipo', LAN_CONFIG)), [
    '/api/presets',
    'POST',
    { name: 'equipo', config: LAN_CONFIG },
  ])
})

test('api keeps the router on 127.0.0.1 with no names unless standalone: only on/off and its port go through', async () => {
  const lan = { enabled: true, host: '0.0.0.0', port: 7999, allowed_hosts: ['mi-pc'] }
  for (const known of [async () => answerMode(true), async () => setKnownServiceMode(null)]) {
    await known()
    for (const enabled of [true, false]) {
      assert.deepEqual(await sent(() => api.setGatewayConfig({ ...lan, enabled })), [
        '/api/gateway/config',
        'PUT',
        { enabled, host: '127.0.0.1', port: 7999, allowed_hosts: [] },
      ])
    }
  }
  await answerMode(false)
  assert.deepEqual(await sent(() => api.setGatewayConfig(lan)), ['/api/gateway/config', 'PUT', lan])
})

// ── Legacy keys ──────────────────────────────────────────────────────────────

test('legacyRouterKeys: every router client but the internal ones, by id (not by person), sorted', () => {
  assert.deepEqual([...ROUTER_INTERNAL_CLIENTS].sort(), ['asesor', 'microharness'])
  const before = CLIENTS.map((c) => c.id)
  assert.deepEqual(
    legacyRouterKeys(CLIENTS).map((c) => c.id),
    ['ana', 'backup-script'],
  )
  assert.deepEqual(
    CLIENTS.map((c) => c.id),
    before,
  )
})

// ── What the engine's state says ─────────────────────────────────────────────

test('needsInternalKey: service mode, an engine up that takes a key, and key_managed false or the relaunch notice', () => {
  const adopted = serverState({ status: 'running', engine: 'strata', key_managed: false, error: RELAUNCH_FOR_INTERNAL_KEY })
  assert.equal(needsInternalKey(adopted, true), true)
  assert.equal(needsInternalKey({ ...adopted, status: 'loading' }, true), true)
  assert.equal(needsInternalKey({ ...adopted, status: 'starting' }, true), true)
  assert.equal(needsInternalKey({ ...adopted, error: '' }, true), true)
  // Launched with an internal key that OmniLLm couldn't get back at startup: it says so in `error`.
  const keyLost = { ...adopted, key_managed: true }
  assert.equal(needsInternalKey(keyLost, true), true)
  assert.equal(needsInternalKey({ ...keyLost, error: `${RELAUNCH_FOR_INTERNAL_KEY}.` }, true), true)
  // Launched by OmniLLm with its internal key.
  assert.equal(needsInternalKey({ ...adopted, key_managed: true, error: '' }, true), false)
  // Standalone OmniLLm never manages the key: nothing to say there.
  assert.equal(needsInternalKey(adopted, false), false)
  assert.equal(needsInternalKey(keyLost, false), false)
  // Neither the field nor the notice (an older backend): nothing.
  const { key_managed, ...withoutField } = adopted
  assert.equal(key_managed, false)
  assert.equal(needsInternalKey({ ...withoutField, error: '' }, true), false)
  // Nothing running (stopping doesn't clear `error`).
  assert.equal(needsInternalKey({ ...adopted, status: 'stopped' }, true), false)
  assert.equal(needsInternalKey({ ...keyLost, status: 'stopped' }, true), false)
  assert.equal(needsInternalKey({ ...adopted, status: 'error' }, true), false)
  // Ollama takes no key: relaunching it changes nothing.
  assert.equal(needsInternalKey({ ...adopted, engine: 'ollama' }, true), false)
  assert.equal(needsInternalKey({ ...keyLost, engine: 'ollama' }, true), false)
})

test('stoppedNetworkEngine: only a stopped engine with the error OmniLLm leaves when it stops one on the network', () => {
  const stopped = serverState({ engine: 'strata', model_name: 'qwen', error: STOPPED_NETWORK_ENGINE })
  assert.equal(stoppedNetworkEngine(stopped), true)
  // Any other error left in a stopped state is old: «Limpiar estado» stops without clearing it.
  assert.equal(stoppedNetworkEngine({ ...stopped, error: 'El motor se detuvo inesperadamente (código 1).' }), false)
  assert.equal(stoppedNetworkEngine({ ...stopped, error: '' }), false)
  assert.equal(stoppedNetworkEngine({ ...stopped, status: 'running' }), false)
  assert.equal(stoppedNetworkEngine({ ...stopped, status: 'error' }), false)
})

test('AdoptedKeyNotice renders its notice only when needsInternalKey says so', () => {
  const adopted = serverState({ status: 'running', engine: 'llamacpp', key_managed: false })
  const shown = render(AdoptedKeyNotice, { serverState: adopted, serviceMode: true })
  assert.ok(shown.includes(ADOPTED_KEY_NOTICE))
  assert.match(shown, /relánzalo desde el Lanzador para que su clave sea interna/)
  const keyLost = { ...adopted, key_managed: true, error: RELAUNCH_FOR_INTERNAL_KEY }
  assert.ok(render(AdoptedKeyNotice, { serverState: keyLost, serviceMode: true }).includes(ADOPTED_KEY_NOTICE))
  assert.equal(render(AdoptedKeyNotice, { serverState: adopted, serviceMode: false }), '')
  assert.equal(render(AdoptedKeyNotice, { serverState: { ...adopted, key_managed: true }, serviceMode: true }), '')
  const { key_managed: _ignored, ...withoutField } = adopted
  assert.equal(render(AdoptedKeyNotice, { serverState: withoutField, serviceMode: true }), '')
})

test('StoppedEngineNotice renders what OmniLLm says of the engine it stopped at startup, and nothing for old errors', () => {
  const stopped = serverState({ engine: 'strata', model_name: 'qwen', error: STOPPED_NETWORK_ENGINE })
  const shown = render(StoppedEngineNotice, { serverState: stopped })
  assert.ok(shown.includes('Se ha parado el motor anterior: escuchaba en la red. Vuelve a lanzarlo desde el Lanzador.'))
  assert.ok(!shown.includes('<button'), 'nothing to clear')
  assert.equal(render(StoppedEngineNotice, { serverState: { ...stopped, error: 'Error viejo' } }), '')
  assert.equal(render(StoppedEngineNotice, { serverState: serverState() }), '')
})

// ── What the pages render ────────────────────────────────────────────────────

test('EngineLinks renders the engine URL, the LAN pill and «Configurar» only outside service mode', () => {
  const props = { serverState: RUNNING_LAN, clientBusy: null, onConfigureClient: noop }
  const standalone = render(EngineLinks, { ...props, serviceMode: false })
  assert.ok(standalone.includes('http://127.0.0.1:8080/v1'))
  assert.ok(standalone.includes('LAN · http://192.168.50.130:8080/v1'))
  assert.ok(standalone.includes('Configurar OpenCode'))
  assert.ok(standalone.includes('Configurar DeepSeek Harness'))
  assert.equal(render(EngineLinks, { ...props, serviceMode: true }), '')
})

test('DashboardPage renders no «Conectar clientes externos» card in service mode', () => {
  const standalone = dashboard(false)
  assert.ok(standalone.includes('Conectar Clientes Externos'))
  assert.ok(standalone.includes('Configurar en OpenCode'))
  assert.ok(standalone.includes('192.168.50.130:8080'))
  const service = dashboard(true)
  assert.ok(!service.includes('Conectar Clientes Externos'))
  assert.ok(!service.includes('Configurar'))
  assert.ok(!service.includes(':8080'))
  assert.ok(!service.includes('192.168.50.130'))
  // The rest of the Monitor stays.
  assert.ok(service.includes('Velocidad decode'))
})

test('LauncherPage renders no network access block, port, host nor API key in service mode', () => {
  const standalone = launcher(false, LAN_CONFIG)
  for (const text of ['Acceso de red al servidor', 'Host de escucha', 'Puerto', 'API Key', 'Permitir acceso externo', 'Generar']) {
    assert.ok(standalone.includes(text), text)
  }
  assert.ok(standalone.includes('192.168.50.130:8081'))
  const service = launcher(true, LAN_CONFIG)
  for (const text of ['Acceso de red al servidor', 'Host de escucha', 'Puerto', 'API Key', 'Permitir acceso externo', 'Generar', 'Red']) {
    assert.ok(!service.includes(text), text)
  }
  assert.ok(!service.includes('192.168.50.130'))
  assert.ok(!service.includes('clave-del-navegador'))
  // Still a launcher.
  assert.ok(service.includes('Lanzar'))
  assert.ok(service.includes('Argumentos CLI extra'))
  // A Strata preset says it stays on this machine with an internal key.
  assert.ok(service.includes('con una clave interna'))
  assert.ok(!service.includes('el acceso de red viene definido por el'))
})

test('RouterPage (providers) renders the internal-router note instead of port, listen address, names and URL in service mode', () => {
  const standalone = render(RouterPage, { showUsage: false, view: 'providers', serviceMode: false })
  assert.ok(standalone.includes('127.0.0.1:7870/v1'))
  assert.ok(standalone.includes('Dónde escucha'))
  assert.ok(standalone.includes('Puerto'))
  assert.ok(!standalone.includes(SERVICE_ROUTER_NOTE))
  const service = render(RouterPage, { showUsage: false, view: 'providers', serviceMode: true })
  assert.ok(service.includes(SERVICE_ROUTER_NOTE))
  for (const text of ['7870', 'Dónde escucha', 'Puerto', 'Copiar URL del router', 'Nombres de este equipo', 'Solo escucha en este equipo']) {
    assert.ok(!service.includes(text), text)
  }
  // Still the router: on/off and its backends.
  assert.ok(service.includes('Router activo'))
  assert.ok(service.includes('Backends'))
})

test('RouterPage (users) in service mode renders where accounts live and no program keys to create or revoke', () => {
  const standalone = render(RouterPage, { showUsage: false, view: 'users', serviceMode: false })
  assert.ok(standalone.includes('Agentes y aplicaciones'))
  assert.ok(standalone.includes('Crear cliente'))
  const service = render(RouterPage, { showUsage: false, view: 'users', serviceMode: true })
  assert.ok(service.includes(SERVICE_ACCOUNTS_NOTE))
  assert.ok(!service.includes('Agentes y aplicaciones'))
  assert.ok(!service.includes('Crear cliente'))
})

test('UsersCard in service mode renders the legacy keys read-only, without the internal ones', () => {
  const props = { clients: CLIENTS, onChanged: noop, onError: noop }
  const standalone = render(UsersCard, { ...props, serviceMode: false })
  assert.ok(standalone.includes('Crear usuario y su clave'))
  assert.ok(standalone.includes('Renovar'))

  const service = render(UsersCard, { ...props, serviceMode: true })
  assert.ok(service.includes(SERVICE_ACCOUNTS_NOTE))
  assert.ok(service.includes(LEGACY_KEYS_NOTE))
  assert.ok(service.includes('ana'))
  assert.ok(service.includes('backup-script'))
  assert.ok(service.includes('demo-pagos'))
  assert.ok(!service.includes('microharness'))
  assert.ok(!service.includes('asesor'))
  // Read-only: nothing to create, renew, remove or edit.
  for (const text of ['Crear usuario', 'Renovar', 'Quitar', '<input', '<button']) {
    assert.ok(!service.includes(text), text)
  }

  const empty = render(UsersCard, { ...props, clients: [client('microharness'), client('asesor')], serviceMode: true })
  assert.ok(empty.includes('No hay claves antiguas.'))
})
