# Router de modelos

El router es un **único endpoint** para todos tus agentes y clientes: OpenCode, DeepSeek Harness, Claude Code,
scripts… En lugar de apuntar cada uno a la URL de un motor concreto, todos apuntan al router, y este decide a dónde
va cada petición:

- al **motor que OmniLLm tenga lanzado** (backend `local`);
- a **otra API**, compatible con OpenAI o con Anthropic: tus propios servidores o proveedores en la nube.

Escucha en su propio puerto (por defecto `http://127.0.0.1:7870`), separado de la API de gestión de OmniLLm: por
el router solo pasa inferencia, nunca el lanzamiento de motores, MCP, el agente ni los ajustes. Dentro de la
Plataforma es **interno**: los programas y los demás equipos entran por la pasarela de la Plataforma con la clave de
su cuenta (ver [Dentro de la Plataforma](#dentro-de-la-plataforma-modo-servicio)).

Se configura en la página **Router** de OmniLLm.

## Las dos API que habla

| Ruta | API | Quién la usa |
|---|---|---|
| `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/models` | OpenAI | OpenCode, DeepSeek Harness, la mayoría de clientes |
| `/v1/messages`, `/v1/messages/count_tokens` | Anthropic | Claude Code y los SDK de Anthropic |

Si el cliente y el backend hablan la misma API, la petición pasa tal cual. Si no, el router traduce la petición,
la respuesta y el streaming, herramientas incluidas. Los traductores están portados de
[OmniRoute](https://github.com/cheaper-inference/OmniRoute) (MIT, ver `THIRD_PARTY_NOTICES.md`). Entre otras
cosas:

- sanean los nombres e ids de herramientas que Anthropic rechaza;
- recuperan las llamadas a herramientas que los modelos locales escriben como texto (XML, DSML…), si el cliente
  declaró esa herramienta y no van dentro de código ni son una cita de lo que él mismo mandó: un modelo que copia un
  README no ejecuta lo que el README dice. En la cita sólo cuentan letras y cifras, y da igual lo que su herramienta
  pusiera delante de cada línea (`git diff`, `grep -n`, `git blame`, `> `), los colores de la terminal o que el
  modelo la junte en una. Se miran 32 por respuesta, y ninguna más
  tras leer 2 millones de caracteres en ello; las demás se quedan como texto;
- separan `<think>` en razonamiento;
- conservan el *thinking* firmado de Claude entre turnos con herramientas.

## Nombres de modelo

| Nombre | A dónde va |
|---|---|
| `omnillm` (también `default`, `activo`) | El motor lanzado ahora en OmniLLm. No hay que reconfigurar los clientes al cambiar de modelo |
| `local/<modelo>` | El motor local, explícitamente |
| `<backend>/<modelo>` | Ese backend; `<modelo>` se envía tal cual |
| `<modelo>` | El primer backend que lo declare, los privados primero |
| `fallback/<id>`, `fusion/<id>` | Una ruta compuesta guardada en la página Router (ver abajo) |
| `fallback`, `fusion` | Una ruta compuesta definida en la propia petición (ver abajo) |

### Rutas compuestas: fallback y fusion

Una ruta compuesta pone varios modelos detrás de un solo nombre. Hay dos tipos:

- **Fallback ordenado:** prueba los modelos en orden hasta que uno responde. Pasa al siguiente si el backend no
  contesta o responde 401, 403, 404, 408, 409, 425, 429, 5xx o 529. Un 400, 413 o 422 no se reintenta, porque el
  siguiente recibiría la misma petición errónea. Con streaming, la decisión se toma antes de enviar el primer byte al
  cliente: un corte a mitad de respuesta no se reintenta. Sirve para todos los endpoints.
- **Fusion:** varios modelos trabajan en la misma petición y el cliente recibe una sola respuesta. Solo en
  `/v1/chat/completions`. Tiene dos modos (`mode`):
  - **`revision`** (resolver → revisar → corregir). Es el más útil con dos modelos. El primero resuelve la
    petición tal cual, con herramientas y sin streaming. Si llama a herramientas, su respuesta va al cliente sin
    revisar: los pasos intermedios de un agente no cuestan nada extra. Si responde con texto, los demás la revisan
    en paralelo y contestan `APROBADO` o una lista breve de errores concretos (1024 tokens como máximo, o
    `panel_max_tokens`). Si todos aprueban, esa es la respuesta y no hay tercera llamada. Si no, el que resolvió
    (o el `synthesizer`, si la ruta lo nombra) recibe su respuesta como su turno anterior junto con las revisiones,
    y escribe la versión final; esta llega en streaming si el cliente lo pidió. Una respuesta aprobada llega al
    cliente de una vez, también en formato streaming.
  - **`sintesis`** (el modo por defecto en la petición). Todos responden en paralelo, sin streaming y sin llamar a
    herramientas (`tool_choice: "none"`). El sintetizador (por defecto, el primero) escribe la respuesta final con
    streaming y herramientas. Si el sintetizador estaba en el panel, recibe su borrador como su turno anterior y
    solo los borradores de los demás. Por defecto, el panel solo trabaja en los turnos del usuario: un turno que
    sigue a un resultado de herramienta va directo al sintetizador (`every_turn: true` cambia esto).
  - **Ahorro de tokens en los dos modos:** las instrucciones y los borradores van al final de la conversación,
    nunca al principio. Así la caché de prefijo del backend (motor local, DeepSeek, Anthropic) reutiliza la
    conversación que ese mismo modelo acaba de leer. Además, de los borradores se quitan los bloques `<think>`.
  - Si no responde ningún modelo, el router devuelve un 502 `fusion_panel_failed`.

**¿Compensa?** `scripts/bench_fusion.py` lo mide. Envía tareas con respuesta comprobable
(`scripts/bench_fusion_tareas.jsonl`) a cada modelo por separado, en `revision` (en los dos órdenes) y en
`sintesis`. Después compara aciertos, tiempo y llamadas, y cuenta cuántos fallos de un modelo arregla la fusion y
cuántos aciertos estropea. Las peticiones llevan `X-OmniLLm-Confidencial: 1`, así que nunca llegan a una API
pública. Con un solo modelo mide la autorrevisión (`revision:a→a`). Usa una clave propia para el banco: así su
consumo se ve aparte en la página de Uso.

```bash
.venv/bin/python scripts/bench_fusion.py --modelo omnillm --dificiles --salida bench.json
```

Si `OMNILLM_KEY` no está definida, el script pide la clave sin mostrarla en pantalla. Con `--dificiles` usa 35 tareas
más duras: cálculo de muchos pasos, combinatoria, fechas con husos horarios, acertijos y trazas de código.
Cada respuesta la calcula `scripts/gen_bench_fusion_dificiles.py`, no una persona. Si un modelo acierta casi
todo en solitario, la fusion no tiene margen para mejorar: hacen falta tareas en las que falle a menudo.

**Rutas guardadas.** El administrador las crea en la página Router, en «Rutas compuestas». Cada una aparece en
`GET /v1/models` como `fallback/<id>` o `fusion/<id>`, con su descripción y sus modelos en
`omnillm.route`. Cualquier agente la usa como un modelo más, sin campos extra: OpenCode, Claude Code…
También se gestionan por API: `GET /api/gateway/routes`, `PUT` y `DELETE /api/gateway/routes/<id>`.

**En la petición.** Para probar o para scripts, las opciones van en un campo con el nombre del tipo. El router quita
ese campo antes de enviar nada al backend:

```json
{"model": "fallback", "fallback": {"models": ["local/qwen4", "empresa/llama-70b"]}, "messages": [...]}
{"model": "fusion",
 "fusion": {"models": ["local/qwen4", "empresa/llama-70b"], "mode": "revision"},
 "messages": [...]}
```

Cada ruta lleva entre 2 y 8 modelos, y una ruta no puede contener otra.

- **NDA:** todos los modelos se resuelven antes de la primera llamada. En una petición confidencial, uno solo en un
  backend público hace que la petición entera reciba un 403, aunque vaya el último de la lista. Un cliente NDA solo ve
  en `/v1/models` las rutas cuyos modelos son todos privados.
- **Modelos no disponibles:** un modelo que ahora no se puede enrutar (el motor local apagado, un modelo borrado) se
  salta y se avisa en la cabecera de la respuesta.
- **Consumo:** cada llamada es una fila del registro de uso, con su modelo, backend y coste. La columna API lleva
  `·fallback`, `·fallback:fallido`, `·fusion:panel`, `·fusion:sintesis`, `·fusion:directo`, `·fusion:resolutor`,
  `·fusion:revisor` o `·fusion:correccion`.
- **Cabeceras:** `X-OmniLLm-Fallback` (el modelo que respondió) y `X-OmniLLm-Fallback-Saltados`; `X-OmniLLm-Fusion` (los
  modelos que han trabajado en la respuesta), `X-OmniLLm-Fusion-Fallidos` y `X-OmniLLm-Fusion-Paso` (`panel`,
  `directo`, `aprobado`, `corregido`, `herramientas` o `sin-revision`).
- Los ids de backend `fusion` y `fallback` están reservados.

## Backends: privados y públicos

Cada backend es **privado** (un servidor bajo tu control: este equipo, tu LAN, tu empresa) o **público** (una API
de terceros). La página Router ofrece **plantillas** con unos 225 proveedores, sacadas del registro de OmniRoute, y
los servidores locales habituales (Ollama, llama.cpp, LM Studio, vLLM). Al elegir una se rellenan:

- la URL base;
- el formato de la API;
- las cabeceras;
- los modelos;
- la ventana de contexto;
- la opción *reenviar `reasoning_content`*, que necesitan los modos de razonamiento de DeepSeek y otros.

La URL base se guarda **tal como la documenta el proveedor**, porque unos incluyen `/v1` y otros no.

Un backend solo es privado si su dirección lo es (este equipo, una red privada o `OMNILLM_PRIVATE_HOSTS`) y si él mismo
no reenvía a la nube: eso el router no puede verlo. A uno privado va siempre directamente, aunque el equipo tenga
un proxy (`HTTP_PROXY`, el del sistema en Windows y macOS); a uno público, por el proxy si lo hay.

La clave guardada solo se manda al servidor para el que se escribió: si cambias el host o el puerto de un backend o de
un motor de contexto, hay que escribirla otra vez (salvo en este mismo equipo).

Del catálogo quedan fuera, a propósito, los proveedores que solo se usan con el inicio de sesión de una cuenta de
consumo o con cookies de una web (ChatGPT web, Copilot web…): usarlos desde un router de terceros incumple sus
condiciones.

Para regenerar el catálogo desde una copia de OmniRoute:

```bash
python scripts/sync_omniroute_catalog.py <copia de OmniRoute>
```

El script lee el registro como texto, sin ejecutarlo.

## Clientes, claves y NDA

- Cada cliente tiene **su propia clave** (`omk_…`). Se muestra una sola vez y solo se guarda su huella. El router
  la acepta como `Authorization: Bearer` o como `x-api-key`.
- La clave de cada backend la pone el router: el cliente nunca la ve y su clave nunca llega al backend.
- Un cliente marcado **NDA** solo llega a backends privados, pida lo que pida. Cualquier cliente puede marcar una
  petición como confidencial con la cabecera `X-OmniLLm-Confidencial: 1`, que solo endurece, nunca relaja: vale por
  «sí» cualquier valor que no sea vacío, `0`, `false`, `no` u `off`, y si llega repetida basta con que uno lo sea (dos
  `X-OmniLLm-Project` distintas también la hacen confidencial). El router la añade a lo que manda a un backend
  privado, por si es otro router.
- Una petición confidencial hacia un backend público recibe un **403**: no hay alternativa automática hacia la nube.
- En la Plataforma, las personas y los programas no tienen clave `omk_`: son cuentas de la Plataforma, con su clave
  `plk_…`, y llegan por la pasarela. Las `omk_` que quedan son las internas (`microharness`, `asesor`) y las antiguas,
  que solo valen desde este equipo.

## Conectar los agentes

> En la Plataforma los agentes no se conectan al router: usan la pasarela con la clave de su cuenta (Inicio →
> «Conectar un agente», o el README de la Plataforma, «Conectar un agente desde otro equipo»). Esta sección es para
> OmniLLm suelto.

Activa el router en la página Router y crea un cliente para cada agente.

- **OpenCode y DeepSeek Harness:** con el router activo, los botones del Monitor «Configurar en OpenCode» y
  «Configurar en DeepSeek Harness» los apuntan al router. Cada uno recibe su propia clave y el modelo `omnillm`.
- **Claude Code:** basta con variables de entorno, sin tocar su configuración:

  ```bash
  export ANTHROPIC_BASE_URL=http://127.0.0.1:7870
  export ANTHROPIC_API_KEY=omk_…           # la clave del cliente
  export ANTHROPIC_MODEL=omnillm
  export ANTHROPIC_DEFAULT_HAIKU_MODEL=omnillm ANTHROPIC_DEFAULT_SONNET_MODEL=omnillm ANTHROPIC_DEFAULT_OPUS_MODEL=omnillm
  claude
  ```

  Las variables `*_HAIKU/SONNET/OPUS_MODEL` hacen que las tareas internas de Claude Code también usen tu modelo.

- **Cualquier cliente compatible con OpenAI:** base URL `http://127.0.0.1:7870/v1`, la clave del cliente y el
  modelo `omnillm`.

## Dentro de la Plataforma (modo servicio)

Cuando la Plataforma arranca OmniLLm (`OMNILLM_SERVICE=1`), el router es interno: nadie de fuera lo llama a él. Los
programas y los demás equipos usan la API de la pasarela de la Plataforma (`/v1/*`, en `http://127.0.0.1:7860` y en
`https://<IP>:7443`) con la clave `plk_…` de su cuenta; la pasarela autentica la cuenta y reenvía la petición al
router. El modo se lee del entorno una sola vez (`service_mode_from_env()`) y se pasa como parámetro a lo demás
(`create_gateway_app(..., service=True, router_token=…)`, `ProcessManager(..., service=True)`…). OmniLLm suelto
sigue como siempre, salvo lo marcado «siempre» al final.

**El router solo escucha en este equipo.**

- Al arrancar, si `gateway.json` tenía otro host o nombres permitidos, se cambian a `127.0.0.1` y `[]` antes de abrir
  el puerto, con un aviso en el registro.
- `PUT /api/gateway/config` con otro host o con nombres → 400: «En la Plataforma el router solo escucha en este
  equipo; los demás entran por la pasarela».
- Solo acepta `Host` de loopback (los nombres del propio equipo valen solo en OmniLLm suelto).
- La página Router no muestra puerto, host, nombres ni «Copiar URL», sino «Router interno: los programas y los demás
  equipos entran por la pasarela de la Plataforma con la clave de su cuenta».

**Rama de confianza** (en `authenticate()`). Solo existe en modo servicio y con `OMNILLM_ROUTER_TOKEN` de 32
caracteres o más: un token de cada arranque que genera la Plataforma y que solo conoce su pasarela. No es el token de
gestión de OmniLLm (`OMNILLM_INTERNAL_TOKEN`), que nunca se manda a este puerto. La pasarela envía:

| Cabecera | Valor |
|---|---|
| `X-Plataforma-Token` | `OMNILLM_ROUTER_TOKEN` |
| `X-Plataforma-Cuenta` | El nombre de la cuenta, que debe ser un id válido tal cual (sin normalizar) |
| `X-Plataforma-NDA` | `1` o `0`: la marca NDA de la cuenta |
| `X-Plataforma-Proyectos` | Sus proyectos: `*` (todos), ids separados por comas o vacío (ninguno) |

- Si llega cualquiera de ellas sin la rama, con otro token (`hmac.compare_digest`) o con un valor que no vale (cuenta
  que falta, repetida, que no es un id o que es `microharness` o `asesor`; NDA que no es `0`/`1`; proyectos
  inválidos) → 401, sin probar ninguna clave `omk_`.
- Si todo vale, la petición es de un cliente que no se guarda: `GatewayClient(id=cuenta, name=cuenta, person=cuenta,
  nda=…, ck_projects=…)`. Nunca se mezcla con una clave `omk_` ni con un cliente guardado del mismo id.
- Un proyecto pedido con `X-OmniLLm-Project` que la cuenta no tiene se trata como confidencial sin consultar al hub,
  con la misma respuesta para cualquier nombre no permitido: así no se averigua qué proyectos existen. También el que
  el hub no conoce y el que no es un id: un error al escribirlo no deja pasar un proyecto NDA.
- El registro de uso anota la cuenta como cliente y como persona.
- Sin esas cabeceras, la clave `omk_` de siempre: el agente de la consola (`microharness`), el Asesor (`asesor`) y las
  claves antiguas de los programas de este equipo que llamen al router directamente.

**Los motores también solo escuchan en este equipo.**

- `start_engine` lanza siempre en `127.0.0.1` y sin acceso externo; `/api/engines/start` y `/preview` dan 400 si se
  pide otro host o acceso externo. Un preset de Strata queda en `127.0.0.1`, con `--access local --api-key-env
  STRATA_API_KEY` al final de la orden.
- Cada lanzamiento lleva una **clave interna** nueva (`secrets.token_urlsafe(32)`; la que mande la interfaz se
  ignora). La usan el router, el chat y la telemetría, y nunca se devuelve: `/api/engines/status`, `/start` y `/stop`
  dan `api_key: ""`. Ollama no admite clave: queda en loopback sin ella, y `plataforma doctor` lo avisa.
- Al arrancar OmniLLm, un motor que ya estaba en marcha y escucha fuera de loopback se para: «Se ha parado el motor
  anterior: escuchaba en la red. Vuelve a lanzarlo desde el Lanzador.» Uno en loopback sin clave interna se adopta,
  con el aviso «Relánzalo para que su clave sea interna».
- Un motor lanzado que resulta escuchar en la red se para en cuanto contesta, escriba lo que escriba en su consola.
- «Configurar OpenCode / DeepSeek Harness» → 409: «En la Plataforma conecta tus agentes con la clave de tu cuenta
  (Inicio → Conectar un agente)».
- La interfaz oculta lo que abriría la red: la URL del motor y la pastilla «LAN» de la barra superior, los botones
  «Configurar», la tarjeta «Conectar clientes externos» del Monitor y, en el Lanzador, el bloque «Acceso de red» y la
  clave. La página de usuarios del router remite a Plataforma → Cuentas, con las claves antiguas en solo lectura, y un
  motor adoptado sin clave interna se avisa.

**Siempre, también en OmniLLm suelto:**

- `extra_args` no puede abrir un motor a la red ni tocar su clave: se rechaza cualquier `--flag` (sin distinguir
  mayúsculas ni `_`/`-`, con o sin `=valor`) que sea, o abrevie con tres letras o más, `--host`, `--port`,
  `--listen`, `--access`, `--api-key`, `--api-key-env`, `--no-api-key`, `--new-key`, `--show-key`, `--log-file` o
  `--trust-remote-code`, y un `--set` que toque host, listen, access o api-key.
- El entorno de cada motor sale limpio (`backend/services/engine_env.py`): sin `OMNILLM_*`, `MICROHARNESS_*`, `CK_*`,
  `ASESOR_*`, `PLATAFORMA_*`, `*_INTERNAL_TOKEN` ni claves de proveedores de la nube (se conservan `HF_TOKEN`,
  `HUGGING_FACE_HUB_TOKEN`, `OPENAI_BASE_URL` y `AZURE_OPENAI_ENDPOINT`). La clave del propio motor, `PATH`, CUDA y
  ROCm se conservan.
- La telemetría manda la clave del motor solo a `/metrics`, y no hasta que el motor está en marcha (`running`).
- Un motor no pasa a `running`, el estado en que se usa con su clave, hasta comprobar que quien contesta en su puerto
  es él. Si ya no hay un proceso de OmniLLm que vigilar (Strata en segundo plano, un motor adoptado) se comprueba en
  cada consulta de salud, cada 1,5 s; si lo hay, con la primera respuesta, tras cada consulta sin ella y cada 30 s. Si es
  otro programa: «En el puerto del motor escucha otro programa: no se usa».
  macOS no dice quién escucha: allí solo se nota si el proceso lanzado ha terminado.

## Contexto del proyecto (Context Kernel)

Si un cliente tiene asignado un proyecto de **Context Kernel**, el
router añade a cada turno del usuario el contexto de ese proyecto y, si se pide, sus requisitos y su perfil
técnico. Sigue el contrato de Context Kernel (`spec/ecosistema.md`, v0.1):

- **Una consulta por turno del usuario**, con sus propias palabras. El bloque va **al principio del mensaje del
  usuario, nunca en el de sistema**, para no invalidar la caché del prompt. En los pasos siguientes del mismo
  turno se reenvía el mismo bloque sin volver a consultar.
- **Tamaño:** ~12 % de la ventana del modelo de destino.
- **Contenido:** de cada nota llegan su id, sección, origen, citas y **avisos** (generada por IA, en revisión,
  desfasada…), para que el modelo sepa qué es fiable y lo cite. Unas especificaciones no válidas se dicen.

### Motores de Context Kernel

Hacen falta uno o dos motores en modo solo lectura:

```bash
# Motor normal
CK_HUB_DB_PATH=… CK_HTTP_TOKEN=… context-kernel --project multi --transport streamable-http --read-only --port 8766
# Motor confidencial, para proyectos NDA
CK_HUB_DB_PATH=… CK_HTTP_TOKEN=… CK_CONFIDENTIAL=1 CK_CONFIDENTIAL_CLIENTS=omnillm-router \
  context-kernel --project multi --transport streamable-http --read-only --port 8767
```

En la tarjeta «Contexto del proyecto» de la página Router:

1. Pon las URL (`http://127.0.0.1:8766/mcp`…) y sus tokens.
2. Prueba un proyecto.
3. En la tabla de clientes, asigna a cada uno su proyecto.

**Proyectos NDA:** se sirven solo desde el motor confidencial, a clientes NDA y hacia backends privados. Se
comprueba antes de consultar nada. Cualquier respuesta `[confidencial]` del motor es un rechazo, nunca «seguimos
sin contexto».

**Peticiones NDA sobre un proyecto normal:** su texto tampoco va al motor normal, que puede usar embeddings de la nube.
Las atiende el confidencial si el proyecto usa embeddings `hash`, `local` u `omnillm`; si usa `auto` o un proveedor de
la nube, siguen sin contexto y la respuesta lo dice en `X-OmniLLm-Contexto: sin-motor-local`. Para que lo tengan, cambia
los embeddings del proyecto en Context Kernel → Ajustes.

## Consumo: tokens y coste por persona y proyecto

Cada petición que atiende el router deja una fila en `gateway_usage.db` (SQLite, en la carpeta de datos de OmniLLm):
la clave, la **persona** a la que pertenece, el **proyecto**, el modelo, el backend, su privacidad, el estado, la
duración, los tokens de entrada, de caché y de salida, y el **coste**. Nunca el texto.

- **Persona**: un campo de cada clave (`person`, en Clientes); una persona puede tener varias claves. En la
  Plataforma, una petición que llega por la pasarela anota su cuenta como cliente y como persona.
- **Proyecto**: el `ck_project` de la clave o, si no tiene, el que el agente indique en la cabecera
  `X-OmniLLm-Project` (un id simple: letras, dígitos y `._:/-`, hasta 80 caracteres).
  MicroHarness la envía en cada turno con el proyecto del chat (el elegido en él, si es uno, o el del hub cuyo
  repositorio contiene su workspace), y solo a los routers de OmniLLm: una API externa nunca recibe el nombre.
- **Tokens**: los que informa el backend, en su formato (OpenAI: `usage`, también en el último trozo de un stream con
  `stream_options.include_usage`; Anthropic: `message_start` y `message_delta`). Un stream sin uso cuenta sus trozos
  como tokens de salida y estima la entrada (~4 caracteres por token); esas filas van marcadas `estimated`. Una
  respuesta que se corta a la mitad (el cliente cuelga o falla el backend) también se anota, con lo que llegó a salir y
  `·cortada` en la columna API.
- **Coste**: con la tarifa del backend en ese momento (`tariff`: por millón de tokens de entrada, de caché y de
  salida, y por hora de uso). Un backend externo lleva su precio de lista; el motor local, una tarifa interna
  (`PUT /api/gateway/usage/settings`: la hora de su GPU o un precio por token) para comparar su uso con el de pago.
  Cambiar una tarifa no recalcula las filas pasadas. Una petición rechazada o fallida no cuesta nada.
- `GET /api/gateway/usage?group_by=person,project&since=AAAA-MM-DD&until=AAAA-MM-DD` agrupa por persona, proyecto,
  clave, modelo, backend, día o mes (filtros `person`, `project`, `client`, `model`, `backend`), y
  `GET /api/gateway/usage.csv` exporta una fila por petición. Las dos viven en la API de gestión, que sólo atiende a
  este equipo. La página Router lo muestra en «Consumo».
- Un fallo al escribir el registro nunca hace fallar la petición: queda en el log.

### Límites por cuenta

Para que un bucle o una clave robada no se queden con todo el router:

- **Peticiones a la vez:** 16 por cuenta (64 las claves internas de la Plataforma, que usan todos los de la consola).
  Las siguientes esperan su turno hasta 120 s; pasado ese tiempo, o con más de 4 en espera por hueco, reciben un 429
  con `Retry-After`. Se cambian en `limits` con `PUT /api/gateway/config`: en `per_account` e `internal`, 0 = sin
  límite; en `wait_s`, 0 = no esperar (429 en cuanto no hay hueco). Contar tokens
  (`/v1/messages/count_tokens`) también ocupa un hueco.
- **Gasto máximo al día:** por cuenta y de todo el router, en «Consumo» (`daily_cost_per_account` y
  `daily_cost_total`). Sin límite hasta que se pone. Al llegar, 429 `cost_limit` hasta la medianoche. Cuenta las
  peticiones que ya han acabado, así que puede pasarse por las que estén en marcha. Las claves internas solo cuentan
  para el total.
- **Tamaño:** 32 MB por petición y 512 caracteres para el nombre del modelo.

## Lo que guarda y lo que no

- `gateway.json` (en la carpeta de datos de OmniLLm) guarda la configuración, los backends y los clientes, sin
  ninguna clave.
- Las claves de los backends y los tokens de Context Kernel van al almacén de secretos del sistema.
- La actividad reciente (en memoria, las últimas 200) y el registro de consumo (`gateway_usage.db`) solo guardan
  metadatos: cliente, persona, proyecto, modelo, backend, privacidad, contexto, estado, duración, tokens y coste.
  **Nunca** guardan el contenido de los prompts ni de las respuestas.

## Limitaciones actuales

- Dentro de la Plataforma solo escucha en este equipo (loopback): los demás equipos entran por la pasarela de la
  Plataforma, con HTTPS y la clave de su cuenta. En OmniLLm suelto, servir a otros equipos con TLS llegará con la red
  de modelos compartidos (#24).
- Aún no habla el formato nativo de Gemini ni la API Responses de OpenAI.
- Las herramientas de servidor de Anthropic (búsqueda web…) se descartan cuando el backend no es Anthropic.
