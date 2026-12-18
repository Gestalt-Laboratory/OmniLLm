# Router de modelos

El router es un **único endpoint** para todos tus agentes y clientes: OpenCode, DeepSeek Harness, Claude Code,
scripts… En lugar de apuntar cada uno a la URL de un motor concreto, todos apuntan al router, y este decide a dónde
va cada petición:

- al **motor que OmniLLm tenga lanzado** (backend `local`);
- a **otra API**, compatible con OpenAI o con Anthropic: tus propios servidores o proveedores en la nube.

Escucha en su propio puerto (por defecto `http://127.0.0.1:7870`), separado de la API de gestión de OmniLLm: por
el router solo pasa inferencia, nunca el lanzamiento de motores, MCP, el agente ni los ajustes.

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
- recuperan las llamadas a herramientas que los modelos locales escriben como texto (XML, DSML…);
- separan `<think>` en razonamiento;
- conservan el *thinking* firmado de Claude entre turnos con herramientas.

## Nombres de modelo

| Nombre | A dónde va |
|---|---|
| `omnillm` (también `default`, `activo`) | El motor lanzado ahora en OmniLLm. No hay que reconfigurar los clientes al cambiar de modelo |
| `local/<modelo>` | El motor local, explícitamente |
| `<backend>/<modelo>` | Ese backend; `<modelo>` se envía tal cual |
| `<modelo>` | El primer backend que lo declare, los privados primero |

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
  petición como confidencial con la cabecera `X-OmniLLm-Confidencial: 1`, que solo endurece, nunca relaja.
- Una petición confidencial hacia un backend público recibe un **403**: no hay alternativa automática hacia la nube.

## Conectar los agentes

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

## Consumo: tokens y coste por persona y proyecto

Cada petición que atiende el router deja una fila en `gateway_usage.db` (SQLite, en la carpeta de datos de OmniLLm):
la clave, la **persona** a la que pertenece, el **proyecto**, el modelo, el backend, su privacidad, el estado, la
duración, los tokens de entrada, de caché y de salida, y el **coste**. Nunca el texto.

- **Persona**: un campo de cada clave (`person`, en Clientes); una persona puede tener varias claves.
- **Proyecto**: el `ck_project` de la clave o, si no tiene, el que el agente indique en la cabecera
  `X-OmniLLm-Project` (un id simple: letras, dígitos y `._:/-`, hasta 80 caracteres).
  MicroHarness la envía en cada turno con el proyecto del chat (el elegido en él, si es uno, o el del hub cuyo
  repositorio contiene su workspace), y solo a los routers de OmniLLm: una API externa nunca recibe el nombre.
- **Tokens**: los que informa el backend, en su formato (OpenAI: `usage`, también en el último trozo de un stream con
  `stream_options.include_usage`; Anthropic: `message_start` y `message_delta`). Un stream sin uso cuenta sus trozos
  como tokens de salida y estima la entrada (~4 caracteres por token); esas filas van marcadas `estimated`.
- **Coste**: con la tarifa del backend en ese momento (`tariff`: por millón de tokens de entrada, de caché y de
  salida, y por hora de uso). Un backend externo lleva su precio de lista; el motor local, una tarifa interna
  (`PUT /api/gateway/usage/settings`: la hora de su GPU o un precio por token) para comparar su uso con el de pago.
  Cambiar una tarifa no recalcula las filas pasadas. Una petición rechazada o fallida no cuesta nada.
- `GET /api/gateway/usage?group_by=person,project&since=AAAA-MM-DD&until=AAAA-MM-DD` agrupa por persona, proyecto,
  clave, modelo, backend, día o mes (filtros `person`, `project`, `client`, `model`, `backend`), y
  `GET /api/gateway/usage.csv` exporta una fila por petición. Las dos viven en la API de gestión, que sólo atiende a
  este equipo. La página Router lo muestra en «Consumo».
- Un fallo al escribir el registro nunca hace fallar la petición: queda en el log.

## Lo que guarda y lo que no

- `gateway.json` (en la carpeta de datos de OmniLLm) guarda la configuración, los backends y los clientes, sin
  ninguna clave.
- Las claves de los backends y los tokens de Context Kernel van al almacén de secretos del sistema.
- La actividad reciente (en memoria, las últimas 200) y el registro de consumo (`gateway_usage.db`) solo guardan
  metadatos: cliente, persona, proyecto, modelo, backend, privacidad, contexto, estado, duración, tokens y coste.
  **Nunca** guardan el contenido de los prompts ni de las respuestas.

## Limitaciones actuales

- Solo escucha en este equipo (loopback). Servir a otros equipos llegará con la red de modelos compartidos (#24).
- Aún no habla el formato nativo de Gemini ni la API Responses de OpenAI.
- Las herramientas de servidor de Anthropic (búsqueda web…) se descartan cuando el backend no es Anthropic.
