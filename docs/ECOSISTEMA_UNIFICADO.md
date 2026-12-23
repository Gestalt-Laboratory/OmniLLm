# Arquitectura del Ecosistema Unificado y Hoja de Ruta

Documento maestro de diseño técnico y plan de convergencia del ecosistema federado compuesto por **OmniLLm**, **MicroHarness** y **Context Kernel**.

- **Contrato abierto de referencia:** [`context-kernel/spec/ecosistema.md`](../../context-kernel/spec/ecosistema.md) (`v0.1`)
- **Integración vigente OmniLLm ↔ MicroHarness:** [`ARQUITECTURA_MICROHARNESS.md`](ARQUITECTURA_MICROHARNESS.md)
- **Router y etapa de contexto:** [`ROUTER.md`](ROUTER.md)

---

## 1. Resumen Ejecutivo y Diagrama de Arquitectura

El objetivo es consolidar cuatro repositorios/workspaces con capacidades complementarias y solapamientos parciales en **una plataforma federada de tres capas**, sin código duplicado y con aislamiento estricto para proyectos confidenciales (NDA):

1. **Plano de Inferencia, Enrutamiento y Shell (`OmniLLm`):** único lanzador de escritorio, orquestador de motores locales, router unificado OpenAI/Anthropic (`:7870`) y supervisor de servicios locales.
2. **Plano de Memoria, Gobernanza y Sesiones (`context-kernel`):** motor híbrido RAG + KAG + CAG (`engine/`), ingesta determinista (`ingest/`), hub multi-agente (`hub/`), especificación abierta (`spec/`) y puente externo `opencode-bridge`.
3. **Plano Agéntico y Workflows Deterministas (`MicroHarness`):** motor único de ejecución agéntica (modo `light` y modo `strict` gobernado por fases/estándares/requisitos) más un motor opcional de grafos DAG deterministas (`DAG` + `SemanticEnvelope` v0.3) extraído de `IA/Gestalt-Engine`.

```mermaid
flowchart TD
    Shell["OmniLLm Desktop Shell (App única de escritorio)"]
    Engines["Motores Locales (Basalt, Strata, llama.cpp, vLLM, Ollama)"]
    Router["OmniLLm Router (:7870 OpenAI + Anthropic)"]
    AgentUI["MicroHarness UI (?embedded=1 / CLI / Standalone)"]
    AgentCore["MicroHarness Core (Modo light + Modo strict)"]
    WorkflowDAG["Motor DAG + SemanticEnvelope v0.3"]
    CKHub["ck-hub serve (Sesiones, Proyectos, Requisitos, Standards)"]
    CKNormal["context-kernel MCP Normal (:8766 --read-only)"]
    CKNDA["context-kernel MCP Confidencial (:8767 CK_CONFIDENTIAL=1)"]
    Bridge["opencode-bridge (Claude Code / OpenCode)"]
    Cloud["Backends Públicos / Nube"]
    Private["Backends Privados (Local / LAN / Empresa)"]

    Shell --> Engines
    Shell --> Router
    Shell --> AgentUI
    Shell --> CKHub
    Shell --> CKNormal
    Shell --> CKNDA

    AgentUI --> AgentCore
    AgentCore --> WorkflowDAG
    AgentCore -->|"Inferencia y contexto de turno"| Router
    AgentCore -->|"MCP + hub_record_turn / Handoff"| CKHub
    AgentCore -->|"Consultas y escrituras vault"| CKNormal
    AgentCore -->|"Solo si modo NDA local"| CKNDA

    Router -->|"Clientes normales"| CKNormal
    Router -->|"Solo cliente NDA + backend privado"| CKNDA
    Router -->|"Peticiones no NDA"| Cloud
    Router -->|"Peticiones NDA o locales"| Private
    Private -.-> Engines

    Bridge -->|"bridge-state.json + MCP"| CKHub
    Bridge -->|"MCP"| CKNormal
    Bridge -->|"Solo local + NDA"| CKNDA
```

> **Frontera NDA:** cualquier proyecto marcado `confidential` o cliente `nda` solo puede enrutarse hacia backends `privado` y consultar el motor `CK_CONFIDENTIAL=1` con embeddings `hash`, `local` u `omnillm`. El texto de una petición confidencial tampoco va al motor normal: si el confidencial no puede atenderla, sigue sin contexto. Toda denegación con `[confidencial]` falla cerrado (`HTTP 403` en router; bloqueo de lecturas del turno en el harness).

---

## 2. Registro de Decisiones de Arquitectura (ADR)

### ADR-01 — Arquitectura federada con contrato único frente a monorepo
> **Sustituido en parte por ADR-05:** la federación de tres repos se mantiene, pero el shell y la supervisión pasan de `OmniLLm` a la Plataforma.

- **Decisión:** Mantener tres repositorios independientes (`OmniLLm`, `MicroHarness`, `context-kernel`) vinculados por un contrato abierto versionado (`context-kernel/spec/ecosistema.md`) y por mecanismos de empaquetado/submódulo sin copia de fuentes.
- **Justificación:** `OmniLLm` ↔ `MicroHarness` ya operan con éxito bajo este patrón (`external/MicroHarness` + `backend/harness_loader.py` + `MicroHarness-runtime-*.tar.gz`), preservando ciclos de release independientes y suites de CI separadas.

### ADR-02 — Consolidación en `MicroHarness` + shell `OmniLLm` (retirada de `dsh` y `desktop/`)
- **Decisión:** Portar a Python dentro de `MicroHarness` la gobernanza estricta de `context-kernel/harness` (`phase-machine`, `context-gate`, `standards-guard`, `token-budget`, `audit-recorder`) y la integración nativa con `ck-hub`. Retirar de forma progresiva la dependencia operativa de `@deepseek-ai/dsh` (`preset-strict`) y la app Tauri `context-kernel/desktop/`, conservando `opencode-bridge` para Claude Code y OpenCode.
- **Justificación:** Elimina mantener dos harnesses (Python vs TypeScript/`dsh`) y dos aplicaciones de escritorio (WebKit/PyInstaller en `OmniLLm` vs Tauri en `context-kernel/desktop/`), concentrando la experiencia en una única interfaz.

### ADR-03 — Extracción selectiva del patrón `DAG` + `SemanticEnvelope` de `IA/Gestalt-Engine`
- **Decisión:** Incorporar únicamente el patrón de grafo acíclico determinista (`DAGValidator`, `WorkflowEngine`, `DAGSnapshot` para `human_review`) y el contrato tipado `SemanticEnvelope` (actualizado a `v0.3.0`) dentro de `MicroHarness` (`micro_harness/workflows/`), prescindiendo de CrewAI y retirando `IA/Gestalt-Engine` como runtime independiente.
- **Justificación:** Aporta orquestación multi-paso auditable, reintentos con *circuit breaker* y asimetría de modelos sin duplicar servidores MCP ni arrastrar dependencias acopladas a migración `.NET`.

### ADR-04 — Exclusión de `IA/finetune-coder` y `IA/Middleware` del núcleo horizontal
- **Decisión:** Mantener `IA/finetune-coder` y `IA/Middleware` fuera del núcleo horizontal del ecosistema.
- **Justificación:** `finetune-coder` es una fábrica de modelos offline cuyo producto final (archivos GGUF / Modelfile) ya es consumido directamente por `OmniLLm`. `Middleware` es un vertical especializado de migración `.NET Framework → .NET 10` (Roslyn + Sandbox Windows) que, de necesitar integrarse en el futuro, puede conectarse como servidor MCP o flujo vertical sin acoplar el núcleo general.

### ADR-05 — Plataforma: un repositorio nuevo que compone los tres (2026-12-17)
- **Decisión:** Crear la **Plataforma** (nombre provisional, `Plataforma/`). Es un repositorio que compone `OmniLLm`, `MicroHarness` y `context-kernel` sin copiar su código, y es dueño del shell de escritorio, de una pasarela única (`:7860`) con la UI unificada, del supervisor de todos los servicios, de la configuración y los secretos comunes, de `platform.lock` y del instalador.
  - `OmniLLm` pasa a ser un servicio de inferencia y router, y conserva su modo independiente.
  - La UI de Context Kernel es la de `MicroHarness`: la `ContextKernelPage` de OmniLLm no se integra, y `ck_manager.py` sirve de referencia para el supervisor de la Plataforma.
  - Se despliega primero como app local y queda preparada para un servidor multiusuario.
- **Justificación:** OmniLLm no puede ser a la vez un componente y el shell de los demás. Hoy importa MicroHarness en su proceso y duplica la supervisión del hub que ya hace MicroHarness, y Context Kernel necesita sus propios entornos `uv`.
- **Referencias:** `Plataforma/docs/ARQUITECTURA.md` (diseño y fases) y `context-kernel/spec/ecosistema.md` §1 y §4 (contrato revisado).

---

## 3. Mapa de Responsabilidades por Repositorio

| Dominio funcional | Repositorio propietario | Rutas actuales / destino |
|---|---|---|
| Motores locales, presets, sonda VRAM/RAM, telemetría y HF Hub | **`OmniLLm`** | `backend/engines/`, `backend/services/{hf_service,model_probe,model_scanner,process_manager,telemetry}.py`, `frontend/src/pages/{Dashboard,Launcher,Models,Hub}Page.tsx` |
| Router OpenAI/Anthropic, aislamiento NDA y etapa de contexto | **`OmniLLm`** | `backend/gateway/{app,ck_client,context_stage,management,models,routing,store,translate}.py`, `frontend/src/pages/RouterPage.tsx` |
| Supervisión del ciclo de vida de `MicroHarness` y `context-kernel` | **`OmniLLm`** | `backend/harness_loader.py`, `backend/main.py`, *(Fase 1)* `backend/services/ck_manager.py`, `frontend/src/pages/ContextKernelPage.tsx` |
| Núcleo agéntico, herramientas nativas, browser CDP, *skills*, MCP, permisos, secretos y `LocalOnlyMiddleware` | **`MicroHarness`** | `micro_harness/{engine,tools,browser,skills,mcp_client,permissions,prompts,providers,router,secrets,sessions,local_only,updater}.py`, `frontend/` |
| Gobernanza estricta en Python (`phase-machine`, `context-gate`, `standards-guard`, verificación, auditoría) | **`MicroHarness`** | *(Fase 3)* `micro_harness/governance/` |
| Motor de workflows deterministas (`DAG` + `SemanticEnvelope` v0.3) | **`MicroHarness`** | *(Fase 4)* `micro_harness/workflows/` |
| Especificación abierta y contratos v0.1 | **`context-kernel`** | `spec/{ecosistema.md,mcp_contract.md,frontmatter.schema.json,session.schema.json,session_hub.md,project.schema.json,standards.md,requirements.md,vault_conventions.md}` |
| Motor híbrido RAG/KAG/CAG, ingesta y hub multi-agente | **`context-kernel`** | `engine/src/context_kernel/`, `ingest/src/context_kernel_ingest/`, `hub/src/context_kernel_hub/` |
| Puente externo para Claude Code y OpenCode | **`context-kernel`** | `harness/packages/opencode-bridge/` (en Fase 5, desacoplado de `@deepseek-ai/dsh`) |
| Artefactos en transición hacia retirada | **`context-kernel`** / **`IA`** | `context-kernel/desktop/`, `context-kernel/harness/packages/preset-strict/`, `IA/Gestalt-Engine/` |

---

## 4. Hoja de Ruta Ejecutable por Fases

### Fase 0 — Contrato y Arquitectura Base *(Completada)*
- **Repositorios:** `context-kernel`, `OmniLLm`.
- **Entregables:**
  - `context-kernel/spec/ecosistema.md` (contrato abierto v0.1, alineando `§2–§3` con `backend/gateway/ck_client.py` y `backend/gateway/context_stage.py`).
  - `context-kernel/.agent/context/project_map.md` actualizado con `spec/ecosistema.md`.
  - `OmniLLm/docs/ECOSISTEMA_UNIFICADO.md` (este documento).
- **Criterio de salida:** `ck-hub sync-rules --check` y tests de `engine` (`test_engine.py`, `test_confidential.py`) en verde.

---

### Fase 1 — `context-kernel` gestionado desde `OmniLLm` *(Completada)*
- **Objetivo:** Que `OmniLLm` lance, supervise, configure y muestre `ck-hub` y los motores MCP normal/confidencial de `context-kernel` sin arranque manual en consola.
- **Repositorios:** `OmniLLm` (principal) y `context-kernel` (ajustes menores de healthcheck/CLI si hiciera falta).
- **Cambios previstos:**
  1. Crear `OmniLLm/backend/services/ck_manager.py` para supervisar el ciclo de vida de tres procesos locales gestionados:
     - `ck-hub serve` (API local y gestor de proyectos/sesiones/vault).
     - Motor MCP normal (`--project multi --transport streamable-http --read-only`, puerto por defecto `8766`).
     - Motor MCP confidencial (`--project multi --transport streamable-http --read-only` con `CK_CONFIDENTIAL=1` y `CK_CONFIDENTIAL_CLIENTS`, puerto por defecto `8767`).
     - Saneamiento de variables de entorno hijas (nunca heredar `CK_CONFIDENTIAL` al hub) y cierre completo del árbol de procesos al salir.
     - Almacenamiento de `CK_HTTP_TOKEN` en el keyring del sistema (`micro_harness.secrets` o `SecretStore` compartido) e inyección automática en `backend/gateway/store.py` (`ContextSettings`).
  2. Exponer endpoints REST `/api/context-kernel/*` en `OmniLLm/backend/main.py` (estado de servicios, arranque/parada, proxy seguro hacia `ck-hub` para proyectos, vault, ingesta, requisitos y sesiones).
  3. Crear la pestaña `OmniLLm/frontend/src/pages/ContextKernelPage.tsx` y registrarla en `OmniLLm/frontend/src/App.tsx` (reemplazando la necesidad de abrir `ck-web-panel` en `dsh`).
- **Verificación y criterios de salida:**
  - Tests de integración en `OmniLLm/tests/` que verifiquen arranque/parada limpia de procesos, auto-configuración de `ContextSettings` en el router y rechazo `403` si un cliente no NDA intenta usar un proyecto confidencial.
- **Dentro de la Plataforma (2026-12-18):** quien arranca OmniLLm puede darle el hub y los motores por el entorno (`backend/gateway/ck_env.py`): `OMNILLM_CK_ENGINE_URL`/`OMNILLM_CK_ENGINE_TOKEN`, `OMNILLM_CK_CONFIDENTIAL_ENGINE_URL`/`OMNILLM_CK_CONFIDENTIAL_ENGINE_TOKEN` y `OMNILLM_CK_HUB_URL`. Con cualquiera de ellas el router usa esos motores (y ese hub para saber qué proyectos son NDA) en lugar de los guardados en `ContextSettings` y el keyring; `ck_manager` no arranca nada ni reescribe esos ajustes, la API los rechaza con `409` y la UI los muestra de sólo lectura. Un motor confidencial fuera de este equipo o de una red privada se descarta: sin él, los proyectos NDA se rechazan. Es lo que hace la Plataforma, que supervisa el hub y los motores. Sin esas variables nada cambia.
- **Página «Context Kernel» de `MicroHarness` embebido (`/api/ck`, 2026-12-18):** OmniLLm monta el router de `micro_harness.ck_hub` (submódulo `external/MicroHarness` en `3862b55`, que lo trae), apuntado al hub que ya gestiona OmniLLm (el de la Plataforma o el de `ck_manager`; `CK_HUB_URL`, y `CK_HUB_AUTOSTART=0` para no arrancar un segundo hub, salvo que quien lanza OmniLLm los dé). Como `/api/context-kernel`, sólo se atiende desde este equipo cuando la UI se abre a la red local.
- **Modo servicio (`OMNILLM_SERVICE=1`) y carpeta de datos (`OMNILLM_DATA_DIR`, 2026-12-18):** la Plataforma arranca OmniLLm como un servicio más: sin su `MicroHarness` dentro (no crea el agente ni monta `/api/agent`, `/api/ck`, `/micro-harness/` ni el actualizador de MicroHarness; la UI quita esa pestaña), porque el agente es el servicio `microharness` de la Plataforma, y sin actualizarse solo al arrancar (la Plataforma fija las versiones). `OMNILLM_DATA_DIR` pone sus ajustes, el router y sus claves de cliente en otra carpeta (la de la Plataforma) por encima de cualquier valor por defecto. Sin esas variables, OmniLLm sigue igual.
- **Ruta base propia de la UI (2026-12-18):** la UI hace todas sus peticiones relativas a la carpeta desde la que se cargó (`frontend/src/base.ts`, Vite con `base: './'`) y lo declara en su HTML (`<meta name="base-path" content="relative">`), así que la Plataforma la sirve bajo `/omnillm/` sin reescribir nada. El MicroHarness embebido se abre con `?api_base=/`, porque OmniLLm sirve su UI en `/micro-harness/` y su API en la raíz. En modo servicio la UI tampoco pregunta por las actualizaciones de MicroHarness. Requiere MicroHarness `8569ab9` o posterior.
- **Tokens internos (2026-12-18):** con `OMNILLM_INTERNAL_TOKEN`, OmniLLm exige `X-Internal-Token` en cada petición, también desde loopback (401 si no): la Plataforma se lo da y lo presenta su pasarela, así que ningún otro programa del equipo llega a su API. Con `OMNILLM_CK_HUB_TOKEN`, su router pregunta al hub con ese token (`Authorization: Bearer`), el que el hub exige con `CK_HUB_TOKEN`. Sin las variables, nada cambia. Requiere MicroHarness `5f08c16` o posterior.
- **Router para otros equipos de la compañía (2026-12-18):** el router puede escuchar en todas las interfaces o en una IP privada de este equipo (nunca en una pública; `management.listen_host_error`) y sólo atiende los `Host` declarados en `allowed_hosts` (su IP o nombre) además de loopback; cada equipo sigue necesitando su clave `omk_…`. `GET /v1/omnillm/client` dice a una clave quién es y si es `nda`: el `MicroHarness` de otro equipo, con el router declarado en sus ajustes (`omnillm_remote_routers`), sólo abre una sesión confidencial con él si su clave es `nda`, porque entonces el router sólo la envía a backends privados. Las peticiones viajan sin cifrar por la red local.

---

### Fase 2 — Integración nativa `MicroHarness` ↔ `context-kernel` / `ck-hub`
- **Objetivo:** Que `MicroHarness` consulte el motor de contexto, registre sus turnos en `ck-hub`, pueda recibir/generar `HandoffBundle` y respete las señales `[confidencial]`.
- **Repositorios:** `context-kernel` (*spec-first*) y `MicroHarness`.
- **Cambios previstos:**
  1. **Spec primero (`context-kernel/spec/`):** añadir `"micro-harness"` al enum `agent` de `spec/session.schema.json` y documentarlo en `spec/session_hub.md`.
  2. **Motor y Hub (`context-kernel`):**
     - Añadir `"micro-harness"` a `LOCAL_CLIENTS` o a la lista documentada de `CK_CONFIDENTIAL_CLIENTS` según corresponda en `engine/src/context_kernel/clients.py` (solo para sesiones locales verificadas).
     - Crear `hub/src/context_kernel_hub/adapters/micro_harness.py` para ingerir sesiones JSONL de `MicroHarness` y registrar el adaptador en `adapters/__init__.py`.
  3. **Harness (`MicroHarness`):**
     - Integrar cliente/configuración de proyecto Context Kernel en `micro_harness/engine.py`, `micro_harness/router.py` y `frontend/src/pages/AgentPage.tsx` (selector de proyecto, envío de `hub_record_turn`, importación de `HandoffBundle` al iniciar sesión).
     - Al recibir `[confidencial]` desde el motor o desde el router, bloquear herramientas de lectura/escritura de archivos durante el turno salvo sesión explícita en modo confidencial con proveedor local en loopback.
- **Verificación y criterios de salida:**
  - `cd hub && uv run pytest` (adaptador y handoff con `"micro-harness"`).
  - `cd engine && uv run pytest tests/test_confidential.py`.
  - Tests en `MicroHarness/tests/` validando registro de turnos y bloqueo ante `[confidencial]`.

---

### Fase 3 — Modo Estricto nativo en `MicroHarness`
- **Objetivo:** Alcanzar paridad funcional en Python dentro de `MicroHarness` con los plugins de gobernanza de `context-kernel/harness` (`openspec/specs/harness/`).
- **Repositorios:** `MicroHarness` (con `context-kernel/openspec/specs/harness/` como especificación de aceptación).
- **Cambios previstos:**
  1. Crear el paquete `micro_harness/governance/`:
     - `phase_machine.py`: ciclo `ENTENDER → PLANIFICAR → EJECUTAR → VERIFICAR → REGISTRAR → DONE`, clasificación `consulta` vs `cambio`, validación de citas a `note_id` recibidos en el turno.
     - `context_gate.py`: compuerta monotónica hasta carga de contexto, confinamiento de escrituras a `scope_files` concretos o `dir/` (rechazando comodines), protección de `openspec/specs/`, `openspec/changes/archive/`, `ck-standards.yml` y manifiestos/lockfiles; mutaciones del vault restringidas a `REGISTRAR`.
     - `standards_guard.py`: lectura de `ck-standards.yml` y validación estática al escribir en `EJECUTAR` (reglas prohibidas, dependencias permitidas y estilos de nombrado).
     - `verification.py`: herramienta `run_verification` ejecutada por el propio harness (nunca autodeclarada por el LLM) sobre las comprobaciones de `ck-standards.yml`; cualquier escritura posterior invalida la verificación.
     - `audit.py`: trazas locales en JSONL por sesión/turno y control de presupuesto (`token-budget` con paso de gracia final).
  2. Añadir `governance_mode: Literal["light", "strict"] = "light"` en `AgentConfig` (`micro_harness/engine.py`), eventos SSE de transición de fase/plan/verificación en `micro_harness/router.py` y su visualización en `MicroHarness/frontend/`.
- **Verificación y criterios de salida:**
  - Suite de tests en `MicroHarness/tests/` que cubra todos los escenarios descritos en `context-kernel/openspec/specs/harness/` y `openspec/specs/confidencialidad/`.

---

### Fase 4 — Motor de Workflows Deterministas (`DAG` + `SemanticEnvelope` v0.3)
- **Objetivo:** Dotar a `MicroHarness` de ejecución declarativa multi-paso auditable y reanudable, portando la base conceptual de `IA/Gestalt-Engine/core/`.
- **Repositorios:** `MicroHarness`.
- **Cambios previstos:**
  1. Crear el paquete `micro_harness/workflows/`:
     - `envelope.py`: `SemanticEnvelope` v0.3 (`NodeMeta`, `WorkspaceState`, `ContextRef`, `NodeExecution`, reintentos).
     - `dag_validator.py`: validación previa determinista (ciclos, dependencias inexistentes, claves obligatorias por tipo de nodo, advertencias de nodos huérfanos).
     - `workflow_engine.py` y `snapshot.py`: ejecución topológica asíncrona, *circuit breaker* por nodo, `WorkflowSuspended` y `DAGSnapshot` persistente en disco para nodos `human_review`.
     - `executors.py` y `telemetry.py`: ejecutores para `tool`, `mcp`, `llm` (enrutando cada nodo al modelo configurado vía `OmniLLm`), `subagent`, `verify`, `condition` y `human_review`.
  2. Integrar los nodos con `context-gate`, `standards-guard` y la política NDA del proyecto (prohibición de backends `publico` y de persistir código/prompts en trazas cuando `confidential == True`).
  3. Exponer endpoints `/api/agent/workflows/*` en `micro_harness/router.py` y vista de ejecución / aprobación humana en `MicroHarness/frontend/`.
- **Verificación y criterios de salida:**
  - Tests de validación DAG, reintentos/fallo permanente, suspensión/reanudación con `DAGSnapshot` y pruebas de aislamiento NDA.

---

### Fase 5 — Desacoplo de `opencode-bridge`, retirada de `dsh`/`desktop/` y empaquetado unificado
- **Objetivo:** Eliminar los artefactos redundantes de transición y entregar un instalador unificado con actualizaciones verificadas.
- **Repositorios:** `context-kernel`, `OmniLLm`, `MicroHarness`, `IA/Gestalt-Engine`.
- **Cambios previstos:**
  1. Desacoplar `context-kernel/harness/packages/opencode-bridge/` de `@deepseek-ai/dsh` (extraer tipos y utilidades compartidas mínimas para que OpenCode y Claude Code sigan usando `bridge-state.json` sin instalar `dsh`).
  2. Deprecar y archivar/retirar `context-kernel/desktop/` (Tauri) y el preset/lanzador de `dsh` (`preset-strict`, `dsh-web-strict.mjs`), documentándolo en `context-kernel/README.md`.
  3. Añadir nota de deprecación en `IA/Gestalt-Engine` señalando la migración de `DAG` + `SemanticEnvelope` hacia `MicroHarness`.
  4. Empaquetar el runtime de `context-kernel` (junto al de `MicroHarness`) en los instaladores de `OmniLLm` (`packaging/`), manteniendo verificación `SHA256SUMS`/Ed25519 para actualizaciones de runtime.
- **Verificación y criterios de salida:**
  - CI verde en los tres repositorios (`context-kernel`, `MicroHarness`, `OmniLLm`).
  - Prueba E2E de `OmniLLm` empaquetado ejecutando: (a) flujo normal con router + `MicroHarness` estricto + `context-kernel`, y (b) flujo NDA completamente sin red (`hash` o `local` + motor local).

---

## 5. Matriz de Riesgos y Mitigaciones

| Riesgo | Impacto | Mitigación |
|---|---|---|
| **Deriva entre `opencode-bridge` (TS) y `MicroHarness` (Python)** | Reglas distintas entre Claude Code/OpenCode y MicroHarness en modo estricto. | Definir fixtures JSON compartidos en `context-kernel/spec/` para transiciones de fase, validación de `scope_files` y análisis de `ck-standards.yml`, validados en CI de ambos repos. |
| **Fugas NDA en snapshots DAG o logs del hub/router** | Exposición involuntaria de código o prompts bajo NDA. | Aplicar filtrado previo (*fail-closed*) en `context_stage.py` y en `workflows/snapshot.py`; en proyectos `confidential`, almacenar solo hashes/IDs en telemetría y exigir backend `privado`. |
| **Bloqueos de `hub.db` o rutas de red (SQLite WAL)** | Errores de concurrencia o denegaciones `[confidencial]` por registro ilegible. | Mantener `indices/<proyecto>/` en disco local (reutilizando `netfs.py` de `context-kernel`), acceso serializado y timeouts explícitos en `ck_manager.py`. |
| **Desfase de versiones entre submódulos/servicios** | Fallos silenciosos entre `OmniLLm`, `MicroHarness` y `context-kernel`. | Declarar rango SemVer compatible en `spec/ecosistema.md` y comprobar handshake/versión de capacidades al arrancar `ck_manager` y `harness_loader`. |
