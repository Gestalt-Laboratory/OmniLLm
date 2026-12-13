# Arquitectura unificada OmniLLm ↔ MicroHarness

A partir de **OmniLLm `v1.0.4`** y **MicroHarness `v1.0.3` / `v1.0.4`**, se ha eliminado por completo la duplicación del código de MicroHarness dentro de `cobraneeo/OmniLLm`.

**`cobraneeo/MicroHarness`** es ahora la **única fuente de código (*single source of truth*)** para todo el harness agéntico (módulo Python `micro_harness/` + interfaz web `frontend/`), mientras que **OmniLLm** lo integra de forma transparente mediante el submódulo Git `external/MicroHarness`, el cargador dinámico [`backend/harness_loader.py`](../backend/harness_loader.py) y el actualizador independiente de runtime (`/api/updates/microharness/*`).

---

## Verificación de cambios integrados entre repositorios

Todos los cambios realizados previamente por separado en **OmniLLm** y en **MicroHarness** han quedado unificados sin pérdidas en `cobraneeo/MicroHarness`:

### Cambios provenientes del antiguo `micro_harness/` integrado en OmniLLm
- [x] **Secretos y credenciales (`micro_harness/secrets.py`):** almacenamiento en keyring del sistema (con fallback `0o600` `.secrets.json`), migración automática desde JSON en claro y enmascarado completo en respuestas REST (`SecretStore`, `mask_secret`, `redact_secrets_in_text`).
- [x] **Aislamiento de entorno MCP (`micro_harness/mcp_client.py`):** los servidores MCP `stdio` reciben por defecto solo variables seguras (`MCP_SAFE_ENV_KEYS` + `server.env`), con `inherit_env: false` por defecto.
- [x] **Confinamiento del agente y *Workspace Trust* (`micro_harness/tools.py`, `prompts.py`, `engine.py`, `router.py`):** `read`/`list_dir`/`glob`/`grep`/`write`/`edit` validan ruta canónica + symlinks dentro del workspace (y `allowed_paths`); `AGENTS.md`/`CLAUDE.md` requieren aprobación explícita del workspace; aprobaciones interactivas unificadas con `resolve_approval`.
- [x] **Seguridad API local y SPA (`micro_harness/local_only.py`, `__main__.py`):** `LocalOnlyMiddleware` (`Host`, `Origin`, `Sec-Fetch-Site`) y servicio estático confinado al `dist` compilado.
- [x] **Integridad del actualizador (`micro_harness/updater.py`):** verificación obligatoria de `SHA256SUMS` y soporte de firma Ed25519 (RFC 8032 en Python puro).

### Cambios provenientes de `cobraneeo/MicroHarness` (PR `#4` y `v1.0.3`–`v1.0.4`)
- [x] **Navegador nativo vía CDP (`micro_harness/browser.py`, `BrowserPanel.tsx`):** control de Chrome/Edge/Chromium sin dependencias externas, snapshots *Set-of-Marks* (`[1]`, `[2]`...), capturas anotadas y panel lateral en vivo.
- [x] **Sistema de *Skills* (`micro_harness/skills.py`):** herramientas y pestaña UI para crear/editar skills Markdown globales (`.micro_harness/skills/`) y por proyecto (`.microharness/skills/`).
- [x] **Permisos en 3 modos (`micro_harness/permissions.py`):** `strict`, `balanced` (laxo en lecturas) y `allow_all`, con tarjeta interactiva SSE (`permission_request`).
- [x] **Herramientas y UI enriquecida (`micro_harness/tools.py`, `MarkdownView.tsx`, `AgentPage.tsx`):** `list_dir`, `glob` y `grep`, renderizado Markdown con copia de código y subida de imágenes (`/api/agent/uploads`).
- [x] **Modo embebido `?embedded=1` y paquete runtime (`frontend/src/App.tsx`, `packaging/build_runtime_bundle.py`):** interfaz embebida limpia dentro de OmniLLm sin cabecera duplicada, sincronizada por `postMessage` (`omnillm:server-status`), y archivo multiplataforma `MicroHarness-runtime-<version>.tar.gz`.

---

## Mapa de responsabilidades: dónde va cada parte ahora

| Qué necesitas modificar o consultar | Repositorio | Ubicación exacta |
| --- | --- | --- |
| **Motor del agente, sesiones, prompts, MCP, permisos, skills, navegador CDP, secretos, `LocalOnlyMiddleware`, `UpdateManager`** | **`cobraneeo/MicroHarness`** | `micro_harness/*.py` (visible en OmniLLm en `external/MicroHarness/micro_harness/`) |
| **UI del Agente (`AgentPage`, `BrowserPanel`, `MarkdownView`) y modo standalone / `?embedded=1`** | **`cobraneeo/MicroHarness`** | `frontend/` (visible en OmniLLm en `external/MicroHarness/frontend/`) |
| **App de escritorio independiente y CLI de MicroHarness** (`python -m micro_harness`, `.exe` / `.dmg` / `.deb` / `.AppImage`) | **`cobraneeo/MicroHarness`** | `launch_micro_harness.py`, `pyproject.toml`, `packaging/` |
| **Paquete runtime actualizable dentro de OmniLLm** | **`cobraneeo/MicroHarness`** | `packaging/build_runtime_bundle.py` → `MicroHarness-runtime-<ver>.tar.gz` |
| **Motores LLM (Basalt, Strata, llama.cpp, vLLM, Ollama), presets, sonda de compatibilidad, telemetría GPU/RAM, Hugging Face Hub y conectores** | **`cobraneeo/OmniLLm`** | `backend/`, `frontend/src/pages/{Dashboard,Launcher,Models,Hub,Settings}Page.tsx` |
| **Carga transparente del runtime MicroHarness (overlay → bundled → submódulo) e instalador de overlays** | **`cobraneeo/OmniLLm`** | `backend/harness_loader.py`, `backend/__init__.py`, `tests/conftest.py` |
| **Montaje de UI embebida (`/micro-harness/`), rutas `/api/agent/*` y `/api/updates/microharness/*`** | **`cobraneeo/OmniLLm`** | `backend/main.py`, `frontend/src/App.tsx` (iframe), `frontend/src/pages/SettingsPage.tsx` |
| **Instaladores todo-en-uno de OmniLLm (con MicroHarness empaquetado dentro)** | **`cobraneeo/OmniLLm`** | `packaging/OmniLLm.spec`, `.github/workflows/build-installers.yml` |

> **Regla para contribuciones (Issues y PRs):**
> - Cualquier cambio en el **agente/harness** va en **`cobraneeo/MicroHarness`**. Nunca edites copias locales ni vuelvas a crear `micro_harness/` en OmniLLm.
> - Para fijar una nueva versión estable por defecto en el instalador base de OmniLLm, basta con avanzar el puntero del submódulo `external/MicroHarness`. Además, los usuarios con OmniLLm ya instalado recibirán esa actualización automáticamente vía `/api/updates/microharness/*`.

---

## Flujo de resolución en tiempo de ejecución y auto-actualización

```mermaid
flowchart TD
    A["Inicio de OmniLLm (backend/__init__.py)"] --> B["backend/harness_loader.py: resolve_harness_runtime()"]
    B --> C{"¿Existe overlay válido en<br/>DATA_DIR/micro_harness_runtime/active.json?"}
    C -- "Sí y semver(overlay) > semver(base)" --> D["Activar overlay<br/>(micro_harness/ + frontend/dist/)"]
    C -- "No (o base es más reciente)" --> E{"¿Modo empaquetado<br/>(PyInstaller frozen)?"}
    E -- "Sí" --> F["Activar micro_harness_bundled/<br/>incluido en el instalador"]
    E -- "No (código fuente)" --> G["Activar submódulo<br/>external/MicroHarness/"]
    D --> H["sys.path[0] + FastAPI /api/agent + /micro-harness/?embedded=1"]
    F --> H
    G --> H

    U["Arranque / Botón Buscar en Ajustes"] --> V["GET GitHub Releases de cobraneeo/MicroHarness"]
    V --> W["select_runtime_bundle_asset()<br/>MicroHarness-runtime-<ver>.tar.gz"]
    W --> X["Descargar y verificar SHA256SUMS (+ Ed25519)"]
    X --> Y["install_runtime_bundle()<br/>Valida tar sin traversal → versions/<ver>/ + active.json"]
    Y --> Z["Aviso de reinicio limpio para activar la nueva versión"]
```

---

## Flujo de trabajo para desarrolladores

1. **Clonar OmniLLm con el submódulo completo:**
   ```bash
   git clone --recursive https://github.com/cobraneeo/OmniLLm.git
   ```
   Si ya clonaste sin `--recursive` (o al cambiar de rama):
   ```bash
   git submodule update --init --recursive
   ```
   *(Los scripts `OmniLLm.sh` y `OmniLLm.bat` inicializan el submódulo automáticamente si falta.)*

2. **Actualizar la versión base de MicroHarness fijada en OmniLLm:**
   ```bash
   cd external/MicroHarness
   git fetch origin --tags
   git checkout vX.Y.Z
   (cd frontend && npm ci && npm run build)
   cd ../..
   git add external/MicroHarness
   git commit -m "chore: bump MicroHarness submodule to vX.Y.Z"
   ```

3. **Probar cambios en desarrollo:**
   - Tests completos de OmniLLm: `PYTHONPATH=. .venv/bin/python -m pytest tests -v`
   - Compilación de ambos frontends: `(cd external/MicroHarness/frontend && npm run build) && (cd frontend && npm run build)`
   - Tests propios dentro de MicroHarness: `(cd external/MicroHarness && PYTHONPATH=. ../../.venv/bin/python -m pytest tests -v)`
