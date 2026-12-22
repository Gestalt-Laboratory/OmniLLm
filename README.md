# OmniLLm

**Local Multi-Engine LLM Desktop Orchestrator** — Interfaz de escritorio nativa (Windows, macOS y Linux) para configurar, descargar, lanzar y monitorizar servidores locales de **Basalt**, **Strata**, **llama.cpp**, **vLLM** y **Ollama**.

> 🌐 **Desarrollado por [CBRIAN](https://cbrian.es)** — Consultoría de IA, automatización e implantación de IA privada para empresas.
> - 🛠️ Página oficial de herramientas: [cbrian.es/#herramientas](https://cbrian.es/#herramientas)
> - 📝 Guía técnica en el blog: [OmniLLm: Cómo ejecutar y orquestar modelos LLM en local sin depender de la nube](https://blog.cbrian.es/omnillm-orquestador-multimotor-llm-local-open-source.html)
> - 🤖 Harness agéntico hermano: [MicroHarness](https://github.com/cobraneeo/MicroHarness) ([guía en el blog](https://blog.cbrian.es/microharness-harness-agentico-ligero-transparente-mcp.html))

## Características

- **Multimotor:** Basalt (`.basalt`), Strata (`.gguf` / `.strata`), llama.cpp (`llama-server`), vLLM (nativo en Linux o WSL2 en Windows) y Ollama.
- **Control total de parámetros:** Contexto máximo, tokens máximos de salida, cache KV (`auto`, `fp16`, `int8`, `fp8`, `nvfp4`, `k8v4`, etc.), capas GPU, presupuestos VRAM/RAM, expertos residentes, PLE I/O, Flash Attention, `mmap`/`mlock`, visión (`mmproj`), especulativo y sampling.
- **Monitor en tiempo real:** Uso de GPU/VRAM (`nvidia-smi` en Windows/Linux, Metal/Unified Memory en macOS, `rocm-smi`/sysfs en Linux AMD), CPU por núcleo, RAM, tok/s de decode/prefill y consola de logs en vivo.
- **Hugging Face Hub integrado:** Búsqueda, variantes Unsloth / OpenUncensored / Basalt / Oficiales, estimación de ajuste a VRAM/RAM y descarga con progreso real.
- **Instalación de motores en 1 clic:** Si falta Strata, Ollama, llama.cpp, Basalt o vLLM, pulsa **Instalar** desde el Lanzador o Ajustes para ejecutar el instalador oficial o descargar el release con logs en vivo.
- **Harness Agéntico `MicroHarness` (fuente única compartida desde [cobraneeo/MicroHarness](https://github.com/cobraneeo/MicroHarness)):** integrado de forma transparente mediante submódulo en `external/MicroHarness`, con **9 herramientas nativas** (`read`, `list_dir`, `glob`, `grep`, `write`, `edit`, `bash`, `skill`, `browser` por CDP nativo), **permisos en 3 modos** (`strict`, `balanced`, `allow_all`), **skills transparentes** (`SKILL.md`), servidores **MCP** (`stdio` aislado y `http`), chat Markdown multimodal, keyring del SO para secretos, *Workspace Trust* y **detección e instalación automática de actualizaciones de MicroHarness desde el propio OmniLLm**.
- **Conexión en 1 clic:** Configura automáticamente **OpenCode** y **DeepSeek Harness** apuntando al servidor activo.
- **Router de modelos:** un único endpoint (API de OpenAI y de Anthropic) para todos tus agentes, incluido **Claude Code**: encamina cada petición al motor local o a una de ~225 APIs del catálogo, traduce entre formatos, aísla las peticiones confidenciales (NDA) en backends privados y puede añadir el contexto y los requisitos de un proyecto de **Context Kernel**. Guía: [docs/ROUTER.md](docs/ROUTER.md).

---

## Integración de MicroHarness (sin código duplicado)

A partir de OmniLLm `v1.0.4`, todo el código del harness agéntico (**Python + UI**) vive exclusivamente en el repositorio **[cobraneeo/MicroHarness](https://github.com/cobraneeo/MicroHarness)** y se integra en **OmniLLm** sin duplicación mediante el submódulo Git `external/MicroHarness` y [`backend/harness_loader.py`](backend/harness_loader.py).

- **Todos los cambios unificados:** las mejoras de seguridad hechas originalmente en el harness integrado de OmniLLm (`SecretStore` en keyring, aislamiento de entorno en MCP `stdio`, confinamiento al workspace/symlinks, *Workspace Trust*, aprobaciones y verificación `SHA256SUMS`/Ed25519 en `updater.py`) y todas las nuevas capacidades de `cobraneeo/MicroHarness` (navegador nativo CDP `browser`, *skills* autocreables, permisos en 3 modos, `list_dir`/`glob`/`grep`, Markdown y adjuntos de imagen) están integradas en un único código base dentro de `cobraneeo/MicroHarness`.
- **Instalación todo-en-uno transparente:** al instalar OmniLLm (con `.exe`, `.dmg`, `.deb` o `.tar.gz`, o ejecutando `OmniLLm.sh`/`OmniLLm.bat`), **todo queda instalado de serie**: `MicroHarness` se empaqueta automáticamente en `micro_harness_bundled/` y su interfaz embebida se sirve en `/micro-harness/?embedded=1`.
- **Actualizaciones independientes desde el propio entorno:** OmniLLm comprueba automáticamente las releases de `cobraneeo/MicroHarness`, descarga `MicroHarness-runtime-<version>.tar.gz`, verifica su `SHA256SUMS` (y firma Ed25519 si está configurada) e instala la actualización como *overlay* en `<DATA_DIR>/micro_harness_runtime/` desde la cabecera o desde **Ajustes → Actualizaciones de MicroHarness integrado** (`/api/updates/microharness/*`), sin tener que esperar a un nuevo instalador de OmniLLm.

### ¿Dónde va cada parte ahora?

| Parte | Repositorio | Ruta / Detalle |
| --- | --- | --- |
| Orquestador LLM (Basalt, Strata, llama.cpp, vLLM, Ollama), presets, sonda de modelos, telemetría GPU/RAM, Hugging Face Hub, conectores OpenCode/DeepSeek | **`cobraneeo/OmniLLm`** | `backend/` y `frontend/src/pages/{Dashboard,Launcher,Models,Hub,Settings}Page.tsx` |
| Cargador runtime / overlays y puente UI + auto-updater embebido | **`cobraneeo/OmniLLm`** | `backend/harness_loader.py`, `backend/main.py` (`/micro-harness/`, `/api/updates/microharness/*`), `frontend/src/App.tsx` |
| Motor agéntico, herramientas, CDP `browser`, `skills`, permisos 3 modos, MCP, secretos, `LocalOnlyMiddleware`, `UpdateManager` | **`cobraneeo/MicroHarness`** | `micro_harness/*.py` (integrado vía `external/MicroHarness`) |
| Interfaz del agente (`AgentPage`, `BrowserPanel`, `MarkdownView`) standalone y embebida (`?embedded=1`) | **`cobraneeo/MicroHarness`** | `frontend/` en `cobraneeo/MicroHarness` |
| App de escritorio independiente / CLI (`python -m micro_harness`) y paquete `MicroHarness-runtime-*.tar.gz` | **`cobraneeo/MicroHarness`** | `launch_micro_harness.py`, `packaging/` (instaladores propios en [releases de MicroHarness](https://github.com/cobraneeo/MicroHarness/releases)) |

📘 Consulta la documentación técnica completa en [docs/ARQUITECTURA_MICROHARNESS.md](docs/ARQUITECTURA_MICROHARNESS.md).

---

## Instalación y ejecución desde código fuente

> Clona con submódulos (`git clone --recursive https://github.com/cobraneeo/OmniLLm.git`) o ejecuta `git submodule update --init --recursive` tras clonar. `OmniLLm.sh` y `OmniLLm.bat` inicializan el submódulo automáticamente si falta.

### Windows

```powershell
git submodule update --init --recursive
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd external\MicroHarness\frontend && npm ci && npm run build && cd ..\..\..
cd frontend && npm ci && npm run build && cd ..
.\OmniLLm.bat
```

### macOS (Apple Silicon / Intel)

```bash
git submodule update --init --recursive
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements-macos.txt
(cd external/MicroHarness/frontend && npm ci && npm run build)
(cd frontend && npm ci && npm run build)
chmod +x OmniLLm.sh
./OmniLLm.sh
```

### Linux (CUDA / ROCm / CPU)

Dependencias de sistema recomendadas para ventana nativa (WebKitGTK) en Debian/Ubuntu:

```bash
sudo apt-get install -y python3-gi python3-gi-cairo gir1.2-gtk-3.0 gir1.2-webkit2-4.1
```

Luego instala dependencias y ejecuta:

```bash
git submodule update --init --recursive
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements-linux.txt
(cd external/MicroHarness/frontend && npm ci && npm run build)
(cd frontend && npm ci && npm run build)
chmod +x OmniLLm.sh
./OmniLLm.sh
```

> Si no instalas WebKitGTK en Linux, OmniLLm abre automáticamente en modo ventana app de Chromium/Chrome o navegador predeterminado.

> **Motores aislados en Linux.** Cada motor que lanza OmniLLm corre en una unidad de systemd propia
> (`omnillm-<motor>-<id>.scope`, con `systemd-run --user --scope`), dentro de la misma slice que OmniLLm. Si el
> equipo se queda sin memoria, `systemd-oomd` tiene ese motor como candidato propio. Hasta ahora mataba la unidad
> entera donde corrían la terminal o la Plataforma, OmniLLm y el motor. Al parar la unidad desde la que se arrancó
> OmniLLm (por ejemplo, al cerrar su terminal), sus motores se paran igual que antes. Si OmniLLm se cae, el motor
> sigue en marcha para que el siguiente OmniLLm lo adopte. El motor se lanza como siempre en estos casos:
> `systemd-run` no está disponible; OmniLLm corre fuera de una unidad del usuario (una sesión SSH o TTY, un servicio
> del sistema); o el binario del motor no existe o no se puede ejecutar. Para desactivar el aislamiento:
> `OMNILLM_ENGINE_SCOPE=0`.

---

## Generar instaladores nativos

Todos los empaquetadores compilan e incluyen automáticamente ambos frontends y el paquete integrado `MicroHarness`:

- **Windows (`.exe` con PyInstaller + Inno Setup 6):**
  ```powershell
  .\packaging\build_installer.ps1
  ```
  Salida: `release/OmniLLm-Setup-<version>.exe`

- **macOS (`.app` + `.dmg`):**
  ```bash
  ./.venv/bin/python -m pip install -r requirements-build.txt
  chmod +x packaging/macos/build_dmg.sh
  ./packaging/macos/build_dmg.sh
  ```
  Salida: `release/OmniLLm-<version>-macos-<arch>.dmg`

- **Linux (`.tar.gz`, `.deb`, `.AppImage`):**
  ```bash
  ./.venv/bin/python -m pip install -r requirements-build.txt
  chmod +x packaging/linux/build_linux.sh
  ./packaging/linux/build_linux.sh
  ```
  Salida en `release/` (`.tar.gz` portable con `install-linux.sh`, `.deb` si existe `dpkg-deb`, y `.AppImage` si existe `appimagetool`).

> Para generar el instalador independiente de **MicroHarness** por separado, usa los scripts de [cobraneeo/MicroHarness](https://github.com/cobraneeo/MicroHarness).

También se incluye el workflow de GitHub Actions `.github/workflows/build-installers.yml` para compilar automáticamente los instaladores de Windows, macOS y Linux en la nube.

---

## Más información y soporte empresarial (CBRIAN)

- **Web oficial:** [cbrian.es](https://cbrian.es)
- **Sección de Herramientas Open Source:** [cbrian.es/#herramientas](https://cbrian.es/#herramientas)
- **Artículo técnico en el blog:** [OmniLLm en blog.cbrian.es](https://blog.cbrian.es/omnillm-orquestador-multimotor-llm-local-open-source.html)
- **Implantación privada y consultoría RGPD:** [cbrian.es/#contacto](https://cbrian.es/#contacto)

---

## Licencia

**OmniLLm** y **MicroHarness** se distribuyen bajo la licencia **Apache License 2.0**. Consulta los archivos [LICENSE](LICENSE) y [NOTICE](NOTICE) para más detalles.
