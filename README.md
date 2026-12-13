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
- **Harness Agéntico `MicroHarness` (ligero y completamente transparente):** Sustituye al chat simple con herramientas nativas (`read`, `write`, `edit`, `bash`), soporte de servidores **MCP** (`stdio` y `http`), sesiones JSONL, compactación y **prompts internos Markdown completamente editables y transparentes**. También usable de forma independiente desde terminal o API propia (`python -m micro_harness`).
- **Conexión en 1 clic:** Configura automáticamente **OpenCode** y **DeepSeek Harness** apuntando al servidor activo.

---

## Harness Agéntico Independiente (`MicroHarness`)

Puedes usar **MicroHarness** tanto dentro de la pestaña **MicroHarness** de OmniLLm como como aplicación de escritorio independiente (con su propio instalador `MicroHarness-Setup-1.0.0.exe` / `.dmg` / `.deb` / `.tar.gz`):

- **Servicios Locales:** **OmniLLm** (destacado con detección automática), **Ollama**, **llama.cpp**, **LM Studio**, **vLLM / SGLang**.
- **Servicios Remotos / Cloud:** **GitHub Copilot / Models**, **Anthropic Claude**, **Google Gemini**, **OpenAI**, **OpenRouter**, **OpenCode Go / Zen**, **DeepSeek**, **Groq**, **Mistral AI**, **xAI (Grok)**, **Together AI** y **Endpoint personalizado** (OpenAI o Anthropic).

```bash
# Modo aplicación de escritorio independiente
python launch_micro_harness.py

# Modo CLI interactivo en terminal (prompts en ~/.micro_harness/prompts/)
python -m micro_harness --base-url http://127.0.0.1:8080/v1 --workspace /tu/proyecto

# Modo servidor web independiente
python -m micro_harness --serve --port 8787
```

Compilar instalador Windows independiente de MicroHarness:

```powershell
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean packaging\MicroHarness.spec
& "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe" packaging\MicroHarness.iss
```

Los prompts (`system.md`, `tool_guidelines.md`, `compaction.md`) y servidores MCP (`mcp_servers.json`) se guardan en texto plano para que puedas inspeccionarlos, personalizarlos o versionarlos a tu gusto.

---

## Instalación y ejecución desde código fuente

### Windows

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd frontend && npm install && npm run build && cd ..
.\OmniLLm.bat
```

### macOS (Apple Silicon / Intel)

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements-macos.txt
(cd frontend && npm install && npm run build)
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
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements-linux.txt
(cd frontend && npm install && npm run build)
chmod +x OmniLLm.sh
./OmniLLm.sh
```

> Si no instalas WebKitGTK en Linux, OmniLLm abre automáticamente en modo ventana app de Chromium/Chrome o navegador predeterminado.

---

## Generar instaladores nativos

- **Windows (`.exe` con PyInstaller + Inno Setup 6):**
  ```powershell
  .\packaging\build_installer.ps1
  ```
  Salida: `release/OmniLLm-Setup-1.0.0.exe`

- **macOS (`.app` + `.dmg`):**
  ```bash
  ./.venv/bin/python -m pip install -r requirements-build.txt
  chmod +x packaging/macos/build_dmg.sh
  ./packaging/macos/build_dmg.sh
  ```
  Salida: `release/OmniLLm-1.0.0-macos-<arch>.dmg`

- **Linux (`.tar.gz`, `.deb`, `.AppImage`):**
  ```bash
  ./.venv/bin/python -m pip install -r requirements-build.txt
  chmod +x packaging/linux/build_linux.sh
  ./packaging/linux/build_linux.sh
  ```
  Salida en `release/` (`.tar.gz` portable con `install-linux.sh`, `.deb` si existe `dpkg-deb`, y `.AppImage` si existe `appimagetool`).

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
