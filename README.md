# OmniLLm

**Local Multi-Engine LLM Desktop Orchestrator** — Interfaz de escritorio nativa (Windows, macOS y Linux) para configurar, descargar, lanzar y monitorizar servidores locales de **Basalt**, **Strata**, **llama.cpp**, **vLLM** y **Ollama**.

## Características

- **Multimotor:** Basalt (`.basalt`), Strata (`.gguf` / `.strata`), llama.cpp (`llama-server`), vLLM (nativo en Linux o WSL2 en Windows) y Ollama.
- **Control total de parámetros:** Contexto máximo, tokens máximos de salida, cache KV (`auto`, `fp16`, `int8`, `fp8`, `nvfp4`, `k8v4`, etc.), capas GPU, presupuestos VRAM/RAM, expertos residentes, PLE I/O, Flash Attention, `mmap`/`mlock`, visión (`mmproj`), especulativo y sampling.
- **Monitor en tiempo real:** Uso de GPU/VRAM (`nvidia-smi` en Windows/Linux, Metal/Unified Memory en macOS, `rocm-smi`/sysfs en Linux AMD), CPU por núcleo, RAM, tok/s de decode/prefill y consola de logs en vivo.
- **Hugging Face Hub integrado:** Búsqueda, variantes Unsloth / OpenUncensored / Basalt / Oficiales, estimación de ajuste a VRAM/RAM y descarga con progreso real.
- **Conexión en 1 clic:** Configura automáticamente **OpenCode** y **DeepSeek Harness** apuntando al servidor activo.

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
