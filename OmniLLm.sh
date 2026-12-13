#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ ! -f "$ROOT_DIR/external/MicroHarness/micro_harness/__init__.py" ]] && [[ -d "$ROOT_DIR/.git" ]] && command -v git >/dev/null 2>&1; then
  echo "[OmniLLm] Inicializando submódulo MicroHarness..."
  git submodule update --init --recursive
fi

if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  PY_BIN="$ROOT_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY_BIN="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PY_BIN="$(command -v python)"
else
  echo "[OmniLLm] Error: Python 3 no encontrado. Instala Python 3.11+ y dependencias." >&2
  exit 1
fi

exec "$PY_BIN" "$ROOT_DIR/launch.py" "$@"
