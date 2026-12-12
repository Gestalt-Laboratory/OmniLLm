#!/usr/bin/env bash
set -euo pipefail

# User-level Linux installer for an unpacked OmniLLm bundle (no root required)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_SRC="${1:-$SCRIPT_DIR}"
INSTALL_DIR="${HOME}/.local/opt/omnillm"
BIN_DIR="${HOME}/.local/bin"
APPS_DIR="${HOME}/.local/share/applications"
ICON_DIR="${HOME}/.local/share/icons/hicolor/256x256/apps"

if [[ ! -x "$APP_SRC/OmniLLm" ]]; then
  echo "Error: No se encontró el ejecutable OmniLLm en $APP_SRC" >&2
  exit 1
fi

mkdir -p "$INSTALL_DIR" "$BIN_DIR" "$APPS_DIR" "$ICON_DIR"
rm -rf "$INSTALL_DIR"/*
cp -R "$APP_SRC"/* "$INSTALL_DIR/"
chmod +x "$INSTALL_DIR/OmniLLm"

ln -sf "$INSTALL_DIR/OmniLLm" "$BIN_DIR/omnillm"

if [[ -f "$INSTALL_DIR/_internal/frontend/dist/logo-icon.png" ]]; then
  cp "$INSTALL_DIR/_internal/frontend/dist/logo-icon.png" "$ICON_DIR/omnillm.png"
elif [[ -f "$SCRIPT_DIR/omnillm.png" ]]; then
  cp "$SCRIPT_DIR/omnillm.png" "$ICON_DIR/omnillm.png"
fi

cat > "$APPS_DIR/omnillm.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=OmniLLm
Comment=Local Multi-Engine LLM Orchestrator
Exec=$BIN_DIR/omnillm
Icon=omnillm
Terminal=false
Categories=Development;Science;Utility;
StartupWMClass=OmniLLm
EOF

chmod +x "$APPS_DIR/omnillm.desktop"
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS_DIR" || true

echo "OmniLLm instalado en $INSTALL_DIR"
echo "Ejecutable enlazado en $BIN_DIR/omnillm"
