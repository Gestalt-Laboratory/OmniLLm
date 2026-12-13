#!/usr/bin/env bash
set -euo pipefail

# Build Linux packages (.tar.gz, .deb if dpkg-deb exists, .AppImage if appimagetool exists)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VERSION="${OMNILLM_VERSION:-1.0.4}"
ARCH_UNAME="$(uname -m)"
PY_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"

case "$ARCH_UNAME" in
  x86_64) DEB_ARCH="amd64" ;;
  aarch64|arm64) DEB_ARCH="arm64" ;;
  *) DEB_ARCH="$ARCH_UNAME" ;;
esac

if [[ ! -x "$PY_BIN" ]]; then
  PY_BIN="$(command -v python3)"
fi

if [[ "${SKIP_FRONTEND:-0}" != "1" ]]; then
  echo "[1/4] Building MicroHarness & OmniLLm React frontends..."
  (cd "$ROOT_DIR/external/MicroHarness/frontend" && npm ci && npm run build)
  (cd "$ROOT_DIR/frontend" && npm ci && npm run build)
fi

echo "[2/4] Bundling OmniLLm with PyInstaller..."
(cd "$ROOT_DIR" && "$PY_BIN" -m PyInstaller --noconfirm --clean "$ROOT_DIR/packaging/OmniLLm.spec")

DIST_APP="$ROOT_DIR/dist/OmniLLm"
if [[ ! -x "$DIST_APP/OmniLLm" ]]; then
  echo "Error: $DIST_APP/OmniLLm was not generated." >&2
  exit 1
fi

mkdir -p "$ROOT_DIR/release"

echo "[3/4] Creating portable Linux .tar.gz..."
STAGE_TAR="$(mktemp -d)"
trap 'rm -rf "$STAGE_TAR"' EXIT
mkdir -p "$STAGE_TAR/OmniLLm"
cp -R "$DIST_APP"/* "$STAGE_TAR/OmniLLm/"
cp "$ROOT_DIR/packaging/linux/install-linux.sh" "$STAGE_TAR/OmniLLm/install-linux.sh"
cp "$ROOT_DIR/frontend/public/logo-icon.png" "$STAGE_TAR/OmniLLm/omnillm.png"
chmod +x "$STAGE_TAR/OmniLLm/OmniLLm" "$STAGE_TAR/OmniLLm/install-linux.sh"

TAR_PATH="$ROOT_DIR/release/OmniLLm-${VERSION}-linux-${ARCH_UNAME}.tar.gz"
tar -C "$STAGE_TAR" -czf "$TAR_PATH" OmniLLm
echo "Created: $TAR_PATH"

echo "[4/4] Creating .deb and .AppImage (when tools are available)..."
if command -v dpkg-deb >/dev/null 2>&1; then
  DEB_ROOT="$(mktemp -d)"
  mkdir -p "$DEB_ROOT/DEBIAN" \
    "$DEB_ROOT/usr/lib/omnillm" \
    "$DEB_ROOT/usr/bin" \
    "$DEB_ROOT/usr/share/applications" \
    "$DEB_ROOT/usr/share/icons/hicolor/256x256/apps"

  cp -R "$DIST_APP"/* "$DEB_ROOT/usr/lib/omnillm/"
  chmod +x "$DEB_ROOT/usr/lib/omnillm/OmniLLm"
  ln -s /usr/lib/omnillm/OmniLLm "$DEB_ROOT/usr/bin/omnillm"
  cp "$ROOT_DIR/packaging/linux/omnillm.desktop" "$DEB_ROOT/usr/share/applications/omnillm.desktop"
  cp "$ROOT_DIR/frontend/public/logo-icon.png" "$DEB_ROOT/usr/share/icons/hicolor/256x256/apps/omnillm.png"

  cat > "$DEB_ROOT/DEBIAN/control" <<EOF
Package: omnillm
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: ${DEB_ARCH}
Maintainer: OmniLLm Contributors
Description: Local Multi-Engine LLM Desktop Orchestrator
 Desktop application to manage Basalt, Strata, llama.cpp, vLLM, and Ollama
 with live hardware telemetry, Hugging Face Hub downloads, and client setup.
EOF

  DEB_PATH="$ROOT_DIR/release/omnillm_${VERSION}_${DEB_ARCH}.deb"
  dpkg-deb --build "$DEB_ROOT" "$DEB_PATH"
  rm -rf "$DEB_ROOT"
  echo "Created: $DEB_PATH"
else
  echo "dpkg-deb not found; skipping .deb build."
fi

if command -v appimagetool >/dev/null 2>&1; then
  APPDIR="$(mktemp -d)"
  mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/share/icons/hicolor/256x256/apps"
  cp -R "$DIST_APP"/* "$APPDIR/usr/bin/"
  chmod +x "$APPDIR/usr/bin/OmniLLm"
  cp "$ROOT_DIR/frontend/public/logo-icon.png" "$APPDIR/omnillm.png"
  cp "$ROOT_DIR/frontend/public/logo-icon.png" "$APPDIR/.DirIcon"
  cp "$ROOT_DIR/packaging/linux/omnillm.desktop" "$APPDIR/omnillm.desktop"
  cat > "$APPDIR/AppRun" <<'EOF'
#!/usr/bin/env bash
HERE="$(dirname "$(readlink -f "${0}")")"
exec "$HERE/usr/bin/OmniLLm" "$@"
EOF
  chmod +x "$APPDIR/AppRun"

  APPIMAGE_PATH="$ROOT_DIR/release/OmniLLm-${VERSION}-${ARCH_UNAME}.AppImage"
  ARCH="$ARCH_UNAME" appimagetool "$APPDIR" "$APPIMAGE_PATH"
  rm -rf "$APPDIR"
  echo "Created: $APPIMAGE_PATH"
else
  echo "appimagetool not found; skipping .AppImage build."
fi
