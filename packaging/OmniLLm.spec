# -*- mode: python ; coding: utf-8 -*-
import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
APP_VERSION = os.environ.get("OMNILLM_VERSION", "1.0.3")
IS_WIN = sys.platform == "win32"
IS_MAC = sys.platform == "darwin"

datas = [
    (str(ROOT / "frontend" / "dist"), "frontend/dist"),
]
binaries = []
hiddenimports = [
    "uvicorn",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.protocols.websockets.websockets_impl",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "websockets",
    "fastapi",
    "starlette",
    "pydantic",
    "yaml",
    "psutil",
    "httpx",
    "huggingface_hub",
    *collect_submodules("backend"),
    *collect_submodules("micro_harness"),
]

packages_to_collect = ["webview", "hf_xet"]
if IS_WIN:
    packages_to_collect.extend(["pythonnet", "clr_loader"])

for pkg in packages_to_collect:
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception:
        pass

a = Analysis(
    [str(ROOT / "launch.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "PySide6", "PyQt5", "PyQt6"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe_kwargs = {}
win_icon = ROOT / "frontend" / "public" / "favicon.ico"
if IS_WIN and win_icon.exists():
    exe_kwargs["icon"] = str(win_icon)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="OmniLLm",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    **exe_kwargs,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="OmniLLm",
)

if IS_MAC:
    mac_icns = ROOT / "packaging" / "macos" / "OmniLLm.icns"
    app = BUNDLE(
        coll,
        name="OmniLLm.app",
        icon=str(mac_icns) if mac_icns.exists() else None,
        bundle_identifier="com.omnillm.desktop",
        info_plist={
            "CFBundleDisplayName": "OmniLLm",
            "CFBundleName": "OmniLLm",
            "CFBundleShortVersionString": APP_VERSION,
            "CFBundleVersion": APP_VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "13.0",
        },
    )
