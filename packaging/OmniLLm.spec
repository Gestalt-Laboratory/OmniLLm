# -*- mode: python ; coding: utf-8 -*-
import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
MH_ROOT = ROOT / "external" / "MicroHarness"
APP_VERSION = os.environ.get("OMNILLM_VERSION", "1.0.4")
IS_WIN = sys.platform == "win32"
IS_MAC = sys.platform == "darwin"

datas = [
    (str(ROOT / "frontend" / "dist"), "frontend/dist"),
]
vllm_lock = ROOT / "backend" / "services" / "vllm-requirements.lock"
if vllm_lock.is_file():
    datas.append((str(vllm_lock), "backend/services"))
# Router: provider catalog generated from OmniRoute's registry (scripts/sync_omniroute_catalog.py).
router_catalog = ROOT / "backend" / "gateway" / "omniroute" / "providers.json"
if router_catalog.is_file():
    datas.append((str(router_catalog), "backend/gateway/omniroute"))
if (MH_ROOT / "frontend" / "dist").is_dir():
    datas.append((str(MH_ROOT / "frontend" / "dist"), "micro_harness_bundled/frontend/dist"))
mh_pkg = MH_ROOT / "micro_harness"
if mh_pkg.is_dir():
    for py_file in sorted(mh_pkg.rglob("*")):
        if "__pycache__" in py_file.parts or py_file.suffix == ".pyc" or not py_file.is_file():
            continue
        rel_parent = py_file.relative_to(MH_ROOT).parent.as_posix()
        datas.append((str(py_file), f"micro_harness_bundled/{rel_parent}"))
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
    "keyring",
    *collect_submodules("websockets"),
    *collect_submodules("backend"),
]

packages_to_collect = ["webview", "hf_xet", "keyring"]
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
    excludes=["tkinter", "PySide6", "PyQt5", "PyQt6", "micro_harness"],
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
