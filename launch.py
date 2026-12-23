"""Native desktop launcher for OmniLLm (PyWebView: Edge WebView2 / Cocoa WKWebView / WebKitGTK + Uvicorn)."""
from __future__ import annotations

import argparse
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config_store import DATA_DIR, bundle_root, is_frozen  # noqa: E402
from backend.engines.base import get_lan_ipv4_addresses  # noqa: E402
from backend.main import app  # noqa: E402
import micro_harness.local_only as _mh_local_only  # noqa: E402
from micro_harness.local_only import build_allowed_origins, is_loopback_host  # noqa: E402

EDGE_PATHS = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def select_webview_gui(plat: str | None = None) -> str | None:
    """Return PyWebView GUI backend name for the current platform."""
    target = plat or sys.platform
    if target == "win32":
        return "edgechromium"
    if target == "darwin":
        return "cocoa"
    return None


def find_edge() -> str:
    for p in EDGE_PATHS:
        if p.exists():
            return str(p)
    return shutil.which("msedge") or ""


def find_posix_browser_binary() -> str:
    """Find a Chromium-based browser on macOS or Linux for app-window fallback."""
    if sys.platform == "darwin":
        mac_apps = [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
        ]
        for app_bin in mac_apps:
            if Path(app_bin).exists():
                return app_bin
        return ""

    for cmd in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable", "microsoft-edge", "brave-browser"):
        found = shutil.which(cmd)
        if found:
            return found
    return ""


def find_free_port(host: str, preferred: int, strict: bool = False, max_tries: int = 40) -> int:
    """Return preferred port if available, else next free port unless strict is True."""
    candidates = [preferred] if strict else [preferred + i for i in range(max_tries)]
    for port in candidates:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    return preferred


def wait_for_server(url: str, timeout: float = 20.0, auth_token: str = "") -> bool:
    deadline = time.monotonic() + timeout
    headers = {"Authorization": f"Bearer {auth_token}"} if auth_token else {}
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # this very program: never through a proxy
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(url, headers=headers)
            with direct.open(req, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.2)
    return False


def open_browser_app_window(url: str) -> None:
    """Open OmniLLm in a chromeless browser app window or default browser."""
    if sys.platform == "win32":
        edge = find_edge()
        if edge:
            user_data_dir = DATA_DIR / "edge_profile"
            user_data_dir.mkdir(parents=True, exist_ok=True)
            try:
                subprocess.Popen(
                    [
                        edge,
                        f"--app={url}",
                        "--window-size=1440,920",
                        f"--user-data-dir={user_data_dir}",
                        "--no-first-run",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return
            except Exception:
                pass
        webbrowser.open(url)
        return

    browser_bin = find_posix_browser_binary()
    if browser_bin:
        profile_dir = DATA_DIR / "browser_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.Popen(
                [
                    browser_bin,
                    f"--app={url}",
                    "--window-size=1440,920",
                    f"--user-data-dir={profile_dir}",
                    "--no-first-run",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        except Exception:
            pass

    opener = "open" if sys.platform == "darwin" else "xdg-open"
    if shutil.which(opener):
        try:
            subprocess.Popen([opener, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        except Exception:
            pass
    webbrowser.open(url)


open_edge_app_window = open_browser_app_window


def resolve_window_icon() -> str | None:
    if sys.platform == "win32":
        candidates = [
            bundle_root() / "frontend" / "dist" / "favicon.ico",
            bundle_root() / "frontend" / "public" / "favicon.ico",
            ROOT_DIR / "frontend" / "dist" / "favicon.ico",
            ROOT_DIR / "frontend" / "public" / "favicon.ico",
        ]
    else:
        candidates = [
            bundle_root() / "frontend" / "dist" / "logo-icon.png",
            bundle_root() / "frontend" / "public" / "logo-icon.png",
            ROOT_DIR / "frontend" / "dist" / "logo-icon.png",
            ROOT_DIR / "frontend" / "public" / "logo-icon.png",
        ]
    for p in candidates:
        if p.exists() and p.is_file():
            return str(p)
    return None


def main() -> None:
    # The commands of the embedded agent are children of this process: they would read its tokens and keys from
    # /proc/<pid>/environ.
    try:
        from micro_harness.command_env import hide_environ
    except ImportError:  # an older MicroHarness runtime, without the function or the whole module
        pass
    else:
        hide_environ()
    parser = argparse.ArgumentParser(description="OmniLLm Desktop Launcher")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--strict-port", action="store_true", help="Fail instead of picking next free port")
    parser.add_argument("--no-window", action="store_true", help="Run backend server without opening a window")
    parser.add_argument("--browser", action="store_true", help="Open in Edge app window instead of PyWebView")
    parser.add_argument(
        "--allow-external",
        action="store_true",
        help="Allow accessing OmniLLm web UI from other devices on the LAN (binds 0.0.0.0)",
    )
    args = parser.parse_args()

    effective_host = args.host
    if args.allow_external and effective_host in ("", "127.0.0.1", "localhost", "::1"):
        effective_host = "0.0.0.0"

    # The API only answers local hosts; when listening on another address, allow that one too.
    # (The middleware reads the variable when the server starts, after `app` was created.)
    extra_hosts = [h for h in os.environ.get("OMNILLM_ALLOWED_HOSTS", "").split(",") if h.strip()]
    allowed = [*extra_hosts, effective_host]
    if effective_host in ("0.0.0.0", "::"):
        allowed.extend(get_lan_ipv4_addresses())
    os.environ["OMNILLM_ALLOWED_HOSTS"] = ",".join(dict.fromkeys(allowed))

    probe_host = "127.0.0.1" if effective_host in ("0.0.0.0", "::", "") else effective_host
    port = find_free_port(probe_host, args.port, strict=args.strict_port)
    url = f"http://{probe_host}:{port}/"
    health_url = f"http://{probe_host}:{port}/api/system/info"

    extra_origins = [o for o in os.environ.get("OMNILLM_ALLOWED_ORIGINS", "").split(",") if o.strip()]
    origin_hosts = [*allowed, probe_host, "127.0.0.1", "localhost", "::1"]
    os.environ["OMNILLM_ALLOWED_ORIGINS"] = ",".join(
        dict.fromkeys([*extra_origins, *build_allowed_origins(origin_hosts, port)])
    )

    lan_token = os.environ.get("OMNILLM_LAN_TOKEN", "").strip()
    _install_log_filter = getattr(_mh_local_only, "install_uvicorn_token_log_filter", None)
    if callable(_install_log_filter):
        _install_log_filter(env_vars=("OMNILLM_LAN_TOKEN", "MICROHARNESS_LAN_TOKEN"))

    if args.allow_external or not is_loopback_host(effective_host):
        if not lan_token:
            lan_token = secrets.token_urlsafe(32)
            os.environ["OMNILLM_LAN_TOKEN"] = lan_token
        lan_urls = [f"http://{ip}:{port}/" for ip in get_lan_ipv4_addresses()]
        url = f"http://{probe_host}:{port}/"
        print(
            f"[AVISO DE SEGURIDAD] OmniLLm escuchando en red externa ({effective_host}:{port}). "
            f"Se requiere token LAN para acceder (introdúcelo en el formulario de acceso /_lan_auth). "
            f"Token LAN: {lan_token} | URL local: {url}"
            + (f" | URLs LAN: {', '.join(lan_urls)}" if lan_urls else ""),
            flush=True,
        )

    frozen = is_frozen()
    # When frozen with console=False, sys.stdout/stderr may be None; disable uvicorn's tty log formatter
    uv_kwargs: dict = {
        "host": effective_host,
        "port": port,
        "log_level": "warning" if frozen else "info",
        "ws": "websockets",
    }
    if frozen:
        uv_kwargs["log_config"] = None
    uv_config = uvicorn.Config(app, **uv_kwargs)
    server = uvicorn.Server(uv_config)

    def _request_shutdown() -> None:
        try:
            app.state.proc_mgr.stop_engine(app.state.store.get_settings())
        except Exception:
            pass
        server.should_exit = True
        try:
            import webview

            for win in list(webview.windows):
                win.destroy()
        except Exception:
            pass

    if hasattr(app.state, "updater"):
        app.state.updater.set_shutdown_callback(_request_shutdown)

    if args.no_window:
        if not frozen:
            print(f"[OmniLLm] Iniciando en {url}", flush=True)
        server.run()
        return

    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    if not wait_for_server(health_url, timeout=20.0, auth_token=lan_token):
        server.should_exit = True
        raise SystemExit("OmniLLm backend failed to start in time.")

    if args.browser:
        open_browser_app_window(url)
        try:
            while server_thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            server.should_exit = True
            server_thread.join(timeout=5)
        return

    try:
        import webview

        icon_path = resolve_window_icon()
        webview.create_window(
            "OmniLLm — Local Multi-Engine Inference",
            url,
            width=1440,
            height=920,
            min_size=(1024, 680),
            background_color="#070a10",
            text_select=True,
        )
        storage_dir = DATA_DIR / "webview_cache"
        storage_dir.mkdir(parents=True, exist_ok=True)
        start_kwargs: dict = {
            "private_mode": False,
            "storage_path": str(storage_dir),
        }
        gui_backend = select_webview_gui()
        if gui_backend:
            start_kwargs["gui"] = gui_backend
        if icon_path and sys.platform != "darwin":
            start_kwargs["icon"] = icon_path
        webview.start(**start_kwargs)
    except Exception:
        open_browser_app_window(url)
        try:
            while server_thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
    finally:
        try:
            app.state.proc_mgr.stop_engine(app.state.store.get_settings())
        except Exception:
            pass
        server.should_exit = True
        server_thread.join(timeout=5)


if __name__ == "__main__":
    main()
