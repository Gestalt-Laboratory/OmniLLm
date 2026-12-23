"""FastAPI application entry point for OmniLLm."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import string
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Iterable, Literal, Optional

import httpx
import psutil
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.config_store import ConfigStore, ROOT_DIR, bundle_root, detect_default_engine_paths, platform_key
from backend.engines import ADAPTERS, get_adapter
from backend.engines.base import (
    LOCAL_ONLY_HOST,
    get_lan_ipv4_addresses,
    mask_argv_secrets,
    resolve_bind_host,
    split_extra_args,
)
from backend.engines.strata import list_presets as list_strata_presets
from backend.harness_loader import (
    get_harness_startup_warning,
    install_runtime_bundle,
    is_compatible_harness_version,
    load_micro_harness_with_fallback,
    resolve_harness_runtime,
)
from backend.lan_access import RemoteLanAllowlistMiddleware
from backend.models import (
    AppSettings,
    ChatStreamRequest,
    DownloadRequest,
    EngineCompatibleModelsResponse,
    EngineId,
    EnginePreviewResponse,
    FolderAddRequest,
    FolderDeleteRequest,
    LaunchConfig,
    PickFileRequest,
    validate_folder_path,
)
from backend.services.client_connectors import (
    configure_deepseek_harness,
    configure_opencode,
    get_clients_status,
    resolve_served_model_id,
)
from backend.services.engine_installer import EngineInstallerService, get_install_catalog
from backend.services.hf_service import HFService
from backend.services.model_probe import ModelProbeService
from backend.services.model_scanner import scan_local_models
from backend.services.native_dialogs import pick_file, pick_folder
from backend.services.process_manager import LOCAL_ONLY_REFUSAL, ProcessManager
from backend.services.telemetry import TelemetryService, query_gpus
from backend.version import APP_NAME, APP_VERSION, GITHUB_REPO

load_micro_harness_with_fallback()

from micro_harness import AgentHarness, EndpointInfo
from micro_harness.local_only import LocalOnlyMiddleware
from micro_harness.ck_hub import create_context_kernel_router
from micro_harness.router import create_agent_router
from micro_harness.secrets import is_masked_or_empty
from micro_harness.updater import UpdateManager, create_updates_router, select_runtime_bundle_asset
from micro_harness.version import APP_VERSION as MH_APP_VERSION, GITHUB_REPO as MH_GITHUB_REPO

# The router imports micro_harness modules: only after the verified runtime is loaded above.
from urllib.parse import urlparse  # noqa: E402

from backend.ck_router import create_ck_router  # noqa: E402
from backend.gateway import ActiveEngine, GatewayServer, GatewayStore, create_gateway_app, create_gateway_router  # noqa: E402
from backend.gateway.app import MIN_ROUTER_TOKEN_LENGTH  # noqa: E402
from backend.gateway.management import service_config  # noqa: E402
from backend.services.ck_manager import ContextKernelManager  # noqa: E402
from backend.gateway.ck_projects import HubProjectFlags  # noqa: E402
from backend.gateway.usage import open_ledger  # noqa: E402
from micro_harness.local_only import is_loopback_host  # noqa: E402

#: Service mode: «Configurar OpenCode / DeepSeek Harness» does not apply (agents use their account's key).
CONNECT_THROUGH_PLATFORM = (
    "En la Plataforma conecta tus agentes con la clave de tu cuenta (Inicio → Conectar un agente)"
)
#: Variable with the token only the Plataforma's gateway knows: the router's trusted branch (service mode).
ROUTER_TOKEN_ENV = "OMNILLM_ROUTER_TOKEN"


def resolve_frontend_dist() -> Path:
    bundled = bundle_root() / "frontend" / "dist"
    if bundled.exists():
        return bundled
    return ROOT_DIR / "frontend" / "dist"


FRONTEND_DIST = resolve_frontend_dist()


class PresetSaveBody(BaseModel):
    id: Optional[str] = None
    name: str
    config: LaunchConfig


_REMOTE_ALLOWED_SETTINGS_FIELDS: frozenset[str] = frozenset()


def _is_remote_request(request: Request) -> bool:
    client_host = (request.client.host if request.client else "").strip().lower()
    return (
        bool(client_host)
        and client_host not in ("testclient", "127.0.0.1", "::1", "localhost")
        and not client_host.startswith("127.")
    )


def _resolve_launch_config(config: LaunchConfig, store: ConfigStore) -> LaunchConfig:
    """Resolve preset API keys on the server and reject masked placeholder keys."""
    if is_masked_or_empty(config.api_key) and config.preset_id:
        resolved = store.get_preset_secret(config.preset_id)
        if resolved:
            config = config.model_copy(update={"api_key": resolved})
    clean_key = (config.api_key or "").strip()
    if clean_key == "****" or "…" in clean_key:
        raise HTTPException(
            status_code=400,
            detail="Clave enmascarada: vuelve a introducirla.",
        )
    return config


def _service_launch_config(config: LaunchConfig) -> LaunchConfig:
    """Service mode: the engine listens on this machine only (400 if the request asks for another host or for access
    from other machines) and the browser's key is ignored: each launch gets one of its own (``ProcessManager``)."""
    if resolve_bind_host(config)[1]:
        raise HTTPException(status_code=400, detail=LOCAL_ONLY_REFUSAL)
    return config.model_copy(update={
        "host": LOCAL_ONLY_HOST,
        "allow_external": False,
        "allow_unauthenticated_external": False,
        "strata_preset_access": "",
        "strata_preset_listen": "",
        "api_key": "",
    })


def service_mode_from_env() -> bool:
    """`OMNILLM_SERVICE=1`: OmniLLm as one service among others (the Plataforma). MicroHarness runs as its own
    process there, so OmniLLm doesn't host the agent, its «Context Kernel» page or its updater, and doesn't update
    itself at startup (the Plataforma pins the versions that were tested together). Its router and its engines only
    listen on this machine: the Plataforma's gateway is their door (``create_gateway_app``, ``ProcessManager``).
    Read here only: everything else gets the mode as a ``service`` parameter."""
    return os.environ.get("OMNILLM_SERVICE", "").strip().lower() not in ("", "0", "false", "no", "off")


def create_app(
    data_dir: Optional[Path] = None, allowed_hosts: Iterable[str] = (), service: Optional[bool] = None
) -> FastAPI:
    service = service_mode_from_env() if service is None else service
    store = ConfigStore(data_dir=data_dir)
    proc_mgr = ProcessManager(
        runtime_dir=store.runtime_dir, state_file=store.data_dir / "active_engine.json", secrets=store.secrets,
        service=service,
    )
    # An engine left running by the previous OmniLLm (a restart from the Plataforma, say) is adopted, not lost. In
    # service mode one that listens beyond this machine is stopped instead.
    proc_mgr.adopt(store.get_settings(), service=service)

    def active_engine_provider():
        st = proc_mgr.get_state()
        return st.engine, st.status, st.api_url

    def engine_api_key() -> str:
        st = proc_mgr.get_state()
        return st.config.api_key if st.config else ""

    telemetry = TelemetryService(active_engine_provider=active_engine_provider, api_key_provider=engine_api_key)

    def on_dl_complete(folder_path: str) -> None:
        store.add_folder(folder_path)

    hf_svc = HFService(on_download_complete=on_dl_complete, state_path=store.data_dir / "downloads.json")
    # Downloads a restart cut carry on from the chunks already on disk.
    hf_svc.resume_interrupted(store.get_settings().hf_token)
    installer = EngineInstallerService(store=store)
    model_probe = ModelProbeService(cache_path=store.data_dir / "probe_cache.json")

    def agent_endpoint_provider() -> EndpointInfo:
        st = proc_mgr.get_state()
        if st.status != "running" or not st.api_url:
            return EndpointInfo(
                base_url="",
                model="default",
                ready=False,
                reason="No hay ningún motor ejecutándose. Inicia un modelo en Lanzador o configura un Endpoint propio en Ajustes del Agente.",
            )
        model_name = st.model_name or "default"
        if st.engine == "ollama" and st.model_path.lower().endswith(".gguf"):
            slug = Path(st.model_path).stem.lower()
            model_name = f"llmforge-{slug}"
        return EndpointInfo(
            base_url=st.api_url,
            model=model_name,
            api_key=(st.config.api_key if st.config else ""),
            engine=st.engine or "",
            ready=True,
        )

    # The id the running engine serves its model under, when that can differ from OmniLLm's label (a preset or a
    # file name): Strata serves one model under its own id and rejects a file name it maps to another catalog
    # model. Engines whose /v1/models lists several models (Ollama lists every installed one) are left out: their
    # first entry need not be the launched model, and the label already names it.
    single_model_engines = {"strata"}
    served_model_cache: dict[tuple[Any, ...], str] = {}
    served_model_retry_at: dict[tuple[Any, ...], float] = {}

    def probe_single_served_model(base_url: str, api_key: str) -> str:
        """The only id on ``base_url``'s /v1/models, or "" (several, none, or no answer). A loopback call, kept short
        because the gateway's handlers call it on the event loop."""
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        try:
            r = httpx.get(f"{base_url.rstrip('/')}/v1/models", headers=headers, timeout=0.5, trust_env=False)
            data = r.json().get("data") if r.status_code == 200 else None
        except Exception:
            return ""
        if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
            return str(data[0].get("id") or "")
        return ""

    def served_model_id(info: EndpointInfo, st: Any) -> str:
        if info.engine not in single_model_engines:
            return ""
        # One launch: a relaunch under the same label (another file, another port) is asked again.
        key = (info.engine, info.base_url, info.model, st.model_path, st.pid, st.started_at)
        if key in served_model_cache:
            return served_model_cache[key]
        now = time.monotonic()
        if served_model_retry_at.get(key, 0.0) > now:
            return ""
        served = probe_single_served_model(info.base_url, info.api_key)
        if not served:
            # Still loading, or not answering: the label goes as before, and it is asked again in a while.
            served_model_retry_at.clear()
            served_model_retry_at[key] = now + 30.0
            return ""
        served_model_cache.clear()  # one engine runs at a time
        served_model_cache[key] = served
        return served

    def gateway_active_engine() -> Optional[ActiveEngine]:
        info = agent_endpoint_provider()
        if not info.ready or not info.base_url:
            return None
        st = proc_mgr.get_state()
        if service and ProcessManager.listens_beyond_loopback(st):
            # Never expected (service mode launches on 127.0.0.1 and `adopt` stops network engines at startup, by
            # the same rule and this machine's sockets): not used.
            return None
        window = st.config.max_context if st.config else None
        return ActiveEngine(
            base_url=info.base_url, model=info.model, api_key=info.api_key, engine=info.engine, context_window=window,
            served_model=served_model_id(info, st),
        )

    gateway_store = GatewayStore(store.data_dir, store.secrets)
    router_token = os.environ.get(ROUTER_TOKEN_ENV, "") if service else ""
    if service and len(router_token.strip()) < MIN_ROUTER_TOKEN_LENGTH:
        logging.getLogger("omnillm.gateway").warning(
            "Modo servicio sin %s válido (al menos %d caracteres): el router rechaza las peticiones de la pasarela "
            "de la Plataforma.", ROUTER_TOKEN_ENV, MIN_ROUTER_TOKEN_LENGTH,
        )
    if service:
        # The router is internal: the Plataforma's gateway is the door for other machines and programs. Fixed before
        # anything starts it (the lifespan), so it never opens the network, not even while starting.
        gw_config, changed = service_config(gateway_store.get_config())
        if changed:
            gateway_store.set_config(gw_config)
            logging.getLogger("omnillm.gateway").warning(
                "En la Plataforma el router solo escucha en este equipo: su configuración pasa a 127.0.0.1 y sin "
                "nombres permitidos (los demás entran por la pasarela)."
            )
    # ck-hub's registry says which projects are NDA; `ck_manager` (below) knows where the hub listens.
    ck_project_flags = HubProjectFlags(lambda: ck_manager.hub_base_url(), hub_token=lambda: ck_manager.hub_token())
    gateway_server = GatewayServer(
        create_gateway_app(
            gateway_store,
            gateway_active_engine,
            on_local_progress=telemetry.record_generation_progress,
            on_local_complete=telemetry.record_generation_complete,
            confidential_project=ck_project_flags.is_confidential,
            project_mode=ck_project_flags.context_mode,
            nda_project=ck_project_flags.forces_private,
            known_project=ck_project_flags.knows,
            usage=open_ledger(store.data_dir),
            service=service,
            # Read once, above: only the Plataforma's gateway knows it (the trusted branch exists only with it).
            router_token=router_token,
        )
    )

    def local_llm_url_provider() -> Optional[str]:
        st = proc_mgr.get_state()
        if st.status != "running" or not st.api_url:
            return None
        host = urlparse(st.api_url).hostname or ""
        if not is_loopback_host(host):
            return None
        return f"{st.api_url.rstrip('/')}/v1"

    ck_manager = ContextKernelManager(
        store.data_dir,
        gateway_store,
        local_llm_url_provider=local_llm_url_provider,
    )

    agent_harness: Optional[AgentHarness] = None
    ck_api_router = None
    ck_hub_service = None
    if not service:
        agent_harness = AgentHarness(
            agent_dir=store.data_dir / "agent",
            default_workspace=ROOT_DIR,
            on_progress=telemetry.record_generation_progress,
            on_complete=telemetry.record_generation_complete,
        )

        # The embedded MicroHarness's «Context Kernel» page (`/api/ck`) talks to the hub OmniLLm already owns: the
        # platform's (OMNILLM_CK_HUB_URL) or ck_manager's. It must never start a second one, so its HubService gets
        # that URL and no autostart (it reads CK_HUB_URL/CK_HUB_AUTOSTART from this process; values given by whoever
        # launched OmniLLm win). A hub port changed later in OmniLLm's settings applies after a restart.
        os.environ.setdefault("CK_HUB_URL", ck_manager.hub_base_url())
        os.environ.setdefault("CK_HUB_AUTOSTART", "0")
        ck_api_router, ck_hub_service = create_context_kernel_router(agent_harness, agent_endpoint_provider)

    def _can_auto_install_update() -> bool:
        st = proc_mgr.get_state()
        return st.status not in ("starting", "loading", "running")

    updater = UpdateManager(
        app_name=APP_NAME,
        current_version=APP_VERSION,
        github_repo=GITHUB_REPO,
        data_dir=store.data_dir,
        is_frozen_fn=lambda: bool(getattr(sys, "frozen", False)),
        project_root=ROOT_DIR,
        can_auto_install_fn=_can_auto_install_update,
    )

    class _RuntimeOverlayUpdateManager(UpdateManager):
        """Capture verified SHA256SUMS + SHA256SUMS.sig so overlays are re-verified at startup."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._verified_checksums: bytes = b""
            self._verified_checksums_sig: bytes = b""

        async def _verify_downloaded_asset(self, part: Path, asset_name: str) -> None:
            self._verified_checksums = b""
            self._verified_checksums_sig = b""
            sums_bytes = b""
            sig_bytes = b""
            orig_dl = self._download_text_asset

            async def _capturing_dl(url: str) -> bytes:
                nonlocal sums_bytes, sig_bytes
                data = await orig_dl(url)
                if url == self._state.checksums_url:
                    sums_bytes = data
                elif url == self._state.checksums_sig_url:
                    sig_bytes = data
                return data

            self._download_text_asset = _capturing_dl  # type: ignore[method-assign]
            try:
                await super()._verify_downloaded_asset(part, asset_name)
            finally:
                self._download_text_asset = orig_dl  # type: ignore[method-assign]
            self._verified_checksums = sums_bytes
            self._verified_checksums_sig = sig_bytes

    harness_info = resolve_harness_runtime(store.data_dir)
    mh_updater = _RuntimeOverlayUpdateManager(
        app_name="MicroHarness",
        current_version=MH_APP_VERSION,
        github_repo=MH_GITHUB_REPO,
        data_dir=store.data_dir,
        is_frozen_fn=lambda: True,
        can_auto_install_fn=_can_auto_install_update,
        prefs_filename="microharness_update_prefs.json",
        asset_selector=select_runtime_bundle_asset,
        custom_installer=lambda tar_path, ver: install_runtime_bundle(
            tar_path,
            ver,
            store.data_dir,
            checksums_bytes=mh_updater._verified_checksums,
            checksums_sig_bytes=mh_updater._verified_checksums_sig,
        ),
        version_filter=is_compatible_harness_version,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        loop = asyncio.get_running_loop()
        proc_mgr.bind_loop(loop)
        telemetry.start()
        if not service:
            updater.startup_check_and_maybe_update()
            mh_updater.startup_check_and_maybe_update()
        gw_cfg = gateway_store.get_config()
        if gw_cfg.enabled:
            await gateway_server.start(gw_cfg)
        # With OMNILLM_CK_* (the platform supervises ck-hub and the engines) OmniLLm starts none of its own.
        if ck_manager.get_config().enabled and not ck_manager.managed_externally:
            try:
                await ck_manager.start()
            except RuntimeError:
                pass
        try:
            yield
        finally:
            if ck_hub_service is not None:
                ck_hub_service.stop()
            await ck_manager.stop()
            await gateway_server.stop()
            await mh_updater.stop()
            await updater.stop()
            await telemetry.stop()
            proc_mgr.stop_engine(store.get_settings())

    # No /docs nor /redoc: they run a script from a CDN in this origin, which can do whatever the UI can.
    app = FastAPI(title=APP_NAME, version=APP_VERSION, lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    # No CORS: the UI is served from the same origin (in development, through Vite's proxy).
    # Extra hosts to open it from another machine: OMNILLM_ALLOWED_HOSTS=my-pc.local,192.168.1.20
    # Inner middleware enforces the strict remote LAN allowlist after LocalOnlyMiddleware authenticates.
    app.add_middleware(RemoteLanAllowlistMiddleware)
    app.add_middleware(
        LocalOnlyMiddleware,
        extra_hosts=list(allowed_hosts),
        env_var="OMNILLM_ALLOWED_HOSTS",
        origins_env_var="OMNILLM_ALLOWED_ORIGINS",
        auth_token_env_var="OMNILLM_LAN_TOKEN",
        # Set by a host that supervises OmniLLm (the Plataforma): only it may call this service.
        internal_token_env_var="OMNILLM_INTERNAL_TOKEN",
        # RemoteLanAllowlistMiddleware supersedes the legacy prefix denylist with a strict
        # allowlist and full IPv4-mapped IPv6 loopback handling.
        lan_restricted_prefixes=(),
    )

    # Store references on app.state for tests/introspection
    app.state.store = store
    app.state.proc_mgr = proc_mgr
    app.state.telemetry = telemetry
    app.state.hf_svc = hf_svc
    app.state.installer = installer
    app.state.model_probe = model_probe
    app.state.agent_harness = agent_harness
    app.state.updater = updater
    app.state.mh_updater = mh_updater
    app.state.harness_info = harness_info
    app.state.client_paths = {}
    app.state.gateway_store = gateway_store
    app.state.gateway_server = gateway_server
    app.state.ck_manager = ck_manager

    app.state.service_mode = service
    if agent_harness is not None:
        app.include_router(create_agent_router(agent_harness, agent_endpoint_provider), prefix="/api/agent")
    app.include_router(create_updates_router(updater), prefix="/api/updates")
    app.include_router(
        create_gateway_router(
            gateway_store, gateway_server, gateway_active_engine, ck_project_flags.list_projects, service=service
        ),
        prefix="/api/gateway",
    )
    app.include_router(create_ck_router(ck_manager), prefix="/api/context-kernel")
    if ck_api_router is not None:
        app.include_router(ck_api_router, prefix="/api/ck")
        app.include_router(create_updates_router(mh_updater), prefix="/api/updates/microharness")

    # ── System & Telemetry ────────────────────────────────────────────────
    @app.get("/api/app/mode")
    async def app_mode() -> dict[str, Any]:
        return {
            "mode": "omnillm",
            "name": APP_NAME,
            "version": APP_VERSION,
            # In service mode there is no embedded MicroHarness: it runs as its own service.
            "service": service,
            "micro_harness_version": "" if service else MH_APP_VERSION,
            "micro_harness_source": "" if service else harness_info.source,
            "micro_harness_warning": "" if service else (get_harness_startup_warning() or ""),
        }

    @app.get("/api/system/info")
    async def system_info() -> dict[str, Any]:
        vm = psutil.virtual_memory()
        gpus = await asyncio.to_thread(query_gpus)
        return {
            "os": platform.platform(),
            "platform_system": platform_key(),
            "python": platform.python_version(),
            "cpu_count_logical": psutil.cpu_count(logical=True) or 0,
            "cpu_count_physical": psutil.cpu_count(logical=False) or 0,
            "ram_total_bytes": int(vm.total),
            "ram_available_bytes": int(vm.available),
            "gpus": [g.model_dump(mode="json") for g in gpus],
            "lan_ips": await asyncio.to_thread(get_lan_ipv4_addresses),
        }

    @app.get("/api/telemetry/history")
    async def telemetry_history() -> list[dict[str, Any]]:
        hist = telemetry.get_history()
        if not hist:
            hist = [await asyncio.to_thread(telemetry.get_latest)]
        return [h.model_dump(mode="json") for h in hist]

    @app.post("/api/telemetry/reset")
    async def telemetry_reset() -> dict[str, str]:
        telemetry.reset_token_counters()
        return {"status": "ok"}

    # ── Engines ───────────────────────────────────────────────────────────
    @app.get("/api/engines")
    async def list_engines() -> list[dict[str, Any]]:
        settings = store.get_settings()
        statuses = await asyncio.to_thread(
            lambda: [ADAPTERS[eid].detect(settings).model_dump(mode="json") for eid in ADAPTERS]
        )
        return statuses

    @app.post("/api/engines/detect")
    async def autodetect_engines() -> AppSettings:
        settings = store.get_settings()
        detected = await asyncio.to_thread(detect_default_engine_paths, store.data_dir)
        for k, v in detected.items():
            if v and not settings.engine_paths.get(k):
                settings.engine_paths[k] = v
        store.save_settings(settings)
        model_probe.invalidate()
        return store.get_settings_masked()

    @app.get("/api/engines/install/catalog")
    async def engine_install_catalog() -> list[dict[str, Any]]:
        return [item.model_dump(mode="json") for item in get_install_catalog()]

    @app.post("/api/engines/install/{engine_id}")
    async def start_engine_install(engine_id: EngineId) -> dict[str, Any]:
        try:
            job = installer.start_install(engine_id)
            return job.model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/engines/install/jobs")
    async def list_engine_install_jobs() -> list[dict[str, Any]]:
        return [j.model_dump(mode="json") for j in installer.list_jobs()]

    @app.get("/api/engines/strata/presets")
    async def strata_presets() -> list[dict[str, Any]]:
        settings = store.get_settings()
        try:
            presets = await asyncio.to_thread(list_strata_presets, settings)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"No se pudieron leer los presets de Strata: {exc}") from exc
        return [p.model_dump(mode="json") for p in presets]

    @app.post("/api/engines/preview", response_model=EnginePreviewResponse)
    async def preview_engine(config: LaunchConfig) -> EnginePreviewResponse:
        config = _service_launch_config(config) if service else _resolve_launch_config(config, store)
        settings = store.get_settings()
        adapter = get_adapter(config.engine)
        try:
            spec = (
                adapter.build_launch_spec(config, settings, store.runtime_dir, local_only=True)
                if service
                else adapter.build_launch_spec(config, settings, store.runtime_dir)
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return EnginePreviewResponse(
            command=spec.preview_cmd,
            argv=mask_argv_secrets(spec.argv),
            api_url=spec.api_base_url,
            health_url=spec.health_url,
            bind_host=spec.bind_host,
            external_access=spec.external_access,
            external_urls=spec.external_urls,
            generated_files=spec.generated_files,
            warnings=spec.warnings,
        )

    @app.post("/api/engines/start")
    async def start_engine(config: LaunchConfig) -> dict[str, Any]:
        # Service mode: this machine only and a key of its own (the ProcessManager forces both again).
        config = _service_launch_config(config) if service else _resolve_launch_config(config, store)
        settings = store.get_settings()
        try:
            split_extra_args(config.extra_args)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _, is_external = resolve_bind_host(config)
        if is_external and not (config.strata_preset or "").strip():
            if config.engine == "ollama" and not config.allow_unauthenticated_external:
                raise HTTPException(
                    status_code=400,
                    detail="Ollama no admite API Key en la red local. Confirma explícitamente el acceso externo sin autenticación si deseas continuar.",
                )
            if config.engine != "ollama" and not (config.api_key or "").strip() and not config.allow_unauthenticated_external:
                raise HTTPException(
                    status_code=400,
                    detail="Para exponer el servidor en la red local debes configurar una API Key o confirmar el lanzamiento sin autenticación.",
                )
        try:
            await asyncio.to_thread(proc_mgr.start_engine, config, settings)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return proc_mgr.get_state(mask_secrets=True).model_dump(mode="json")

    @app.post("/api/engines/stop")
    async def stop_engine() -> dict[str, Any]:
        settings = store.get_settings()
        await asyncio.to_thread(proc_mgr.stop_engine, settings)
        return proc_mgr.get_state(mask_secrets=True).model_dump(mode="json")

    @app.get("/api/engines/status")
    async def engine_status() -> dict[str, Any]:
        return proc_mgr.get_state(mask_secrets=True).model_dump(mode="json")

    @app.get("/api/logs")
    async def get_logs() -> dict[str, Any]:
        return {"lines": proc_mgr.get_logs()}

    @app.post("/api/logs/clear")
    async def clear_logs() -> dict[str, str]:
        proc_mgr.clear_logs()
        return {"status": "ok"}

    # ── Local Models & Folders ────────────────────────────────────────────
    @app.get("/api/models/local")
    async def list_local_models() -> list[dict[str, Any]]:
        settings = store.get_settings()
        models = await asyncio.to_thread(scan_local_models, settings, True)
        return [m.model_dump(mode="json") for m in models]

    @app.get("/api/models/compatible", response_model=EngineCompatibleModelsResponse)
    async def list_compatible_models(
        engine: EngineId = Query(...),
        refresh: bool = Query(default=False),
    ) -> EngineCompatibleModelsResponse:
        settings = store.get_settings()
        return await asyncio.to_thread(
            model_probe.get_compatible_models,
            engine,
            settings,
            store.runtime_dir,
            None,
            refresh,
        )

    @app.post("/api/models/rescan")
    async def rescan_models() -> list[dict[str, Any]]:
        model_probe.invalidate()
        settings = store.get_settings()
        models = await asyncio.to_thread(scan_local_models, settings, True)
        return [m.model_dump(mode="json") for m in models]

    @app.get("/api/folders")
    async def get_folders() -> list[dict[str, Any]]:
        return [f.model_dump(mode="json") for f in store.get_settings().model_folders]

    @app.post("/api/folders")
    async def add_folder(req: FolderAddRequest, request: Request) -> AppSettings:
        if _is_remote_request(request):
            raise HTTPException(status_code=403, detail="No se permite añadir carpetas desde un equipo remoto.")
        if not req.path.strip():
            raise HTTPException(status_code=400, detail="Ruta vacía")
        try:
            store.add_folder(req.path.strip(), req.label.strip())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        model_probe.invalidate()
        return store.get_settings_masked()

    @app.delete("/api/folders")
    async def delete_folder(req: FolderDeleteRequest, request: Request) -> AppSettings:
        if _is_remote_request(request):
            raise HTTPException(status_code=403, detail="No se permite eliminar carpetas desde un equipo remoto.")
        store.remove_folder(req.path)
        model_probe.invalidate()
        return store.get_settings_masked()

    @app.post("/api/dialogs/pick-folder")
    async def dialog_pick_folder() -> dict[str, Optional[str]]:
        chosen = await asyncio.to_thread(pick_folder)
        return {"path": chosen}

    @app.post("/api/dialogs/pick-file")
    async def dialog_pick_file(req: PickFileRequest) -> dict[str, Optional[str]]:
        chosen = await asyncio.to_thread(pick_file, req.title, req.filetypes)
        return {"path": chosen}

    @app.get("/api/fs/browse")
    async def fs_browse(
        path: str = Query(default=""),
        mode: Literal["file", "folder"] = Query(default="file"),
        extensions: str = Query(default=""),
    ) -> dict[str, Any]:
        settings = store.get_settings()

        def _browse() -> dict[str, Any]:
            if os.name == "nt":
                drives = [f"{d}:\\" for d in string.ascii_uppercase if os.path.exists(f"{d}:\\")]
            else:
                drives = ["/"]

            shortcuts: list[dict[str, str]] = []
            seen_sc: set[str] = set()
            home = Path.home()
            candidates: list[tuple[str, Path]] = []
            if os.name != "nt":
                candidates.append(("Inicio", home))
            candidates.extend([
                ("Escritorio", home / "Desktop"),
                ("Documentos", home / "Documents"),
                ("Descargas", home / "Downloads"),
            ])
            if sys.platform == "darwin":
                candidates.append(("Volúmenes", Path("/Volumes")))
            elif os.name != "nt":
                candidates.extend([
                    ("Montajes (/mnt)", Path("/mnt")),
                    ("Discos (/media)", Path("/media")),
                ])
            for mf in settings.model_folders:
                candidates.append((mf.label or Path(mf.path).name or mf.path, Path(mf.path)))

            for label, p in candidates:
                if p.exists() and p.is_dir():
                    norm = str(p).rstrip("\\/").lower()
                    if norm not in seen_sc:
                        seen_sc.add(norm)
                        shortcuts.append({"label": label, "path": str(p)})

            ext_set = {
                e.strip().lower() if e.strip().startswith(".") else f".{e.strip().lower()}"
                for e in extensions.split(",")
                if e.strip()
            }

            raw_path = path.strip()
            if not raw_path:
                entries = [
                    {"name": drv, "path": drv, "is_dir": True, "size_bytes": 0}
                    for drv in drives
                ]
                return {
                    "current_path": "",
                    "parent_path": "",
                    "drives": drives,
                    "shortcuts": shortcuts,
                    "entries": entries,
                }

            target = Path(raw_path).expanduser()
            if target.is_file():
                target = target.parent
            if not target.exists() or not target.is_dir():
                raise HTTPException(status_code=400, detail=f"La carpeta no existe: {raw_path}")

            resolved = target.resolve()
            parent = str(resolved.parent) if resolved.parent != resolved else ""

            dirs: list[dict[str, Any]] = []
            files: list[dict[str, Any]] = []
            try:
                with os.scandir(resolved) as it:
                    for entry in it:
                        try:
                            is_dir = entry.is_dir(follow_symlinks=False)
                        except OSError:
                            continue
                        if is_dir:
                            dirs.append(
                                {
                                    "name": entry.name,
                                    "path": entry.path,
                                    "is_dir": True,
                                    "size_bytes": 0,
                                }
                            )
                        elif mode == "file":
                            if ext_set and Path(entry.name).suffix.lower() not in ext_set:
                                continue
                            try:
                                sz = entry.stat(follow_symlinks=False).st_size
                            except OSError:
                                sz = 0
                            files.append(
                                {
                                    "name": entry.name,
                                    "path": entry.path,
                                    "is_dir": False,
                                    "size_bytes": sz,
                                }
                            )
            except PermissionError as exc:
                raise HTTPException(status_code=403, detail=f"Sin permisos para leer {resolved}: {exc}") from exc

            dirs.sort(key=lambda x: x["name"].lower())
            files.sort(key=lambda x: x["name"].lower())
            return {
                "current_path": str(resolved),
                "parent_path": parent,
                "drives": drives,
                "shortcuts": shortcuts,
                "entries": [*dirs, *files],
            }

        return await asyncio.to_thread(_browse)

    # ── Presets ───────────────────────────────────────────────────────────
    @app.get("/api/presets")
    async def get_presets() -> list[dict[str, Any]]:
        return [p.model_dump(mode="json") for p in store.list_presets(mask_secrets=True)]

    @app.post("/api/presets")
    async def save_preset(body: PresetSaveBody) -> dict[str, Any]:
        if not body.name.strip():
            raise HTTPException(status_code=400, detail="Nombre de preset requerido")
        p = store.save_preset(body.name, body.config, body.id, mask_secrets=True)
        return p.model_dump(mode="json")

    @app.delete("/api/presets/{preset_id}")
    async def delete_preset(preset_id: str) -> dict[str, bool]:
        return {"deleted": store.delete_preset(preset_id)}

    # ── Hugging Face ──────────────────────────────────────────────────────
    @app.get("/api/hf/search")
    async def hf_search(
        q: str = Query(default=""),
        engine: str = Query(default="all"),
        variant: str = Query(default="all"),
        limit: int = Query(default=24, ge=1, le=50),
    ) -> list[dict[str, Any]]:
        settings = store.get_settings()
        res = await asyncio.to_thread(hf_svc.search_models, q, engine, variant, limit, settings.hf_token)
        return [r.model_dump(mode="json") for r in res]

    @app.get("/api/hf/repo-files")
    async def hf_repo_files(repo_id: str = Query(...)) -> list[dict[str, Any]]:
        settings = store.get_settings()
        snap = await asyncio.to_thread(telemetry.get_latest)
        gpu_vram = snap.gpus[0].vram_total_mib if snap.gpus else 0.0
        try:
            opts = await asyncio.to_thread(
                hf_svc.get_repo_quants,
                repo_id,
                gpu_vram,
                snap.ram_total_bytes,
                settings.hf_token,
            )
            return [o.model_dump(mode="json") for o in opts]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"No se pudo inspeccionar {repo_id}: {exc}") from exc

    @app.post("/api/hf/download")
    async def hf_download(req: DownloadRequest) -> dict[str, Any]:
        settings = store.get_settings()
        try:
            target = validate_folder_path(req.target_dir.strip() or settings.default_download_dir)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not target:
            raise HTTPException(status_code=400, detail="Carpeta de destino requerida")
        req.target_dir = target
        task = hf_svc.start_download(req, token=settings.hf_token)
        return task.model_dump(mode="json")

    @app.get("/api/hf/downloads")
    async def hf_downloads() -> list[dict[str, Any]]:
        return [d.model_dump(mode="json") for d in hf_svc.list_downloads()]

    @app.post("/api/hf/downloads/{task_id}/cancel")
    async def hf_cancel_download(task_id: str) -> dict[str, bool]:
        return {"cancelled": hf_svc.cancel_download(task_id)}

    @app.post("/api/hf/downloads/{task_id}/retry")
    async def hf_retry_download(task_id: str) -> dict[str, bool]:
        return {"retried": hf_svc.retry_download(task_id, token=store.get_settings().hf_token)}

    # ── Chat Playground Proxy (measures TTFT & tok/s in real time) ────────
    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatStreamRequest):
        st = proc_mgr.get_state()
        if st.status != "running" or not st.api_url:
            raise HTTPException(status_code=503, detail="No hay ningún servidor de modelo activo y listo.")

        model_name = req.model or st.model_name or "default"
        if st.engine == "ollama" and st.model_path.lower().endswith(".gguf"):
            slug = Path(st.model_path).stem.lower()
            model_name = f"llmforge-{slug}"

        payload: dict[str, Any] = {
            "model": model_name,
            "messages": [m.model_dump(mode="json") for m in req.messages],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if req.temperature is not None:
            payload["temperature"] = req.temperature
        if req.max_tokens is not None:
            payload["max_tokens"] = req.max_tokens
        if req.top_p is not None:
            payload["top_p"] = req.top_p

        headers = {"Content-Type": "application/json"}
        if st.config and st.config.api_key:
            headers["Authorization"] = f"Bearer {st.config.api_key}"

        endpoint = f"{st.api_url}/v1/chat/completions"

        async def event_gen():
            t0 = time.perf_counter()
            first_token_at: Optional[float] = None
            output_chunks = 0
            usage_prompt = 0
            usage_output = 0

            try:
                stream_timeout = httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0)
                async with httpx.AsyncClient(timeout=stream_timeout, trust_env=False) as client:
                    async with client.stream("POST", endpoint, json=payload, headers=headers) as resp:
                        if resp.status_code >= 400:
                            err_text = await resp.aread()
                            yield f"data: {json.dumps({'error': err_text.decode('utf-8', 'replace')})}\n\n"
                            return

                        async for raw_line in resp.aiter_lines():
                            if not raw_line:
                                continue
                            if not raw_line.startswith("data:"):
                                continue
                            data_part = raw_line[5:].strip()
                            if data_part == "[DONE]":
                                break
                            try:
                                parsed = json.loads(data_part)
                            except json.JSONDecodeError:
                                continue

                            if isinstance(parsed.get("usage"), dict):
                                u = parsed["usage"]
                                usage_prompt = int(u.get("prompt_tokens") or usage_prompt or 0)
                                usage_output = int(u.get("completion_tokens") or usage_output or 0)

                            choices = parsed.get("choices") or []
                            if choices:
                                delta = choices[0].get("delta") or {}
                                content_piece = delta.get("content") or delta.get("reasoning_content") or ""
                                if content_piece:
                                    now = time.perf_counter()
                                    if first_token_at is None:
                                        first_token_at = now
                                    output_chunks += 1
                                    gen_elapsed = max(0.05, now - first_token_at)
                                    live_tps = (usage_output or output_chunks) / gen_elapsed
                                    ttft_ms = (first_token_at - t0) * 1000.0
                                    telemetry.record_generation_progress(decode_tps=live_tps, ttft_ms=ttft_ms)

                            yield f"data: {data_part}\n\n"

                total_elapsed = max(0.05, time.perf_counter() - (first_token_at or t0))
                final_out = usage_output or output_chunks
                final_tps = final_out / total_elapsed if final_out > 0 else 0.0
                ttft_ms = ((first_token_at - t0) * 1000.0) if first_token_at else 0.0
                telemetry.record_generation_complete(
                    prompt_tokens=usage_prompt,
                    output_tokens=final_out,
                    decode_tps=final_tps,
                    ttft_ms=ttft_ms,
                )
                meta = {
                    "llm_forge_stats": {
                        "ttft_ms": round(ttft_ms, 1),
                        "decode_tps": round(final_tps, 2),
                        "prompt_tokens": usage_prompt,
                        "output_tokens": final_out,
                    }
                }
                yield f"data: {json.dumps(meta)}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'error': str(exc)})}\n\n"

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    # ── Client Connectors (OpenCode & DeepSeek Harness) ───────────────────
    @app.get("/api/clients/status")
    async def clients_status() -> dict[str, Any]:
        cp = getattr(app.state, "client_paths", {}) or {}
        return await asyncio.to_thread(
            get_clients_status,
            cp.get("opencode"),
            cp.get("deepseek-harness"),
        )

    @app.post("/api/clients/configure/{client}")
    async def configure_client_endpoint(
        client: Literal["opencode", "deepseek-harness"],
        via: Optional[Literal["router", "motor"]] = Query(default=None),
    ) -> dict[str, Any]:
        if service:
            raise HTTPException(status_code=409, detail=CONNECT_THROUGH_PLATFORM)
        st = proc_mgr.get_state()
        if st.status != "running" or not st.api_url:
            raise HTTPException(
                status_code=409,
                detail="Debes levantar un servidor de modelo antes de configurar este cliente.",
            )

        cfg = st.config
        api_key = cfg.api_key if cfg else ""
        max_ctx = cfg.max_context if cfg else 32768
        max_out = cfg.max_output_tokens if cfg else 4096
        vision = cfg.vision if cfg else "off"
        engine = st.engine or (cfg.engine if cfg else "basalt")

        # Through the router (default when it is running) the client gets a stable URL,
        # its own key and the `omnillm` model, which follows whatever engine is running.
        route = via or ("router" if gateway_server.listening else "motor")
        if route == "router":
            listening = gateway_server.listening
            if listening is None:
                raise HTTPException(status_code=409, detail="Activa el router de OmniLLm antes de conectar el cliente a través de él.")
            _, client_key = gateway_store.rotate_client(client, name=client)
            api_url = f"http://{listening.host}:{listening.port}"
            model_id = "omnillm"
            api_key = client_key
            engine = f"router · {engine}"
        else:
            api_url = st.api_url
            model_id = await asyncio.to_thread(
                resolve_served_model_id,
                st.api_url,
                st.model_name,
                api_key,
            )
        cp = getattr(app.state, "client_paths", {}) or {}
        if client == "opencode":
            result = await asyncio.to_thread(
                configure_opencode,
                api_url,
                model_id,
                engine,
                max_ctx,
                max_out,
                api_key,
                vision,
                cp.get("opencode"),
            )
        else:
            result = await asyncio.to_thread(
                configure_deepseek_harness,
                api_url,
                model_id,
                engine,
                max_ctx,
                max_out,
                api_key,
                vision,
                cp.get("deepseek-harness"),
            )
        return {**result, "via": route}

    # ── Settings ──────────────────────────────────────────────────────────
    @app.get("/api/settings")
    async def get_settings() -> AppSettings:
        return store.get_settings_masked()

    @app.put("/api/settings")
    async def update_settings(new_settings: AppSettings, request: Request) -> AppSettings:
        if _is_remote_request(request):
            current = store.get_settings()
            masked_current = store.get_settings_masked()
            for field_name in AppSettings.model_fields:
                if field_name in _REMOTE_ALLOWED_SETTINGS_FIELDS:
                    continue
                new_val = getattr(new_settings, field_name)
                if field_name == "hf_token":
                    if new_val != masked_current.hf_token and new_val != current.hf_token:
                        raise HTTPException(
                            status_code=403,
                            detail="No se permite modificar `hf_token` desde un equipo remoto.",
                        )
                elif new_val != getattr(current, field_name):
                    raise HTTPException(
                        status_code=403,
                        detail=f"No se permite modificar `{field_name}` desde un equipo remoto.",
                    )
        try:
            store.save_settings(new_settings)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        model_probe.invalidate()
        return store.get_settings_masked()

    # ── WebSockets ────────────────────────────────────────────────────────
    @app.websocket("/ws/telemetry")
    async def ws_telemetry(ws: WebSocket) -> None:
        await ws.accept()
        q = telemetry.subscribe()
        try:
            latest = telemetry.get_latest()
            await ws.send_json(latest.model_dump(mode="json"))
            while True:
                snap = await q.get()
                await ws.send_json(snap.model_dump(mode="json"))
        except WebSocketDisconnect:
            pass
        finally:
            telemetry.unsubscribe(q)

    @app.websocket("/ws/logs")
    async def ws_logs(ws: WebSocket) -> None:
        await ws.accept()
        q = proc_mgr.subscribe_logs()
        try:
            for line in proc_mgr.get_logs():
                await ws.send_text(line)
            while True:
                line = await q.get()
                await ws.send_text(line)
        except WebSocketDisconnect:
            pass
        finally:
            proc_mgr.unsubscribe_logs(q)

    # ── Embedded MicroHarness UI (not in service mode) ────────────────────
    @app.get("/micro-harness", include_in_schema=not service)
    async def redirect_micro_harness():
        if service:
            raise HTTPException(status_code=404, detail="Not found")
        return RedirectResponse(url="/micro-harness/", status_code=307)

    @app.get("/micro-harness/{full_path:path}", include_in_schema=not service)
    async def serve_micro_harness_ui(full_path: str):
        if service:
            raise HTTPException(status_code=404, detail="Not found")
        ui_root = resolve_harness_runtime(store.data_dir).ui_dir.resolve()
        if not ui_root.exists():
            raise HTTPException(status_code=503, detail="UI de MicroHarness no compilada")
        rel = full_path.lstrip("/\\")
        if rel:
            candidate = (ui_root / rel).resolve()
            if not candidate.is_relative_to(ui_root):
                raise HTTPException(status_code=404, detail="Not found")
            if candidate.is_file():
                return FileResponse(str(candidate))
            if "." in Path(rel).name:
                raise HTTPException(status_code=404, detail="Not found")
        index_html = ui_root / "index.html"
        if not index_html.is_file():
            raise HTTPException(status_code=503, detail="UI de MicroHarness no disponible")
        return FileResponse(str(index_html), headers={"Cache-Control": "no-cache"})

    # ── Frontend Static SPA Hosting ───────────────────────────────────────
    if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
        assets_dir = FRONTEND_DIST / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/favicon.ico")
        async def serve_favicon():
            ico = FRONTEND_DIST / "favicon.ico"
            if ico.exists() and ico.is_file():
                return FileResponse(str(ico))
            raise HTTPException(status_code=404, detail="Not found")

        dist_root = FRONTEND_DIST.resolve()

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str):
            if full_path.startswith("api/") or full_path.startswith("ws/") or full_path.startswith("micro-harness/"):
                raise HTTPException(status_code=404, detail="Not found")
            # uvicorn decodes %2e/%2f and pathlib drops the base for absolute paths ("//etc/passwd"):
            # serve only files that resolve inside the frontend build.
            candidate = (dist_root / full_path.lstrip("/\\")).resolve()
            if full_path and candidate.is_relative_to(dist_root) and candidate.is_file():
                return FileResponse(str(candidate))
            # Always revalidated: a cached index.html keeps loading the previous build's bundle after an update.
            return FileResponse(str(FRONTEND_DIST / "index.html"), headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
