"""Engines in the Plataforma's service mode: on 127.0.0.1 only, with a key OmniLLm generates and never shows.

Also what holds in every mode: abbreviated or `--set` flags can't open the network or drop the key, and the telemetry
sends the engine's key to its `/metrics`.
"""
from __future__ import annotations

import asyncio
import stat
import sys
import time
from pathlib import Path

import httpx
import pytest

from backend.engines import get_adapter
from backend.engines import strata as strata_mod
from backend.engines.base import extra_args_listen_beyond, split_extra_args, validate_extra_args
from backend.models import AppSettings, LaunchConfig, TelemetrySnapshot
from backend.services import telemetry as telemetry_mod
from backend.services.process_manager import ProcessManager
from backend.services.telemetry import TelemetryService

LOCAL_TAIL = ["--access", "local", "--api-key-env", "STRATA_API_KEY"]


# ── extra arguments (always) ─────────────────────────────────────────────
@pytest.mark.parametrize(
    "bad",
    [
        "--acc lan", "--lis 0.0.0.0", "--no-api", "--new-k", "--hos 0.0.0.0", "--por 9000", "--ACCESS=lan",
        "--Api_Key=x", "--Show_Key", "--show-key", "--new-key", "--no-api-key", "--api-key-env MI_CLAVE",
        "--log 1", "--tru", "--set host=0.0.0.0", "--set=api_key=x", "--set server.listen=0.0.0.0",
        "--set ACCESS=lan", "--set 'api-key=x'", "--thinking off --set apiKey=x", "--se host=0.0.0.0",
        "--s=listen=0.0.0.0",
        # Shorter than the abbreviations checked, but Strata's parser takes them for --show-key, --new-key, --access.
        "--sh", "--SH", "--ne", "--ne=x", "--ac lan", "--Ac=lan",
    ],
)
def test_managed_flags_are_refused_abbreviated_too(bad: str) -> None:
    with pytest.raises(ValueError, match="Opción no permitida en extra_args"):
        split_extra_args(bad)


@pytest.mark.parametrize("bad", ["--sh", "--ne", "--ac lan"])
def test_strata_never_gets_the_short_abbreviations_of_its_key_and_access_flags(tmp_path: Path, bad: str) -> None:
    """`--sh` would print the preset's key into the engine's log (and launch nothing); `--ne` would replace the
    internal key with one OmniLLm does not know; `--ac lan` would open the network where no last flag closes it."""
    for cfg in (
        LaunchConfig(engine="strata", strata_preset="Qwen4", port=8080, api_key="clave", extra_args=bad),
        LaunchConfig(engine="strata", model_path=str(tmp_path / "m.gguf"), api_key="clave", extra_args=bad),
    ):
        for local_only in (True, False):
            with pytest.raises(ValueError, match="Opción no permitida en extra_args"):
                get_adapter("strata").build_launch_spec(cfg, _settings(tmp_path), tmp_path, local_only=local_only)


@pytest.mark.parametrize(
    "ok",
    ["--flash-attn", "--ctx-size 4096", "--thinking off", "--set temperature=0.2", "--se temperature=0.2",
     "--log-format json", "--no-mmap", "--ho", "--api-server-count 2"],
)
def test_other_flags_still_pass(ok: str) -> None:
    assert split_extra_args(ok) == ok.split()


@pytest.mark.parametrize("engine", ["strata", "llamacpp", "vllm"])
def test_the_api_refuses_abbreviated_managed_flags(tmp_path: Path, engine: str) -> None:
    from fastapi.testclient import TestClient

    from backend.main import create_app

    with TestClient(create_app(data_dir=tmp_path / "data", service=False), base_url="http://127.0.0.1:7860") as client:
        bad_args = ("--acc lan", "--lis 0.0.0.0", "--no-api", "--new-k", "--set host=0.0.0.0", "--sh", "--ne", "--ac lan")
        for bad in bad_args:
            payload = LaunchConfig(engine=engine, model_path=str(tmp_path / "m.gguf"), extra_args=bad).model_dump()
            assert client.post("/api/engines/preview", json=payload).status_code == 400, bad
            assert client.post("/api/engines/start", json=payload).status_code == 400, bad
        assert client.get("/api/engines/status").json()["status"] == "stopped"


def test_validate_extra_args_checks_the_value_after_set() -> None:
    assert validate_extra_args(["--set", "temperature=0.1"]) == ["--set", "temperature=0.1"]
    with pytest.raises(ValueError):
        validate_extra_args(["--set", "listen=0.0.0.0"])
    assert validate_extra_args(["--set"]) == ["--set"]  # nothing after it: nothing to change


# ── extra arguments of an engine already running (adoption) ──────────────
@pytest.mark.parametrize(
    "extra",
    [
        "--access lan", "--ACCESS=Lan", "--ac lan", "--a address", "--acc cloudflare", "--li 0.0.0.0",
        "--lis=192.168.1.20", "--hos 0.0.0.0", "--ho ::", "--h 10.0.0.2", "--ho", "--set host=0.0.0.0",
        "--se server.listen=0.0.0.0", "--s=access=lan", "--thinking off --access lan",
    ],
)
def test_extra_args_that_may_have_opened_the_network(extra: str) -> None:
    assert extra_args_listen_beyond(extra) is True


@pytest.mark.parametrize(
    "extra",
    [
        "", "--thinking off", "--access local", "--ACCESS=Local", "--ho 127.0.0.1", "--host=localhost",
        "--listen [::1]", "--set access=local", "--set host=127.0.0.1", "--set temperature=0.2", "--log-format json",
        "--hf-token x", "--help", "--api-key-env MI_CLAVE", "--no-api-key", "--lo", "--sh",
    ],
)
def test_extra_args_that_keep_the_engine_on_this_machine(extra: str) -> None:
    assert extra_args_listen_beyond(extra) is False


# ── launch specs with local_only ─────────────────────────────────────────
def _settings(tmp_path: Path) -> AppSettings:
    return AppSettings(engine_paths={e: str(tmp_path / e) for e in ("basalt", "strata", "llamacpp", "vllm", "ollama")},
                       vllm_use_wsl=False)


NETWORK = {"host": "0.0.0.0", "allow_external": True, "allow_unauthenticated_external": True, "port": 8095}


@pytest.mark.parametrize("engine", ["basalt", "strata", "llamacpp", "vllm", "ollama"])
def test_local_only_listens_on_this_machine_whatever_the_config_asks(tmp_path: Path, monkeypatch, engine: str) -> None:
    monkeypatch.setattr("backend.engines.base.get_lan_ipv4_addresses", lambda: ["192.168.1.42"])
    cfg = LaunchConfig(engine=engine, model_path=str(tmp_path / "m.gguf"), api_key="clave", **NETWORK)
    spec = get_adapter(engine).build_launch_spec(cfg, _settings(tmp_path), tmp_path, local_only=True)
    assert (spec.bind_host, spec.external_access, spec.external_urls) == ("127.0.0.1", False, [])
    assert spec.api_base_url == "http://127.0.0.1:8095"
    assert "0.0.0.0" not in spec.argv and "lan" not in spec.argv
    if engine in ("llamacpp", "vllm"):
        assert spec.argv[spec.argv.index("--host") + 1] == "127.0.0.1"
        # Repeated last, after the extra arguments: the value argparse keeps.
        late = cfg.model_copy(update={"extra_args": "--ho 0.0.0.0"})
        argv = get_adapter(engine).build_launch_spec(late, _settings(tmp_path), tmp_path, local_only=True).argv
        assert argv[-4:] == ["--ho", "0.0.0.0", "--host", "127.0.0.1"]
    if engine == "basalt":
        assert next(iter(spec.generated_files.values()))["server"]["host"] == "127.0.0.1"
    if engine == "ollama":
        assert spec.env["OLLAMA_HOST"] == "127.0.0.1:8095" and any("no admite clave" in w for w in spec.warnings)
    # Without local_only the same config still opens the network (standalone OmniLLm, unchanged).
    assert get_adapter(engine).build_launch_spec(cfg, _settings(tmp_path), tmp_path).external_access is True


def test_strata_local_only_ends_with_local_access_and_the_key(tmp_path: Path) -> None:
    cfg = LaunchConfig(engine="strata", model_path=str(tmp_path / "m.gguf"), api_key="clave",
                       extra_args="--thinking off", **NETWORK)
    spec = get_adapter("strata").build_launch_spec(cfg, _settings(tmp_path), tmp_path, local_only=True)
    assert spec.argv[-6:] == ["--thinking", "off", *LOCAL_TAIL]
    assert "--no-api-key" not in spec.argv and spec.argv.count("--access") == 1
    assert spec.env["STRATA_API_KEY"] == "clave" and "clave" not in spec.argv
    # Never the branch without a key, not even when none was given.
    keyless = cfg.model_copy(update={"api_key": ""})
    argv = get_adapter("strata").build_launch_spec(keyless, _settings(tmp_path), tmp_path, local_only=True).argv
    assert argv[-4:] == LOCAL_TAIL and "--no-api-key" not in argv


def test_a_strata_preset_stays_on_this_machine(tmp_path: Path, monkeypatch) -> None:
    def no_lookup(settings):
        raise AssertionError("local_only does not ask Strata where the preset listens")

    monkeypatch.setattr(strata_mod, "list_presets", no_lookup)
    cfg = LaunchConfig(engine="strata", strata_preset="Qwen4-LAN", strata_preset_access="lan",
                       strata_preset_listen="0.0.0.0", port=8080, api_key="clave", extra_args="--thinking off")
    spec = get_adapter("strata").build_launch_spec(cfg, _settings(tmp_path), tmp_path, local_only=True)
    assert spec.argv[1:] == [
        "launch", "--preset", "Qwen4-LAN", "--port", "8080", "--yes", "--no-tui", "--restart", "--thinking", "off",
        *LOCAL_TAIL,
    ]
    assert (spec.bind_host, spec.external_access, spec.external_urls) == ("127.0.0.1", False, [])
    assert spec.env["STRATA_API_KEY"] == "clave" and spec.health_url == "http://127.0.0.1:8080/health"


# ── the key on /metrics (always) ─────────────────────────────────────────
@pytest.mark.parametrize("engine", ["basalt", "strata", "llamacpp", "vllm"])
def test_metrics_get_the_engine_key_and_health_does_not(engine: str) -> None:
    seen: dict[str, str | None] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen[request.url.path] = request.headers.get("authorization")
        return httpx.Response(200, json={"status": "ok"})

    async def fetch(key: str) -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await get_adapter(engine).fetch_metrics(client, "http://127.0.0.1:8080", key)

    asyncio.run(fetch("clave-interna"))
    assert seen["/metrics"] == "Bearer clave-interna" and seen["/health"] is None
    seen.clear()
    asyncio.run(fetch(""))
    assert seen["/metrics"] is None


def test_ollama_never_sends_a_key() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"models": []})

    async def fetch() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await get_adapter("ollama").fetch_metrics(client, "http://127.0.0.1:11434", "clave")

    asyncio.run(fetch())
    assert seen and all("authorization" not in r.headers for r in seen)


def test_telemetry_passes_the_running_engine_key(monkeypatch) -> None:
    seen: list[tuple[str, str]] = []

    class Adapter:
        async def fetch_metrics(self, client, base_url, api_key=""):
            seen.append((base_url, api_key))
            return {}

    monkeypatch.setattr(telemetry_mod, "get_adapter", lambda engine: Adapter())

    async def scenario() -> None:
        svc = TelemetryService(lambda: ("strata", "running", "http://127.0.0.1:8080"), api_key_provider=lambda: "clave")
        snap = TelemetrySnapshot(timestamp=0.0, cpu_percent=0.0)
        svc._collect_hardware_sync = lambda: snap  # type: ignore[method-assign]
        svc.start()
        for _ in range(100):
            if seen:
                break
            await asyncio.sleep(0.02)
        await svc.stop()

    asyncio.run(scenario())
    assert seen[0] == ("http://127.0.0.1:8080", "clave")
    assert TelemetryService(lambda: (None, "stopped", ""))._engine_key() == ""


# ── ProcessManager in service mode ───────────────────────────────────────
def _fake_engine(tmp_path: Path, name: str = "llama-server") -> Path:
    """An engine binary that prints its arguments, the names in its environment and the key it got (llama.cpp's
    `LLAMA_API_KEY`, as an engine that echoes its settings would), then waits to be stopped."""
    fake = tmp_path / name
    fake.write_text(
        f"#!{sys.executable}\nimport os, sys, time\n"
        "print('ARGS ' + ' '.join(sys.argv[1:]), flush=True)\n"
        "print('ENV ' + ' '.join(sorted(os.environ)), flush=True)\n"
        "print('KEY ' + os.environ.get('LLAMA_API_KEY', '-'), flush=True)\ntime.sleep(30)\n",
        encoding="utf-8",
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    return fake


def _log_lines(pm: ProcessManager, marker: str, count: int = 1) -> list[str]:
    """What follows *marker* in the first *count* log lines that have it (fewer if they don't come in 5 s)."""
    found: list[str] = []
    for _ in range(100):
        found = [ln.split(f" {marker} ", 1)[1] for ln in pm.get_logs() if f" {marker} " in ln]
        if len(found) >= count:
            return found[:count]
        time.sleep(0.05)
    return found


def _log_line(pm: ProcessManager, marker: str) -> str:
    return next(iter(_log_lines(pm, marker)), "")


@pytest.mark.skipif(sys.platform == "win32", reason="a POSIX script stands in for the engine")
def test_service_mode_launches_on_loopback_with_an_internal_key(tmp_path: Path) -> None:
    settings = AppSettings(engine_paths={"llamacpp": str(_fake_engine(tmp_path))})
    pm = ProcessManager(tmp_path / "runtime", service=True)
    (tmp_path / "runtime").mkdir()
    asked = LaunchConfig(engine="llamacpp", model_path=str(tmp_path / "m.gguf"), port=18094, api_key="la-del-navegador",
                         host="0.0.0.0", allow_external=True, allow_unauthenticated_external=True)
    try:
        st = pm.start_engine(asked, settings)
        args = _log_line(pm, "ARGS").split()
        assert args[args.index("--host") + 1] == "127.0.0.1"
        assert "LLAMA_API_KEY" in _log_line(pm, "ENV").split()
        key = pm.get_state().config.api_key
        assert len(key) >= 40 and key != "la-del-navegador"
        assert (st.bind_host, st.external_access, st.key_managed) == ("127.0.0.1", False, True)
        cfg = pm.get_state().config
        assert (cfg.host, cfg.allow_external, cfg.allow_unauthenticated_external) == ("127.0.0.1", False, False)
        # Never returned, not even masked; and what the engine prints of it reaches the log redacted.
        assert pm.get_state(mask_secrets=True).config.api_key == ""
        assert _log_line(pm, "KEY") == "****"
        assert key not in "\n".join(pm.get_logs())
        # A new key on every launch, redacted too.
        pm.start_engine(asked, settings)
        again = pm.get_state().config.api_key
        assert again not in ("", key)
        assert _log_lines(pm, "KEY", 2) == ["****", "****"]
        logs = "\n".join(pm.get_logs())
        assert key not in logs and again not in logs
    finally:
        pm.stop_engine(settings)


@pytest.mark.skipif(sys.platform == "win32", reason="a POSIX script stands in for the engine")
def test_service_mode_ollama_runs_on_loopback_without_a_key(tmp_path: Path) -> None:
    settings = AppSettings(engine_paths={"ollama": str(_fake_engine(tmp_path, "ollama"))})
    pm = ProcessManager(tmp_path, service=True)
    try:
        asked = LaunchConfig(engine="ollama", model_path="llama3", api_key="x", allow_external=True)
        st = pm.start_engine(asked, settings)
        assert st.bind_host == "127.0.0.1" and st.key_managed and pm.get_state().config.api_key == ""
    finally:
        pm.stop_engine(settings)


def test_standalone_launches_keep_the_masked_key(tmp_path: Path) -> None:
    pm = ProcessManager(tmp_path)
    pm._state = pm._state.model_copy(update={"config": LaunchConfig(api_key="clave-del-usuario-1234")})
    assert pm.get_state(mask_secrets=True).config.api_key not in ("", "clave-del-usuario-1234")
    assert pm.get_state().key_managed is False
