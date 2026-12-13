import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.engines.base import parse_basalt_metrics_json
from backend.main import create_app
from backend.models import LaunchConfig, TelemetrySnapshot
from backend.services.engine_installer import get_install_catalog
from backend.services.telemetry import TelemetryService
from micro_harness import AgentHarness, EndpointInfo, MCPServerConfig
from micro_harness.tools import execute_core_tool


def test_basalt_metrics_real_schema_and_telemetry_reset():
    raw_metrics = {
        "engine": {"model": "Qwen4-35B-A3B", "running": 1},
        "live": {
            "state": "generating",
            "slots": {"total": 4, "active": 2, "queue_depth": 0},
            "prompt_tokens": 131168,
            "generated": 150,
            "tok_s": 116.5,
            "prefill_tok_s_mean": 853.7,
        },
        "totals": {
            "requests": 20,
            "prompt": 1542376,
            "reused": 1486277,
            "written": 119862,
        },
        "requests": [
            {
                "id": "r_0020",
                "prompt_tokens": 134427,
                "output_tokens": 112,
                "prompt_ms": 135.5,
                "decode_tok_s": 105.1,
                "ttft_s": 0.18,
            }
        ],
    }
    parsed = parse_basalt_metrics_json(raw_metrics)
    assert parsed["decode_tps"] == 116.5
    assert parsed["prefill_tps"] == 853.7
    assert parsed["last_ttft_ms"] == pytest.approx(180.0)
    assert parsed["total_prompt_tokens"] == 1542376
    assert parsed["total_output_tokens"] == 119862 + 150
    assert parsed["total_requests"] == 20
    assert parsed["active_slots"] == 2

    svc = TelemetryService(active_engine_provider=lambda: (None, "stopped", ""))
    snap1 = svc.merge_engine_metrics(TelemetrySnapshot(timestamp=1.0, cpu_percent=0.0), parsed, now=10.0)
    assert snap1.total_prompt_tokens == 1542376
    assert snap1.total_output_tokens == 120012
    assert snap1.total_tokens == 1542376 + 120012
    assert snap1.decode_tps == 116.5
    assert snap1.last_ttft_ms == 180.0
    assert snap1.active_slots == 2

    svc.reset_token_counters()
    snap_zero = svc.merge_engine_metrics(TelemetrySnapshot(timestamp=2.0, cpu_percent=0.0), parsed, now=11.0)
    assert snap_zero.total_prompt_tokens == 0
    assert snap_zero.total_output_tokens == 0
    assert snap_zero.total_requests == 0

    # New tokens generated after reset should increment from 0
    parsed2 = dict(parsed)
    parsed2["total_output_tokens"] = parsed["total_output_tokens"] + 50
    snap_after = svc.merge_engine_metrics(TelemetrySnapshot(timestamp=3.0, cpu_percent=0.0), parsed2, now=12.0)
    assert snap_after.total_output_tokens == 50


def test_launch_config_defaults():
    cfg = LaunchConfig()
    assert cfg.parallel == 4
    assert cfg.max_context == 262144
    assert cfg.max_output_tokens == 131072


def test_install_catalog_platforms():
    win = {item.engine: item for item in get_install_catalog("windows")}
    mac = {item.engine: item for item in get_install_catalog("darwin")}
    lin = {item.engine: item for item in get_install_catalog("linux")}

    assert win["strata"].supported is True
    assert win["llamacpp"].supported is True
    assert mac["basalt"].supported is False
    assert mac["llamacpp"].method == "brew"
    assert lin["vllm"].supported is True
    assert lin["ollama"].method == "script"


@pytest.mark.anyio
async def test_micro_harness_core_tools_and_prompts(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "AGENTS.md").write_text("Usa pytest siempre.", encoding="utf-8")

    harness = AgentHarness(agent_dir=tmp_path / "agent", default_workspace=ws)

    # write -> read -> edit -> bash
    ok_w, msg_w = await execute_core_tool(ws, "write", {"path": "src/hello.txt", "content": "hola\nmundo\n"})
    assert ok_w and "src" in msg_w

    ok_r, msg_r = await execute_core_tool(ws, "read", {"path": "src/hello.txt", "offset": 1, "limit": 10})
    assert ok_r and "1: hola" in msg_r and "2: mundo" in msg_r

    ok_e, diff = await execute_core_tool(
        ws, "edit", {"path": "src/hello.txt", "old_text": "mundo", "new_text": "MicroHarness"}
    )
    assert ok_e and "+MicroHarness" in diff

    ok_b, out_b = await execute_core_tool(ws, "bash", {"command": "echo ok_bash"})
    assert ok_b and "ok_bash" in out_b

    # Prompts transparency + Workspace Trust + reset
    harness.prompts.save_prompt("tool_guidelines", "MI_GUIA_PERSONALIZADA")
    rendered_untrusted, tools, warnings = await harness.preview_system_prompt(str(ws))
    assert "MI_GUIA_PERSONALIZADA" in rendered_untrusted
    assert "Usa pytest siempre." not in rendered_untrusted
    assert any("AGENTS.md" in w for w in warnings)
    assert len(tools) == 4

    harness.trust_workspace(str(ws), trusted=True)
    rendered, tools, _ = await harness.preview_system_prompt(str(ws))
    assert "Usa pytest siempre." in rendered

    harness.prompts.reset_prompt("tool_guidelines")
    assert harness.prompts.get_prompt("tool_guidelines").is_customized is False


@pytest.mark.anyio
async def test_micro_harness_mcp_stdio_real_process(tmp_path: Path):
    mcp_script = tmp_path / "mini_mcp.py"
    mcp_script.write_text(
        """import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2024-11-05", "capabilities": {}}}
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "add_nums", "description": "Add two ints", "inputSchema": {"type": "object"}}]}}
    elif method == "tools/call":
        args = (msg.get("params") or {}).get("arguments") or {}
        total = int(args.get("a", 0)) + int(args.get("b", 0))
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": f"sum={total}"}]}}
    elif mid is None:
        continue
    else:
        resp = {"jsonrpc": "2.0", "id": mid, "result": {}}
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )

    harness = AgentHarness(agent_dir=tmp_path / "agent", default_workspace=tmp_path)
    harness.mcp.save_servers(
        [
            MCPServerConfig(
                name="calc",
                transport="stdio",
                enabled=True,
                command=sys.executable,
                args=[str(mcp_script)],
            )
        ]
    )
    schemas, discovered, errs = await harness.mcp.discover_all_tools()
    assert not errs
    assert len(schemas) == 1
    assert discovered[0].qualified_name == "mcp__calc__add_nums"

    ok, out = await harness.mcp.call_tool("mcp__calc__add_nums", {"a": 17, "b": 25})
    assert ok is True
    assert "sum=42" in out


@pytest.mark.anyio
async def test_micro_harness_tool_calling_loop_with_mock_sse(monkeypatch, tmp_path: Path):
    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "note.txt").write_text("contenido secreto 123\n", encoding="utf-8")

    harness = AgentHarness(agent_dir=tmp_path / "agent", default_workspace=ws)
    sess = harness.sessions.create_session("Test Loop", str(ws))

    call_count = 0

    class FakeStreamResponse:
        def __init__(self, lines: list[str]) -> None:
            self.status_code = 200
            self.headers = {"content-type": "text/event-stream"}
            self._lines = lines

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_lines(self):
            for l in self._lines:
                yield l

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method: str, url: str, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                tc = {
                    "choices": [
                        {
                            "delta": {
                                "reasoning_content": "Voy a leer note.txt.",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_1",
                                        "function": {
                                            "name": "read",
                                            "arguments": '{"path": "note.txt"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
                return FakeStreamResponse([f"data: {json.dumps(tc)}", "data: [DONE]"])
            final = {
                "choices": [{"delta": {"content": "Leído: contenido secreto 123."}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            }
            return FakeStreamResponse([f"data: {json.dumps(final)}", "data: [DONE]"])

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    ep = EndpointInfo(base_url="http://127.0.0.1:8080", model="test-model", engine="basalt", ready=True)
    events: list[dict[str, Any]] = []
    async for ev in harness.run_turn(sess.id, "Lee note.txt", ep):
        events.append(ev)

    types = [e["type"] for e in events]
    assert "system_prompt" in types
    assert "tool_call" in types
    assert "tool_result" in types
    assert "done" in types
    tool_res = next(e for e in events if e["type"] == "tool_result")
    assert tool_res["ok"] is True
    assert "contenido secreto 123" in tool_res["output"]
    done_ev = next(e for e in events if e["type"] == "done")
    assert len(done_ev["session"]["messages"]) == 4  # user, assistant(tool_call), tool, assistant


def test_app_exposes_agent_and_installer_routes(tmp_path: Path):
    app = create_app(data_dir=tmp_path / "data")
    with TestClient(app, base_url="http://127.0.0.1:7860") as client:
        r_cat = client.get("/api/engines/install/catalog")
        assert r_cat.status_code == 200
        assert len(r_cat.json()) == 5

        r_prompts = client.get("/api/agent/prompts")
        assert r_prompts.status_code == 200
        names = {p["name"] for p in r_prompts.json()}
        assert names == {"system", "tool_guidelines", "compaction"}

        r_tools = client.get("/api/agent/tools")
        assert r_tools.status_code == 200
        assert r_tools.json()["total"] == 4
