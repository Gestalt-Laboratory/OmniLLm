"""Tests for the OmniRoute port: OpenAI client → Anthropic (Claude) backend.

Cases are ported from OmniRoute (https://github.com/cheaper-inference/OmniRoute,
MIT, Copyright (c) 2026 Cheaper Inference — Diego Souza) at e78369b:
``tests/fixtures/translation/openai-to-claude.json`` with its snapshots and the
``tests/unit`` files that target ``openai-to-claude``, ``claude-to-openai``
(response) and ``claudeThinkingStore``. Each test names its source file.

OmniRoute's registry is not ported: where a TS case relied on a model's output
cap from it, the cap is passed as ``options["max_output_tokens"]``. The TS
tests ran without a provider, so ``tr`` uses ``provider="test"`` (no provider
cap) unless a case says otherwise.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

from backend.gateway.omniroute import claude_thinking_store as store_mod
from backend.gateway.omniroute import claude_to_openai_response as c2o
from backend.gateway.omniroute import openai_to_claude as o2c
from backend.gateway.omniroute.claude_thinking_store import ClaudeThinkingStore
from backend.gateway.omniroute.claude_to_openai_response import (
    ClaudeToOpenAIStream,
    claude_to_openai_response,
    convert_stop_reason,
    read_cache_write_usage,
)
from backend.gateway.omniroute.openai_to_claude import openai_to_claude_request

FIXTURES = Path(__file__).parent / "fixtures" / "omniroute" / "openai_to_claude"


def tr(model: str, body: dict[str, Any], *, stream: bool = False, provider: str = "test",
       connection_id: str = "", **options: Any) -> dict[str, Any]:
    return openai_to_claude_request(
        body, model, stream=stream, provider=provider, connection_id=connection_id, options=options or None
    )


def strip_cache_control(value: Any) -> Any:
    if isinstance(value, list):
        return [strip_cache_control(v) for v in value]
    if isinstance(value, dict):
        return {k: strip_cache_control(v) for k, v in value.items() if k != "cache_control"}
    return value


def blocks_of(result: dict[str, Any], btype: str) -> list[dict[str, Any]]:
    return [b for m in result["messages"] if isinstance(m["content"], list) for b in m["content"] if b.get("type") == btype]


def first_assistant(result: dict[str, Any]) -> dict[str, Any]:
    turn = next((m for m in result["messages"] if m["role"] == "assistant"), None)
    assert turn is not None, "translated request has an assistant turn"
    return turn


def tool(name: str, **extra: Any) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": name,
                                             "parameters": {"type": "object", "properties": {}}, **extra}}


def call(call_id: str, name: str, args: str = "{}") -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}


@pytest.fixture(autouse=True)
def _clean_default_store():
    store_mod.clear_claude_thinking_store()
    yield
    store_mod.clear_claude_thinking_store()


# ── fixtures + snapshots (tests/fixtures/translation/openai-to-claude.json) ─
_SNAPSHOT_CAPS = {
    # The snapshots were produced with OmniRoute's model specs; this is the cap they encode.
    "openai-to-claude/basic-chat": 32768,
}


@pytest.mark.parametrize("case", json.loads((FIXTURES / "openai-to-claude.json").read_text()), ids=lambda c: c["name"])
def test_fixture_matches_snapshot(case):
    name = case["name"].split("/", 1)[1]
    body = copy.deepcopy(case["input"])
    out = tr(body["model"], body, stream=True, max_output_tokens=_SNAPSHOT_CAPS.get(case["name"]))
    snapshot = json.loads((FIXTURES / "snapshots" / f"{name}.json").read_text())
    # OmniRoute's snapshot pipeline re-derives cache markers after translation.
    assert strip_cache_control(out) == snapshot
    assert body == case["input"], "the input body is not modified"


# ── translator-openai-to-claude.test.ts ────────────────────────────────────
def test_helpers_normalize_array_content_and_strip_nested_empty_text():
    assert o2c.normalize_content_to_string(
        [{"type": "text", "text": "Line 1"}, {"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "Line 2"}]
    ) == "Line 1\nLine 2"
    assert o2c.strip_empty_text_blocks(
        [{"type": "text", "text": ""}, {"type": "text", "text": "keep"},
         {"type": "tool_result", "content": [{"type": "text", "text": ""}, {"type": "text", "text": "nested"}]}]
    ) == [{"type": "text", "text": "keep"}, {"type": "tool_result", "content": [{"type": "text", "text": "nested"}]}]


def test_maps_system_messages_parameters_and_assistant_cache_marker():
    result = tr("claude-4-sonnet", {
        "messages": [
            {"role": "system", "content": "Rule A"},
            {"role": "system", "content": [{"type": "text", "text": "Rule B"},
                                           {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                                           {"type": "text", "text": "Rule C"}]},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ],
        "max_completion_tokens": 33, "temperature": 0.25, "top_p": 0.8, "stop": ["DONE"],
    }, stream=True)
    assert result["model"] == "claude-4-sonnet"
    assert result["stream"] is True
    assert result["max_tokens"] == 33
    assert result["temperature"] == 0.25
    assert "top_p" not in result  # Anthropic rejects both
    assert result["stop_sequences"] == ["DONE"]
    assert result["system"][0]["text"] == "Rule A\nRule B\nRule C"
    assert result["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert result["messages"][0] == {"role": "user", "content": [{"type": "text", "text": "Hello"}]}
    assert result["messages"][1]["content"][0]["text"] == "Hi there"
    assert result["messages"][1]["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_strips_top_p_when_temperature_present_and_keeps_it_alone():
    result = tr("claude-4-sonnet", {"messages": [{"role": "user", "content": "Hello"}], "temperature": 0.25, "top_p": 0.8})
    assert result["temperature"] == 0.25 and "top_p" not in result
    assert tr("claude-4-sonnet", {"messages": [{"role": "user", "content": "x"}], "top_p": 0.8})["top_p"] == 0.8


def test_converts_multimodal_tools_tool_calls_and_tool_results():
    result = tr("claude-4-sonnet", {
        "thinking": {"type": "enabled", "budget_tokens": 4096},
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "Inspect this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
            ]},
            {"role": "assistant", "reasoning_content": "Need a tool", "content": [{"type": "text", "text": "Calling tool"}],
             "tool_calls": [call("call_weather", "weather.get", '{"city":"Tokyo"}'), call("call_skip", "")]},
            {"role": "tool", "tool_call_id": "call_weather", "content": [{"type": "text", "text": ""}, {"type": "text", "text": "20C"}]},
        ],
        "tools": [tool("weather.get", parameters={"type": "object"}), tool("", parameters={"type": "object"})],
    })
    assert len(result["tools"]) == 1
    wire = result["tools"][0]["name"]
    # `weather.get` has a dot, which Claude rejects: sent as a legal alias that maps back.
    assert re.fullmatch(r"weather_get_[0-9a-f]{12}", wire)
    assert result["_tool_name_map"] == {wire: "weather.get"}
    assert result["tools"][0]["input_schema"] == {"type": "object", "properties": {}}
    assert result["tools"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    user = result["messages"][0]["content"]
    assert user[1] == {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "abc"}}
    assert user[2] == {"type": "image", "source": {"type": "url", "url": "https://example.com/cat.png"}}
    assistant = first_assistant(result)
    # Signature-less reasoning_content is never replayed nor turned into a placeholder.
    assert [b["type"] for b in assistant["content"]] == ["text", "tool_use"]
    assert assistant["content"][1]["name"] == wire
    assert assistant["content"][1]["input"] == {"city": "Tokyo"}
    assert assistant["content"][1]["cache_control"] == {"type": "ephemeral"}
    assert blocks_of(result, "tool_result")[0] == {
        "type": "tool_result", "tool_use_id": "call_weather", "content": [{"type": "text", "text": "20C"}], "is_error": False,
    }


def test_tool_result_is_moved_next_to_its_tool_use():
    result = tr("claude-4-sonnet", {"messages": [
        {"role": "user", "content": "Start"},
        {"role": "assistant", "content": "Calling tool", "tool_calls": [call("call_weather", "weather.get")]},
        {"role": "user", "content": "Please wait before using that result."},
        {"role": "tool", "tool_call_id": "call_weather", "content": "20C"},
    ]})
    msgs = result["messages"]
    idx = next(i for i, m in enumerate(msgs) if any(b.get("type") == "tool_result" for b in m["content"]))
    assert msgs[idx - 1]["role"] == "assistant"
    assert any(b.get("type") == "tool_use" and b["id"] == "call_weather" for b in msgs[idx - 1]["content"])
    wait = next(i for i, m in enumerate(msgs) if any(b.get("text") == "Please wait before using that result." for b in m["content"]))
    assert wait > idx


def test_tool_choice_and_response_format_instructions():
    schema_result = tr("claude-4-sonnet", {
        "messages": [{"role": "user", "content": "Return JSON"}], "tool_choice": "required",
        "response_format": {"type": "json_schema", "json_schema": {"schema": {
            "type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}}},
    })
    assert schema_result["tool_choice"] == {"type": "any"}
    assert re.search(r"strictly follows this JSON schema", schema_result["system"][0]["text"], re.I)
    assert '"answer"' in schema_result["system"][0]["text"]
    json_object = tr("claude-4-sonnet", {"messages": [{"role": "user", "content": "Return JSON"}],
                                         "tool_choice": {"function": {"name": "emit_json"}},
                                         "response_format": {"type": "json_object"}})
    assert json_object["tool_choice"] == {"type": "tool", "name": "emit_json"}
    assert re.search(r"Respond ONLY with a JSON object", json_object["system"][0]["text"], re.I)


def test_reasoning_settings_become_budgets_and_expand_max_tokens():
    effort = tr("claude-4-sonnet", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 10, "reasoning_effort": "low"})
    assert effort["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert effort["max_tokens"] == 2048
    explicit = tr("claude-4-sonnet", {"messages": [{"role": "user", "content": "x"}], "max_completion_tokens": 1000,
                                      "thinking": {"type": "enabled", "budget_tokens": 2000, "max_tokens": 3000}})
    assert explicit["thinking"] == {"type": "enabled", "budget_tokens": 2000, "max_tokens": 3000}
    assert explicit["max_tokens"] == 3024


def test_unknown_models_are_not_capped():
    result = tr("claude-4-sonnet", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 32000, "reasoning_effort": "high"})
    assert result["max_tokens"] == 163072
    assert result["thinking"] == {"type": "enabled", "budget_tokens": 131072}


def test_xhigh_only_for_models_that_expose_it():
    preserved = tr("claude-opus-4-7", {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "xhigh"})
    assert preserved["thinking"] == {"type": "adaptive"}
    assert preserved["output_config"] == {"effort": "xhigh"}
    downgraded = tr("claude-opus-4-6", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 10,
                                        "reasoning_effort": "xhigh"}, max_output_tokens=128000)
    assert downgraded["thinking"] == {"type": "enabled", "budget_tokens": 126976}
    assert "output_config" not in downgraded
    assert downgraded["max_tokens"] == 128000


def test_max_effort_kept_except_for_haiku():
    preserved = tr("claude-sonnet-4-6", {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "max"})
    assert preserved["thinking"] == {"type": "adaptive"} and preserved["output_config"] == {"effort": "max"}
    haiku = tr("claude-haiku-4-5-20251001", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 10,
                                             "reasoning_effort": "max"}, max_output_tokens=64000)
    assert "output_config" not in haiku
    assert haiku["thinking"] == {"type": "enabled", "budget_tokens": 62976}
    assert haiku["max_tokens"] == 64000


def test_fits_thinking_budget_within_128k_output_cap():
    result = tr("claude-opus-4-6", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 32000,
                                    "reasoning_effort": "high"}, max_output_tokens=128000)
    assert result["max_tokens"] == 128000
    assert result["thinking"] == {"type": "enabled", "budget_tokens": 96000}


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
@pytest.mark.parametrize("model", ["claude-opus-4-8", "claude-opus-4-7", "claude-fable-5"])
def test_adaptive_only_models_use_effort_for_every_level(model, effort):
    result = tr(model, {"messages": [{"role": "user", "content": "x"}], "max_tokens": 4000, "reasoning_effort": effort})
    assert result["thinking"] == {"type": "adaptive"}
    assert result["output_config"] == {"effort": effort}


def test_manual_budgets_kept_on_pre_4_7_models():
    result = tr("claude-opus-4-6", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 20000, "reasoning_effort": "medium"})
    assert result["thinking"] == {"type": "enabled", "budget_tokens": 10240}
    assert "output_config" not in result


def test_reasoning_content_on_tool_call_turn_is_not_replayed():
    result = tr("claude-4-sonnet", {
        "messages": [
            {"role": "user", "content": "What is the weather?"},
            {"role": "assistant", "reasoning_content": "I need to check", "content": "Let me check that for you.",
             "tool_calls": [call("call_weather_1", "get_weather", '{"location":"Tokyo"}')]},
            {"role": "tool", "tool_call_id": "call_weather_1", "content": "Sunny, 25C"},
            {"role": "user", "content": "Thanks!"},
        ],
        "tools": [tool("get_weather")], "thinking": {"type": "enabled", "budget_tokens": 1024},
    })
    assistants = [m for m in result["messages"] if m["role"] == "assistant"]
    assert len(assistants) == 1
    assert [b["type"] for b in assistants[0]["content"]] == ["text", "tool_use"]
    assert assistants[0]["content"][1]["name"] == "get_weather"
    assert assistants[0]["content"][1]["input"] == {"location": "Tokyo"}


def test_developer_role_is_system():
    marker = "MAGIC_IDENTITY_847261"
    result = tr("claude-sonnet-4-6", {"messages": [{"role": "developer", "content": f"You are {marker}"},
                                                   {"role": "user", "content": "Who?"}]}, stream=True)
    assert marker in json.dumps(result["system"])
    assert marker not in json.dumps(result["messages"])
    assert len([m for m in result["messages"] if m["role"] == "user"]) == 1


def test_tool_choice_none_stays_none():
    def body(choice):
        return {"messages": [{"role": "user", "content": "x"}], "tools": [tool("get_weather")], "tool_choice": choice}
    assert tr("claude-4-sonnet", body("none"))["tool_choice"] == {"type": "none"}
    assert tr("claude-4-sonnet", body({"type": "none"}))["tool_choice"] == {"type": "none"}
    assert tr("claude-4-sonnet", body("auto"))["tool_choice"] == {"type": "auto"}


# ── claude-bare-content-object.test.ts ─────────────────────────────────────
def test_bare_block_content_is_kept():
    out = tr("claude-sonnet-4-5", {"max_tokens": 64, "messages": [
        {"role": "system", "content": {"type": "text", "text": "SYSTEM-BARE"}},
        {"role": "user", "content": {"type": "text", "text": "USER-BARE"}},
    ]})
    assert "SYSTEM-BARE" in json.dumps(out["system"])
    assert "USER-BARE" in json.dumps(out["messages"])


# ── claude-forced-tool-thinking.test.ts ────────────────────────────────────
@pytest.mark.parametrize("choice", ["required", {"type": "function", "function": {"name": "inspect"}}])
def test_forced_tools_disable_thinking(choice):
    result = tr("claude-haiku-4-5", {"messages": [{"role": "user", "content": "inspect"}], "tools": [tool("inspect")],
                                     "reasoning_effort": "low", "tool_choice": choice})
    assert "thinking" not in result


def test_auto_tool_choice_keeps_thinking():
    result = tr("claude-haiku-4-5", {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "low", "tool_choice": "auto"})
    assert result["thinking"]["type"] == "enabled"


# ── fix-2130-system-passthrough.test.ts ────────────────────────────────────
def test_native_system_array_and_string_pass_through_and_merge():
    cc = [{"type": "text", "text": "You are a coding assistant."}]
    out = tr("claude-opus-4-7", {"max_tokens": 2048, "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}], "system": cc})
    assert any("coding assistant" in b["text"] for b in out["system"])
    out = tr("claude-sonnet-4-6", {"messages": [{"role": "user", "content": "hello"}], "system": "You are helpful."}, stream=True)
    assert out["system"][0]["text"] == "You are helpful."
    out = tr("claude-opus-4-7", {"messages": [{"role": "system", "content": "Be concise."}, {"role": "user", "content": "hi"}], "system": cc})
    assert any("coding assistant" in b["text"] for b in out["system"])
    assert any("Be concise" in b["text"] for b in out["system"])
    assert "system" not in tr("claude-sonnet-4-6", {"messages": [{"role": "user", "content": "hello"}]})


# ── image-data-url-newline.test.ts, openai-to-claude-tool-result-images-9692.test.ts ──
PNG = "data:image/png;base64,iVBORw0KGgo="
PNG_BLOCK = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}


def test_wrapped_base64_data_url_loses_line_breaks():
    assert o2c.url_to_claude_image_block("data:image/png;base64,AAAA\nBBBB\r\nCCCC") == {
        "type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAABBBBCCCC"}}
    assert o2c.url_to_claude_image_block("https://example.test/a.png") == {
        "type": "image", "source": {"type": "url", "url": "https://example.test/a.png"}}
    assert o2c.url_to_claude_image_block("   ") is None


def test_wrapped_base64_file_part_is_attached():
    out = tr("claude-sonnet-4-5", {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "see"},
        {"type": "file", "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64,JVBE\nRi0x"}}]}]})
    doc = next(b for b in out["messages"][0]["content"] if b["type"] == "document")
    assert doc["source"]["data"] == "JVBERi0x"


def test_image_helpers():
    assert o2c.extract_openai_image_url({"url": PNG}) == PNG
    assert o2c.extract_openai_image_url(PNG) == PNG
    assert o2c.extract_openai_image_url({}) == ""
    assert o2c.extract_openai_image_url(None) == ""
    assert o2c.openai_image_part_to_claude_block({"type": "image_url", "image_url": {"url": PNG}}) == PNG_BLOCK
    assert o2c.openai_image_part_to_claude_block({"type": "image", "image": PNG}) == PNG_BLOCK
    assert o2c.openai_image_part_to_claude_block({"type": "text", "text": "ok"}) is None
    assert o2c.normalize_tool_result_images([
        {"type": "text", "text": "caption"}, {"type": "image_url", "image_url": {"url": PNG}},
        {"type": "tool_result", "content": [{"type": "image_url", "image_url": "https://cdn.example/a.png"}]},
    ]) == [
        {"type": "text", "text": "caption"}, PNG_BLOCK,
        {"type": "tool_result", "content": [{"type": "image", "source": {"type": "url", "url": "https://cdn.example/a.png"}}]},
    ]


def _media_history(result_message):
    return {"messages": [
        {"role": "user", "content": "describe"},
        {"role": "assistant", "content": "", "tool_calls": [call("tool_123", "ReadMediaFile")]},
        result_message,
    ]}


def test_tool_message_image_url_becomes_claude_image():
    out = tr("claude-sonnet-4", _media_history({"role": "tool", "tool_call_id": "tool_123",
                                                 "content": [{"type": "image_url", "image_url": {"url": PNG}}]}))
    assert blocks_of(out, "tool_result")[0]["content"] == [PNG_BLOCK]


def test_tool_message_mixed_text_and_image():
    out = tr("claude-sonnet-4", _media_history({"role": "tool", "tool_call_id": "tool_123", "content": [
        {"type": "text", "text": "file: shot.png"}, {"type": "image_url", "image_url": PNG}]}))
    assert blocks_of(out, "tool_result")[0]["content"] == [{"type": "text", "text": "file: shot.png"}, PNG_BLOCK]


def test_nested_tool_result_image_on_user_message():
    out = tr("claude-sonnet-4", _media_history({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "tool_123", "content": [{"type": "image_url", "image_url": {"url": PNG}}]}]}))
    assert blocks_of(out, "tool_result")[0]["content"][0]["source"]["media_type"] == "image/png"


# ── translator-ai-sdk-image-parts.test.ts ──────────────────────────────────
def test_ai_sdk_image_string_becomes_base64_block():
    out = tr("claude-sonnet-4-6", {"messages": [{"role": "user", "content": [{"type": "image", "image": "data:image/png;base64,AAAABBBB"}]}]})
    assert out["messages"][0]["content"][0]["source"] == {"type": "base64", "media_type": "image/png", "data": "AAAABBBB"}


# ── issue-13364-zed-hosted-haiku-thinking-inflation.test.ts ────────────────
def test_haiku_thinking_with_tools_respects_output_cap():
    out = tr("claude-haiku-4-5", {"max_tokens": 16000, "reasoning_effort": "high", "tools": [tool("read_file")],
                                  "messages": [{"role": "user", "content": "hello"}]}, max_output_tokens=64000)
    assert out["max_tokens"] <= 64000


# ── issue-7705-tool-use-id-mismatch.test.ts ────────────────────────────────
def test_tool_use_and_tool_result_ids_are_sanitised_identically():
    raw = "call.read_file:0"
    out = tr("claude-sonnet-4-5", {"messages": [
        {"role": "user", "content": "Read foo.txt"},
        {"role": "assistant", "content": None, "tool_calls": [call(raw, "read_file")]},
        {"role": "tool", "tool_call_id": raw, "content": "file contents"}]})
    tool_use = blocks_of(out, "tool_use")[0]
    assert tool_use["id"] == "call_read_file_0"
    assert any(b["tool_use_id"] == tool_use["id"] for b in blocks_of(out, "tool_result"))


# ── null-entries-in-tools-and-input.test.ts, openai-to-claude-bare-tool.test.ts ──
def test_null_tool_entry_is_dropped():
    out = tr("claude-sonnet-4-5", {"messages": [{"role": "user", "content": "hi"}], "tools": [None, tool("read_file")]})
    assert [t["name"] for t in out["tools"]] == ["read_file"]


@pytest.mark.parametrize("wrapped", [False, True])
def test_bare_and_spec_function_tools_convert(wrapped):
    fn = {"name": "get_weather", "description": "Get the current weather",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
    out = tr("claude-sonnet-4", {"messages": [{"role": "user", "content": "hi"}],
                                 "tools": [{"type": "function", "function": fn} if wrapped else {"function": fn}]})
    assert len(out["tools"]) == 1
    assert out["tools"][0]["name"] == "get_weather"
    assert out["tools"][0]["description"] == "Get the current weather"
    assert out["tools"][0]["input_schema"] == {"type": "object", "properties": {"city": {"type": "string"}}}


# ── openai-to-claude-custom-tool-4938.test.ts ──────────────────────────────
def _tools_body(tools):
    return {"messages": [{"role": "user", "content": "use the tool"}], "tools": tools}


def test_custom_tool_with_input_schema_is_unwrapped():
    out = tr("claude-sonnet-4", _tools_body([{"type": "custom", "custom": {
        "name": "example_tool", "description": "Example custom tool",
        "input_schema": {"type": "object", "properties": {"value": {"type": "string"}}}}}]))
    assert len(out["tools"]) == 1
    assert out["tools"][0]["name"] == "example_tool"
    assert out["tools"][0]["description"] == "Example custom tool"
    assert out["tools"][0]["input_schema"] == {"type": "object", "properties": {"value": {"type": "string"}}}
    out = tr("claude-sonnet-4", _tools_body([{"type": "custom", "custom": {"name": "example_tool", "input_schema": {"type": "object"}}}]))
    assert out["tools"][0]["input_schema"] == {"type": "object", "properties": {}}


def test_freeform_custom_tool_gets_default_schema_without_format():
    out = tr("claude-sonnet-4", _tools_body([{"type": "custom", "custom": {
        "name": "apply_patch", "description": "Apply a patch", "format": {"type": "text"}}}]))
    assert out["tools"][0]["input_schema"] == {"type": "object", "properties": {}, "required": []}
    assert "format" not in out["tools"][0]


def test_custom_tool_honours_strict_and_parameters():
    out = tr("claude-sonnet-4", _tools_body([{"type": "custom", "custom": {
        "name": "lookup", "strict": True, "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}}}}]))
    assert out["tools"][0]["strict"] is True
    assert out["tools"][0]["input_schema"] == {"type": "object", "properties": {"id": {"type": "integer"}}}


def test_function_bare_and_claude_shape_custom_tools_unchanged():
    schema = {"type": "object", "properties": {"city": {"type": "string"}}}
    out = tr("claude-sonnet-4", _tools_body([
        {"type": "function", "function": {"name": "spec_fn", "description": "a", "parameters": schema}},
        {"function": {"name": "bare_fn", "description": "b", "parameters": schema}},
        {"type": "custom", "name": "claude_shape", "description": "c", "input_schema": schema},
        {"type": "custom", "custom": "not-an-object"},
    ]))
    assert [t["name"] for t in out["tools"]] == ["spec_fn", "bare_fn", "claude_shape"]
    assert [t["description"] for t in out["tools"]] == ["a", "b", "c"]
    assert all(t["input_schema"] == schema for t in out["tools"])


# ── openai-to-claude-empty-messages-5245.test.ts ───────────────────────────
def test_all_system_input_gets_a_synthesized_user_turn():
    out = tr("claude-sonnet-4-6", {"messages": [{"role": "system", "content": "You summarize."},
                                                {"role": "system", "content": "Summarize."}]})
    assert out["system"]
    assert out["messages"] == [{"role": "user", "content": [{"type": "text", "text": "."}]}]
    assert tr("claude-sonnet-4-6", {"messages": [{"role": "developer", "content": "Rules."}]})["messages"][0]["role"] == "user"
    normal = tr("claude-sonnet-4-6", {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "Summarize: hello world"}]})
    assert len(normal["messages"]) == 1 and "hello world" in json.dumps(normal["messages"][0]["content"])


# ── openai-to-claude-explicit-max-tokens-cap.test.ts ───────────────────────
def _cap_body(**extra):
    return {"messages": [{"role": "user", "content": "hi"}], "tools": [tool("f")], **extra}


@pytest.mark.parametrize("field,value", [("max_tokens", 1), ("max_completion_tokens", 1), ("max_tokens", 4096)])
def test_explicit_cap_is_honoured_with_tools(field, value):
    assert tr("claude-sonnet-4-5", _cap_body(**{field: value}))["max_tokens"] == value


def test_no_cap_defaults_to_default_max_tokens():
    assert tr("claude-sonnet-4-5", _cap_body())["max_tokens"] == o2c.DEFAULT_MAX_TOKENS


def test_cap_one_with_thinking_keeps_max_tokens_above_budget():
    out = tr("claude-sonnet-4-5", _cap_body(max_tokens=1, thinking={"type": "enabled", "budget_tokens": 2048}))
    assert out["max_tokens"] > out["thinking"]["budget_tokens"]


def test_adjust_max_tokens_tool_floor_without_explicit_cap():
    assert o2c.adjust_max_tokens({"max_tokens": 0, "tools": [{}]}) == o2c.DEFAULT_MAX_TOKENS
    assert o2c.adjust_max_tokens({"max_tokens": 100, "tools": [{}]}) == o2c.DEFAULT_MIN_TOKENS
    assert o2c.adjust_max_tokens({"max_tokens": 100, "tools": [{}]}, honor_explicit_cap=True) == 100


# ── openai-to-claude-file-attachments.test.ts ──────────────────────────────
def _user_blocks(content):
    return tr("claude-sonnet-4", {"messages": [{"role": "user", "content": content}]})["messages"][0]["content"]


def test_pdf_file_becomes_document():
    blocks = _user_blocks([{"type": "text", "text": "summarize"},
                           {"type": "file", "file": {"filename": "edital.pdf", "file_data": "data:application/pdf;base64,JVBERiAtMQ=="}}])
    doc = next(b for b in blocks if b["type"] == "document")
    assert doc == {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERiAtMQ=="},
                   "title": "edital.pdf"}


def test_image_file_becomes_image_and_remote_pdf_url_document_and_video_skipped():
    img = _user_blocks([{"type": "file", "file": {"filename": "shot.png", "file_data": PNG}}])[0]
    assert img == PNG_BLOCK
    remote = _user_blocks([{"type": "file", "file": {"filename": "remote.pdf", "file_data": "https://example.com/a.pdf"}}])[0]
    assert remote["source"] == {"type": "url", "url": "https://example.com/a.pdf"}
    video = _user_blocks([{"type": "text", "text": "watch this"},
                          {"type": "file", "file": {"filename": "clip.mp4", "file_data": "data:video/mp4;base64,AAAAIGZ0"}}])
    assert [b["type"] for b in video] == ["text"]


# ── openai-to-claude-history-tool-stubs.test.ts ────────────────────────────
HISTORY = [
    {"role": "user", "content": "find it"},
    {"role": "assistant", "content": None, "tool_calls": [call("call_1", "tool_search"), call("call_2", "read_file")]},
    {"role": "tool", "tool_call_id": "call_1", "content": "found"},
    {"role": "tool", "tool_call_id": "call_2", "content": "text"},
    {"role": "user", "content": "go on"},
]


def test_history_tool_calls_without_tools_get_stubs():
    out = tr("claude-sonnet-4-5", {"messages": HISTORY})
    assert [t["name"] for t in out["tools"]] == ["tool_search", "read_file"]
    assert out["tools"][0]["input_schema"]["type"] == "object"
    assert out["tool_choice"] == {"type": "none"}
    assert len(tr("claude-sonnet-4-5", {"messages": HISTORY, "tools": []})["tools"]) == 2


def test_declared_tools_are_kept_and_no_history_means_no_tools():
    out = tr("claude-sonnet-4-5", {"messages": HISTORY, "tools": [tool("other")]})
    assert [t["name"] for t in out["tools"]] == ["other"]
    assert "tool_choice" not in out
    plain = tr("claude-sonnet-4-5", {"messages": [{"role": "user", "content": "hi"}]})
    assert "tools" not in plain and "tool_choice" not in plain


def test_illegal_history_tool_name_gets_a_legal_stub():
    out = tr("claude-sonnet-4-5", {"messages": [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": None, "tool_calls": [call("c1", "bad name!")]},
        {"role": "tool", "tool_call_id": "c1", "content": "r"}]})
    assert len(out["tools"]) == 1
    stub = out["tools"][0]["name"]
    assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", stub)
    assert [b["name"] for b in blocks_of(out, "tool_use")] == [stub]
    assert out["tool_choice"] == {"type": "none"}


# ── openai-to-claude-idless-tool-result.test.ts ────────────────────────────
def _assistant_calls(ids):
    return {"role": "assistant", "content": None, "tool_calls": [call(i, f"fn_{i.replace('.', '_').replace(':', '_').replace('/', '_')}") for i in ids]}


def _results(out):
    return [(b["tool_use_id"], b["content"]) for b in blocks_of(out, "tool_result")]


def test_idless_tool_messages_pair_in_order():
    out = tr("claude-sonnet-4", {"messages": [{"role": "user", "content": "run"}, _assistant_calls(["call_a", "call_b"]),
                                              {"role": "tool", "content": "result A"}, {"role": "tool", "content": "result B"}]})
    assert _results(out) == [("call_a", "result A"), ("call_b", "result B")]


def test_idless_result_takes_the_unanswered_call():
    out = tr("claude-sonnet-4", {"messages": [{"role": "user", "content": "run"}, _assistant_calls(["call_a", "call_b"]),
                                              {"role": "tool", "tool_call_id": "call_b", "content": "result B"},
                                              {"role": "tool", "content": "result A"}]})
    assert _results(out) == [("call_a", "result A"), ("call_b", "result B")]


def test_claude_shaped_idless_tool_result_is_paired():
    out = tr("claude-sonnet-4", {"messages": [{"role": "user", "content": "run"}, _assistant_calls(["call_x"]),
                                              {"role": "user", "content": [{"type": "tool_result", "content": "x output"}]}]})
    assert _results(out) == [("call_x", "x output")]


def test_idless_result_with_nothing_pending_is_dropped():
    out = tr("claude-sonnet-4", {"messages": [{"role": "user", "content": "run"}, _assistant_calls(["call_a"]),
                                              {"role": "tool", "tool_call_id": "call_a", "content": "result A"},
                                              {"role": "tool", "content": "stray"}]})
    assert [r[0] for r in _results(out)] == ["call_a"]


def test_pairing_uses_sanitised_ids():
    out = tr("claude-sonnet-4", {"messages": [{"role": "user", "content": "run"},
                                              _assistant_calls(["call.with:bad/chars", "call.two:x"]),
                                              {"role": "tool", "content": "paired"},
                                              {"role": "tool", "tool_call_id": "call.two:x", "content": "explicit"}]})
    assert [b["id"] for b in blocks_of(out, "tool_use")] == ["call_with_bad_chars", "call_two_x"]
    assert _results(out) == [("call_with_bad_chars", "paired"), ("call_two_x", "explicit")]


# ── openai-to-claude-redacted-replay-5312.test.ts ──────────────────────────
def _reasoning_turn(**extra):
    return {"messages": [{"role": "user", "content": "hello"},
                         {"role": "assistant", "reasoning_content": "thinking about it",
                          "tool_calls": [call("call_1", "get_weather")]}], **extra}


def test_reasoning_content_on_plain_text_turn_adds_no_block():
    out = tr("claude-opus-4-8", {"messages": [{"role": "user", "content": "hello"},
                                              {"role": "assistant", "reasoning_content": "thinking", "content": "hi there"}]})
    assert [b["type"] for b in first_assistant(out)["content"]] == ["text"]


@pytest.mark.parametrize("model,extra", [
    ("claude-opus-4-8", {}),
    ("claude-opus-4-8", {"thinking": {"type": "enabled", "budget_tokens": 4096}}),
    ("claude-opus-5-5", {"reasoning_effort": "high"}),
    ("claude-sonnet-4-5", {"reasoning_effort": "high"}),
])
def test_reasoning_content_with_tool_use_injects_no_placeholder(model, extra):
    out = tr(model, _reasoning_turn(**extra))
    assert [b["type"] for b in first_assistant(out)["content"]] == ["tool_use"]


# ── openai-to-claude-strip-empty-signature-6953.test.ts, -undefined-signature-12105,
#    codex-claude-signature-provenance-15534 ──────────────────────────────────
@pytest.mark.parametrize("thinking_block", [
    {"type": "thinking", "thinking": "reasoning here", "signature": ""},
    {"type": "thinking", "thinking": "cross-provider reasoning"},
    {"type": "thinking", "thinking": "", "signature": ""},
])
def test_unsigned_thinking_blocks_are_dropped(thinking_block):
    out = tr("claude-opus-4-8", {"messages": [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": [{"type": "text", "text": "I will help."}, thinking_block, {"type": "text", "text": "More."}]},
        {"role": "user", "content": "ok"}]})
    assert [b["type"] for b in first_assistant(out)["content"]] == ["text", "text"]
    assert "signature" not in json.dumps(out)


def test_signed_thinking_is_preserved_verbatim():
    sig = "ErUBCkYI... real-anthropic-signature ...xyz=="
    out = tr("claude-opus-4-8", {"messages": [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "real", "signature": sig}, {"type": "text", "text": "answer"}]},
        {"role": "user", "content": "ok"}]})
    thinking = [b for b in first_assistant(out)["content"] if b["type"] == "thinking"]
    assert len(thinking) == 1 and thinking[0]["signature"] == sig


def test_redacted_thinking_with_empty_data_is_dropped():
    out = tr("claude-opus-4-8", {"messages": [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": [{"type": "redacted_thinking", "data": ""}, {"type": "text", "text": "response"}]},
        {"role": "user", "content": "ok"}]})
    assert [b["type"] for b in first_assistant(out)["content"]] == ["text"]


def test_codex_sourced_thinking_does_not_block_tool_use():
    out = tr("claude-opus-4-8", {"messages": [
        {"role": "user", "content": "write a function"},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "**Reviewing**", "signature": ""},
            {"type": "text", "text": "Here's the function:"},
            {"type": "tool_use", "id": "toolu_01abc", "name": "write_file", "input": {"path": "main.rs"}}]},
        {"role": "user", "content": "looks good"}]})
    content = first_assistant(out)["content"]
    assert [b["type"] for b in content] == ["text", "tool_use"]
    assert content[1]["input"] == {"path": "main.rs"}


# ── openai-to-claude-request-shape.test.ts ─────────────────────────────────
USER = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize("thinking", [{"type": "enabled"}, {"type": "enabled", "budget_tokens": 0}])
def test_enabled_thinking_without_budget_gets_one(thinking):
    out = tr("claude-sonnet-4-5", {"messages": USER, "thinking": thinking})
    assert out["thinking"]["type"] == "enabled"
    assert out["thinking"]["budget_tokens"] >= 1024
    assert out["max_tokens"] > out["thinking"]["budget_tokens"]


def test_explicit_budget_is_kept_and_default_budget_option():
    out = tr("claude-sonnet-4-5", {"messages": USER, "thinking": {"type": "enabled", "budget_tokens": 4096}, "max_tokens": 20000})
    assert out["thinking"]["budget_tokens"] == 4096
    out = tr("claude-sonnet-4-5", {"messages": USER, "thinking": {"type": "enabled"}}, default_thinking_budget=8000)
    assert out["thinking"]["budget_tokens"] == 8000


def test_empty_system_parts_are_dropped():
    assert "system" not in tr("claude-sonnet-4-5", {"messages": [{"role": "system", "content": ""}, *USER]})
    out = tr("claude-sonnet-4-5", {"messages": [{"role": "system", "content": ""}, {"role": "system", "content": "Be brief."}, *USER]})
    assert "|".join(b["text"] for b in out["system"]) == "Be brief."


def test_temperature_kept_for_api_key_providers_and_when_thinking_disabled():
    # OmniRoute's OAuth-only forced-thinking strip is not ported: an API key keeps temperature.
    for provider in ("anthropic", "anthropic-compatible-x", "test"):
        assert tr("claude-sonnet-4-5", {"messages": USER, "temperature": 0.2}, provider=provider)["temperature"] == 0.2
    out = tr("claude-haiku-5-20251001", {"messages": USER, "temperature": 0.2, "thinking": {"type": "disabled"}})
    assert out["temperature"] == 0.2


# ── openai-to-claude-strip-temperature-thinking.test.ts (API-key cases) ────
def test_temperature_dropped_when_thinking_on_and_kept_otherwise():
    base = {"messages": USER, "temperature": 0.7}
    assert tr("claude-haiku-5-20251001", base)["temperature"] == 0.7
    assert tr("claude-3-5-sonnet-20241022", base)["temperature"] == 0.7
    out = tr("claude-haiku-5-20251001", {**base, "thinking": {"type": "enabled", "budget_tokens": 4096}})
    assert "temperature" not in out and out["thinking"]
    out = tr("claude-haiku-5-20251001", {**base, "reasoning_effort": "medium"})
    assert "temperature" not in out and out["thinking"]
    out = tr("claude-haiku-5-20251001", {**base, "reasoning_effort": "none"})
    assert out["temperature"] == 0.7 and "thinking" not in out


# ── openai-to-claude-strip-empty.test.ts ───────────────────────────────────
def test_strip_empty_text_blocks_recurses():
    assert o2c.strip_empty_text_blocks([
        {"type": "text", "text": ""}, {"type": "text", "text": "keep-top-level"},
        {"type": "tool_result", "content": [{"type": "text", "text": ""}, {"type": "text", "text": "keep-nested"},
                                            {"type": "tool_result", "content": [{"type": "text", "text": ""},
                                                                                {"type": "text", "text": "keep-deep"}]}]},
    ]) == [
        {"type": "text", "text": "keep-top-level"},
        {"type": "tool_result", "content": [{"type": "text", "text": "keep-nested"},
                                            {"type": "tool_result", "content": [{"type": "text", "text": "keep-deep"}]}]},
    ]


def test_tool_message_array_content_is_stripped():
    out = tr("claude-sonnet-4", {"messages": [
        {"role": "user", "content": "run tool"},
        {"role": "assistant", "content": "", "tool_calls": [call("call_1", "demo_tool")]},
        {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": ""}, {"type": "text", "text": "tool ok"}]}]})
    assert blocks_of(out, "tool_result")[0]["content"] == [{"type": "text", "text": "tool ok"}]


# ── openai-to-claude-tool-choice-prefix.test.ts, openai-to-claude-tool-names.test.ts ──
def _choice_body(**extra):
    return {"messages": [{"role": "user", "content": "q"}], **extra}


def test_forced_function_choice_names_the_declared_tool():
    out = tr("claude-sonnet-4-5", _choice_body(tools=[tool("get_weather")],
                                               tool_choice={"type": "function", "function": {"name": "get_weather"}}))
    assert out["tool_choice"] == {"type": "tool", "name": "get_weather"}
    out = tr("claude-sonnet-4-5", _choice_body(tools=[tool("a")], tool_choice={"type": "tool", "name": "a"}))
    assert out["tool_choice"] == {"type": "tool", "name": "a"}


def test_allowed_tools_required_with_one_tool():
    out = tr("claude-sonnet-4-5", _choice_body(tools=[tool("a"), tool("b")], tool_choice={
        "type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": [{"type": "function", "function": {"name": "a"}}]}}))
    assert out["tool_choice"] == {"type": "tool", "name": "a"}
    assert [t["name"] for t in out["tools"]] == ["a"]


LONG = "n" * 64


def _names_request(name):
    return {"messages": [{"role": "user", "content": "hi"},
                         {"role": "assistant", "content": None, "tool_calls": [call("call_1", name)]},
                         {"role": "tool", "tool_call_id": "call_1", "content": "ok"}],
            "tools": [tool(name)], "tool_choice": {"type": "function", "function": {"name": name}}}


@pytest.mark.parametrize("name", ["srv.get", "mcp__a.b/c", LONG, "x" * 200])
def test_tool_names_are_legal_on_the_wire_everywhere(name):
    out = tr("claude-sonnet-4-5", _names_request(name))
    wire = out["tools"][0]["name"]
    assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", wire)
    assert [b["name"] for b in blocks_of(out, "tool_use")] == [wire]
    assert out["tool_choice"]["name"] == wire
    if wire == name:
        assert "_tool_name_map" not in out  # legal names travel unchanged
    else:
        assert out["_tool_name_map"][wire] == name


def test_alias_is_deterministic_and_distinct():
    a = tr("m", _names_request("srv.get"))["tools"][0]["name"]
    b = tr("m", _names_request("srv.get"))["tools"][0]["name"]
    c = tr("m", _names_request("srv_get"))["tools"][0]["name"]
    assert a == b and a != c


def test_reply_calling_the_alias_comes_back_with_the_original_name():
    out = tr("m", _names_request("srv.get"))
    wire = out["tools"][0]["name"]
    stream = ClaudeToOpenAIStream("m", tool_name_map=out["_tool_name_map"])
    chunks = []
    for event in [
        {"type": "message_start", "message": {"id": "m1", "model": "m", "role": "assistant"}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t1", "name": wire, "input": {}}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{}"}},
        {"type": "content_block_stop", "index": 0},
    ]:
        chunks += stream.feed(event)
    names = [tc["function"].get("name") for c in chunks for tc in c["choices"][0]["delta"].get("tool_calls", [])]
    assert [n for n in names if n] == ["srv.get"]
    body = claude_to_openai_response({"content": [{"type": "tool_use", "id": "t1", "name": wire, "input": {}}],
                                      "stop_reason": "tool_use"}, "m", tool_name_map=out["_tool_name_map"])
    assert body["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "srv.get"


# ── openai-to-claude-tool-result-is-error.test.ts ──────────────────────────
def test_tool_results_carry_boolean_is_error():
    out = tr("claude-sonnet-5-5", {"messages": [
        {"role": "assistant", "tool_calls": [call("call_1", "read"), call("call_2", "read")]},
        {"role": "tool", "tool_call_id": "call_1", "content": "file contents"},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_2", "content": "ok"}]}]})
    assert [b["is_error"] for b in blocks_of(out, "tool_result")] == [False, False]
    out = tr("claude-sonnet-5-5", {"messages": [
        {"role": "assistant", "tool_calls": [call("call_3", "read"), call("call_4", "read")]},
        {"role": "tool", "tool_call_id": "call_3", "content": "boom", "is_error": True},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_4", "content": "boom", "is_error": True}]}]})
    assert [b["is_error"] for b in blocks_of(out, "tool_result")] == [True, True]


# ── openai-tool-message-cache-control-400.test.ts ──────────────────────────
def _cache_body():
    return {"messages": [
        {"role": "system", "content": [{"type": "text", "text": "sys"}]},
        {"role": "user", "content": "list the files"},
        {"role": "assistant", "content": None, "tool_calls": [call("call_TEST1", "list_files")]},
        {"role": "tool", "tool_call_id": "call_TEST1",
         "content": [{"type": "text", "text": "file contents", "cache_control": {"type": "ephemeral"}}]},
    ], "tools": [{"type": "function", "function": {"name": "list_files", "description": "ls", "parameters": {}}}]}


def test_nested_tool_result_marker_is_hoisted():
    result = blocks_of(tr("claude-opus-5", _cache_body()), "tool_result")[0]
    assert result["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in json.dumps(result["content"])


def test_marker_in_user_turn_tool_result_part_is_hoisted():
    out = tr("claude-opus-5", {"messages": [
        {"role": "user", "content": "list"},
        {"role": "assistant", "content": None, "tool_calls": [call("call_TEST2", "list_files")]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_TEST2",
                                      "content": [{"type": "text", "text": "nested", "cache_control": {"type": "ephemeral"}}]}]}]})
    result = blocks_of(out, "tool_result")[0]
    assert result["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in json.dumps(result["content"])


def test_explicit_message_marker_wins_and_no_marker_adds_none():
    body = _cache_body()
    body["messages"][3]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
    result = blocks_of(tr("claude-opus-5", body), "tool_result")[0]
    assert result["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert "cache_control" not in json.dumps(result["content"])
    body = _cache_body()
    del body["messages"][3]["content"][0]["cache_control"]
    assert "cache_control" not in blocks_of(tr("claude-opus-5", body), "tool_result")[0]


# ── orphaned-tool-filter.test.ts, tool-result-adjacency-coverage.test.ts ───
def test_orphaned_tool_result_becomes_unpaired_text():
    out = tr("claude-3", {"messages": [
        {"role": "user", "content": "hello"},
        {"role": "tool", "tool_call_id": "tu_orphan_1", "content": "stale result"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_valid_1", "name": "read_file", "input": {}}]},
        {"role": "tool", "tool_call_id": "tu_valid_1", "content": "file contents"}]}, stream=True)
    assert [b["tool_use_id"] for b in blocks_of(out, "tool_result")] == ["tu_valid_1"]
    assert {"type": "text", "text": "[Unpaired tool result tu_orphan_1]\nstale result"} in blocks_of(out, "text")


def test_no_empty_user_or_assistant_messages_remain():
    out = tr("claude-3", {"messages": [
        {"role": "user", "content": "hello"}, {"role": "tool", "tool_call_id": "tu_orphan_only", "content": "stale"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "", "input": {}}]},
        {"role": "assistant", "content": "I can help"}]})
    assert all(m["content"] for m in out["messages"])


def test_valid_tool_pairs_are_preserved():
    out = tr("claude-3", {"messages": [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {}}]},
        {"role": "tool", "tool_call_id": "tu_1", "content": "file data"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_2", "name": "write_file", "input": {}}]},
        {"role": "tool", "tool_call_id": "tu_2", "content": "written"}]})
    assert len(blocks_of(out, "tool_result")) == 2


def test_enforce_adjacency_moves_result_and_marks_unpaired():
    out = o2c.enforce_tool_result_adjacency([
        {"role": "assistant", "content": [{"type": "tool_use", "id": "A", "name": "f", "input": {}}]},
        {"role": "user", "content": [{"type": "text", "text": "wait"}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "A", "content": "ok"}]},
    ])
    assert [m["role"] for m in out] == ["assistant", "user", "user"]
    assert out[1]["content"][0]["tool_use_id"] == "A"
    assert out[2]["content"][0]["text"] == "wait"
    ghost = o2c.enforce_tool_result_adjacency([{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "ghost", "content": "x"}]}])
    assert ghost[0]["content"][0] == {"type": "text", "text": "[Unpaired tool result ghost]\nx"}


# ── reused-tool-call-id-across-turns.test.ts ───────────────────────────────
def test_reused_tool_call_id_pairs_per_turn():
    out = tr("claude-sonnet-4-5", {"messages": [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": None, "tool_calls": [call("call_1", "a")]},
        {"role": "tool", "tool_call_id": "call_1", "content": "R1"},
        {"role": "assistant", "content": None, "tool_calls": [call("call_1", "b")]},
        {"role": "tool", "tool_call_id": "call_1", "content": "R2"}]})
    assert "Unpaired tool result" not in json.dumps(out["messages"])
    msgs = out["messages"]
    results = []
    for i, m in enumerate(msgs):
        for b in m["content"]:
            if b.get("type") == "tool_use":
                tr_block = next(r for r in msgs[i + 1]["content"] if r.get("type") == "tool_result" and r["tool_use_id"] == b["id"])
                results.append(tr_block["content"])
    assert results == ["R1", "R2"]


# ── openai-claude-tool-controls-4171.test.ts ───────────────────────────────
def _controls(**extra):
    return {"messages": [{"role": "user", "content": "hi"}], "tools": [tool("tool_a"), tool("tool_b"), tool("tool_c")], **extra}


def test_allowed_tools_required_several_and_auto():
    out = tr("claude-4-sonnet", _controls(tool_choice={"type": "allowed_tools", "mode": "required", "tools": [
        {"type": "function", "name": "tool_a"}, {"type": "function", "function": {"name": "tool_c"}}]}))
    assert out["tool_choice"] == {"type": "any"}
    assert [t["name"] for t in out["tools"]] == ["tool_a", "tool_c"]
    assert out["tools"][-1]["cache_control"]
    out = tr("claude-4-sonnet", _controls(tool_choice={"type": "allowed_tools", "allowed_tools": {
        "mode": "auto", "tools": [{"type": "function", "function": {"name": "tool_a"}}]}}))
    assert out["tool_choice"] == {"type": "auto"}
    assert [t["name"] for t in out["tools"]] == ["tool_a"]


def test_parallel_tool_calls_false():
    assert tr("claude-4-sonnet", _controls(parallel_tool_calls=False))["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert tr("claude-4-sonnet", _controls(tool_choice="required", parallel_tool_calls=False))["tool_choice"] == {
        "type": "any", "disable_parallel_tool_use": True}
    assert tr("claude-4-sonnet", _controls(tool_choice={"type": "function", "function": {"name": "tool_a"}},
                                           parallel_tool_calls=False))["tool_choice"] == {
        "type": "tool", "name": "tool_a", "disable_parallel_tool_use": True}
    assert tr("claude-4-sonnet", _controls(tool_choice="none", parallel_tool_calls=False))["tool_choice"] == {"type": "none"}
    assert "tool_choice" not in tr("claude-4-sonnet", {"messages": USER, "parallel_tool_calls": False})
    assert "tool_choice" not in tr("claude-4-sonnet", _controls(parallel_tool_calls=True))


def test_function_strict_and_plain_choices():
    out = tr("claude-4-sonnet", {"messages": USER, "tools": [tool("tool_a", strict=True), tool("tool_b")]})
    assert out["tools"][0]["strict"] is True and "strict" not in out["tools"][1]
    assert tr("claude-4-sonnet", _controls(tool_choice="auto"))["tool_choice"] == {"type": "auto"}
    assert [t["name"] for t in tr("claude-4-sonnet", _controls(tool_choice="auto"))["tools"]] == ["tool_a", "tool_b", "tool_c"]


# ── claude-tool-schema-root-unions.test.ts ─────────────────────────────────
def _no_root_union(schema):
    return not any(k in schema for k in ("anyOf", "oneOf", "allOf")) and schema["type"] == "object"


def test_has_root_level_schema_union():
    for k in ("anyOf", "oneOf", "allOf"):
        assert o2c.has_root_level_schema_union({"type": "object", k: []})
    assert not o2c.has_root_level_schema_union({"type": "object", "properties": {"pin": {"anyOf": []}}})
    assert not o2c.has_root_level_schema_union(None)
    assert not o2c.has_root_level_schema_union([{"anyOf": []}])


def test_normalize_root_unions():
    n = o2c.normalize_claude_tool_input_schema
    r = n({"anyOf": [{"type": "object", "properties": {"a": {"type": "string"}}},
                     {"type": "object", "properties": {"b": {"type": "integer"}}}]})
    assert _no_root_union(r) and r["properties"] == {"a": {"type": "string"}, "b": {"type": "integer"}}
    r = n({"type": "object", "properties": {"nested": {"oneOf": [{"type": "string"}]}},
           "oneOf": [{"properties": {"a": {"type": "string"}}, "required": ["a"]}, {"properties": {"b": {"type": "string"}}, "required": ["b"]}]})
    assert _no_root_union(r) and r["properties"]["nested"] == {"oneOf": [{"type": "string"}]} and "a" in r["properties"]
    assert "required" not in r
    r = n({"type": "object", "properties": {"base": {"type": "boolean"}}, "required": ["base"],
           "allOf": [{"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]},
                     {"properties": {"b": {"type": "integer"}}, "required": ["a", "b"]}]})
    assert sorted(r["properties"]) == ["a", "b", "base"] and r["required"] == ["base", "a", "b"]
    r = n({"type": "object", "properties": {"shared": {"type": "string", "description": "root wins"}},
           "allOf": [{"properties": {"shared": {"type": "integer"}}}]})
    assert r["properties"]["shared"] == {"type": "string", "description": "root wins"}
    r = n({"type": "object", "properties": {"keep": {"type": "string"}},
           "anyOf": [{"type": "string"}, {"type": "null"}, {"type": ["object", "null"], "properties": {"fromUnionType": {}}}]})
    assert sorted(r["properties"]) == ["fromUnionType", "keep"]
    r = n({"type": "object", "properties": {"a": {"type": "string"}}, "allOf": "not-an-array"})
    assert _no_root_union(r) and r["properties"] == {"a": {"type": "string"}}
    clean = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"], "additionalProperties": False}
    assert n(clean) is clean
    r = n({"title": "Search", "additionalProperties": False, "$defs": {"Ref": {"type": "string"}},
           "oneOf": [{"type": "object", "properties": {"q": {"type": "string"}}}]})
    assert r["title"] == "Search" and r["additionalProperties"] is False and r["$defs"] == {"Ref": {"type": "string"}}
    original = {"type": "object", "properties": {"a": {}}, "anyOf": [{"type": "object", "properties": {"b": {}}}]}
    snapshot = copy.deepcopy(original)
    n(original)
    assert original == snapshot


def test_request_flattens_root_union_and_keeps_nested_ones():
    bad = {"type": "function", "function": {"name": "op", "parameters": {
        "type": "object", "properties": {"act": {"type": "string"}}, "required": ["act"],
        "anyOf": [{"type": "object", "properties": {"delegationId": {"type": "string"}}}]}}}
    schema = tr("claude-opus-5", {"messages": [{"role": "user", "content": "x"}], "max_tokens": 32, "tools": [bad]})["tools"][0]["input_schema"]
    assert _no_root_union(schema) and sorted(schema["properties"]) == ["act", "delegationId"] and schema["required"] == ["act"]
    nested = {"type": "object", "properties": {"pin": {"anyOf": [{"type": "boolean"}, {"type": "object"}]}}, "required": ["pin"]}
    out = tr("claude-opus-5", {"messages": USER, "tools": [{"type": "function", "function": {"name": "ordinary", "parameters": nested}}]})
    assert out["tools"][0]["input_schema"] == nested


# ── json-mode-fence-unwrap.test.ts ─────────────────────────────────────────
@pytest.mark.parametrize("fmt", [{"type": "json_object"}, {"type": "json_schema", "json_schema": {"name": "F", "schema": {"type": "object"}}}])
def test_json_mode_instructions_forbid_fences(fmt):
    out = tr("claude-sonnet-4-20250514", {"messages": [{"role": "user", "content": "facts?"}], "response_format": fmt})
    assert "no markdown code fences" in "\n".join(b["text"] for b in out["system"])


# ── translator-openai-to-claude-tool-input-14798.test.ts ───────────────────
@pytest.mark.parametrize("args", ["", "null", None, "[]", "5", "true", '"text"', "{}"])
def test_non_object_tool_arguments_become_empty_object(args):
    out = tr("claude-4-sonnet", {"messages": [{"role": "user", "content": "x"},
                                              {"role": "assistant", "tool_calls": [call("c", "list_teams", args)]}]})
    assert out["messages"][1]["content"][0]["input"] == {}


def test_valid_object_tool_arguments_are_parsed():
    out = tr("claude-4-sonnet", {"messages": [{"role": "user", "content": "x"},
                                              {"role": "assistant", "tool_calls": [call("c", "list_teams", '{"limit":5}')]}]})
    assert out["messages"][1]["content"][0]["input"] == {"limit": 5}


# ── translator-stop-null.test.ts ───────────────────────────────────────────
def test_stop_sequences():
    assert "stop_sequences" not in tr("claude-haiku-4-5", {"messages": USER, "stop": None})
    assert tr("claude-haiku-4-5", {"messages": USER, "stop": "END"})["stop_sequences"] == ["END"]
    assert tr("claude-haiku-4-5", {"messages": USER, "stop": ["A", None, "B"]})["stop_sequences"] == ["A", "B"]


# ── repro-10119-claude-haiku-adaptive-downgrade.test.ts ────────────────────
@pytest.mark.parametrize("model", ["claude-haiku-4-5-20251001", "claude-sonnet-4-5"])
def test_adaptive_thinking_is_downgraded_on_manual_only_models(model):
    out = tr(model, {"messages": USER, "thinking": {"type": "adaptive"}})
    assert out["thinking"]["type"] == "enabled" and out["thinking"]["budget_tokens"] >= 1024


def test_adaptive_thinking_is_kept_on_adaptive_only_models():
    assert tr("claude-opus-4-7", {"messages": USER, "thinking": {"type": "adaptive"}})["thinking"] == {"type": "adaptive"}


def test_capability_heuristics_can_be_overridden():
    out = tr("my-claude-proxy", {"messages": USER, "thinking": {"type": "adaptive"}}, adaptive_thinking_only=True)
    assert out["thinking"] == {"type": "adaptive"}
    out = tr("claude-opus-4-6", {"messages": USER, "reasoning_effort": "xhigh"}, supports_xhigh_effort=True)
    assert out["thinking"] == {"type": "adaptive"} and out["output_config"] == {"effort": "xhigh"}


# ── claude-cache-tail-ttl.test.ts (openai-to-claude cases) ─────────────────
def test_tail_cache_marker_ttl():
    body = {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello"},
                         {"role": "assistant", "content": "Hi there"}, {"role": "user", "content": "How are you?"}]}
    assert first_assistant(tr("claude-opus-5", body))["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert first_assistant(tr("claude-opus-5", body, tail_cache_ttl="1h"))["content"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert tr("claude-opus-5", body, system_cache_ttl=None)["system"][0]["cache_control"] == {"type": "ephemeral"}


# ── thinking budget (thinking-cap-explicit-max-tokens, claude-thinking-cap-response-room,
#    thinking-budget-provider-cap, repro-10139-claude-thinking-output-cap) ──
fit = o2c.fit_thinking_to_max_tokens


def test_budget_under_minimum_drops_thinking_and_keeps_caller_cap():
    assert fit(256, {"type": "enabled", "budget_tokens": 512}, 64000) == (256, None)
    max_tokens, thinking = fit(10_000_000, {"type": "enabled", "budget_tokens": 512}, 64000)
    assert thinking is None and 1000 < max_tokens <= 128_000
    assert fit(4096, {"type": "enabled", "budget_tokens": 2048}, 64000) == (6144, {"type": "enabled", "budget_tokens": 2048})
    max_tokens, thinking = fit(0, None, None)
    assert thinking is None and max_tokens >= 1


@pytest.mark.parametrize("caller", [64000, 128000])
def test_haiku_keeps_capped_output_allowance(caller):
    assert fit(caller, {"type": "enabled", "budget_tokens": 1024}, 64000) == (64000, {"type": "enabled", "budget_tokens": 1024})


def test_haiku_fits_a_high_budget():
    assert fit(128000, {"type": "enabled", "budget_tokens": 131072}, 64000) == (64000, {"type": "enabled", "budget_tokens": 62976})
    out = tr("claude-haiku-4-5-20251001", {"messages": USER, "max_tokens": 128000, "reasoning_effort": "low"}, max_output_tokens=64000)
    assert out["max_tokens"] == 64000 and out["thinking"] == {"type": "enabled", "budget_tokens": 1024}


@pytest.mark.parametrize("cap", [2047, 2048])
def test_minimum_response_room(cap):
    max_tokens, thinking = fit(128000, {"type": "enabled", "budget_tokens": 1024}, cap)
    assert max_tokens == cap
    assert thinking == (None if cap < 2048 else {"type": "enabled", "budget_tokens": 1024})


def test_provider_cap_bounds_the_budget():
    out = tr("claude-opus-4-1", {"messages": USER, "max_tokens": 1000, "reasoning_effort": "high"}, provider="anthropic")
    assert 1024 <= out["thinking"]["budget_tokens"] <= 65536 - 1024
    assert out["thinking"]["budget_tokens"] < out["max_tokens"] <= 65536
    out = tr("claude-opus-4-1", {"messages": USER, "max_tokens": 1000, "reasoning_effort": "high"}, provider="claude")
    assert out["thinking"]["budget_tokens"] == 131072 and out["max_tokens"] == 132096
    out = tr("claude-opus-4-1", {"messages": USER, "max_tokens": 1000, "thinking": {"type": "enabled", "budget_tokens": 8000}},
             provider="anthropic")
    assert out["thinking"]["budget_tokens"] == 8000


def test_explicit_output_cap_clamps_and_none_is_uncapped():
    assert fit(64000, {"type": "enabled", "budget_tokens": 131072}, 131072) == (131072, {"type": "enabled", "budget_tokens": 67072})
    assert fit(64000, {"type": "enabled", "budget_tokens": 131072}, None) == (195072, {"type": "enabled", "budget_tokens": 131072})
    out = tr("qwen3.7-plus", {"messages": USER, "thinking": {"type": "enabled", "budget_tokens": 131072}},
             provider="anthropic", provider_max_tokens=None, max_output_tokens=65536)
    assert out["max_tokens"] == 65536 and out["thinking"]["budget_tokens"] == 65536 - 64000


# ── ts7-open-sse-type-fixes.test.ts (sanitizeToolResultId) ─────────────────
def test_sanitize_tool_result_id():
    for falsy in (None, "", 0):
        assert o2c.sanitize_tool_result_id(falsy) is None
    assert o2c.sanitize_tool_result_id("toolu_abc-123") == "toolu_abc-123"
    assert o2c.sanitize_tool_result_id("call:with spaces//slashes") == "call_with_spaces__slashes"
    assert o2c.sanitize_tool_result_id(12345) == "12345"
    assert re.fullmatch(r"tool_[0-9a-f_]{36}", o2c.sanitize_tool_id(None))


# ══ response: claude → openai ═══════════════════════════════════════════════
def run_stream(events, stream=None, **kwargs):
    stream = stream or ClaudeToOpenAIStream(kwargs.pop("model", "claude-3-7-sonnet"), **kwargs)
    chunks = []
    for event in events:
        chunks += stream.feed(event)
    return chunks, stream


def deltas(chunks):
    return [c["choices"][0]["delta"] for c in chunks if c.get("choices")]


# ── translator-resp-claude-to-openai.test.ts (non-stream) ──────────────────
def test_non_stream_text_thinking_and_tool_use():
    result = claude_to_openai_response({
        "id": "msg_123", "model": "claude-3-7-sonnet",
        "content": [{"type": "thinking", "thinking": "Plan first."}, {"type": "text", "text": "Final answer"},
                    {"type": "tool_use", "id": "tool_1", "name": "read_file", "input": {"path": "/tmp/a"}}],
        "stop_reason": "tool_use", "usage": {"input_tokens": 10, "output_tokens": 4},
    }, "fallback")
    assert result["id"] == "chatcmpl-msg_123"
    assert result["object"] == "chat.completion"
    assert result["model"] == "claude-3-7-sonnet"
    message = result["choices"][0]["message"]
    assert message["content"] == "Final answer"
    assert message["reasoning_content"] == "Plan first."
    assert message["tool_calls"] == [{"id": "tool_1", "type": "function",
                                      "function": {"name": "read_file", "arguments": json.dumps({"path": "/tmp/a"}, separators=(",", ":"))}}]
    assert result["choices"][0]["finish_reason"] == "tool_calls"
    assert result["usage"] == {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}


def test_non_stream_empty_text_and_max_tokens():
    result = claude_to_openai_response({"id": "m", "model": "claude-3-5-haiku", "content": [{"type": "text", "text": ""}],
                                        "stop_reason": "end_turn", "usage": {"input_tokens": 2, "output_tokens": 1}}, "x")
    assert result["choices"][0]["message"]["content"] == "" and result["choices"][0]["finish_reason"] == "stop"
    result = claude_to_openai_response({"id": "m", "model": "claude-opus-5-5", "content": [], "stop_reason": "max_tokens"}, "x")
    assert result["choices"][0]["finish_reason"] == "length" and result["choices"][0]["message"]["content"] == ""


@pytest.mark.parametrize("stop,finish", [("refusal", "content_filter"), ("pause_turn", "stop"), ("stop_sequence", "stop"),
                                         ("model_context_window_exceeded", "length"), (None, "stop")])
def test_non_stream_finish_reasons(stop, finish):
    result = claude_to_openai_response({"content": [{"type": "text", "text": "x"}], "stop_reason": stop}, "m")
    assert result["choices"][0]["finish_reason"] == finish


def test_non_stream_thinking_tokens_do_not_inflate_completion():
    result = claude_to_openai_response({"id": "m", "model": "claude-sonnet-4-6", "content": [{"type": "text", "text": "x"}],
                                        "stop_reason": "end_turn",
                                        "usage": {"input_tokens": 22, "output_tokens": 267, "output_tokens_details": {"thinking_tokens": 85}}}, "m")
    assert result["usage"]["completion_tokens"] == 267
    assert result["usage"]["reasoning_tokens"] == 85
    assert result["usage"]["completion_tokens_details"] == {"reasoning_tokens": 85}


# ── usage-cache-write-roundtrip.test.ts, cache-write-tiers.test.ts (non-stream legs) ──
def test_non_stream_cache_write_stays_out_of_prompt_tokens():
    usage = {"input_tokens": 910, "cache_creation_input_tokens": 713119, "cache_read_input_tokens": 0, "output_tokens": 135}
    result = claude_to_openai_response({"id": "m", "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "usage": usage}, "m")
    assert result["usage"]["prompt_tokens"] == 910
    assert result["usage"]["prompt_tokens_details"] == {"cache_creation_tokens": 713119, "cache_creation_in_prompt": False}
    read = claude_to_openai_response({"content": [], "stop_reason": "end_turn",
                                      "usage": {"input_tokens": 42, "cache_read_input_tokens": 8941, "output_tokens": 7}}, "m")
    assert read["usage"]["prompt_tokens"] == 8983
    assert read["usage"]["prompt_tokens_details"] == {"cached_tokens": 8941}


TIERS = {"ephemeral_5m_input_tokens": 30, "ephemeral_1h_input_tokens": 70}
TIER_USAGE = {"input_tokens": 10, "output_tokens": 2, "cache_creation_input_tokens": 100, "cache_creation": TIERS}


def test_non_stream_preserves_cache_tiers():
    result = claude_to_openai_response({"id": "m", "model": "synthetic", "content": [{"type": "text", "text": "ok"}],
                                        "stop_reason": "end_turn", "usage": TIER_USAGE}, "m")
    assert result["usage"]["prompt_tokens_details"]["cache_creation"] == TIERS
    assert result["usage"]["cache_creation"] == TIERS


# ── issue-13558-minimax-m3-think-leak.test.ts ──────────────────────────────
def test_non_stream_inline_think_moves_to_reasoning():
    result = claude_to_openai_response({"id": "m", "model": "MiniMax-M3", "content": [
        {"type": "text", "text": "<think>The user said hi.</think>你好呀！"}], "stop_reason": "end_turn"}, "m")
    message = result["choices"][0]["message"]
    assert message["content"] == "你好呀！"
    assert message["reasoning_content"] == "The user said hi."


def test_non_stream_think_tags_left_alone_for_other_models():
    result = claude_to_openai_response({"content": [{"type": "text", "text": "<think>x</think>y"}], "model": "claude-sonnet-4-5"}, "m")
    assert result["choices"][0]["message"]["content"] == "<think>x</think>y"


@pytest.mark.parametrize("pieces,content,reasoning", [
    (["<think>", "The user said hi.", "</think>", "你好呀！"], "你好呀！", "The user said hi."),
    (["<th", "ink>reasoning here", "</th", "ink>final answer"], "final answer", "reasoning here"),
])
def test_stream_inline_think_split_across_deltas(pieces, content, reasoning):
    events = [{"type": "message_start", "message": {"id": "m3", "model": "MiniMax-M3", "usage": {}}},
              {"type": "content_block_start", "index": 0, "content_block": {"type": "text"}}]
    events += [{"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": p}} for p in pieces]
    events.append({"type": "content_block_stop", "index": 0})
    chunks, _ = run_stream(events, provider="")
    text = "".join(d.get("content", "") for d in deltas(chunks))
    thought = "".join(d.get("reasoning_content", "") for d in deltas(chunks))
    assert text == content and "<th" not in text and "think>" not in text
    assert thought == reasoning


def test_extract_thinking_from_content_unclosed_and_absent():
    assert c2o.extract_thinking_from_content("plain") == ("plain", None)
    assert c2o.extract_thinking_from_content("<think>\nstill thinking") == ("", "still thinking")
    assert c2o.should_parse_textual_reasoning_tags("minimax", "MiniMax-M3")
    assert not c2o.should_parse_textual_reasoning_tags("anthropic", "claude-sonnet-4-5")


# ── translator-resp-claude-to-openai.test.ts (stream) ──────────────────────
START = {"type": "message_start", "message": {"id": "msg1", "model": "claude-3-7-sonnet"}}


def test_stream_message_start_text_and_thinking():
    stream = ClaudeToOpenAIStream("fallback")
    first = stream.feed(START)
    assert len(first) == 1 and first[0]["id"] == "chatcmpl-msg1" and first[0]["model"] == "claude-3-7-sonnet"
    assert first[0]["object"] == "chat.completion.chunk"
    assert first[0]["choices"][0]["delta"] == {"role": "assistant"}
    stream.feed({"type": "content_block_start", "index": 0, "content_block": {"type": "text"}})
    assert stream.feed({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}})[0]["choices"][0]["delta"] == {"content": "Hello"}
    started = stream.feed({"type": "content_block_start", "index": 1, "content_block": {"type": "thinking"}})
    assert started[0]["choices"][0]["delta"] == {"reasoning_content": ""}
    delta = stream.feed({"type": "content_block_delta", "index": 1, "delta": {"type": "thinking_delta", "thinking": "I should inspect."}})
    assert delta[0]["choices"][0]["delta"] == {"reasoning_content": "I should inspect."}


def test_stream_tool_use_arguments_split_across_calls():
    stream = ClaudeToOpenAIStream("m", tool_name_map={"rf_alias": "read_file"})
    stream.feed(START)
    started = stream.feed({"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "tool1", "name": "rf_alias"}})
    tc = started[0]["choices"][0]["delta"]["tool_calls"][0]
    assert tc == {"index": 0, "id": "tool1", "type": "function", "function": {"name": "read_file", "arguments": ""}}
    d1 = stream.feed({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"path":'}})
    d2 = stream.feed({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '"/tmp/a"}'}})
    assert d1[0]["choices"][0]["delta"]["tool_calls"] == [{"index": 0, "function": {"arguments": '{"path":'}}]
    assert d2[0]["choices"][0]["delta"]["tool_calls"] == [{"index": 0, "function": {"arguments": '"/tmp/a"}'}}]
    assert stream.feed({"type": "content_block_stop", "index": 2}) == []
    assert stream.tool_calls[2]["function"]["arguments"] == '{"path":"/tmp/a"}'


@pytest.mark.parametrize("empty_delta", [False, True])
def test_stream_parameterless_tool_closes_with_empty_object(empty_delta):
    stream = ClaudeToOpenAIStream("m")
    stream.feed(START)
    stream.feed({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t", "name": "get_screen_size", "input": {}}})
    if empty_delta:
        assert stream.feed({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": ""}}) == []
    stopped = stream.feed({"type": "content_block_stop", "index": 0})
    assert stopped[0]["choices"][0]["delta"]["tool_calls"] == [{"index": 0, "function": {"arguments": "{}"}}]
    assert stream.tool_calls[0]["function"]["arguments"] == "{}"


def test_stream_zero_param_tool_then_parameterised_tool():
    stream = ClaudeToOpenAIStream("m")
    stream.feed(START)
    stream.feed({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "call_0", "name": "get_time"}})
    stop0 = stream.feed({"type": "content_block_stop", "index": 0})
    assert stop0[0]["choices"][0]["delta"]["tool_calls"][0] == {"index": 0, "function": {"arguments": "{}"}}
    stream.feed({"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "call_1", "name": "format_time"}})
    stream.feed({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"fmt":"iso"}'}})
    assert stream.feed({"type": "content_block_stop", "index": 1}) == []
    finish = stream.feed({"type": "message_delta", "delta": {"stop_reason": "tool_use"}})
    assert finish[0]["choices"][0]["finish_reason"] == "tool_calls"
    assert stream.tool_calls[1]["index"] == 1


def _finish_usage(usage, include_usage=True):
    stream = ClaudeToOpenAIStream("m", include_usage=include_usage)
    stream.feed(START)
    out = stream.feed({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": usage})
    return out[-1]


def test_stream_usage_with_cache_tokens():
    chunk = _finish_usage({"input_tokens": 10, "output_tokens": 4, "cache_read_input_tokens": 2, "cache_creation_input_tokens": 1})
    assert chunk["usage"]["prompt_tokens"] == 12 and chunk["usage"]["completion_tokens"] == 4 and chunk["usage"]["total_tokens"] == 16
    assert chunk["usage"]["prompt_tokens_details"] == {"cached_tokens": 2, "cache_creation_tokens": 1, "cache_creation_in_prompt": False}


def test_stream_thinking_tokens_and_cache_write_rules():
    chunk = _finish_usage({"input_tokens": 22, "output_tokens": 267, "output_tokens_details": {"thinking_tokens": 85}})
    assert chunk["usage"]["completion_tokens"] == 267 and chunk["usage"]["reasoning_tokens"] == 85
    assert chunk["usage"]["completion_tokens_details"] == {"reasoning_tokens": 85}
    chunk = _finish_usage({"input_tokens": 8, "output_tokens": 11, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 2000})
    assert (chunk["usage"]["prompt_tokens"], chunk["usage"]["total_tokens"]) == (8, 19)
    assert chunk["usage"]["prompt_tokens_details"]["cache_creation_tokens"] == 2000
    assert "cached_tokens" not in chunk["usage"]["prompt_tokens_details"]
    chunk = _finish_usage({"input_tokens": 8, "output_tokens": 5, "cache_read_input_tokens": 2000, "cache_creation_input_tokens": 0})
    assert chunk["usage"]["prompt_tokens"] == 2008 and chunk["usage"]["prompt_tokens_details"] == {"cached_tokens": 2000}
    chunk = _finish_usage({"input_tokens": 50, "output_tokens": 20})
    assert chunk["usage"] == {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}


def test_stream_usage_omitted_without_include_usage():
    chunk = _finish_usage({"input_tokens": 50, "output_tokens": 20}, include_usage=False)
    assert "usage" not in chunk and chunk["choices"][0]["finish_reason"] == "stop"


def test_stream_message_stop_falls_back_to_tool_calls():
    stream = ClaudeToOpenAIStream("m")
    stream.feed(START)
    stream.feed({"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "tool1", "name": "read_file"}})
    assert stream.feed({"type": "message_stop"})[0]["choices"][0]["finish_reason"] == "tool_calls"
    assert stream.finish() == []


def test_stream_usage_from_earlier_delta_reaches_message_stop():
    stream = ClaudeToOpenAIStream("m", include_usage=True)
    stream.feed(START)
    assert stream.feed({"type": "message_delta", "delta": {}, "usage": {
        "input_tokens": 8, "output_tokens": 5, "cache_read_input_tokens": 2000, "cache_creation_input_tokens": 0}}) == []
    usage = stream.feed({"type": "message_stop"})[0]["usage"]
    assert (usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]) == (2008, 5, 2013)
    assert usage["prompt_tokens_details"]["cached_tokens"] == 2000


def test_stream_start_usage_survives_output_only_delta():
    stream = ClaudeToOpenAIStream("m", include_usage=True)
    stream.feed({"type": "message_start", "message": {"id": "m", "model": "synthetic", "usage": TIER_USAGE}})
    last = stream.feed({"type": "message_delta", "usage": {"output_tokens": 2}, "delta": {"stop_reason": "end_turn"}})[-1]
    assert last["usage"]["prompt_tokens_details"]["cache_creation"] == TIERS
    assert last["usage"]["prompt_tokens"] == 10


def test_stream_unsupported_events_return_nothing():
    stream = ClaudeToOpenAIStream("m")
    assert stream.feed({"type": "error"}) == []
    assert stream.feed({"type": "ping"}) == []
    assert stream.finish() == []


# ── finish-reason-refusal-mapping.test.ts, combo-empty-turn-trust.test.ts ──
@pytest.mark.parametrize("stop,finish", [("refusal", "content_filter"), ("model_context_window_exceeded", "length"),
                                         ("end_turn", "stop"), ("stop_sequence", "stop"), ("max_tokens", "length"),
                                         ("tool_use", "tool_calls"), ("pause_turn", "stop")])
def test_stream_stop_reason_mapping(stop, finish):
    stream = ClaudeToOpenAIStream("claude-sonnet-4-5")
    stream.feed({"type": "message_start", "message": {"id": "msg_test"}})
    out = stream.feed({"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 1}})
    assert out[-1]["choices"][0]["finish_reason"] == finish
    assert convert_stop_reason(stop) == finish


# ── anthropic-stream-thinking-close-marker, claude-to-openai-think-close-5123,
#    think-close-marker-suppress-5245 ─────────────────────────────────────────
def _thinking_events(then):
    events = [START,
              {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
              {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Plan..."}},
              {"type": "content_block_stop", "index": 0}]
    if then == "text":
        events += [{"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
                   {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Hello!"}},
                   {"type": "content_block_stop", "index": 1}]
    elif then == "tool":
        events += [{"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_01", "name": "get_weather"}},
                   {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"city":"Paris"}'}},
                   {"type": "content_block_stop", "index": 1}]
    events.append({"type": "message_delta", "delta": {"stop_reason": "tool_use" if then == "tool" else "end_turn"}, "usage": {"output_tokens": 5}})
    return events


@pytest.mark.parametrize("then", ["text", "tool", "none"])
def test_think_close_marker_suppressed_by_default(then):
    chunks, stream = run_stream(_thinking_events(then))
    assert not any(d.get("content") == "</think>" for d in deltas(chunks))
    # With tool calls the marker stays pending forever (never emitted), as in OmniRoute.
    assert stream.pending_think_close is (then == "tool")
    if then == "text":
        assert any(d.get("content") == "Hello!" for d in deltas(chunks))


@pytest.mark.parametrize("then,expected", [("text", True), ("none", True), ("tool", False)])
def test_think_close_marker_opt_in(then, expected):
    events = _thinking_events(then)
    stream = ClaudeToOpenAIStream("m", emit_think_close_marker=True)
    chunks = []
    for event in events[:4]:
        chunks += stream.feed(event)
    assert not any(d.get("content") == "</think>" for d in deltas(chunks)), "deferred, not emitted at block stop"
    assert stream.pending_think_close is True
    for event in events[4:]:
        chunks += stream.feed(event)
    contents = [d.get("content") for d in deltas(chunks) if "content" in d]
    assert ("</think>" in contents) is expected
    if then == "text":
        assert contents.index("</think>") < contents.index("Hello!")


# ── claude-thinking-continuity / -exact-replay-18607 / -replay-layout /
#    -restore-duplicate-tool-ids / thinking-modified-recovery-recurrence ─────
MODEL = "claude-sonnet-4-5-20250929"
CONN = "conn-test"
THINKING_TEXT = "I should read the file first, then decide."
SIGNATURE = "EqQBCkYIBhgCKkA_real_signature_part1_part2"


def tool_turn_events(tool_use_id="toolu_01ABC", model=MODEL, with_signature=True, with_redacted=False, thinking_text=THINKING_TEXT):
    half = len(thinking_text) // 2
    events = [
        {"type": "message_start", "message": {"id": "msg_1", "model": model, "usage": {"input_tokens": 10}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": thinking_text[:half]}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": thinking_text[half:]}},
    ]
    if with_signature:
        events += [{"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": SIGNATURE[:20]}},
                   {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": SIGNATURE[20:]}}]
    events.append({"type": "content_block_stop", "index": 0})
    nxt = 1
    if with_redacted:
        events += [{"type": "content_block_start", "index": 1, "content_block": {"type": "redacted_thinking", "data": "REDACTED_OPAQUE_DATA"}},
                   {"type": "content_block_stop", "index": 1}]
        nxt = 2
    events += [
        {"type": "content_block_start", "index": nxt, "content_block": {"type": "tool_use", "id": tool_use_id, "name": "read_file", "input": {}}},
        {"type": "content_block_delta", "index": nxt, "delta": {"type": "input_json_delta", "partial_json": '{"path":"a.ts"}'}},
        {"type": "content_block_stop", "index": nxt},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 42}},
        {"type": "message_stop"},
    ]
    return events


def stream_to_chat(events, provider="claude", connection_id=CONN):
    return run_stream(events, model="ignored", provider=provider, connection_id=connection_id)[0]


def chat_history(tool_use_id="toolu_01ABC"):
    return [
        {"role": "user", "content": "Read a.ts"},
        {"role": "assistant", "content": None, "reasoning_content": THINKING_TEXT,
         "tool_calls": [call(tool_use_id, "read_file", '{"path":"a.ts"}')]},
        {"role": "tool", "tool_call_id": tool_use_id, "content": "export const a = 1;"},
    ]


def chat_turn(messages, model=MODEL, provider="claude", effort="high", connection_id=CONN):
    body = {"messages": messages, "tools": [tool("read_file")]}
    if effort:
        body["reasoning_effort"] = effort
    return tr(model, body, stream=True, provider=provider, connection_id=connection_id)


def test_signed_thinking_from_stream_is_restored_before_its_tool_use():
    stream_to_chat(tool_turn_events())
    turn = first_assistant(chat_turn(chat_history()))
    assert strip_cache_control(turn["content"][0]) == {"type": "thinking", "thinking": THINKING_TEXT, "signature": SIGNATURE}
    assert turn["content"][1]["type"] == "tool_use" and turn["content"][1]["id"] == "toolu_01ABC"


def test_interleaved_thinking_and_redacted_keep_their_order():
    stream_to_chat(tool_turn_events(with_redacted=True))
    turn = first_assistant(chat_turn(chat_history()))
    assert strip_cache_control(turn["content"][:2]) == [
        {"type": "thinking", "thinking": THINKING_TEXT, "signature": SIGNATURE},
        {"type": "redacted_thinking", "data": "REDACTED_OPAQUE_DATA"},
    ]
    assert turn["content"][2]["type"] == "tool_use"


def test_no_restore_across_connections_or_with_adaptive_thinking():
    adaptive = "claude-opus-5-5"
    stream_to_chat(tool_turn_events(model=adaptive), connection_id="conn-org-a")
    for conn in ("conn-org-b", "conn-org-a"):
        turn = first_assistant(chat_turn(chat_history(), model=adaptive, connection_id=conn))
        assert not any(b["type"] in ("thinking", "redacted_thinking") for b in turn["content"])


def test_unbound_capture_is_not_stored():
    stream_to_chat(tool_turn_events(), connection_id="")
    assert store_mod.default_store.size() == 0
    turn = first_assistant(chat_turn(chat_history(), connection_id="conn-org-a"))
    assert not any(b["type"] == "thinking" for b in turn["content"])
    assert not store_mod.store_claude_thinking_from_response(
        {"model": "m", "content": [{"type": "thinking", "thinking": "t", "signature": "s"},
                                   {"type": "tool_use", "id": "x", "name": "n", "input": {}}]},
        provider="claude", model="m")


def test_stream_output_never_carries_the_signature():
    serialized = json.dumps(stream_to_chat(tool_turn_events()))
    assert SIGNATURE not in serialized and "signature" not in serialized


@pytest.mark.parametrize("change", [
    {"model": "claude-opus-4-5"},                 # different model
    {"provider": "anthropic-compatible-other"},   # different provider
    {"effort": None},                              # thinking disabled
    {"history": "toolu_TAMPERED"},                 # unknown id
])
def test_binding_mismatch_restores_nothing(change):
    stream_to_chat(tool_turn_events())
    history = chat_history(change.get("history", "toolu_01ABC"))
    kwargs = {k: v for k, v in change.items() if k != "history"}
    turn = first_assistant(chat_turn(history, **kwargs))
    assert not any(b["type"] in ("thinking", "redacted_thinking") for b in turn["content"])
    assert turn["content"][0]["type"] == "tool_use"


def test_dated_response_model_binds_to_undated_alias():
    stream_to_chat(tool_turn_events())
    turn = first_assistant(chat_turn(chat_history(), model="claude-sonnet-4-5"))
    assert turn["content"][0]["type"] == "thinking" and turn["content"][0]["signature"] == SIGNATURE
    assert store_mod.normalize_claude_thinking_model("anthropic/Claude-Sonnet-4-5-20250929") == "claude-sonnet-4-5"


def test_turn_without_tool_calls_restores_nothing():
    stream_to_chat(tool_turn_events())
    turn = first_assistant(chat_turn([{"role": "user", "content": "hi"},
                                      {"role": "assistant", "content": "hello", "reasoning_content": THINKING_TEXT},
                                      {"role": "user", "content": "again"}]))
    assert [b["type"] for b in turn["content"]] == ["text"]


def test_unsigned_or_oversized_thinking_is_never_stored():
    stream_to_chat(tool_turn_events(with_signature=False))
    assert store_mod.default_store.size() == 0
    stream_to_chat(tool_turn_events(thinking_text="x" * (store_mod.MAX_CLAUDE_THINKING_ENTRY_CHARS + 1)))
    assert store_mod.default_store.size() == 0


def test_client_supplied_signed_thinking_wins():
    stream_to_chat(tool_turn_events())
    messages = chat_history()
    messages[1] = {"role": "assistant", "content": [{"type": "thinking", "thinking": "client copy", "signature": "CLIENT_SIG"}],
                   "tool_calls": messages[1]["tool_calls"]}
    thinking = [b for b in first_assistant(chat_turn(messages))["content"] if b["type"] == "thinking"]
    assert len(thinking) == 1 and thinking[0]["signature"] == "CLIENT_SIG"


def test_expired_entries_are_not_restored():
    now = [1000.0]
    store = ClaudeThinkingStore(clock=lambda: now[0])
    run_stream(tool_turn_events(), model="x", provider="claude", connection_id=CONN, thinking_store=store)
    assert store.restore_blocks(["toolu_01ABC"], provider="claude", model=MODEL, connection_id=CONN)
    now[0] += store.ttl_s + 1
    assert store.restore_blocks(["toolu_01ABC"], provider="claude", model=MODEL, connection_id=CONN) is None
    assert store.size() == 0


def test_store_is_size_bounded():
    store = ClaudeThinkingStore(max_entries=2)
    for i in range(3):
        assert store.store_blocks([{"type": "thinking", "thinking": "t", "signature": f"s{i}"},
                                   {"type": "tool_use", "id": f"toolu_{i}"}], provider="p", model="m", connection_id="c")
    assert store.size() == 2
    assert store.restore_blocks(["toolu_0"], provider="p", model="m", connection_id="c") is None
    assert store.restore_blocks(["toolu_2"], provider="p", model="m", connection_id="c")


def test_trailing_thinking_without_tool_use_is_not_stored():
    assert not store_mod.store_claude_thinking_blocks(
        [{"type": "tool_use", "id": "a"}, {"type": "thinking", "thinking": "t", "signature": "s"}],
        provider="p", model="m", connection_id="c")


def test_downgrade_drops_and_forgets_restored_blocks():
    stream_to_chat(tool_turn_events())
    turn = first_assistant(chat_turn(chat_history()))
    assert turn["content"][0]["type"] == "thinking"
    kept = store_mod.downgrade_restored_claude_thinking(turn["content"])
    assert [b["type"] for b in kept] == ["tool_use"]
    assert store_mod.restore_claude_thinking_blocks(["toolu_01ABC"], provider="claude", model=MODEL, connection_id=CONN) is None
    assert store_mod.downgrade_restored_claude_thinking([{"type": "text", "text": "x"}]) is None


def test_non_stream_response_stores_and_never_shows_the_signature():
    body = {"id": "msg_ns", "type": "message", "role": "assistant", "model": MODEL, "stop_reason": "tool_use",
            "content": [{"type": "thinking", "thinking": THINKING_TEXT, "signature": SIGNATURE},
                        {"type": "tool_use", "id": "toolu_03NS", "name": "read_file", "input": {"path": "a.ts"}}],
            "usage": {"input_tokens": 10, "output_tokens": 20}}
    response = claude_to_openai_response(body, MODEL, provider="claude", connection_id=CONN)
    assert SIGNATURE not in json.dumps(response)
    assert response["choices"][0]["message"]["reasoning_content"] == THINKING_TEXT
    turn = first_assistant(chat_turn(chat_history("toolu_03NS")))
    assert strip_cache_control(turn["content"][0]) == {"type": "thinking", "thinking": THINKING_TEXT, "signature": SIGNATURE}


def test_retention_can_be_disabled():
    run_stream(tool_turn_events(), model="x", provider="claude", connection_id=CONN, retain_thinking=False)
    claude_to_openai_response({"model": MODEL, "content": [{"type": "thinking", "thinking": "t", "signature": "s"},
                                                           {"type": "tool_use", "id": "z", "name": "n", "input": {}}]},
                              MODEL, provider="claude", connection_id=CONN, retain_thinking=False)
    assert store_mod.default_store.size() == 0
    stream_to_chat(tool_turn_events())
    turn = first_assistant(tr(MODEL, {"messages": chat_history(), "reasoning_effort": "high"}, provider="claude",
                              connection_id=CONN, restore_thinking=False))
    assert turn["content"][0]["type"] == "tool_use"


def test_forget_for_client_response():
    stream_to_chat(tool_turn_events(tool_use_id="toolu_chat"))
    stream_to_chat(tool_turn_events(tool_use_id="toolu_resp"))
    assert store_mod.default_store.size() == 2
    store_mod.forget_claude_thinking_for_client_response({"choices": [{"message": {"tool_calls": [{"id": "toolu_chat"}]}}]})
    assert store_mod.default_store.size() == 1
    store_mod.forget_claude_thinking_for_client_response({"output": [{"type": "function_call", "call_id": "toolu_resp"}]})
    assert store_mod.default_store.size() == 0


# exact replay (#18607)
T1 = {"type": "thinking", "thinking": "SYNTHETIC_1", "signature": "SYNTHETIC_SIG_1"}
T2 = {"type": "redacted_thinking", "data": "SYNTHETIC_OPAQUE_2"}
RMODEL = "claude-sonnet-4-5"
RCONN = "conn-18607"


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def capture_interleaved_turn():
    run_stream([
        {"type": "message_start", "message": {"id": "msg_1", "model": RMODEL}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": T1["thinking"]}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": T1["signature"]}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Reading A"}},
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_A", "name": "read", "input": {}}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{}"}},
        {"type": "content_block_stop", "index": 2},
        {"type": "content_block_start", "index": 3, "content_block": {"type": "redacted_thinking", "data": T2["data"]}},
        {"type": "content_block_stop", "index": 3},
        {"type": "content_block_start", "index": 4, "content_block": {"type": "tool_use", "id": "toolu_B", "name": "read", "input": {}}},
        {"type": "content_block_delta", "index": 4, "delta": {"type": "input_json_delta", "partial_json": "{}"}},
        {"type": "content_block_stop", "index": 4},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    ], model="x", provider="claude", connection_id=RCONN)


def replay(assistant_messages, results=("toolu_A", "toolu_B"), model=RMODEL):
    out = tr(model, {"reasoning_effort": "high", "messages": [
        {"role": "user", "content": "Synthetic task"}, *assistant_messages,
        *({"role": "tool", "tool_call_id": r, "content": r[-1]} for r in results)],
        "tools": [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]},
        provider="claude", connection_id=RCONN)
    return [[{"type": "tool_use", "id": b["id"]} if b["type"] == "tool_use" else strip_cache_control(b) for b in m["content"]]
            for m in out["messages"] if m["role"] == "assistant"]


def test_restored_blocks_keep_their_original_index():
    capture_interleaved_turn()
    [turn] = replay([{"role": "assistant", "content": "Reading A", "tool_calls": [call("toolu_A", "read"), call("toolu_B", "read")]}])
    assert [digest(b) for b in turn] == [digest(b) for b in [T1, {"type": "text", "text": "Reading A"},
                                                             {"type": "tool_use", "id": "toolu_A"}, T2,
                                                             {"type": "tool_use", "id": "toolu_B"}]]


def test_split_client_turn_replays_each_block_once():
    capture_interleaved_turn()
    [turn] = replay([{"role": "assistant", "content": "Reading A"},
                     {"role": "assistant", "content": None, "tool_calls": [call("toolu_A", "read"), call("toolu_B", "read")]}])
    assert turn == [{"type": "text", "text": "Reading A"}, T1, {"type": "tool_use", "id": "toolu_A"}, T2,
                    {"type": "tool_use", "id": "toolu_B"}]


def test_history_with_only_the_second_tool_gets_only_its_block():
    capture_interleaved_turn()
    [turn] = replay([{"role": "assistant", "content": None, "tool_calls": [call("toolu_B", "read")]}], results=("toolu_B",))
    assert turn == [T2, {"type": "tool_use", "id": "toolu_B"}]


def test_layout_store_fails_closed_for_another_model():
    capture_interleaved_turn()
    turns = replay([{"role": "assistant", "content": "Reading A", "tool_calls": [call("toolu_A", "read"), call("toolu_B", "read")]}],
                   model="claude-opus-4-1")
    assert not any(b["type"] in ("thinking", "redacted_thinking") for t in turns for b in t)


def test_blocks_stored_per_response_are_restored_per_turn():
    first = {"type": "thinking", "thinking": "SYNTHETIC_A", "signature": "SYNTHETIC_SIG_A"}
    second = {"type": "redacted_thinking", "data": "SYNTHETIC_OPAQUE_B"}
    for block, tid in ((first, "toolu_SYNTHETIC_A"), (second, "toolu_SYNTHETIC_B")):
        assert store_mod.store_claude_thinking_from_response(
            {"model": RMODEL, "content": [block, {"type": "tool_use", "id": tid, "name": "read", "input": {}}]},
            provider="claude", model=RMODEL, connection_id=RCONN)
    turns = replay([
        {"role": "assistant", "content": None, "tool_calls": [call("toolu_SYNTHETIC_A", "read")]},
        {"role": "tool", "tool_call_id": "toolu_SYNTHETIC_A", "content": "A"},
        {"role": "assistant", "content": None, "tool_calls": [call("toolu_SYNTHETIC_B", "read")]},
    ], results=("toolu_SYNTHETIC_B",))
    assert turns == [[first, {"type": "tool_use", "id": "toolu_SYNTHETIC_A"}], [second, {"type": "tool_use", "id": "toolu_SYNTHETIC_B"}]]


def test_restore_returns_fresh_copies():
    store = ClaudeThinkingStore()
    store.store_blocks([dict(T1), {"type": "tool_use", "id": "toolu_x"}], provider="p", model="m", connection_id="c")
    a = store.restore_blocks(["toolu_x"], provider="p", model="m", connection_id="c")
    a[0]["blocks"][0]["thinking"] = "mutated"
    b = store.restore_blocks(["toolu_x"], provider="p", model="m", connection_id="c")
    assert b == [{"tool_use_id": "toolu_x", "blocks": [T1]}]


# duplicated tool ids (claude-thinking-restore-duplicate-tool-ids.test.ts)
DMODEL = "claude-opus-5-5"
DCONN = "conn-dup-ids"


def _warm(tid, thinking, signature):
    return store_mod.store_claude_thinking_from_response(
        {"content": [{"type": "thinking", "thinking": thinking, "signature": signature},
                     {"type": "tool_use", "id": tid, "name": "get_time", "input": {}}]},
        provider="claude", model=DMODEL, connection_id=DCONN)


def _dup_translate(ids):
    return tr(DMODEL, {"max_tokens": 4096, "thinking": {"type": "enabled", "budget_tokens": 2048}, "messages": [
        {"role": "user", "content": "do something"},
        *({"role": "assistant", "content": "", "tool_calls": [call(i, "get_time")]} for i in ids),
        *({"role": "tool", "tool_call_id": i, "content": "12:00"} for i in ids),
        {"role": "user", "content": "continue"}]}, stream=True, provider="claude", connection_id=DCONN)


def _thinking_count(msg):
    return sum(1 for b in msg["content"] if b.get("type") in ("thinking", "redacted_thinking"))


def test_duplicated_tool_call_id_skips_the_restore():
    assert _warm("toolu_dup_1", "old", "IMZA_A")
    out = _dup_translate(["toolu_dup_1", "toolu_dup_1"])
    assert all(_thinking_count(m) == 0 for m in out["messages"] if m["role"] == "assistant")


def test_unique_tool_call_id_is_restored_and_only_duplicates_are_skipped():
    assert _warm("toolu_tekil_1", "right", "IMZA_B")
    out = _dup_translate(["toolu_tekil_1"])
    assert [_thinking_count(m) for m in out["messages"] if m["role"] == "assistant"] == [1]
    store_mod.clear_claude_thinking_store()
    assert _warm("toolu_mix_dup", "x", "IMZA_C") and _warm("toolu_mix_tek", "y", "IMZA_D")
    out = _dup_translate(["toolu_mix_dup", "toolu_mix_dup", "toolu_mix_tek"])
    with_thinking = [m for m in out["messages"] if m["role"] == "assistant" and _thinking_count(m)]
    assert len(with_thinking) == 1
    assert next(b for b in with_thinking[0]["content"] if b["type"] == "tool_use")["id"] == "toolu_mix_tek"


def test_adaptive_turn_never_replays_even_on_same_connection():
    assert store_mod.store_claude_thinking_from_response(
        {"model": DMODEL, "content": [{"type": "redacted_thinking", "data": "OPAQUE_ORG_A"},
                                      {"type": "tool_use", "id": "toolu_01ADAPTIVE", "name": "read_file", "input": {}}]},
        provider="claude", model=DMODEL, connection_id="conn-org-a")
    out = tr(DMODEL, {"messages": [{"role": "user", "content": "Read"},
                                   {"role": "assistant", "content": None, "tool_calls": [call("toolu_01ADAPTIVE", "read_file")]},
                                   {"role": "tool", "tool_call_id": "toolu_01ADAPTIVE", "content": "x"}],
                      "reasoning_effort": "high"}, stream=True, provider="claude", connection_id="conn-org-a")
    assert all(_thinking_count(m) == 0 for m in out["messages"] if m["role"] == "assistant")


# ── cache-write-snapshots.test.ts ("Claude translator" adapter) ────────────
CW_START = {"input_tokens": 10, "output_tokens": 0, "cache_creation_input_tokens": 100,
            "cache_creation": {**TIERS, "provider_field": "retained"}}
CW_ROWS = [
    ("empty final object", [{"cache_creation": {}}], {}),
    ("missing tiers", [{}], {}),
    ("null tiers", [{"cache_creation": None}], {}),
    ("partial later snapshot", [{"cache_creation": {"ephemeral_5m_input_tokens": 30}}], {}),
    ("successive partial snapshots", [{"cache_creation": {"ephemeral_5m_input_tokens": 40}},
                                      {"cache_creation": {"ephemeral_1h_input_tokens": 60}}],
     {"five": 40, "hour": 60, "status": "inconsistent"}),
    ("repeated cumulative snapshot", [CW_START, CW_START], {}),
    ("valid zero snapshot", [{"cache_creation_input_tokens": 0, "cache_creation": {
        "ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0}}], {"five": 0, "hour": 0, "total": 0}),
    ("invalid later bucket", [{"cache_creation": {"ephemeral_5m_input_tokens": -1}}, {"cache_creation": {}}], {"status": "invalid"}),
    ("malformed tier object", [{"cache_creation": "malformed"}, {}], {"status": "invalid"}),
    ("inconsistent later total", [{"cache_creation_input_tokens": 10, "cache_creation": TIERS}, {}], {"total": 10, "status": "inconsistent"}),
    ("status-only inconsistent evidence", [{"cache_creation_tier_status": "inconsistent"}, {}], {"status": "inconsistent"}),
]


@pytest.mark.parametrize("name,fragments,row", CW_ROWS, ids=[r[0] for r in CW_ROWS])
def test_stream_cache_write_tiers_merge(name, fragments, row):
    stream = ClaudeToOpenAIStream("m")
    stream.feed({"type": "message_start", "message": {"id": "msg_synthetic", "model": "synthetic", "type": "message", "usage": CW_START}})
    for fragment in fragments:
        stream.feed({"type": "message_delta", "usage": {"output_tokens": 2, **fragment}})
    total = row.get("total", 100)
    assert read_cache_write_usage(stream.usage) == {
        "total": total, "fiveMinute": row.get("five", 30), "oneHour": row.get("hour", 70),
        "unknown": total if "status" in row else 0, "status": row.get("status", "reported"),
    }
    assert stream.usage["cache_creation"]["provider_field"] == "retained"


# ── stream end-to-end with events split across calls and finish() ──────────
def test_stream_without_message_stop_is_closed_by_finish():
    stream = ClaudeToOpenAIStream("m", include_usage=True)
    chunks = []
    for event in [START,
                  {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                  {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hel"}},
                  {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "lo"}}]:
        chunks += stream.feed(event)
    assert "".join(d.get("content", "") for d in deltas(chunks)) == "Hello"
    final = stream.finish()
    assert len(final) == 1 and final[0]["choices"][0]["finish_reason"] == "stop"
    assert stream.finish() == []


def test_full_tool_stream_reassembles_arguments_and_ids():
    chunks = stream_to_chat(tool_turn_events())
    calls = [tc for d in deltas(chunks) for tc in d.get("tool_calls", [])]
    assert calls[0]["id"] == "toolu_01ABC" and calls[0]["function"]["name"] == "read_file"
    assert "".join(tc["function"].get("arguments", "") for tc in calls) == '{"path":"a.ts"}'
    assert "".join(d.get("reasoning_content", "") for d in deltas(chunks)) == THINKING_TEXT
    finishes = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"][0]["finish_reason"]]
    assert finishes == ["tool_calls"], "message_stop after message_delta adds no second finish"
    assert all(c["id"] == "chatcmpl-msg_1" and c["model"] == MODEL for c in chunks)


def test_retained_budget_drops_fragments_past_the_cap():
    stream = ClaudeToOpenAIStream("m", max_retained_chars=10)
    stream.feed(START)
    stream.feed({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t", "name": "f"}})
    assert stream.feed({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"a":1}'}})
    assert stream.feed({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"long":true}'}}) == []
    assert stream.retained_budget_exceeded
