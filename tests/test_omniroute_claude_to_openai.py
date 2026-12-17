"""Tests for the OmniRoute port: Anthropic (Claude) client -> OpenAI-compatible backend.

Ported from OmniRoute (https://github.com/cheaper-inference/OmniRoute, MIT, Copyright (c) 2026
Cheaper Inference — Diego Souza) at e78369b: tests/unit/*.test.ts and tests/fixtures/translation.
Each test names the TS file and case it ports.
"""
from __future__ import annotations

import base64
import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest

from backend.gateway.omniroute.claude_to_openai import (
    adjust_max_tokens,
    claude_to_openai_request,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MIN_TOKENS,
    hoist_system_directive_effort,
    ToolHistoryError,
)
from backend.gateway.omniroute.openai_to_claude_response import (
    _coerce_to_array,
    append_tool_call_argument_delta,
    apply_tool_call_shim_to_buffer,
    contains_or_may_end_with_think_open_tag,
    DirectivePreambleStripper,
    extract_think_tags,
    extract_xml_invoke_blocks,
    find_declared_tool_name,
    flush_think_buffer,
    has_dots_tool_calls,
    has_tool_call_shim,
    MalformedToolCallArgumentsError,
    NON_ANTHROPIC_THINKING_PLACEHOLDER,
    openai_finish_reason_to_claude_stop_reason,
    openai_to_claude_response,
    OpenAIToClaudeStream,
    parse_dots_tool_calls,
    parse_dsml_tool_calls,
    process_streaming_think_delta,
    read_cache_write_usage,
    repair_tool_arguments,
    restore_declared_tool_name,
    split_markdown_boundary,
    strip_dots_tool_call_blocks,
    strip_internal_reasoning_placeholder,
    ThinkState,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "omniroute" / "claude_to_openai"


# ══════════════════════════════════════════════════════════════════════════
# Request: Anthropic request -> OpenAI request (claude-to-openai.ts)
# ══════════════════════════════════════════════════════════════════════════
def c2o(model, body, stream=False, options=None):
    """TS claudeToOpenAIRequest(model, body, stream, credentials) argument order."""
    return claude_to_openai_request(body, model, stream=stream, options=options)


def roles(result):
    return [m["role"] for m in result["messages"]]


# ═══ fixtures/translation/claude-to-openai.json + snapshots/translation/claude-to-openai/*.json ═══
def _fixture_cases():
    cases = json.loads((FIXTURES_DIR / "claude-to-openai.json").read_text())
    return [pytest.param(case, id=case["name"]) for case in cases]


@pytest.mark.parametrize("case", _fixture_cases())
def test_fixture_snapshot(case):
    """fixtures/translation/claude-to-openai.json: each case (stream=true) matches its snapshot."""
    snap_name = case["name"].split("/", 1)[1]
    expected = json.loads(
        (FIXTURES_DIR / "snapshots" / f"{snap_name}.json").read_text()
    )
    body = copy.deepcopy(case["input"])
    assert c2o(body["model"], body, True) == expected


# ═══ unit/translator-claude-to-openai.test.ts ═══
def test_maps_system_blocks_parameters_tools_and_tool_choice():
    """translator-claude-to-openai: maps system blocks, parameters, tool declarations and tool choice."""
    result = c2o(
        "gpt-4o",
        {
            "system": [{"text": "Rule A"}, {"text": "Rule B"}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
            "tools": [
                {"name": "weather", "description": None, "input_schema": {"type": "object"}},
                {"name": "   ", "description": "skip", "input_schema": {"type": "object"}},
            ],
            "tool_choice": {"type": "tool", "name": "weather"},
            "max_tokens": 40000,
            "temperature": 0.4,
            "top_p": 0.7,
            "stop_sequences": ["DONE"],
        },
        True,
    )
    assert result["model"] == "gpt-4o"
    assert result["stream"] is True
    assert result["max_tokens"] == 40000
    assert result["temperature"] == 0.4
    assert result["top_p"] == 0.7
    assert result["stop"] == ["DONE"]
    assert result["messages"][0] == {"role": "system", "content": "Rule A\nRule B"}
    assert result["messages"][1] == {"role": "user", "content": "Hello"}
    assert len(result["tools"]) == 1
    assert result["tools"][0] == {
        "type": "function",
        "function": {"name": "weather", "description": "", "parameters": {"type": "object", "properties": {}}},
    }
    assert result["tool_choice"] == {"type": "function", "function": {"name": "weather"}}


def test_server_web_search_degrades_to_function_for_chat():
    """translator-claude-to-openai: "translateRequest maps Claude server WebSearch natively only
    for Responses targets" — chat half only. The Responses half (native web_search) is not
    ported; ``additionalProperties: true`` in the TS expectation is added by a later pipeline
    step (openaiHelper), not by claude-to-openai.ts, so it is not asserted here."""
    body = {
        "messages": [{"role": "user", "content": "Search docs"}],
        "tools": [{"type": "web_search_20250305", "name": "web_search"}],
        "tool_choice": {"type": "tool", "name": "web_search"},
    }
    chat = c2o("gpt-4o", copy.deepcopy(body), True)
    assert chat["tools"] == [
        {
            "type": "function",
            "function": {"name": "web_search", "description": "", "parameters": {"type": "object", "properties": {}}},
        }
    ]
    assert chat["tool_choice"] == {"type": "function", "function": {"name": "web_search"}}


def test_skips_invalid_tool_payloads():
    """translator-claude-to-openai: skips invalid tool payloads without crashing."""
    result = c2o(
        "gpt-4o",
        {
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [None, "bad", 42, [], {"name": "", "input_schema": {"type": "object"}}, {"name": "ok"}],
        },
        False,
    )
    assert result["tools"] == [
        {"type": "function", "function": {"name": "ok", "description": "", "parameters": {"type": "object", "properties": {}}}}
    ]


def test_ordinary_web_search_function_stays_function():
    """translator-claude-to-openai: leaves ordinary web_search function tools as functions."""
    result = c2o(
        "gpt-4o",
        {
            "messages": [{"role": "user", "content": "Search docs"}],
            "tools": [
                {
                    "type": "custom",
                    "name": "web_search",
                    "description": "User-defined search function",
                    "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}},
                }
            ],
            "tool_choice": {"type": "tool", "name": "web_search"},
        },
        False,
    )
    assert result["tools"][0] == {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "User-defined search function",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    }
    assert result["tool_choice"] == {"type": "function", "function": {"name": "web_search"}}


def test_assistant_text_and_base64_and_url_images():
    """translator-claude-to-openai: converts assistant text and both base64 and URL images."""
    result = c2o(
        "gpt-4o",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Look at this"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "abc"}},
                        {"type": "image", "source": {"type": "url", "url": "https://example.com/cat.png"}},
                    ],
                }
            ]
        },
        False,
    )
    assert len(result["messages"]) == 1
    assert result["messages"][0]["role"] == "assistant"
    assert result["messages"][0]["content"] == [
        {"type": "text", "text": "Look at this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
        {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
    ]


def test_thinking_and_tool_use_become_tool_calls_with_placeholder():
    """translator-claude-to-openai: thinking + tool_use -> assistant tool_calls, auto-filled tool responses."""
    result = c2o(
        "gpt-4o",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "I should inspect the file"},
                        {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"path": "/tmp/demo"}},
                    ],
                }
            ]
        },
        False,
    )
    first = result["messages"][0]
    assert first["role"] == "assistant"
    assert "content" not in first
    assert first["reasoning_content"] == "I should inspect the file"
    assert first["tool_calls"] == [
        {"id": "tu_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"/tmp/demo"}'}}
    ]
    assert result["messages"][1] == {"role": "tool", "tool_call_id": "tu_1", "content": "[No response received]"}


def test_pre_stringified_tool_use_input_passes_verbatim():
    """translator-claude-to-openai: passes pre-stringified tool_use input through verbatim (#2279)."""
    result = c2o(
        "gpt-4o",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "tu_2", "name": "read_file", "input": '{"path":"/tmp/demo"}'}],
                }
            ]
        },
        False,
    )
    assert result["messages"][0]["tool_calls"] == [
        {"id": "tu_2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"/tmp/demo"}'}}
    ]


def test_tool_result_becomes_tool_message_and_keeps_trailing_text():
    """translator-claude-to-openai: converts tool_result blocks into tool messages and preserves trailing user text."""
    result = c2o(
        "gpt-4o",
        {
            "messages": [
                {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "weather", "input": {}}]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu_1",
                            "content": [
                                {"type": "text", "text": "20C"},
                                {"type": "image", "source": {"type": "url", "url": "https://example.com/chart.png"}},
                            ],
                        },
                        {"type": "text", "text": "Thanks"},
                    ],
                },
            ]
        },
        False,
    )
    assert result["messages"][0] == {
        "role": "assistant",
        "tool_calls": [{"id": "tu_1", "type": "function", "function": {"name": "weather", "arguments": "{}"}}],
    }
    assert result["messages"][1] == {"role": "tool", "tool_call_id": "tu_1", "content": "20C"}
    assert result["messages"][2] == {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/chart.png"}},
            {"type": "text", "text": "Thanks"},
        ],
    }


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        pytest.param({"output_config": {"effort": "high"}}, "high", id="maps output_config.effort"),
        pytest.param({"output_config": {"effort": "MEDIUM"}}, "medium", id="normalizes output_config.effort casing"),
        pytest.param(
            {"output_config": {"effort": "low"}, "thinking": {"type": "enabled", "budget_tokens": 131072}},
            "low",
            id="prefers output_config.effort over thinking.budget_tokens",
        ),
        pytest.param(
            {"output_config": {"effort": "high"}, "thinking": {"type": "disabled"}, "reasoning_effort": "NONE"},
            "high",
            id="prefers output_config.effort over explicit reasoning opt-out",
        ),
        pytest.param(
            {"thinking": {"type": "enabled", "budget_tokens": 1024}, "reasoning_effort": "NONE"},
            "low",
            id="prefers an enabled thinking budget over reasoning_effort=none",
        ),
        pytest.param({"output_config": {"effort": "max"}}, "max", id="passes output_config.effort=max verbatim"),
        pytest.param({"reasoning_effort": "none"}, "none", id="reasoning_effort=none"),
        pytest.param({"reasoning_effort": "NONE"}, "none", id="reasoning_effort=NONE casing"),
        pytest.param(
            {"thinking": {"type": "enabled", "budget_tokens": 0}}, None, id="zero budget leaves reasoning_effort unset"
        ),
        pytest.param({}, None, id="no thinking/output_config leaves reasoning_effort unset"),
        # "translateRequest maps disabled Claude thinking to reasoning_effort=none": the
        # translator alone produces it.
        pytest.param({"thinking": {"type": "disabled"}}, "none", id="disabled thinking -> none"),
    ],
)
def test_reasoning_effort_mapping(extra, expected):
    """translator-claude-to-openai: the output_config.effort / thinking / reasoning_effort cases."""
    result = c2o("gpt-5", {"messages": [{"role": "user", "content": "hi"}], **extra}, False)
    assert result.get("reasoning_effort") == expected


@pytest.mark.parametrize(
    ("budget", "expected"),
    [(512, "low"), (1024, "low"), (8192, "medium"), (10240, "medium"), (65536, "high"), (131072, "xhigh")],
)
def test_thinking_budget_buckets(budget, expected):
    """translator-claude-to-openai: maps thinking.budget_tokens to reasoning_effort buckets."""
    result = c2o(
        "gpt-5",
        {"messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "enabled", "budget_tokens": budget}},
        False,
    )
    assert result["reasoning_effort"] == expected


def test_redacted_thinking_empty_arrays_and_unknown_blocks():
    """translator-claude-to-openai: handles redacted thinking, empty arrays and unknown blocks defensively."""
    result = c2o(
        "gpt-4o",
        {
            "messages": [
                {"role": "assistant", "content": [{"type": "redacted_thinking", "signature": "sig"}]},
                {"role": "assistant", "content": []},
                {"role": "assistant", "content": [{"type": "unknown", "value": 1}]},
            ]
        },
        False,
    )
    assert result["messages"][0] == {"role": "assistant", "content": "", "reasoning_content": ""}
    assert result["messages"][1] == {"role": "assistant", "content": ""}
    assert result["messages"][2] == {
        "role": "assistant",
        "content": "[unknown block omitted: not supported on this route]",
    }
    assert len(result["messages"]) == 3


def test_tool_choice_none_is_not_widened():
    """translator-claude-to-openai: keeps tool_choice none instead of widening it to auto."""

    def body(choice):
        return {
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Just answer in text"}]}],
            "tools": [{"name": "weather", "description": "Weather", "input_schema": {"type": "object"}}],
            "tool_choice": choice,
        }

    assert c2o("gpt-4o", body({"type": "none"}), False)["tool_choice"] == "none"
    assert c2o("gpt-4o", body({"type": "auto"}), False)["tool_choice"] == "auto"


# ═══ unit/claude-to-openai-bare-content-and-orphan-only.test.ts (via translateRequest) ═══
def _bare_to_openai(messages):
    return c2o("gpt-4.1", copy.deepcopy({"model": "gpt-4.1", "max_tokens": 50, "messages": messages}), False)


def test_bare_text_block_object_keeps_text():
    """bare-content-and-orphan-only: a message whose content is one bare text block object keeps its text."""
    out = _bare_to_openai([{"role": "user", "content": {"type": "text", "text": "inspect-me"}}])
    assert "inspect-me" in json.dumps(out["messages"])


def test_bare_block_array_and_string_translate_the_same():
    """bare-content-and-orphan-only: a bare block object, a block array and a string translate to the same user text."""
    bare = _bare_to_openai([{"role": "user", "content": {"type": "text", "text": "same"}}])
    array = _bare_to_openai([{"role": "user", "content": [{"type": "text", "text": "same"}]}])
    string = _bare_to_openai([{"role": "user", "content": "same"}])
    assert bare["messages"] == array["messages"]
    assert bare["messages"] == string["messages"]


def test_orphan_only_tool_result_rejected_with_400():
    """bare-content-and-orphan-only: a request whose only message is an orphan tool_result is rejected with 400."""
    with pytest.raises(ToolHistoryError) as excinfo:
        _bare_to_openai(
            [
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "toolu_gone", "content": "boom", "is_error": True}],
                }
            ]
        )
    assert excinfo.value.status_code == 400
    assert excinfo.value.error_type == "invalid_request_error"


def test_orphan_tool_result_next_to_text_dropped_text_kept():
    """bare-content-and-orphan-only: an orphan tool_result next to user text is dropped and the text is kept."""
    out = _bare_to_openai(
        [
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_gone", "content": "stale"},
                    {"type": "text", "text": "please continue"},
                ],
            }
        ]
    )
    assert "please continue" in json.dumps(out["messages"])
    assert [m for m in out["messages"] if m["role"] == "tool"] == []


# ═══ unit/claude-to-openai-document-block.test.ts ═══
PDF_B64 = base64.b64encode(b"%PDF-1.4 fake document body").decode()
PDF_DATA_URI = f"data:application/pdf;base64,{PDF_B64}"


def _pdf_document(**extra):
    return {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": PDF_B64}, **extra}


def _doc_translate(messages, options=None):
    return c2o("gpt-4o", {"messages": messages}, False, options)


def _user_parts(result):
    users = [m for m in result["messages"] if m["role"] == "user"]
    assert users, "expected a user message"
    content = users[-1]["content"]
    assert isinstance(content, list), "expected array content on the user message"
    return content


def test_document_base64_pdf_becomes_file_part():
    """document-block: base64 PDF document becomes an OpenAI file part with a data URI."""
    parts = _user_parts(
        _doc_translate([{"role": "user", "content": [{"type": "text", "text": "Summarise this PDF."}, _pdf_document()]}])
    )
    assert len(parts) == 2
    assert parts[0] == {"type": "text", "text": "Summarise this PDF."}
    assert parts[1]["type"] == "file"
    assert parts[1]["file"] == {"file_data": PDF_DATA_URI}


def test_document_title_is_file_name():
    """document-block: document title is carried as the file name."""
    parts = _user_parts(
        _doc_translate([{"role": "user", "content": [{"type": "text", "text": "Read it"}, _pdf_document(title="spec.pdf")]}])
    )
    assert parts[1]["file"] == {"file_data": PDF_DATA_URI, "filename": "spec.pdf"}


def test_document_without_media_type_defaults_to_pdf():
    """document-block: base64 document without media_type defaults to application/pdf."""
    parts = _user_parts(
        _doc_translate(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Read it"},
                        {"type": "document", "source": {"type": "base64", "data": PDF_B64}},
                    ],
                }
            ]
        )
    )
    assert parts[1]["file"] == {"file_data": PDF_DATA_URI}


def test_document_plain_text_becomes_text_part():
    """document-block: plain-text document becomes a text part carrying the document text."""
    result = _doc_translate(
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "title": "notes.txt",
                        "source": {"type": "text", "media_type": "text/plain", "data": "The launch is on Tuesday."},
                    }
                ],
            }
        ]
    )
    user = next(m for m in result["messages"] if m["role"] == "user")
    content = user["content"]
    text = content if isinstance(content, str) else "\n".join(p.get("text", "") for p in content)
    assert "notes.txt" in text
    assert "The launch is on Tuesday." in text


def test_document_url_kept_as_text_reference():
    """document-block: URL document is kept as a text reference instead of being dropped."""
    url = "https://example.com/report.pdf"
    parts = _user_parts(
        _doc_translate(
            [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Read it"}, {"type": "document", "source": {"type": "url", "url": url}}],
                }
            ]
        )
    )
    assert len(parts) == 2
    assert parts[1]["type"] == "text"
    assert url in parts[1]["text"]


def test_document_cache_control_only_when_preserving():
    """document-block: cache_control on a document survives only when preservation is requested."""
    cache_control = {"type": "ephemeral"}
    messages = [{"role": "user", "content": [{"type": "text", "text": "Read it"}, _pdf_document(cache_control=cache_control)]}]
    kept = _user_parts(_doc_translate(copy.deepcopy(messages), {"preserve_cache_control": True}))
    assert kept[1]["cache_control"] == cache_control
    dropped = _user_parts(_doc_translate(copy.deepcopy(messages)))
    assert "cache_control" not in dropped[1]


def test_document_in_tool_result_lifted_to_user_file_part():
    """document-block: document returned inside a tool_result is lifted into a following user file part."""
    result = _doc_translate(
        [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "tool-doc", "name": "fetch_pdf", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tool-doc", "content": [_pdf_document()]}]},
        ]
    )
    tool_msg = next(m for m in result["messages"] if m["role"] == "tool")
    assert tool_msg["tool_call_id"] == "tool-doc"
    assert isinstance(tool_msg["content"], str)
    assert PDF_B64 not in tool_msg["content"], "base64 must not be stringified into the tool message"
    file = next(p for p in _user_parts(result) if p["type"] == "file")
    assert file["file"] == {"file_data": PDF_DATA_URI}


def test_document_file_part_with_filename_before_openai_filter():
    """document-block: "the OpenAI-format filter keeps the emitted file part intact" — only the
    translator's own output is checked; filterToOpenAIFormat (openaiHelper) is not ported."""
    translated = _doc_translate(
        [{"role": "user", "content": [{"type": "text", "text": "Read it"}, _pdf_document(title="a.pdf")]}]
    )
    file = next(p for p in _user_parts(translated) if p["type"] == "file")
    assert file["file"] == {"file_data": PDF_DATA_URI, "filename": "a.pdf"}


# ═══ unit/claude-to-openai-glm-user-turn.test.ts ═══
TOOL_LOOP_BODY = {
    "system": "You are helpful.",
    "max_tokens": 64,
    "messages": [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "tool-1", "name": "Read", "input": {"file_path": "/x"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tool-1", "content": "file contents"}]},
    ],
}


def test_glm_pure_tool_loop_gains_synthetic_user_turn():
    """glm-user-turn: pure tool-loop with _ensureUserTurn gains a synthetic trailing user message."""
    result = c2o("ox-alpha-free", copy.deepcopy(TOOL_LOOP_BODY), False, {"ensure_user_turn": True})
    assert "user" in roles(result)
    last = result["messages"][-1]
    assert last["role"] == "user"
    assert isinstance(last["content"], str) and last["content"].strip()


def test_glm_without_flag_no_user_injected():
    """glm-user-turn: without the flag the body stays unchanged (no user injected)."""
    result = c2o("gpt-4o", copy.deepcopy(TOOL_LOOP_BODY), False, None)
    assert "user" not in roles(result)


def test_glm_existing_user_turn_not_duplicated():
    """glm-user-turn: existing user turns are preserved untouched (no duplicate injection)."""
    body = {
        "system": "You are helpful.",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "hi"}]},
        ],
    }
    result = c2o("glm-5.2", body, False, {"ensure_user_turn": True})
    assert len([m for m in result["messages"] if m["role"] == "user"]) == 1


# ═══ unit/claude-to-openai-image-toolresult.test.ts ═══
FAKE_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
MEDIA_TYPE = "image/png"
EXPECTED_DATA_URI = f"data:{MEDIA_TYPE};base64,{FAKE_BASE64}"


def _image_tool_turns(tool_id, name, content, tool_input=None):
    return {
        "messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": tool_id, "name": name, "input": tool_input or {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_id, "content": content}]},
        ]
    }


def _image_block():
    return {"type": "image", "source": {"type": "base64", "media_type": MEDIA_TYPE, "data": FAKE_BASE64}}


def _user_content_list(msg):
    return msg["content"] if isinstance(msg["content"], list) else [msg["content"]]


def test_image_only_tool_result_lifted_to_user_turn():
    """image-toolresult: image-only tool_result produces image_url in following user turn."""
    msgs = c2o("gpt-4o", _image_tool_turns("tool-abc", "screenshot", [_image_block()]), False)["messages"]
    tool_msg = next(m for m in msgs if m["role"] == "tool")
    assert FAKE_BASE64 not in json.dumps(tool_msg["content"])
    user_msg = next(m for m in msgs if m["role"] == "user")
    assert any(
        isinstance(p, dict) and p.get("type") == "image_url" and p["image_url"]["url"] == EXPECTED_DATA_URI
        for p in _user_content_list(user_msg)
    )
    content = tool_msg["content"] if isinstance(tool_msg["content"], str) else json.dumps(tool_msg["content"])
    assert len(content) > 0


def test_mixed_text_image_tool_result():
    """image-toolresult: mixed text+image tool_result: text stays in tool message, image in following user turn."""
    msgs = c2o(
        "gpt-4o",
        _image_tool_turns("tool-xyz", "run_test", [{"type": "text", "text": "Test passed."}, _image_block()]),
        False,
    )["messages"]
    tool_msg = next(m for m in msgs if m["role"] == "tool")
    assert tool_msg["content"] == "Test passed."
    assert FAKE_BASE64 not in json.dumps(tool_msg["content"])
    user_msg = next(m for m in msgs if m["role"] == "user")
    assert any(
        isinstance(p, dict) and p.get("type") == "image_url" and p["image_url"]["url"] == EXPECTED_DATA_URI
        for p in _user_content_list(user_msg)
    )


def test_text_only_tool_result_unchanged():
    """image-toolresult: text-only tool_result is byte-identical to before the fix."""
    msgs = c2o(
        "gpt-4o",
        _image_tool_turns("tool-text", "search", [{"type": "text", "text": "Result: 42"}], {"query": "hello"}),
        False,
    )["messages"]
    tool_msg = next(m for m in msgs if m["role"] == "tool")
    assert tool_msg["content"] == "Result: 42"
    assert not any(m["role"] == "user" for m in msgs)


def test_string_tool_result_unchanged():
    """image-toolresult: string content tool_result is unchanged."""
    msgs = c2o("gpt-4o", _image_tool_turns("tool-str", "echo", "Simple string result"), False)["messages"]
    assert next(m for m in msgs if m["role"] == "tool")["content"] == "Simple string result"


# ═══ unit/claude-to-openai-mid-system-user-normalize.test.ts ═══
def test_mid_system_demoted_to_user():
    """mid-system-user-normalize: mid-conversation system roles are demoted to user with content preserved."""
    body = {
        "max_tokens": 64,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "plan the deploy"}]},
            {"role": "system", "content": "SessionStart hook context"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu-1", "name": "Read", "input": {"file_path": "/x"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu-1", "content": "file contents"}]},
            {"role": "system", "content": "PreToolUse hook context"},
        ],
    }
    result = c2o("hcp-vision-latest", body, False, None)
    assert roles(result) == ["user", "user", "assistant", "tool", "user"]
    assert "system" not in roles(result)
    assert result["messages"][1]["content"] == "SessionStart hook context"
    assert result["messages"][4]["content"] == "PreToolUse hook context"


def test_index0_system_from_top_level_preserved():
    """mid-system-user-normalize: index-0 system (translator-made from the top-level system field) is preserved."""
    body = {"system": "You are helpful.", "max_tokens": 64, "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]}
    result = c2o("hcp-vision-latest", body, False, None)
    assert result["messages"][0] == {"role": "system", "content": "You are helpful."}


def test_no_mid_system_is_noop():
    """mid-system-user-normalize: no-op when there is no mid-conversation system (and empty messages edge)."""
    body = {
        "system": "You are helpful.",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "hi"}]},
            {"role": "user", "content": [{"type": "text", "text": "bye"}]},
        ],
    }
    assert roles(c2o("gpt-4o", body, False, None)) == ["system", "user", "assistant", "user"]
    empty = c2o("gpt-4o", {"system": "sys", "messages": []}, False, None)
    assert roles(empty) == ["system"]


def test_demotion_keeps_tool_mapping_and_assistant_content():
    """mid-system-user-normalize: demotion preserves tool_result -> role:tool mapping and assistant content."""
    body = {
        "system": "You are helpful.",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "list files"}]},
            {"role": "system", "content": "SessionStart hook context"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "listing now"},
                    {"type": "tool_use", "id": "toolu-2", "name": "Bash", "input": {"command": "ls"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu-2", "content": "a.ts\nb.ts"},
                    {"type": "text", "text": "continue"},
                ],
            },
        ],
    }
    result = c2o("hcp-vision-latest", body, False, None)
    assert roles(result) == ["system", "user", "user", "assistant", "tool", "user"]
    tool = next(m for m in result["messages"] if m["role"] == "tool")
    assert tool["tool_call_id"] == "toolu-2"
    assert tool["content"] == "a.ts\nb.ts"
    assistant = next(m for m in result["messages"] if m["role"] == "assistant")
    assert assistant["content"] == "listing now"
    assert assistant["tool_calls"][0]["function"]["name"] == "Bash"


def test_full_reproduction_mid_hooks():
    """mid-system-user-normalize: full reproduction: mid hook systems become user, index-0 system stays."""
    body = {
        "system": "You are Claude Code, Anthropic's official CLI for Claude.",
        "max_tokens": 128,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "plan the deploy"}]},
            {"role": "system", "content": "<session-start-hook>~25KB context</session-start-hook>"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "checking the tree"},
                    {"type": "tool_use", "id": "toolu-9", "name": "Bash", "input": {"command": "ls"}},
                ],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu-9", "content": "src\nopen-sse"}]},
            {"role": "user", "content": [{"type": "text", "text": "continue"}]},
            {"role": "system", "content": "<pre-tool-use-hook>context</pre-tool-use-hook>"},
        ],
    }
    result = c2o("hcp-vision-latest", body, False, None)
    assert roles(result) == ["system", "user", "user", "assistant", "tool", "user", "user"]
    assert result["messages"][2]["content"] == "<session-start-hook>~25KB context</session-start-hook>"
    assert result["messages"][6]["content"] == "<pre-tool-use-hook>context</pre-tool-use-hook>"


# ═══ unit/claude-to-openai-service-tier.test.ts (via translateRequest; provider -> forward_service_tier) ═══
SERVICE_TIER_PROVIDERS = {"openai", "azure-openai", "codex"}


def _tier_to_openai(provider, extra):
    body = {"model": "gpt-5.5", "max_tokens": 1000, "stream": True, "messages": [{"role": "user", "content": "hi"}], **extra}
    return c2o("gpt-5.5", body, True, {"forward_service_tier": provider in SERVICE_TIER_PROVIDERS})


def test_service_tier_kept_for_openai_family():
    """service-tier: keeps an explicit valid tier for OpenAI-family targets."""
    assert _tier_to_openai("codex", {"service_tier": "flex"})["service_tier"] == "flex"
    assert _tier_to_openai("openai", {"service_tier": "priority"})["service_tier"] == "priority"
    assert _tier_to_openai("azure-openai", {"service_tier": "auto"})["service_tier"] == "auto"


def test_service_tier_mapping():
    """service-tier: maps Anthropic standard_only to default and fast to priority."""
    assert _tier_to_openai("openai", {"service_tier": "standard_only"})["service_tier"] == "default"
    assert _tier_to_openai("codex", {"service_tier": "fast"})["service_tier"] == "priority"
    assert _tier_to_openai("codex", {"service_tier": " Priority "})["service_tier"] == "priority"


def test_service_tier_unknown_dropped():
    """service-tier: drops an unknown tier."""
    assert "service_tier" not in _tier_to_openai("codex", {"service_tier": "bogus"})


def test_service_tier_none_injected_when_absent():
    """service-tier: injects no tier when the client sent none (OpenAI half; the Responses half is not ported)."""
    assert "service_tier" not in _tier_to_openai("openai", {})


def test_service_tier_not_forwarded_to_other_targets():
    """service-tier: does not forward service_tier to non-OpenAI-family targets."""
    assert "service_tier" not in _tier_to_openai("deepseek", {"service_tier": "priority"})
    assert "service_tier" not in _tier_to_openai(None, {"service_tier": "priority"})


# ═══ unit/claude-to-openai-system-role-6954.test.ts ═══
def test_6954_mid_system_demoted_not_assistant():
    """system-role-6954: mid-conversation system message is demoted to user (not assistant)."""
    result = c2o(
        "gpt-4o",
        {
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
                {"role": "system", "content": "Reminder: be concise."},
                {"role": "user", "content": "ok"},
            ]
        },
        False,
    )
    assert roles(result) == ["user", "assistant", "user", "user"]


def test_6954_array_system_demoted_content_preserved():
    """system-role-6954: system message with array content is demoted to user, content preserved."""
    result = c2o(
        "gpt-4o",
        {"messages": [{"role": "user", "content": "hello"}, {"role": "system", "content": [{"type": "text", "text": "System reminder text"}]}]},
        False,
    )
    demoted = result["messages"][1]
    assert demoted["role"] == "user"
    content = demoted["content"] if isinstance(demoted["content"], str) else json.dumps(demoted["content"])
    assert content == "System reminder text"


def test_6954_body_system_at_index0():
    """system-role-6954: body.system still produces role:system at index 0."""
    result = c2o("gpt-4o", {"system": "You are helpful.", "messages": [{"role": "user", "content": "hi"}]}, False)
    assert roles(result)[:2] == ["system", "user"]


def test_6954_assistant_still_assistant():
    """system-role-6954: assistant role still maps to assistant (no regression)."""
    result = c2o(
        "gpt-4o",
        {
            "messages": [
                {"role": "user", "content": "use the tool"},
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "calling tool"}, {"type": "tool_use", "id": "t1", "name": "foo", "input": {}}],
                },
            ]
        },
        False,
    )
    assert "assistant" in roles(result)


# ═══ unit/claude-to-openai-tool-error.test.ts ═══
_REQ_MISSING = object()


def _tool_messages(is_error, content):
    block = {"type": "tool_result", "tool_use_id": "toolu_1", "content": content}
    if is_error is not _REQ_MISSING:
        block["is_error"] = is_error
    result = c2o(
        "gpt-4.1",
        {
            "max_tokens": 256,
            "messages": [
                {"role": "user", "content": "run it"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "x"}}]},
                {"role": "user", "content": [block]},
            ],
        },
        False,
    )
    return [m for m in result["messages"] if m["role"] == "tool"]


def test_tool_error_string_content_prefixed():
    """tool-error: is_error:true string content is prefixed with the tool_error marker."""
    [tool] = _tool_messages(True, "command not found: x")
    assert tool["tool_call_id"] == "toolu_1"
    assert tool["content"] == "[tool_error: true]\ncommand not found: x"
    assert "is_error" not in tool


def test_tool_error_block_array_prefixed():
    """tool-error: is_error:true block-array content is prefixed too."""
    [tool] = _tool_messages(True, [{"type": "text", "text": "exit code 1"}])
    assert tool["content"] == "[tool_error: true]\nexit code 1"


def test_tool_error_empty_content_marker():
    """tool-error: is_error:true with empty content still carries the marker."""
    [tool] = _tool_messages(True, "")
    assert tool["content"] == "[tool_error: true]"


def test_tool_success_untouched():
    """tool-error: successful tool results are untouched (regression guard)."""
    assert _tool_messages(False, "ok")[0]["content"] == "ok"
    assert _tool_messages(_REQ_MISSING, "ok")[0]["content"] == "ok"


# ═══ unit/openai-to-claude-explicit-max-tokens-cap.test.ts (claude-to-openai + adjustMaxTokens parts) ═══
_OAI_TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]
_HI = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        pytest.param({"max_tokens": 1}, 1, id="explicit max_tokens=1"),
        pytest.param({"max_completion_tokens": 1}, 1, id="explicit max_completion_tokens=1"),
        pytest.param({"max_tokens": 4096}, 4096, id="small explicit cap 4096"),
        pytest.param({}, DEFAULT_MAX_TOKENS, id="no cap -> DEFAULT_MAX_TOKENS"),
    ],
)
def test_adjust_max_tokens_honors_explicit_cap_with_tools(extra, expected):
    """openai-to-claude-explicit-max-tokens-cap: openaiToClaudeRequest's max_tokens is
    adjustMaxTokens(body, {honorExplicitCap: true}); its four max_tokens cases, on the helper."""
    assert adjust_max_tokens({"messages": _HI, "tools": _OAI_TOOLS, **extra}, honor_explicit_cap=True) == expected


def test_claude_to_openai_honors_small_explicit_cap():
    """openai-to-claude-explicit-max-tokens-cap: claude->openai honors a small explicit cap instead of the tool floor."""
    out = c2o("gpt-x", {"messages": _HI, "tools": [{"name": "f", "input_schema": {"type": "object", "properties": {}}}], "max_tokens": 4096}, False)
    assert out["max_tokens"] == 4096
    assert out["max_tokens"] != DEFAULT_MIN_TOKENS


# ═══ unit/translator-explicit-max-tokens-cap-5180.test.ts (claude-to-openai parts) ═══
_CLAUDE_TOOLS = [{"name": "f", "input_schema": {"type": "object", "properties": {}}}]


def test_5180_explicit_cap_1():
    """explicit-max-tokens-cap-5180: claude->openai honors an explicit max_tokens=1 cap with tools."""
    assert c2o("gpt-x", {"messages": _HI, "tools": _CLAUDE_TOOLS, "max_tokens": 1}, False)["max_tokens"] == 1


def test_5180_explicit_cap_4096():
    """explicit-max-tokens-cap-5180: claude->openai honors a small explicit cap (4096) with tools."""
    assert c2o("gpt-x", {"messages": _HI, "tools": _CLAUDE_TOOLS, "max_tokens": 4096}, False)["max_tokens"] == 4096


def test_5180_no_max_tokens_unset():
    """explicit-max-tokens-cap-5180: claude->openai without max_tokens still leaves max_tokens unset."""
    assert "max_tokens" not in c2o("gpt-x", {"messages": _HI, "tools": _CLAUDE_TOOLS}, False)


# ═══ unit/reused-tool-call-id-across-turns.test.ts (claude->openai part) ═══
def test_reused_tool_use_id_keeps_second_result():
    """reused-tool-call-id-across-turns: claude->openai: reused tool_use id across turns keeps the 2nd result."""
    r = c2o(
        "gpt-x",
        {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "RESULT-ONE"}]},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "RESULT-TWO"}]},
            ]
        },
        False,
    )
    s = json.dumps(r["messages"])
    assert "RESULT-TWO" in s
    assert "No response received" not in s
    msgs = r["messages"]
    bash_idx = next(
        i
        for i, m in enumerate(msgs)
        if m["role"] == "assistant" and any(tc["function"]["name"] == "Bash" for tc in m.get("tool_calls", []))
    )
    nxt = msgs[bash_idx + 1]
    assert nxt["role"] == "tool"
    assert nxt["tool_call_id"] == "t1"
    assert "RESULT-TWO" in str(nxt["content"])


# ═══ unit/system-instruction-append-claude-to-openai.test.ts (env -> system_instruction_append) ═══
REQ_DIRECTIVE = "TEST-REQ_DIRECTIVE-ABC"


def _append_body(with_system):
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]}
    if with_system:
        body["system"] = [{"text": "Rule A"}]
    return body


def test_append_to_string_system_tail():
    """system-instruction-append: appends the directive to an existing string system message (tail recency)."""
    sys_msg = c2o("deepseek-v4", _append_body(True), False, {"system_instruction_append": REQ_DIRECTIVE})["messages"][0]
    assert sys_msg["role"] == "system"
    assert isinstance(sys_msg["content"], str)
    assert "Rule A" in sys_msg["content"]
    assert sys_msg["content"].endswith(REQ_DIRECTIVE)


def test_append_creates_system_when_absent():
    """system-instruction-append: creates a system message carrying the directive when body has none."""
    sys_msg = c2o("deepseek-v4", _append_body(False), False, {"system_instruction_append": REQ_DIRECTIVE})["messages"][0]
    assert sys_msg == {"role": "system", "content": REQ_DIRECTIVE}


def test_append_to_array_system_as_text_block():
    """system-instruction-append: appends the directive to array system content as a text block."""
    result = c2o(
        "deepseek-v4",
        {
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
            "system": [{"text": "Block A", "cache_control": {"type": "ephemeral"}}],
        },
        False,
        {"preserve_cache_control": True, "system_instruction_append": REQ_DIRECTIVE},
    )
    sys_msg = result["messages"][0]
    assert sys_msg["role"] == "system"
    assert isinstance(sys_msg["content"], list)
    last = sys_msg["content"][-1]
    assert last["type"] == "text"
    assert REQ_DIRECTIVE in last["text"]


def test_append_not_injected_when_unset():
    """system-instruction-append: does not inject when env is unset."""
    assert c2o("deepseek-v4", _append_body(True), False)["messages"][0]["content"] == "Rule A"


# ═══ unit/translator-claude-to-openai-orphan-tool-4385.test.ts ═══
def _assert_tool_ordering(messages):
    active = None
    for m in messages:
        if m["role"] == "assistant" and isinstance(m.get("tool_calls"), list):
            active = {str(t.get("id")) for t in m["tool_calls"]}
        elif m["role"] == "tool":
            assert active is not None and str(m.get("tool_call_id")) in active
        else:
            active = None


def test_4385_drops_orphan_tool_result():
    """orphan-tool-4385: drops an orphan tool_result with no preceding assistant tool_call."""
    result = c2o(
        "deepseek/deepseek-v4-pro",
        {
            "messages": [
                {"role": "user", "content": "start the task"},
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "orphan_tu", "content": "stale output"},
                        {"type": "text", "text": "please continue"},
                    ],
                },
            ]
        },
        False,
    )
    assert [m for m in result["messages"] if m["role"] == "tool"] == []
    assert len([m for m in result["messages"] if m["role"] == "user"]) == 2


def test_4385_keeps_paired_tool_result():
    """orphan-tool-4385: preserves a tool_result paired with its assistant tool_call."""
    result = c2o(
        "deepseek/deepseek-v4-pro",
        {
            "messages": [
                {"role": "user", "content": "list files"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "ls", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "a.ts"}]},
            ]
        },
        False,
    )
    msgs = result["messages"]
    tools = [m for m in msgs if m["role"] == "tool"]
    assert len(tools) == 1 and tools[0]["tool_call_id"] == "tu_1"
    assistant_idx = next(i for i, m in enumerate(msgs) if m["role"] == "assistant" and isinstance(m.get("tool_calls"), list))
    tool_idx = next(i for i, m in enumerate(msgs) if m["role"] == "tool")
    assert 0 <= assistant_idx < tool_idx


def test_4385_keeps_valid_drops_orphan_same_turn():
    """orphan-tool-4385: keeps valid tool_results and drops orphans in the same user turn."""
    result = c2o(
        "deepseek/deepseek-v4-pro",
        {
            "messages": [
                {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_valid", "name": "fn", "input": {}}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "tu_valid", "content": "ok"},
                        {"type": "tool_result", "tool_use_id": "tu_orphan", "content": "stale"},
                        {"type": "text", "text": "done"},
                    ],
                },
            ]
        },
        False,
    )
    tools = [m for m in result["messages"] if m["role"] == "tool"]
    assert len(tools) == 1 and tools[0]["tool_call_id"] == "tu_valid"


def test_4714_regroups_split_parallel_results():
    """orphan-tool-4385: #4714 regroups parallel tool_results split across user turns next to their assistant."""
    result = c2o(
        "deepseek/deepseek-v4-flash-free",
        {
            "messages": [
                {"role": "user", "content": "do two things"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "calling tools"},
                        {"type": "tool_use", "id": "callA", "name": "toolA", "input": {"x": 1}},
                        {"type": "tool_use", "id": "callB", "name": "toolB", "input": {"y": 2}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "callA", "content": "result A"},
                        {"type": "text", "text": "and here's more context"},
                    ],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "callB", "content": "result B"}]},
            ]
        },
        False,
    )
    msgs = result["messages"]
    _assert_tool_ordering(msgs)
    a = next(i for i, m in enumerate(msgs) if m["role"] == "assistant" and isinstance(m.get("tool_calls"), list))
    assert msgs[a + 1]["tool_call_id"] == "callA"
    assert msgs[a + 2]["tool_call_id"] == "callB"
    tool_b = next(m for m in msgs if m["role"] == "tool" and m["tool_call_id"] == "callB")
    assert tool_b["content"] != "[No response received]"
    assert len([m for m in msgs if m["role"] == "tool" and m["tool_call_id"] == "callB"]) == 1


def test_4714_placeholder_for_unanswered_parallel_call():
    """orphan-tool-4385: #4714 still inserts a placeholder for a genuinely unanswered parallel tool_call."""
    result = c2o(
        "deepseek/deepseek-v4-flash-free",
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "ansA", "name": "toolA", "input": {}},
                        {"type": "tool_use", "id": "noAns", "name": "toolB", "input": {}},
                    ],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "ansA", "content": "ok"}]},
            ]
        },
        False,
    )
    msgs = result["messages"]
    _assert_tool_ordering(msgs)
    placeholder = next(m for m in msgs if m["role"] == "tool" and m["tool_call_id"] == "noAns")
    assert placeholder["content"] == "[No response received]"


# ═══ unit/translator-claude-to-openai-strip-billing-header.test.ts ═══
def test_billing_header_stripped_from_array_system():
    """strip-billing-header: strips x-anthropic-billing-header from array system entries."""
    result = c2o(
        "gpt-4o",
        {
            "system": [{"text": "x-anthropic-billing-header: abc123\nReal system rule A"}, {"text": "Real system rule B"}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        },
        True,
    )
    sys_msg = next(m for m in result["messages"] if m["role"] == "system")
    assert "x-anthropic-billing-header" not in sys_msg["content"]
    assert "Real system rule A" in sys_msg["content"]
    assert "Real system rule B" in sys_msg["content"]


def test_billing_header_stripped_from_string_system():
    """strip-billing-header: strips x-anthropic-billing-header from a string system field."""
    result = c2o(
        "gpt-4o",
        {"system": "x-anthropic-billing-header: zzz\nFollow these rules.", "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]},
        True,
    )
    assert next(m for m in result["messages"] if m["role"] == "system")["content"] == "Follow these rules."


def test_billing_header_no_false_positive():
    """strip-billing-header: leaves unrelated system content intact (no false positives)."""
    result = c2o(
        "gpt-4o",
        {"system": "Normal system prompt with no billing header.", "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]},
        True,
    )
    assert next(m for m in result["messages"] if m["role"] == "system")["content"] == "Normal system prompt with no billing header."


# ═══ unit/claude-system-directive-effort.test.ts (claude-to-openai / hoist parts) ═══
def _turns(directive=None):
    out = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]
    if directive is not None:
        out.append({"role": "system", "content": [], "output_config": directive})
    out.append({"role": "user", "content": "again"})
    return out


def test_directive_effort_from_last_system_directive():
    """system-directive-effort: takes reasoning effort from the last system directive."""
    out = c2o(
        "gpt-5",
        {
            "max_tokens": 64,
            "output_config": {"effort": "low"},
            "messages": [{"role": "system", "content": [], "output_config": {"effort": "medium"}}, *_turns({"effort": "high"})],
        },
        False,
    )
    assert out["reasoning_effort"] == "high"


def test_directive_effort_top_level_without_directive():
    """system-directive-effort: keeps the top-level effort without a system directive."""
    out = c2o("gpt-5", {"max_tokens": 64, "output_config": {"effort": "low"}, "messages": _turns()}, False)
    assert out["reasoning_effort"] == "low"


def test_directive_without_effort_ignored():
    """system-directive-effort: ignores a system directive that has no effort."""
    out = c2o(
        "gpt-5",
        {"max_tokens": 64, "output_config": {"effort": "low"}, "messages": _turns({"format": {"type": "json_schema", "schema": {}}})},
        False,
    )
    assert out["reasoning_effort"] == "low"


def test_directive_earlier_effort_kept_when_last_has_none():
    """system-directive-effort: keeps an earlier directive effort when the last directive has none."""
    out = c2o(
        "gpt-5",
        {
            "max_tokens": 64,
            "output_config": {"effort": "low"},
            "messages": [
                {"role": "system", "content": [], "output_config": {"effort": "high"}},
                *_turns({"format": {"type": "json_schema", "schema": {}}}),
            ],
        },
        False,
    )
    assert out["reasoning_effort"] == "high"


def test_directive_whitespace_effort_empty():
    """system-directive-effort: treats a whitespace-only system effort as empty."""
    out = c2o("gpt-5", {"max_tokens": 64, "output_config": {"effort": "low"}, "messages": _turns({"effort": " "})}, False)
    assert out["reasoning_effort"] == "low"


def test_directive_effort_trimmed_lowercased():
    """system-directive-effort: trims and lowercases a system effort."""
    out = c2o("gpt-5", {"max_tokens": 64, "output_config": {"effort": "low"}, "messages": _turns({"effort": " High "})}, False)
    assert out["reasoning_effort"] == "high"


def test_pipeline_hoisted_directive_effort_wins():
    """system-directive-effort: "pipeline: the system directive effort wins over the top-level
    effort" — hoistSystemDirectiveEffort then the translator; the other pipeline steps are not ported."""
    body = hoist_system_directive_effort(
        {"model": "gpt-5", "max_tokens": 64, "output_config": {"effort": "low"}, "messages": _turns({"effort": "high"})}
    )
    assert body["output_config"] == {"effort": "high"}
    directive = next(m for m in body["messages"] if m["role"] == "system")
    assert "effort" not in directive["output_config"]
    assert c2o("gpt-5", body, False)["reasoning_effort"] == "high"


def test_pipeline_hoisted_effort_survives_losing_system_directive():
    """system-directive-effort: "pipeline: the directive effort survives role normalization for a
    no-system-role model" — role normalization is not ported; it is simulated by dropping the
    system directive after the hoist, which is the loss the hoist guards against."""
    body = hoist_system_directive_effort(
        {"model": "glm-4.7", "max_tokens": 64, "output_config": {"effort": "low"}, "messages": _turns({"effort": "high"})}
    )
    body = {**body, "messages": [m for m in body["messages"] if m["role"] != "system"]}
    assert c2o("glm-4.7", body, False)["reasoning_effort"] == "high"


def test_pipeline_hoist_does_not_mutate_caller_body():
    """system-directive-effort: "pipeline: the caller body keeps its directive and top-level effort"
    (the hoist and the translator must not mutate the caller's body)."""
    body = {"model": "glm-4.7", "max_tokens": 64, "output_config": {"effort": "low"}, "messages": _turns({"effort": "high"})}
    before = json.dumps(body)
    c2o("glm-4.7", hoist_system_directive_effort(body), False)
    assert json.dumps(body) == before


# ══════════════════════════════════════════════════════════════════════════
# Response: streaming state machine and non-streaming conversion (openai-to-claude.ts, responseTranslator.ts)
# ══════════════════════════════════════════════════════════════════════════
# ── helpers ──────────────────────────────────────────────────────────────
def run_stream(chunks, options=None, model="", finish=True, stream=None):
    s = stream or OpenAIToClaudeStream(model, options=options)
    out = []
    for c in chunks:
        out.extend(s.feed(c))
    if finish:
        out.extend(s.finish())
    return out, s


def stream_tool_use_starts(events):
    return [
        e
        for e in events
        if e.get("type") == "content_block_start" and (e.get("content_block") or {}).get("type") == "tool_use"
    ]


def input_json_by_block(events):
    out: dict[int, str] = {}
    for e in events:
        if e.get("type") == "content_block_delta" and e["delta"].get("type") == "input_json_delta":
            out[e["index"]] = out.get(e["index"], "") + e["delta"]["partial_json"]
    return out


def stream_text_of(events):
    return "".join(
        e["delta"]["text"]
        for e in events
        if e.get("type") == "content_block_delta" and e["delta"].get("type") == "text_delta"
    )


def thinking_of(events):
    return "".join(
        e["delta"]["thinking"]
        for e in events
        if e.get("type") == "content_block_delta" and e["delta"].get("type") == "thinking_delta"
    )


def types_of(events):
    return [e.get("type") for e in events]


def message_delta(events):
    deltas = [e for e in events if e.get("type") == "message_delta"]
    return deltas[-1] if deltas else None


# ═════════════════════════════════════════════════════════════════════════
# openai-to-claude-toolcall-keying.test.ts
# ═════════════════════════════════════════════════════════════════════════
def tool_chunk(tool_calls, finish_reason=None):
    return {
        "id": "chatcmpl-keying-probe",
        "model": "test-model",
        "choices": [{"index": 0, "delta": {"tool_calls": tool_calls}, "finish_reason": finish_reason}],
    }


def test_keying_new_id_reusing_occupied_index_opens_second_tool_use():
    """toolcall-keying: a new id reusing an occupied index opens a second tool_use instead of merging args."""
    events, _ = run_stream(
        [
            tool_chunk([{"index": 0, "id": "call_a", "function": {"name": "Bash", "arguments": ""}}]),
            tool_chunk([{"index": 0, "function": {"arguments": '{"command":"ls"}'}}]),
            tool_chunk([{"index": 0, "id": "call_b", "function": {"name": "Grep", "arguments": ""}}]),
            tool_chunk([{"index": 0, "function": {"arguments": '{"pattern":"x"}'}}]),
            tool_chunk([], "tool_calls"),
        ]
    )
    starts = stream_tool_use_starts(events)
    assert len(starts) == 2
    assert [s["content_block"]["id"] for s in starts] == ["call_a", "call_b"]
    assert [s["content_block"]["name"] for s in starts] == ["Bash", "Grep"]
    assert starts[0]["index"] != starts[1]["index"]
    args = input_json_by_block(events)
    assert json.loads(args[starts[0]["index"]]) == {"command": "ls"}
    assert json.loads(args[starts[1]["index"]]) == {"pattern": "x"}
    for js in args.values():
        assert not re.search(r"\}\s*\{", js)
    stops = [e["index"] for e in events if e["type"] == "content_block_stop"]
    assert starts[0]["index"] in stops and starts[1]["index"] in stops
    assert events[-1]["type"] == "message_stop"


def test_keying_idless_call_with_different_name_opens_new_tool_use():
    """toolcall-keying: an id-less call with a different name on a non-empty index opens a new tool_use."""
    events, _ = run_stream(
        [
            tool_chunk([{"index": 0, "id": "call_a", "function": {"name": "Bash", "arguments": '{"command":"ls"}'}}]),
            tool_chunk([{"index": 0, "function": {"name": "Grep", "arguments": '{"pattern":"y"}'}}]),
            tool_chunk([], "tool_calls"),
        ]
    )
    starts = stream_tool_use_starts(events)
    assert len(starts) == 2
    assert starts[1]["content_block"]["name"] == "Grep"
    assert starts[1]["content_block"]["id"]
    assert starts[1]["content_block"]["id"] != "call_a"
    args = input_json_by_block(events)
    assert json.loads(args[starts[0]["index"]]) == {"command": "ls"}
    assert json.loads(args[starts[1]["index"]]) == {"pattern": "y"}


def test_keying_repeated_id_on_every_argument_chunk_stays_one_tool_use():
    """toolcall-keying: a repeated id on every argument chunk (GLM/fireworks) stays one tool_use."""
    events, _ = run_stream(
        [
            tool_chunk([{"index": 0, "id": "call_glm", "function": {"name": "Bash", "arguments": ""}}]),
            tool_chunk([{"index": 0, "id": "call_glm", "function": {"arguments": '{"command":'}}]),
            tool_chunk([{"index": 0, "id": "call_glm", "function": {"arguments": '"pwd"}'}}]),
            tool_chunk([], "tool_calls"),
        ]
    )
    starts = stream_tool_use_starts(events)
    assert len(starts) == 1
    assert json.loads(input_json_by_block(events)[starts[0]["index"]]) == {"command": "pwd"}


def test_keying_parallel_calls_on_distinct_indices():
    """toolcall-keying: parallel calls on distinct indices keep separate blocks."""
    events, _ = run_stream(
        [
            tool_chunk(
                [
                    {"index": 0, "id": "call_a", "function": {"name": "Bash", "arguments": '{"command":"ls"}'}},
                    {"index": 1, "id": "call_b", "function": {"name": "Grep", "arguments": '{"pattern":"z"}'}},
                ]
            ),
            tool_chunk([], "tool_calls"),
        ]
    )
    starts = stream_tool_use_starts(events)
    assert [s["content_block"]["id"] for s in starts] == ["call_a", "call_b"]


def test_keying_idless_tool_call_gets_synthetic_id():
    """toolcall-keying: an id-less tool call (name + arguments, no id) is emitted with a synthetic id."""
    events, _ = run_stream(
        [
            tool_chunk([{"index": 0, "function": {"name": "Bash", "arguments": '{"command":"ls"}'}}]),
            tool_chunk([], "tool_calls"),
        ]
    )
    starts = stream_tool_use_starts(events)
    assert len(starts) == 1
    assert starts[0]["content_block"]["name"] == "Bash"
    tid = starts[0]["content_block"]["id"]
    assert isinstance(tid, str) and tid
    assert re.fullmatch(r"[a-zA-Z0-9_-]+", tid)
    assert json.loads(input_json_by_block(events)[starts[0]["index"]]) == {"command": "ls"}
    assert message_delta(events)["delta"]["stop_reason"] == "tool_use"


def test_keying_two_idless_calls_get_distinct_ids():
    """toolcall-keying: two id-less calls get distinct synthetic ids."""
    events, _ = run_stream(
        [
            tool_chunk(
                [
                    {"index": 0, "function": {"name": "Bash", "arguments": '{"command":"ls"}'}},
                    {"index": 1, "function": {"name": "Bash", "arguments": '{"command":"pwd"}'}},
                ]
            ),
            tool_chunk([], "tool_calls"),
        ]
    )
    ids = [s["content_block"]["id"] for s in stream_tool_use_starts(events)]
    assert len(ids) == 2 and ids[0] != ids[1]


def test_keying_arguments_before_id_name_are_replayed():
    """toolcall-keying: arguments that arrive before the id/name fragment are replayed into the block."""
    events, _ = run_stream(
        [
            tool_chunk([{"index": 0, "function": {"arguments": '{"command":'}}]),
            tool_chunk([{"index": 0, "id": "call_late", "function": {"name": "Bash"}}]),
            tool_chunk([{"index": 0, "function": {"arguments": '"ls"}'}}]),
            tool_chunk([], "tool_calls"),
        ]
    )
    starts = stream_tool_use_starts(events)
    assert len(starts) == 1
    assert starts[0]["content_block"]["id"] == "call_late"
    assert starts[0]["content_block"]["name"] == "Bash"
    assert json.loads(input_json_by_block(events)[starts[0]["index"]]) == {"command": "ls"}


def test_keying_late_real_id_replaces_synthetic_id():
    """toolcall-keying: a late real id replaces the synthetic id while the block is still unopened."""
    events, _ = run_stream(
        [
            tool_chunk([{"index": 0, "function": {"arguments": '{"a":1}'}}]),
            tool_chunk([{"index": 0, "id": "call_real"}]),
            tool_chunk([{"index": 0, "function": {"name": "Bash"}}]),
            tool_chunk([], "tool_calls"),
        ]
    )
    starts = stream_tool_use_starts(events)
    assert len(starts) == 1
    assert starts[0]["content_block"]["id"] == "call_real"


def test_keying_read_path_aliases_normalized():
    """toolcall-keying: Read path/filePath aliases are normalized to file_path; file_path wins."""

    def args_for(arguments, call_id):
        events, _ = run_stream(
            [
                tool_chunk([{"index": 0, "id": call_id, "function": {"name": "Read", "arguments": arguments}}]),
                tool_chunk([], "tool_calls"),
            ]
        )
        return json.loads(input_json_by_block(events)[stream_tool_use_starts(events)[0]["index"]])

    aliased = args_for('{"path":"/a.txt"}', "call_r")
    assert aliased["file_path"] == "/a.txt"
    assert aliased["filePath"] == "/a.txt"
    assert "path" not in aliased
    camel = args_for('{"filePath":"/b.txt"}', "call_r2")
    assert camel["file_path"] == "/b.txt"
    assert camel["filePath"] == "/b.txt"
    both = args_for('{"file_path":"/real","path":"/other"}', "call_r3")
    assert both["file_path"] == "/real"
    assert both["filePath"] == "/real"
    assert "path" not in both


def test_keying_stream_without_finish_reason_emits_error_event():
    """toolcall-keying: stream that ends without finish_reason closes open blocks and emits an error event
    (TS behaviour, error_on_truncated_stream=True)."""
    s = OpenAIToClaudeStream("", options={"error_on_truncated_stream": True})
    out = []
    out.extend(
        s.feed(
            {
                "id": "chatcmpl-trunc",
                "model": "test-model",
                "choices": [{"index": 0, "delta": {"content": "Partial answer"}, "finish_reason": None}],
            }
        )
    )
    out.extend(s.feed(tool_chunk([{"index": 0, "id": "call_t", "function": {"name": "Bash", "arguments": '{"comm'}}])))
    flushed = s.finish()
    assert flushed
    types = types_of(flushed)
    assert "message_stop" not in types
    assert "message_delta" not in types
    err = flushed[-1]
    assert err["type"] == "error"
    assert re.search(r"terminal marker", err["error"]["message"])
    assert isinstance(err["error"]["type"], str)
    allev = out + flushed
    opened = [e["index"] for e in allev if e["type"] == "content_block_start"]
    closed = [e["index"] for e in allev if e["type"] == "content_block_stop"]
    assert len(opened) == 2
    for idx in opened:
        assert idx in closed
    assert any(e["type"] == "content_block_stop" for e in flushed)
    assert s.upstream_error["code"] == "stream_early_eof"
    assert s.upstream_error["status"] == 502
    assert s.finish() == []
    assert s.truncated is True


def test_keying_fresh_state_flush_emits_nothing():
    """toolcall-keying: a fresh state ... does not emit anything on flush (first half of the case)."""
    assert OpenAIToClaudeStream("", options={"error_on_truncated_stream": True}).finish() == []


def test_keying_finished_stream_no_truncation_error():
    """toolcall-keying: ... or a finished stream does not emit a truncation error on flush."""
    events, s = run_stream(
        [
            {
                "id": "chatcmpl-done",
                "model": "test-model",
                "choices": [{"index": 0, "delta": {"content": "Done"}, "finish_reason": "stop"}],
            }
        ],
        options={"error_on_truncated_stream": True},
    )
    assert not any(e["type"] == "error" for e in events)
    assert events[-1]["type"] == "message_stop"
    assert s.upstream_error is None


def test_keying_existing_upstream_error_not_overwritten():
    """toolcall-keying: an existing upstream error is not overwritten by the truncation flush."""
    s = OpenAIToClaudeStream("", options={"error_on_truncated_stream": True})
    s.feed(
        {
            "id": "chatcmpl-err",
            "model": "test-model",
            "choices": [{"index": 0, "delta": {"content": "Partial"}, "finish_reason": None}],
        }
    )
    s.upstream_error = {"status": 429, "code": "rate_limit_exceeded", "message": "Rate limited"}
    s.finish()
    assert s.upstream_error["status"] == 429
    assert s.upstream_error["code"] == "rate_limit_exceeded"


def test_keying_non_streaming_idless_tool_calls_get_distinct_ids():
    """toolcall-keying: non-streaming: id-less tool calls get distinct ids."""
    out = openai_to_claude_response(
        {
            "id": "chatcmpl-ns",
            "object": "chat.completion",
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"type": "function", "function": {"name": "Bash", "arguments": json.dumps({"command": f"echo {i}"})}}
                            for i in range(20)
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        },
        "",
    )
    ids = [b["id"] for b in out["content"] if b["type"] == "tool_use"]
    assert len(ids) == 20
    for i in ids:
        assert re.fullmatch(r"[a-zA-Z0-9_-]+", i)
    assert len(set(ids)) == 20


def test_keying_init_state_claude_two_ids_same_index():
    """toolcall-keying: initState(CLAUDE) supports the keyed tool-call state (fresh stream object)."""
    events, _ = run_stream(
        [
            tool_chunk([{"index": 0, "id": "call_a", "function": {"name": "Bash", "arguments": "{}"}}]),
            tool_chunk([{"index": 0, "id": "call_b", "function": {"name": "Bash", "arguments": "{}"}}]),
            tool_chunk([], "tool_calls"),
        ]
    )
    assert len(stream_tool_use_starts(events)) == 2


# ═════════════════════════════════════════════════════════════════════════
# openai-to-claude-trailing-usage-11817.test.ts
# ═════════════════════════════════════════════════════════════════════════
def test_11817_usage_on_trailing_empty_choices_chunk():
    """#11817 — usage on a trailing choices:[] chunk is harvested, with cache split."""
    s = OpenAIToClaudeStream("kimi-k3")
    s.feed({"choices": [{"index": 0, "delta": {"content": "ok"}}]})
    s.feed({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    s.feed(
        {
            "choices": [],
            "usage": {"prompt_tokens": 6103, "completion_tokens": 24, "prompt_tokens_details": {"cached_tokens": 6102}},
        }
    )
    assert s.usage == {"input_tokens": 1, "output_tokens": 24, "cache_read_input_tokens": 6102}


def test_11817_cache_creation_tokens_on_trailing_chunk():
    """#11817 — cache_creation_tokens on a trailing chunk is mapped too."""
    s = OpenAIToClaudeStream("kimi-k3")
    s.feed(
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 400, "cache_creation_tokens": 100},
            },
        }
    )
    assert s.usage == {
        "input_tokens": 500,
        "output_tokens": 5,
        "cache_read_input_tokens": 400,
        "cache_creation_input_tokens": 100,
    }


def test_11817_usage_only_chunk_emits_no_events():
    """#11817 — a usage-only chunk still emits no Claude events."""
    s = OpenAIToClaudeStream("kimi-k3")
    assert s.feed({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 1}}) == []


def test_11817_usage_inline_on_finish_chunk():
    """#11817 — no regression: usage carried inline on the finish chunk."""
    s = OpenAIToClaudeStream("kimi-k3")
    s.feed({"choices": [{"index": 0, "delta": {"content": "hi"}}]})
    s.feed({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 10}})
    assert s.usage == {"input_tokens": 100, "output_tokens": 10}


def test_11817_empty_and_nullish_chunks_ignored():
    """#11817 — no regression: empty and nullish chunks are still ignored.

    TS openaiToClaudeResponse(null, fresh) == null: in Python that is feed(None) (finish() on a
    fresh stream closes a truncated turn by design, see the deferred-finish tests)."""
    assert OpenAIToClaudeStream("").feed(None) == []
    assert OpenAIToClaudeStream("").feed({"choices": []}) == []
    assert OpenAIToClaudeStream("").feed({}) == []


# ═════════════════════════════════════════════════════════════════════════
# openai-to-claude-glm-split-tool-name-2077.test.ts
# ═════════════════════════════════════════════════════════════════════════
def test_2077_glm_id_then_name_in_separate_chunks():
    """#2077: GLM streams tool id then name in separate chunks — content_block_start carries the real name."""
    base = {"id": "chatcmpl-glm", "model": "glm/glm-5.2"}
    events, _ = run_stream(
        [
            {**base, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_glm_1", "type": "function"}]}, "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"name": "get_weather"}}]}, "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"city":"SP"}'}}]}, "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        ],
        finish=False,
    )
    starts = stream_tool_use_starts(events)
    assert len(starts) == 1
    assert starts[0]["content_block"]["name"] == "get_weather"
    assert starts[0]["content_block"]["id"] == "call_glm_1"
    assert "".join(input_json_by_block(events).values()) == '{"city":"SP"}'


def test_2077_id_name_arguments_in_one_chunk():
    """#2077 no-regression: id+name+arguments in one chunk still emits a single named start."""
    events, _ = run_stream(
        [
            {
                "id": "chatcmpl-x",
                "model": "openai/gpt-4",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "search", "arguments": '{"q":"hi"}'}}]},
                        "finish_reason": None,
                    }
                ],
            },
            {"id": "chatcmpl-x", "model": "openai/gpt-4", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        ],
        finish=False,
    )
    starts = stream_tool_use_starts(events)
    assert len(starts) == 1
    assert starts[0]["content_block"]["name"] == "search"
    assert starts[0]["content_block"]["id"] == "call_1"
    assert "".join(input_json_by_block(events).values()) == '{"q":"hi"}'


# ═════════════════════════════════════════════════════════════════════════
# openai-to-claude-response-flat-cached-tokens.test.ts
# ═════════════════════════════════════════════════════════════════════════
def _usage_after(usage):
    s = OpenAIToClaudeStream("")
    s.feed({"id": "c1", "model": "m", "choices": [], "usage": usage})
    return s.usage


def test_flat_cached_tokens_read_as_cache_hit():
    """flat-cached-tokens: a flat usage.cached_tokens is read as the cache hit (Moonshot / Kimi style)."""
    u = _usage_after({"prompt_tokens": 100, "completion_tokens": 5, "cached_tokens": 40})
    assert u["cache_read_input_tokens"] == 40
    assert u["input_tokens"] == 60


def test_flat_cached_tokens_details_win():
    """flat-cached-tokens: prompt_tokens_details.cached_tokens still wins over the flat field."""
    u = _usage_after({"prompt_tokens": 100, "completion_tokens": 5, "cached_tokens": 10, "prompt_tokens_details": {"cached_tokens": 40}})
    assert u["cache_read_input_tokens"] == 40
    assert u["input_tokens"] == 60


def test_flat_cached_tokens_zero_and_missing():
    """flat-cached-tokens: a flat cached_tokens of 0 reports no cache hit; a missing field reports none."""
    zero = _usage_after({"prompt_tokens": 100, "completion_tokens": 5, "cached_tokens": 0})
    assert zero["cache_read_input_tokens"] == 0
    assert zero["input_tokens"] == 100
    missing = _usage_after({"prompt_tokens": 100, "completion_tokens": 5})
    assert "cache_read_input_tokens" not in missing
    assert missing["input_tokens"] == 100


# ═════════════════════════════════════════════════════════════════════════
# translator-openai-to-claude-empty-reasoning.test.ts
# ═════════════════════════════════════════════════════════════════════════
def test_empty_reasoning_content_delta_ignored():
    """empty-reasoning: openai-to-claude ignores zero-length reasoning_content empty string deltas."""
    s = OpenAIToClaudeStream("")
    s.message_start_sent = True  # the TS state starts with messageStartSent: true
    assert s.feed({"choices": [{"delta": {"reasoning_content": ""}}]}) == []
    assert s.thinking_block_started is False


# ═════════════════════════════════════════════════════════════════════════
# openai-to-claude-unclosed-invoke-tail.test.ts
# ═════════════════════════════════════════════════════════════════════════
def _run_invoke_tail(contents):
    chunks = [
        {"id": "chatcmpl-invoke-tail", "model": "gpt-test", "choices": [{"index": 0, "delta": {"content": c}, "finish_reason": None}]}
        for c in contents
    ]
    chunks.append(
        {
            "id": "chatcmpl-invoke-tail",
            "model": "gpt-test",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
        }
    )
    events, _ = run_stream(chunks, options={"provider": "openai"}, finish=False)
    return events


def test_unclosed_invoke_released_as_text():
    """unclosed-invoke-tail: an unclosed <invoke> in prose is released as text when the stream ends."""
    prose = 'To call a tool, emit an <invoke name="X"> element and then close it. Done.'
    assert stream_text_of(_run_invoke_tail([prose])) == prose


def test_unclosed_tool_call_released_as_text():
    """unclosed-invoke-tail: an unclosed <tool_call> in prose is released as text when the stream ends."""
    prose = "Wrap the JSON in <tool_call> tags, for example <tool_call>{ and so on"
    assert stream_text_of(_run_invoke_tail([prose])) == prose


# ═════════════════════════════════════════════════════════════════════════
# openai-to-claude-trailing-usage-deferred-finish.test.ts
# ═════════════════════════════════════════════════════════════════════════
TRAILING_USAGE = {
    "prompt_tokens": 6103,
    "completion_tokens": 16,
    "total_tokens": 6119,
    "prompt_tokens_details": {"cached_tokens": 6000, "cache_creation_tokens": 100},
}
TRAILING_CLAUDE_USAGE = {
    "input_tokens": 3,
    "output_tokens": 16,
    "cache_read_input_tokens": 6000,
    "cache_creation_input_tokens": 100,
}
KIMI = "accounts/fireworks/models/kimi-k3"


def collect_events(chunks, stream=None):
    """TS collectEvents: a None entry is openaiToClaudeResponse(null) = finish()."""
    s = stream or OpenAIToClaudeStream("")
    out = []
    for c in chunks:
        out.extend(s.finish() if c is None else s.feed(c))
    return out, s


def terminal_events(events):
    return [e for e in events if e["type"] in ("message_delta", "message_stop")]


def test_deferred_usage_only_chunk_updates_usage_without_events():
    """deferred-finish: usage-only choices-empty chunk updates Claude usage without emitting a content delta."""
    s = OpenAIToClaudeStream("")
    assert s.feed({"id": "chatcmpl-11817", "model": KIMI, "choices": [], "usage": TRAILING_USAGE}) == []
    assert s.usage == TRAILING_CLAUDE_USAGE


def test_deferred_trailing_usage_completes_stream():
    """deferred-finish: trailing choices-empty usage completes the stream with real cache accounting."""
    base = {"id": "chatcmpl-11817", "model": KIMI}
    events, _ = collect_events(
        [
            {**base, "choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {**base, "choices": [], "usage": TRAILING_USAGE},
        ]
    )
    assert events[0]["type"] == "message_start"
    assert events[1]["type"] == "content_block_start"
    assert events[2]["type"] == "content_block_delta"
    assert events[2]["delta"]["text"] == "OK"
    assert events[3]["type"] == "content_block_stop"
    assert events[4]["type"] == "message_delta"
    assert events[4]["delta"]["stop_reason"] == "end_turn"
    assert events[4]["usage"] == TRAILING_CLAUDE_USAGE
    assert events[5]["type"] == "message_stop"
    assert len(events) == 6


def test_deferred_stream_end_flush_without_usage():
    """deferred-finish: stream-end flush still emits terminal events when upstream omits usage."""
    base = {"id": "chatcmpl-11817-no-usage", "model": KIMI}
    events, _ = collect_events(
        [
            {**base, "choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            None,
        ]
    )
    assert terminal_events(events) == [
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"input_tokens": 0, "output_tokens": 0}},
        {"type": "message_stop"},
    ]


def test_deferred_trailing_chunk_without_choices_key():
    """deferred-finish: trailing chunk without choices property updates usage and flushes finish."""
    base = {"id": "chatcmpl-11817-no-choices-key", "model": KIMI}
    events, _ = collect_events(
        [
            {**base, "choices": [{"index": 0, "delta": {"content": "Done"}, "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {**base, "usage": TRAILING_USAGE},
        ]
    )
    assert terminal_events(events) == [
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": TRAILING_CLAUDE_USAGE},
        {"type": "message_stop"},
    ]


def test_deferred_tool_calls_finish_preserves_tool_use_and_usage():
    """deferred-finish: trailing choices-empty chunk with tool_calls finish_reason preserves tool_use stop_reason and usage."""
    base = {"id": "chatcmpl-11817-tool", "model": KIMI}
    events, _ = collect_events(
        [
            {
                **base,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": [{"index": 0, "id": "call_123", "function": {"name": "get_weather", "arguments": '{"city":"Beijing"}'}}]},
                        "finish_reason": None,
                    }
                ],
            },
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
            {**base, "choices": [], "usage": TRAILING_USAGE},
        ]
    )
    assert terminal_events(events) == [
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": TRAILING_CLAUDE_USAGE},
        {"type": "message_stop"},
    ]


def _join_deltas(events, delta_type):
    out = []
    for e in events:
        d = e.get("delta") or {}
        if d.get("type") == delta_type:
            out.append(str(d.get("partial_json", d.get("text", ""))))
    return "".join(out)


def _tool_tail_chunks(cid, tail):
    base = {"id": cid, "model": KIMI}
    return [
        {
            **base,
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "id": "call_tail", "function": {"name": "run_python", "arguments": '{"code":"print(1)'}}]},
                    "finish_reason": None,
                }
            ],
        },
        {**base, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"}'}}]}, "finish_reason": "tool_calls"}]},
        tail,
    ]


def test_deferred_trailing_usage_does_not_replay_tool_arg_fragment():
    """deferred-finish: trailing usage flush does not replay the finish chunk's tool-arg fragment."""
    events, _ = collect_events(
        _tool_tail_chunks("chatcmpl-18065-tool-tail", {"id": "chatcmpl-18065-tool-tail", "model": KIMI, "choices": [], "usage": TRAILING_USAGE})
    )
    assert _join_deltas(events, "input_json_delta") == '{"code":"print(1)"}'
    assert sum(1 for e in events if e["type"] == "message_stop") == 1
    assert message_delta(events)["delta"]["stop_reason"] == "tool_use"


def test_deferred_stream_end_does_not_replay_tool_arg_fragment():
    """deferred-finish: stream-end flush does not replay the finish chunk's tool-arg fragment."""
    events, _ = collect_events(_tool_tail_chunks("chatcmpl-18065-tool-tail-eof", None))
    assert _join_deltas(events, "input_json_delta") == '{"code":"print(1)"}'
    assert sum(1 for e in events if e["type"] == "message_stop") == 1


def test_deferred_trailing_usage_does_not_replay_trailing_text():
    """deferred-finish: trailing usage flush does not replay the finish chunk's trailing text."""
    base = {"id": "chatcmpl-18065-text-tail", "model": KIMI}
    events, _ = collect_events(
        [
            {**base, "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}]},
            {**base, "choices": [{"index": 0, "delta": {"content": " world"}, "finish_reason": "stop"}]},
            {**base, "choices": [], "usage": TRAILING_USAGE},
        ]
    )
    assert _join_deltas(events, "text_delta") == "Hello world"
    assert sum(1 for e in events if e["type"] == "message_stop") == 1


_STREAM_MISSING = object()
CACHE_READ_CASES = [
    ("Chat explicit zero", {"prompt_tokens_details": {"cached_tokens": 0}}, 0),
    ("Responses detail explicit zero", {"input_tokens_details": {"cached_tokens": 0}}, 0),
    ("flat Claude-compatible explicit zero", {"cache_read_input_tokens": 0}, 0),
    ("flat legacy zero", {"cached_tokens": 0}, 0),
    ("flat legacy positive numeric string", {"cached_tokens": "20"}, 20),
    ("flat legacy zero before positive Claude count", {"cached_tokens": 0, "cache_read_input_tokens": 20}, 0),
    ("flat legacy positive before Responses detail", {"cached_tokens": 20, "input_tokens_details": {"cached_tokens": 7}}, 20),
    ("Chat detail zero before a positive flat counter", {"prompt_tokens_details": {"cached_tokens": 0}, "cached_tokens": 20}, 0),
    ("legacy numeric-string zero is not measured", {"cached_tokens": "0"}, _STREAM_MISSING),
    ("legacy numeric-string zero falls through", {"cached_tokens": "0", "cache_read_input_tokens": 20}, 20),
    ("positive count", {"prompt_tokens_details": {"cached_tokens": 43264}}, 43264),
    ("omitted count", {"prompt_tokens_details": {}, "input_tokens_details": {}}, _STREAM_MISSING),
    (
        "invalid counts",
        {
            "prompt_tokens_details": {"cached_tokens": -1},
            "input_tokens_details": {"cached_tokens": None},
            "cache_read_input_tokens": float("inf"),
        },
        _STREAM_MISSING,
    ),
    (
        "valid fallback after invalid count",
        {"prompt_tokens_details": {"cached_tokens": float("nan")}, "input_tokens_details": {"cached_tokens": 0}},
        0,
    ),
]


@pytest.mark.parametrize("name,details,expected", CACHE_READ_CASES, ids=[c[0] for c in CACHE_READ_CASES])
def test_deferred_trailing_usage_keeps_cache_read_evidence(name, details, expected):
    """deferred-finish: trailing Claude usage keeps the cache-read evidence: <name> (JSON, SSE state, SSE wire)."""
    events, s = collect_events(
        [
            {"choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 50000, "completion_tokens": 7, **details}},
        ]
    )
    usage = {"input_tokens": 50000 - (0 if expected is _STREAM_MISSING else expected), "output_tokens": 7}
    if expected is not _STREAM_MISSING:
        usage["cache_read_input_tokens"] = expected
    response = openai_to_claude_response(
        {
            "choices": [{"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 50000, "completion_tokens": 7, **details},
        },
        "",
    )
    assert response["usage"] == usage, "JSON"
    assert s.usage == usage, "SSE state"
    assert message_delta(events)["usage"] == usage, "SSE wire"


def test_deferred_later_chunks_without_usage_keep_reported_zero():
    """deferred-finish: later stream chunks without a usage block do not erase a reported zero."""
    events, _ = collect_events(
        [
            {
                "choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": None}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 7, "cached_tokens": 0, "cache_read_input_tokens": 20},
            },
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            None,
        ]
    )
    assert message_delta(events)["usage"] == {"input_tokens": 100, "output_tokens": 7, "cache_read_input_tokens": 0}


def test_deferred_shared_cache_read_evidence_wire_specific_clamping():
    """deferred-finish: shared cache-read evidence preserves wire-specific clamping."""
    usage = {"prompt_tokens": 100, "completion_tokens": 7, "cached_tokens": 101}
    _, s = collect_events([{"choices": [], "usage": usage}])
    assert s.usage == {"input_tokens": 0, "output_tokens": 7, "cache_read_input_tokens": 101}
    response = openai_to_claude_response({"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}], "usage": usage}, "")
    assert response["usage"] == {"input_tokens": 0, "output_tokens": 7, "cache_read_input_tokens": 100}


# ═════════════════════════════════════════════════════════════════════════
# openai-to-claude-inline-think.test.ts
# ═════════════════════════════════════════════════════════════════════════
def _run_inline_think(provider, requested_thinking, model, deltas):
    chunks = [
        {"id": "chatcmpl-inline-think", "model": model, "choices": [{"index": 0, "delta": d, "finish_reason": None}]}
        for d in deltas
    ]
    chunks.append(
        {
            "id": "chatcmpl-inline-think",
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
        }
    )
    opts = {"provider": provider}
    if requested_thinking is not None:
        opts["requested_thinking"] = requested_thinking
    events, _ = run_stream(chunks, options=opts, finish=False)
    return events


def _block_starts(events):
    return [(e["index"], e["content_block"]["type"]) for e in events if e["type"] == "content_block_start"]


def test_inline_think_split_across_chunks_becomes_thinking_block():
    """inline-think: allowlisted route: inline <think> split across chunks becomes a Claude thinking block."""
    events = _run_inline_think("opencode", True, "minimax-m3", [{"content": "<thi"}, {"content": "nk>step 1"}, {"content": "</think>Answer"}])
    assert thinking_of(events) == "step 1"
    assert stream_text_of(events) == "Answer"
    for e in events:
        if e.get("delta", {}).get("type") == "text_delta":
            assert "<think>" not in e["delta"]["text"] and "</think>" not in e["delta"]["text"]
    assert _block_starts(events) == [(0, "thinking"), (1, "text")]
    thinking_stop = next(i for i, e in enumerate(events) if e["type"] == "content_block_stop" and e["index"] == 0)
    text_start = next(i for i, e in enumerate(events) if e["type"] == "content_block_start" and e["index"] == 1)
    assert thinking_stop < text_start
    assert events[-1]["type"] == "message_stop"


def test_inline_think_unclosed_flushed_as_thinking():
    """inline-think: allowlisted route: stream ending inside an unclosed <think> flushes it as thinking."""
    events = _run_inline_think("opencode", True, "minimax-m3", [{"content": "<think>partial reas"}, {"content": "oning tail"}])
    assert thinking_of(events) == "partial reasoning tail"
    assert stream_text_of(events) == ""
    assert not any(t == "text" for _, t in _block_starts(events))


def test_inline_think_native_reasoning_alongside():
    """inline-think: allowlisted route: native reasoning_content still relays alongside inline parsing."""
    events = _run_inline_think("opencode", True, "minimax-m3", [{"reasoning_content": "native "}, {"content": "<think>inline</think>Done"}])
    assert thinking_of(events) == "native inline"
    assert stream_text_of(events) == "Done"


def test_inline_think_non_allowlisted_route_passes_through():
    """inline-think: non-allowlisted route: literal <think> content passes through as text unchanged."""
    events = _run_inline_think("openai", True, "gpt-5", [{"content": "<think>x</think> is literal"}])
    assert stream_text_of(events) == "<think>x</think> is literal"
    assert thinking_of(events) == ""
    assert not any(t == "thinking" for _, t in _block_starts(events))


def test_inline_think_antigravity_excluded():
    """inline-think: antigravity route stays excluded from inline <think> parsing."""
    events = _run_inline_think("antigravity", True, "deepseek-r1", [{"content": "<think>x</think>y"}])
    assert stream_text_of(events) == "<think>x</think>y"
    assert thinking_of(events) == ""


def test_inline_think_requested_thinking_false():
    """inline-think: requestedThinking === false: inline reasoning is not emitted as a thinking block."""
    events = _run_inline_think("opencode", False, "minimax-m3", [{"content": "<think>hidden</think>Answer"}])
    assert thinking_of(events) == ""
    assert not any(t == "thinking" for _, t in _block_starts(events))
    assert stream_text_of(events) == "Answer"


# ═════════════════════════════════════════════════════════════════════════
# openai-to-claude-reasoning-usage-4536.test.ts
# (skipped: "Responses upstream → Claude client" goes through the Responses translator,
#  and "getReasoningTokens" tests src/lib/usage/tokenAccounting.ts: neither is ported)
# ═════════════════════════════════════════════════════════════════════════
def test_4536_completion_tokens_details_reasoning_kept_on_usage():
    """reasoning-usage-4536: OpenAI completion_tokens_details.reasoning_tokens is kept on state.usage."""
    s = OpenAIToClaudeStream("")
    s.feed(
        {
            "id": "chatcmpl-reasoning",
            "model": "openai/gpt-5",
            "choices": [],
            "usage": {"prompt_tokens": 40, "completion_tokens": 300, "total_tokens": 340, "completion_tokens_details": {"reasoning_tokens": 200}},
        }
    )
    assert s.usage == {"input_tokens": 40, "output_tokens": 300, "reasoning_tokens": 200}


def test_4536_output_tokens_details_and_flat_reasoning_read():
    """reasoning-usage-4536: Responses-named output_tokens_details and flat reasoning_tokens are both read."""
    nested = OpenAIToClaudeStream("")
    nested.feed({"id": "chatcmpl-nested", "choices": [], "usage": {"input_tokens": 10, "output_tokens": 90, "output_tokens_details": {"reasoning_tokens": 60}}})
    assert nested.usage["reasoning_tokens"] == 60
    flat = OpenAIToClaudeStream("")
    flat.feed({"id": "chatcmpl-flat", "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 90, "reasoning_tokens": 30}})
    assert flat.usage["reasoning_tokens"] == 30


def test_4536_zero_reasoning_no_key():
    """reasoning-usage-4536: zero/absent reasoning does not add a reasoning_tokens key."""
    s = OpenAIToClaudeStream("")
    s.feed({"id": "chatcmpl-none", "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "completion_tokens_details": {"reasoning_tokens": 0}}})
    assert s.usage == {"input_tokens": 10, "output_tokens": 5}


def test_4536_message_delta_usage_keeps_anthropic_shape():
    """reasoning-usage-4536: message_delta.usage keeps the Anthropic shape when reasoning is present."""
    s = OpenAIToClaudeStream("")
    s.feed({"id": "chatcmpl-delta-shape", "model": "openai/gpt-5", "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]})
    events = s.feed(
        {
            "id": "chatcmpl-delta-shape",
            "model": "openai/gpt-5",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 80,
                "prompt_tokens_details": {"cached_tokens": 20},
                "completion_tokens_details": {"reasoning_tokens": 50},
            },
        }
    )
    assert message_delta(events)["usage"] == {"input_tokens": 100, "output_tokens": 80, "cache_read_input_tokens": 20}
    assert s.usage["reasoning_tokens"] == 50


# ═════════════════════════════════════════════════════════════════════════
# openai-to-claude-responses-usage-14204.test.ts
# ═════════════════════════════════════════════════════════════════════════
def test_14204_responses_style_trailing_usage():
    """responses-usage-14204: Responses-style trailing usage chunk reports real Claude token counts."""
    s = OpenAIToClaudeStream("")
    assert s.feed({"id": "chatcmpl-responses-usage", "model": "openai/gpt-5", "choices": [], "usage": {"input_tokens": 120, "output_tokens": 45, "total_tokens": 165}}) == []
    assert s.usage == {"input_tokens": 120, "output_tokens": 45}


def test_14204_responses_style_cached_details():
    """responses-usage-14204: Responses-style cached details map to Claude cache counters."""
    s = OpenAIToClaudeStream("")
    s.feed(
        {
            "id": "chatcmpl-responses-cached",
            "model": "openai/gpt-5",
            "choices": [],
            "usage": {"input_tokens": 200, "output_tokens": 30, "total_tokens": 230, "input_tokens_details": {"cached_tokens": 150}},
        }
    )
    assert s.usage == {"input_tokens": 50, "output_tokens": 30, "cache_read_input_tokens": 150}


def test_14204_openai_naming_wins_when_both_present():
    """responses-usage-14204: OpenAI naming still wins when both namings are present."""
    s = OpenAIToClaudeStream("")
    s.feed(
        {
            "id": "chatcmpl-mixed-usage",
            "model": "openai/gpt-5",
            "choices": [],
            "usage": {
                "prompt_tokens": 6103,
                "completion_tokens": 16,
                "total_tokens": 6119,
                "input_tokens": 1,
                "output_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 6000, "cache_creation_tokens": 100},
            },
        }
    )
    assert s.usage == TRAILING_CLAUDE_USAGE


def test_14204_classic_openai_naming_control():
    """responses-usage-14204: classic OpenAI naming is unchanged (control)."""
    s = OpenAIToClaudeStream("")
    s.feed({"id": "chatcmpl-classic-usage", "model": "openai/gpt-5", "choices": [], "usage": TRAILING_USAGE})
    assert s.usage == TRAILING_CLAUDE_USAGE


# ═════════════════════════════════════════════════════════════════════════
# 9536-usage-misreporting-openai-to-claude.test.ts
# (skipped: "Pass-through: same format" tests translateNonStreamingResponse's
#  same-format short-circuit, not the OpenAI->Claude conversion)
# ═════════════════════════════════════════════════════════════════════════
DEEPSEEK_OPENAI_RESPONSE = {
    "id": "chatcmpl-deepseek-abc123",
    "object": "chat.completion",
    "model": "deepseek/deepseek-v4-flash",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "I am an AI assistant."}, "finish_reason": "stop"}],
    "usage": {
        "prompt_tokens": 4364,
        "prompt_tokens_details": {"cached_tokens": 4352},
        "prompt_cache_hit_tokens": 4352,
        "prompt_cache_miss_tokens": 12,
        "completion_tokens": 27,
        "total_tokens": 4391,
    },
}


def test_9536_cache_read_input_tokens_present():
    """9536: Defect 1: cache_read_input_tokens should be present when cached_tokens > 0."""
    assert openai_to_claude_response(DEEPSEEK_OPENAI_RESPONSE, "")["usage"]["cache_read_input_tokens"] == 4352


def test_9536_input_tokens_minus_cached():
    """9536: Defect 2: input_tokens should be prompt_tokens minus cached tokens."""
    assert openai_to_claude_response(DEEPSEEK_OPENAI_RESPONSE, "")["usage"]["input_tokens"] == 12


def test_9536_buffer_does_not_inflate_input_tokens():
    """9536: Regression guard #8331: buffer should NOT inflate input_tokens."""
    usage = openai_to_claude_response(
        {
            "id": "chatcmpl-buffer-test",
            "object": "chat.completion",
            "model": "gpt-4o",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
        },
        "",
    )["usage"]
    assert usage["input_tokens"] == 50
    for key in ("context_budget_remaining", "context_budget_consume", "context_budget_add"):
        assert key not in usage


def test_9536_no_cache_data():
    """9536: No cache data: input_tokens unchanged, no cache_read_input_tokens."""
    usage = openai_to_claude_response(
        {
            "id": "chatcmpl-deepseek-no-cache",
            "object": "chat.completion",
            "model": "deepseek/deepseek-v4-flash",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 125, "prompt_tokens_details": {}, "completion_tokens": 5, "total_tokens": 130},
        },
        "",
    )["usage"]
    assert usage["input_tokens"] == 125
    assert "cache_read_input_tokens" not in usage


# ═════════════════════════════════════════════════════════════════════════
# translator-resp-openai-to-claude.test.ts
# ═════════════════════════════════════════════════════════════════════════
def _chunk(cid, model, delta, finish_reason=None, usage=None):
    c = {"id": cid, "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}
    if usage is not None:
        c["usage"] = usage
    return c


def test_resp_text_delta_starts_message_and_closes_on_stop():
    """translator-resp-openai-to-claude: OpenAI stream: text delta starts Claude message and closes cleanly on stop."""
    result, _ = run_stream(
        [
            _chunk("chatcmpl-1", "gpt-4.1", {"content": "Hello"}),
            _chunk("chatcmpl-1", "gpt-4.1", {}, "stop", {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}),
        ],
        finish=False,
    )
    assert result[0]["type"] == "message_start"
    assert result[1]["type"] == "content_block_start"
    assert result[2]["delta"]["text"] == "Hello"
    assert result[3]["type"] == "content_block_stop"
    assert result[4]["type"] == "message_delta"
    assert result[4]["delta"]["stop_reason"] == "end_turn"
    assert result[4]["usage"]["input_tokens"] == 3
    assert result[4]["usage"]["output_tokens"] == 2
    assert result[5]["type"] == "message_stop"


def test_resp_reasoning_closes_before_text():
    """translator-resp-openai-to-claude: OpenAI stream: reasoning_content closes before text content starts."""
    result, _ = run_stream(
        [_chunk("chatcmpl-2", "gpt-4.1", {"reasoning_content": "Plan"}), _chunk("chatcmpl-2", "gpt-4.1", {"content": "Answer"})],
        options={"requested_thinking": True},
        finish=False,
    )
    assert result[1]["content_block"]["type"] == "thinking"
    assert result[2]["delta"]["thinking"] == "Plan"
    assert result[3]["type"] == "content_block_stop"
    assert result[4]["content_block"]["type"] == "text"
    assert result[5]["delta"]["text"] == "Answer"


def test_resp_reasoning_suppressed_when_thinking_not_requested():
    """translator-resp-openai-to-claude: OpenAI stream: reasoning_content is suppressed when the client did not request thinking."""
    result, _ = run_stream(
        [_chunk("chatcmpl-2d", "gpt-4.1", {"reasoning_content": "Plan"}), _chunk("chatcmpl-2d", "gpt-4.1", {"content": "Answer"})],
        options={"requested_thinking": False},
        finish=False,
    )
    assert not any(e["type"] == "content_block_start" and e["content_block"]["type"] == "thinking" for e in result)
    assert result[0]["type"] == "message_start"
    assert result[1]["content_block"]["type"] == "text"
    assert result[2]["delta"]["text"] == "Answer"


def test_resp_reasoning_placeholder_hidden():
    """translator-resp-openai-to-claude: OpenAI stream: internal reasoning replay placeholder stays hidden from Claude thinking block."""
    result, _ = run_stream(
        [
            _chunk("chatcmpl-2b", "gpt-4.1", {"reasoning_content": "(prior reasoning summary unavailable)"}),
            _chunk("chatcmpl-2b", "gpt-4.1", {"content": "Answer"}),
        ],
        finish=False,
    )
    assert not any(e["type"] == "content_block_start" and e["content_block"]["type"] == "thinking" for e in result)
    assert result[0]["type"] == "message_start"
    assert result[1]["content_block"]["type"] == "text"
    assert result[2]["delta"]["text"] == "Answer"


def test_resp_placeholder_only_content_with_finish_still_stops():
    """translator-resp-openai-to-claude: placeholder-only content bundled with finish_reason still emits the stop event (#8081)."""
    result, _ = run_stream(
        [
            _chunk("chatcmpl-2c", "gpt-4.1", {"content": "Answer"}),
            _chunk(
                "chatcmpl-2c",
                "gpt-4.1",
                {"content": "(prior reasoning summary unavailable)"},
                "stop",
                {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
            ),
        ],
        finish=False,
    )
    assert "prior reasoning summary unavailable" not in stream_text_of(result)
    md = message_delta(result)
    assert md is not None
    assert md["delta"]["stop_reason"] == "end_turn"
    assert any(e["type"] == "message_stop" for e in result)


def test_resp_multichunk_whitespace_preserved():
    """translator-resp-openai-to-claude: multi-chunk content passes through byte-identical, boundary whitespace preserved (#8162)."""
    result, _ = run_stream(
        [
            _chunk("chatcmpl-space1", "gpt-4.1", {"content": "Hello, "}),
            _chunk("chatcmpl-space1", "gpt-4.1", {"content": "world."}),
            _chunk("chatcmpl-space1", "gpt-4.1", {"content": " Bye."}),
            _chunk("chatcmpl-space1", "gpt-4.1", {}, "stop", {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}),
        ],
        finish=False,
    )
    deltas = [e["delta"]["text"] for e in result if e["type"] == "content_block_delta" and e["delta"]["type"] == "text_delta"]
    assert deltas == ["Hello, ", "world.", " Bye."]
    assert "".join(deltas) == "Hello, world. Bye."


def test_resp_tool_calls_keep_cache_usage():
    """translator-resp-openai-to-claude: OpenAI stream: tool calls ... keep cache usage.

    The Claude OAuth prefix stripping (proxy_read_file -> read_file) is not ported: the name
    stays as sent. Arguments and usage assertions are kept."""
    result, _ = run_stream(
        [
            _chunk(
                "chatcmpl-3",
                "gpt-4.1",
                {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "proxy_read_file", "arguments": '{"path":'}}]},
            ),
            _chunk(
                "chatcmpl-3",
                "gpt-4.1",
                {"tool_calls": [{"index": 0, "function": {"arguments": '"/tmp/a"}'}}]},
                "tool_calls",
                {
                    "prompt_tokens": 10,
                    "completion_tokens": 4,
                    "total_tokens": 14,
                    "prompt_tokens_details": {"cached_tokens": 2, "cache_creation_tokens": 1},
                },
            ),
        ],
        finish=False,
    )
    assert result[1]["content_block"]["name"] == "proxy_read_file"
    assert result[2]["delta"]["partial_json"] == '{"path":'
    assert result[3]["delta"]["partial_json"] == '"/tmp/a"}'
    assert result[5]["delta"]["stop_reason"] == "tool_use"
    assert result[5]["usage"]["input_tokens"] == 7
    assert result[5]["usage"]["output_tokens"] == 4
    assert result[5]["usage"]["cache_read_input_tokens"] == 2
    assert result[5]["usage"]["cache_creation_input_tokens"] == 1


def test_resp_two_finish_chunks_emit_finish_once():
    """translator-resp-openai-to-claude: OpenAI stream: two finish_reason chunks emit finish events exactly once (#2279)."""
    usage = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    result, _ = run_stream(
        [
            _chunk(
                "chatcmpl-4",
                "gpt-4.1",
                {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"/tmp/a"}'}}]},
                "tool_calls",
                usage,
            ),
            _chunk("chatcmpl-4", "gpt-4.1", {}, "tool_calls", usage),
        ],
        finish=False,
    )
    assert sum(1 for e in result if e["type"] == "content_block_stop") == 1
    assert sum(1 for e in result if e["type"] == "message_delta") == 1
    assert sum(1 for e in result if e["type"] == "message_stop") == 1


def test_resp_non_stream_thinking_text_tool_use():
    """translator-resp-openai-to-claude: OpenAI non-stream: chat completion becomes Claude message with thinking and tool_use."""
    result = openai_to_claude_response(
        {
            "id": "chatcmpl-ns",
            "object": "chat.completion",
            "model": "gpt-4.1",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Think first",
                        "content": "Final answer",
                        "tool_calls": [
                            {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "/tmp/a"})}}
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        },
        "",
    )
    assert result["type"] == "message"
    assert result["model"] == "gpt-4.1"
    assert result["content"][0] == {"type": "thinking", "thinking": "Think first", "signature": ""}
    assert result["content"][1] == {"type": "text", "text": "Final answer"}
    assert result["content"][2]["type"] == "tool_use"
    assert result["content"][2]["name"] == "read_file"
    assert result["content"][2]["input"] == {"path": "/tmp/a"}
    assert result["stop_reason"] == "tool_use"
    assert result["usage"] == {"input_tokens": 5, "output_tokens": 3}


def test_resp_xml_invoke_becomes_tool_use_at_finish():
    """translator-resp-openai-to-claude: OpenAI stream: XML <invoke> block in content becomes tool_use at finish."""
    result, _ = run_stream(
        [
            _chunk("chatcmpl-xml1", "dracarys", {"content": '<invoke name="Bash"><parameter name="command" string="true">ls -la</parameter></invoke>'}),
            _chunk("chatcmpl-xml1", "dracarys", {}, "stop", {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}),
        ],
        finish=False,
    )
    assert result[0]["type"] == "message_start"
    starts = stream_tool_use_starts(result)
    assert starts
    assert starts[0]["content_block"]["name"] == "Bash"
    assert starts[0]["content_block"]["input"] == {"command": "ls -la"}
    assert any(e["type"] == "content_block_stop" for e in result)
    assert message_delta(result)["delta"]["stop_reason"] == "tool_use"


def test_resp_xml_invoke_across_two_chunks():
    """translator-resp-openai-to-claude: OpenAI stream: XML invoke block across two streaming chunks."""
    result, s = run_stream(
        [
            _chunk("chatcmpl-xml2", "dracarys", {"content": '<invoke name="Read"><parameter name="file_path" string="true">/etc/'}),
            _chunk("chatcmpl-xml2", "dracarys", {"content": "hosts</parameter></invoke>"}),
            _chunk("chatcmpl-xml2", "dracarys", {}, "stop", {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}),
        ],
        finish=False,
    )
    assert s.xml_state["_xml_invoke_buffer"] == ""
    starts = stream_tool_use_starts(result)
    assert starts
    assert starts[0]["content_block"]["name"] == "Read"
    assert starts[0]["content_block"]["input"] == {"file_path": "/etc/hosts"}


def test_resp_text_before_xml_block_emitted():
    """translator-resp-openai-to-claude: OpenAI stream: text before XML block is emitted as text content."""
    result, _ = run_stream(
        [
            _chunk("chatcmpl-xml3", "dracarys", {"content": 'Checking...<invoke name="Bash"><parameter name="command">date</parameter></invoke>'}),
            _chunk("chatcmpl-xml3", "dracarys", {"content": " Done."}),
            _chunk("chatcmpl-xml3", "dracarys", {}, "stop", {"prompt_tokens": 3, "completion_tokens": 8, "total_tokens": 11}),
        ],
        finish=False,
    )
    deltas = [e["delta"]["text"] for e in result if e["type"] == "content_block_delta" and e["delta"]["type"] == "text_delta"]
    assert deltas
    assert any("Checking..." in d for d in deltas)
    assert any("Done." in d for d in deltas)
    starts = stream_tool_use_starts(result)
    assert starts
    assert starts[0]["content_block"]["name"] == "Bash"
    assert starts[0]["content_block"]["input"] == {"command": "date"}


def test_resp_no_xml_behaves_normally():
    """translator-resp-openai-to-claude: OpenAI stream: no XML in content behaves normally."""
    result, _ = run_stream(
        [
            _chunk("chatcmpl-normal", "gpt-4.1", {"content": "Hello world"}),
            _chunk("chatcmpl-normal", "gpt-4.1", {}, "stop", {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}),
        ],
        finish=False,
    )
    assert result[1]["type"] == "content_block_start"
    assert result[2]["delta"]["text"] == "Hello world"
    assert result[3]["type"] == "content_block_stop"
    assert result[4]["type"] == "message_delta"
    assert result[4]["delta"]["stop_reason"] == "end_turn"


def test_resp_null_chunk_ignored():
    """translator-resp-openai-to-claude: OpenAI stream: null chunk is ignored (feed(None))."""
    assert OpenAIToClaudeStream("").feed(None) == []


def test_resp_reasoning_only_adaptive_relayed_as_thinking():
    """translator-resp-openai-to-claude: reasoning-only response with thinking:{type:adaptive} is relayed as a thinking block."""
    result, _ = run_stream(
        [
            _chunk("chatcmpl-adaptive-502", "glm-5.2", {"reasoning_content": "Compacting context..."}),
            _chunk("chatcmpl-adaptive-502", "glm-5.2", {}, "stop", {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105}),
        ],
        options={"requested_thinking": True},
        finish=False,
    )
    assert [e for e in result if (e.get("content_block") or {}).get("type") == "thinking"]
    deltas = [e for e in result if (e.get("delta") or {}).get("type") == "thinking_delta"]
    assert deltas[0]["delta"]["thinking"] == "Compacting context..."
    assert [e for e in result if e["type"] == "message_delta"][0]["delta"]["stop_reason"] == "end_turn"


# ═════════════════════════════════════════════════════════════════════════
# translator-resp-dsml-integration.test.ts
# ═════════════════════════════════════════════════════════════════════════
STREAM_FW = "｜"
DSML_STRAY = f"</{STREAM_FW}DSML{STREAM_FW}parameter>\n</{STREAM_FW}DSML{STREAM_FW}invoke>\n</{STREAM_FW}DSML{STREAM_FW}tool_calls>"


def _dsml_run(cid, content, finish_reason):
    result, _ = run_stream(
        [
            _chunk(cid, "deepseek-v4-flash", {"content": content}),
            _chunk(cid, "deepseek-v4-flash", {}, finish_reason, {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}),
        ],
        finish=False,
    )
    return result


def test_stream_dsml_stray_closing_markers_stripped():
    """dsml-integration: translator strips stray DSML closing markers from content delta."""
    text = stream_text_of(_dsml_run("chatcmpl-dsml-stray", DSML_STRAY, "stop"))
    assert "DSML" not in text
    assert STREAM_FW not in text


def test_dsml_echoed_preamble_kept_trailing_closers_stripped():
    """dsml-integration: translator keeps echoed preamble and strips only trailing DSML closers."""
    echo = "# Harness CWD note\n\nsome echoed text.\n"
    text = stream_text_of(_dsml_run("chatcmpl-dsml-echo", echo + DSML_STRAY, "stop"))
    assert "# Harness CWD note" in text
    assert "DSML" not in text


def test_dsml_complete_block_becomes_tool_use():
    """dsml-integration: translator parses a complete DSML block into a tool_use block."""
    block = f"<{STREAM_FW}DSML{STREAM_FW}:Read>\n<path>images/omniroute.png</path>\n</{STREAM_FW}DSML{STREAM_FW}:Read>"
    result = _dsml_run("chatcmpl-dsml-complete", block, "tool_calls")
    assert "DSML" not in stream_text_of(result)
    starts = stream_tool_use_starts(result)
    assert starts
    assert starts[0]["content_block"]["name"] == "Read"


# ═════════════════════════════════════════════════════════════════════════
# text-tool-call-parsing.test.ts (openai-to-claude parts; the Gemini case is not ported)
# ═════════════════════════════════════════════════════════════════════════
def _pending_after(content):
    s = OpenAIToClaudeStream("")
    s.feed({"choices": [{"delta": {"content": content}, "finish_reason": "stop"}]})
    return s.pending_xml_tool_calls


def test_text_tool_call_json_block():
    """text-tool-call-parsing: parses <tool_call> JSON blocks in OpenAI content text."""
    pending = _pending_after('<tool_call>{"name":"Write","arguments":{"file_path":"/tmp/test.txt","content":"hello"}}</tool_call>')
    assert len(pending) == 1
    assert pending[0]["name"] == "Write"
    assert pending[0]["args"]["file_path"] == "/tmp/test.txt"


def test_text_tool_call_name_json():
    """text-tool-call-parsing: parses TOOL_CALL Name: JSON blocks in OpenAI content text."""
    pending = _pending_after('TOOL_CALL Read: {"file_path":"/home/ubuntu/codeatlas-mcp-server/SECURITY.md"}')
    assert len(pending) == 1
    assert pending[0]["name"] == "Read"
    assert pending[0]["args"]["file_path"] == "/home/ubuntu/codeatlas-mcp-server/SECURITY.md"


def test_text_tool_call_xml_invoke():
    """text-tool-call-parsing: parses standard XML <invoke> blocks in OpenAI content text."""
    pending = _pending_after('<invoke name="Bash"><parameter name="command">ls -la</parameter></invoke>')
    assert len(pending) == 1
    assert pending[0]["name"] == "Bash"
    assert pending[0]["args"]["command"] == "ls -la"


# ═════════════════════════════════════════════════════════════════════════
# gemini-malformed-function-call-finish-reason-2462.test.ts (openai-to-claude parts only)
# The Gemini->OpenAI hop is not ported: the OpenAI chunks below are the ones
# gemini-to-openai.ts:909-960 emits (text, a synthesized "malformed_tool_call" tool call,
# finish_reason "tool_calls"), fed to the OpenAI->Claude stream as runGeminiToClaude does.
# The direct Gemini->Claude cases and the geminiToOpenAIResponse-only cases are not ported.
# ═════════════════════════════════════════════════════════════════════════
def _gemini_hub_chunks(text, finish_reason, malformed=None):
    base = {"id": "chatcmpl-test-msg", "object": "chat.completion.chunk", "model": "gemini-2.5-pro"}
    chunks = [{**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]}]
    if malformed:
        chunks.append(
            {
                **base,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "malformed_tool_call-1",
                                    "type": "function",
                                    "function": {"name": "malformed_tool_call", "arguments": json.dumps({"error": malformed, "message": None})},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            }
        )
    chunks.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]})
    return chunks


@pytest.mark.parametrize("reason", ["MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL"])
def test_2462_malformed_function_call_not_clean_end_turn(reason):
    """gemini-malformed-2462: Gemini MALFORMED_FUNCTION_CALL / UNEXPECTED_TOOL_CALL does not surface as a clean Claude end_turn."""
    events, _ = run_stream(_gemini_hub_chunks("partial text", "tool_calls", malformed=reason))
    md = message_delta(events)
    assert md is not None
    assert md["delta"]["stop_reason"] != "end_turn"


@pytest.mark.parametrize("raw", ["malformed_function_call", "unexpected_tool_call"])
def test_2462_raw_abort_finish_reason_not_end_turn(raw):
    """gemini-malformed-2462: the raw abort finish_reason (isAbortFinishReason, the openai->claude hub step) is not end_turn."""
    events, _ = run_stream(_gemini_hub_chunks("partial text", raw))
    assert message_delta(events)["delta"]["stop_reason"] != "end_turn"


def test_2462_clean_stop_still_end_turn():
    """gemini-malformed-2462: Gemini clean STOP still maps to Claude end_turn (no regression)."""
    events, _ = run_stream(_gemini_hub_chunks("All done.", "stop"))
    assert message_delta(events)["delta"]["stop_reason"] == "end_turn"


# ═════════════════════════════════════════════════════════════════════════
# malformed-tool-call-arguments-classification.test.ts
# (only the translateNonStreamingResponse(OPENAI -> CLAUDE) parts; the route, breaker,
#  combo and lockout cases need OmniRoute's HTTP pipeline and are not ported)
# ═════════════════════════════════════════════════════════════════════════
CLIENT_TOOLS = [
    {
        "name": "Read",
        "description": "read a file",
        "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]},
    },
    {
        "name": "Bash",
        "description": "run a command",
        "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
    },
]


def _tool_call_completion(calls):
    return {
        "id": "chatcmpl-malformed",
        "object": "chat.completion",
        "model": "o3-mini",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": f"call_{i}", "type": "function", "function": {"name": c["name"], "arguments": c["args"]}}
                        for i, c in enumerate(calls)
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


def _translate(calls, with_schemas=False):
    return openai_to_claude_response(_tool_call_completion(calls), "", options={"client_tools": CLIENT_TOOLS} if with_schemas else None)


def _assert_malformed(fn):
    with pytest.raises(MalformedToolCallArgumentsError) as info:
        fn()
    assert str(info.value) == "Tool-call arguments must be a JSON object"
    assert info.value.code == "malformed_tool_call_arguments"


MALFORMED_ARGS = [
    ('the literal "null"', "null"),
    ("a JSON number", "42"),
    ("a JSON boolean", "true"),
    ("a JSON string", '"ls"'),
    ("an empty JSON array", "[]"),
    ("a JSON array", '[{"command":"ls"}]'),
    ("whitespace only", " \n\t"),
    ("unparseable text", "{not json"),
    ("a truncated object", '{"command":"ls'),
    ("a non-string array", [{"command": "ls"}]),
    ("a non-string number", 5),
    ("a non-string true", True),
]


@pytest.mark.parametrize("label,args", MALFORMED_ARGS, ids=[m[0] for m in MALFORMED_ARGS])
def test_malformed_tool_arguments_rejected(label, args):
    """malformed-tool-call-arguments: tool arguments that are <label> are rejected with malformed_tool_call_arguments."""
    _assert_malformed(lambda: _translate([{"name": "Bash", "args": args}]))


VALID_ARGS = [
    ("a JSON object string", '{"command":"ls"}', {"command": "ls"}),
    ("a non-string object", {"command": "ls"}, {"command": "ls"}),
    ("a non-string 0", 0, {}),
    ("a non-string false", False, {}),
]


@pytest.mark.parametrize("label,args,expected", VALID_ARGS, ids=[v[0] for v in VALID_ARGS])
def test_valid_tool_arguments_translate(label, args, expected):
    """malformed-tool-call-arguments: tool arguments that are <label> still translate to a tool_use input."""
    out = _translate([{"name": "Bash", "args": args}])
    tool_use = next(b for b in out["content"] if b["type"] == "tool_use")
    assert tool_use["input"] == expected
    assert out["stop_reason"] == "tool_use"


def test_one_malformed_call_rejects_whole_response():
    """malformed-tool-call-arguments: one malformed call rejects the whole response, in either position."""
    valid = {"name": "Read", "args": '{"file_path":"/a"}'}
    malformed = {"name": "Bash", "args": "[1]"}
    _assert_malformed(lambda: _translate([valid, malformed]))
    _assert_malformed(lambda: _translate([malformed, valid]))


def test_several_valid_calls_keep_order():
    """malformed-tool-call-arguments: several valid tool calls keep their order, inputs and tool_use stop reason."""
    out = _translate([{"name": "Bash", "args": '{"command":"ls"}'}, {"name": "Read", "args": '{"file_path":"/a"}'}])
    assert [[b["name"], b["input"]] for b in out["content"] if b["type"] == "tool_use"] == [
        ["Bash", {"command": "ls"}],
        ["Read", {"file_path": "/a"}],
    ]
    assert out["stop_reason"] == "tool_use"


def test_read_shim_normalizes_valid_never_runs_on_malformed():
    """malformed-tool-call-arguments: the Read shim still normalizes a valid call and never runs on a malformed one."""
    alias = _translate([{"name": "Read", "args": '{"path":"/tmp/a.txt"}'}], True)
    assert next(b for b in alias["content"] if b["type"] == "tool_use")["input"] == {"file_path": "/tmp/a.txt"}
    for args in ['{"file_path":"/tmp/a', "[]", "null"]:
        _assert_malformed(lambda args=args: _translate([{"name": "Read", "args": args}], True))


# ═════════════════════════════════════════════════════════════════════════
# tests/fixtures/translation/sse-chunk-sequences.json
# ═════════════════════════════════════════════════════════════════════════
def _load_sse_sequences():
    with open(FIXTURES_DIR / "sse-chunk-sequences.json", encoding="utf-8") as fh:
        return json.load(fh)


SSE_SEQUENCES = _load_sse_sequences()


@pytest.mark.parametrize("case", SSE_SEQUENCES, ids=[c["name"] for c in SSE_SEQUENCES])
def test_fixture_sse_chunk_sequences(case):
    """fixture sse-chunk-sequences.json: feed each data: JSON chunk, finish() on [DONE]; text equals expectedText."""
    s = OpenAIToClaudeStream("")
    events = []
    done = False
    for raw in case["chunks"]:
        for line in raw.splitlines():
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":
                events.extend(s.finish())
                done = True
            else:
                events.extend(s.feed(json.loads(payload)))
    assert done
    assert stream_text_of(events) == case["expectedText"]
    assert events[-1]["type"] == "message_stop"


# ═════════════════════════════════════════════════════════════════════════
# Own stream tests (not from OmniRoute)
# ═════════════════════════════════════════════════════════════════════════
def _assert_well_formed(events):
    """message_start first, message_stop last, every opened block closed once, indices unique."""
    assert events[0]["type"] == "message_start"
    assert events[-1]["type"] == "message_stop"
    assert sum(1 for e in events if e["type"] == "message_stop") == 1
    assert sum(1 for e in events if e["type"] == "message_delta") == 1
    opened = [e["index"] for e in events if e["type"] == "content_block_start"]
    closed = [e["index"] for e in events if e["type"] == "content_block_stop"]
    assert len(opened) == len(set(opened))
    assert sorted(opened) == sorted(closed)
    open_now: set[int] = set()
    for e in events:
        if e["type"] == "content_block_start":
            open_now.add(e["index"])
        elif e["type"] == "content_block_delta":
            assert e["index"] in open_now, "delta on a block that is not open"
        elif e["type"] == "content_block_stop":
            open_now.remove(e["index"])


@pytest.mark.parametrize(
    "text",
    [
        "Hello, world. Bye.",
        "Use `code` and ``double`` spans, a \\* escape,\n```python\nprint('x')\n```\nthen done.",
        "Lists:\n- one\n- two\n\n    indented code\n~~~\nfence\n~~~\n",
    ],
)
def test_own_text_fed_one_char_per_chunk(text):
    """Own: content streamed one character per chunk reassembles byte for byte, in one text block."""
    chunks = [_chunk("chatcmpl-own-1", "m", {"content": ch}) for ch in text]
    chunks.append(_chunk("chatcmpl-own-1", "m", {}, "stop", {"prompt_tokens": 1, "completion_tokens": len(text)}))
    s = OpenAIToClaudeStream("client-model")
    events = []
    for c in chunks:
        out = s.feed(c)
        assert isinstance(out, list)
        events.extend(out)
    assert s.finish() == []  # finish already emitted on the usage-carrying finish chunk
    assert stream_text_of(events) == text
    _assert_well_formed(events)
    starts = [e for e in events if e["type"] == "content_block_start"]
    assert len(starts) == 1 and starts[0]["content_block"]["type"] == "text"
    assert events[0]["message"]["model"] == "client-model"
    assert message_delta(events)["delta"]["stop_reason"] == "end_turn"


def test_own_reasoning_then_text_one_char_per_chunk():
    """Own: reasoning then content, each one character per chunk: one thinking block then one text block."""
    reasoning, answer = "Let me think.", "The answer is 42."
    chunks = [_chunk("chatcmpl-own-2", "m", {"reasoning_content": ch}) for ch in reasoning]
    chunks += [_chunk("chatcmpl-own-2", "m", {"content": ch}) for ch in answer]
    chunks.append(_chunk("chatcmpl-own-2", "m", {}, "stop"))
    events, _ = run_stream(chunks)
    assert thinking_of(events) == reasoning
    assert stream_text_of(events) == answer
    assert _block_starts(events) == [(0, "thinking"), (1, "text")]
    _assert_well_formed(events)


@pytest.mark.parametrize("piece", [1, 2, 3, 7])
def test_own_tool_call_arguments_split_across_chunks(piece):
    """Own: tool-call argument deltas split across many chunks; the concatenated partial_json parses to the full input."""
    full_input = {"command": "grep -rn \"needle\" src/", "timeout": 30, "nested": {"a": [1, 2, {"b": "é ü 漢"}]}}
    raw = json.dumps(full_input, ensure_ascii=False)
    parts = [raw[i : i + piece] for i in range(0, len(raw), piece)]
    chunks = [tool_chunk([{"index": 0, "id": "call_split", "type": "function", "function": {"name": "Bash", "arguments": ""}}])]
    chunks += [tool_chunk([{"index": 0, "function": {"arguments": p}}]) for p in parts]
    chunks.append(tool_chunk([], "tool_calls"))
    events, s = run_stream(chunks)
    starts = stream_tool_use_starts(events)
    assert len(starts) == 1
    assert starts[0]["content_block"] == {"type": "tool_use", "id": "call_split", "name": "Bash", "input": {}}
    assert json.loads(input_json_by_block(events)[starts[0]["index"]]) == full_input
    assert s.tool_calls[0].arg_buffer == raw
    assert message_delta(events)["delta"]["stop_reason"] == "tool_use"
    _assert_well_formed(events)


def test_own_two_parallel_tool_calls_interleaved_split_args():
    """Own: two parallel tool calls whose argument fragments interleave across chunks stay separate."""
    a = json.dumps({"command": "ls -la /tmp"})
    b = json.dumps({"pattern": "TODO", "path": "src"})
    chunks = [
        tool_chunk(
            [
                {"index": 0, "id": "call_a", "function": {"name": "Bash", "arguments": ""}},
                {"index": 1, "id": "call_b", "function": {"name": "Grep", "arguments": ""}},
            ]
        )
    ]
    for i in range(0, max(len(a), len(b)), 4):
        frags = []
        if a[i : i + 4]:
            frags.append({"index": 0, "function": {"arguments": a[i : i + 4]}})
        if b[i : i + 4]:
            frags.append({"index": 1, "function": {"arguments": b[i : i + 4]}})
        chunks.append(tool_chunk(frags))
    chunks.append(tool_chunk([], "tool_calls"))
    events, _ = run_stream(chunks)
    starts = stream_tool_use_starts(events)
    assert [s["content_block"]["id"] for s in starts] == ["call_a", "call_b"]
    args = input_json_by_block(events)
    assert json.loads(args[starts[0]["index"]]) == json.loads(a)
    assert json.loads(args[starts[1]["index"]]) == json.loads(b)
    _assert_well_formed(events)


def test_own_text_then_split_tool_call_closes_text_first():
    """Own: text followed by a split tool call: the text block closes before the tool_use opens."""
    chunks = [_chunk("chatcmpl-own-3", "m", {"content": "I'll list "}), _chunk("chatcmpl-own-3", "m", {"content": "the files."})]
    chunks += [
        tool_chunk([{"index": 0, "id": "call_ls", "function": {"name": "Bash", "arguments": '{"comm'}}]),
        tool_chunk([{"index": 0, "function": {"arguments": 'and":"ls"}'}}]),
        tool_chunk([], "tool_calls"),
    ]
    events, _ = run_stream(chunks)
    assert stream_text_of(events) == "I'll list the files."
    assert _block_starts(events) == [(0, "text"), (1, "tool_use")]
    text_stop = next(i for i, e in enumerate(events) if e["type"] == "content_block_stop" and e["index"] == 0)
    tool_start = next(i for i, e in enumerate(events) if e["type"] == "content_block_start" and e["index"] == 1)
    assert text_stop < tool_start
    assert json.loads(input_json_by_block(events)[1]) == {"command": "ls"}
    _assert_well_formed(events)


def test_own_finish_without_finish_reason_default_closes_turn():
    """Own: finish() with no [DONE]/finish_reason: default closes the turn with end_turn and sets truncated."""
    events, s = run_stream([_chunk("chatcmpl-own-4", "m", {"content": "Partial"}), _chunk("chatcmpl-own-4", "m", {"content": " answer"})])
    assert stream_text_of(events) == "Partial answer"
    assert not any(e["type"] == "error" for e in events)
    assert message_delta(events)["delta"]["stop_reason"] == "end_turn"
    _assert_well_formed(events)
    assert s.truncated is True
    assert s.upstream_error is None
    assert s.finish() == []  # idempotent


def test_own_finish_without_finish_reason_default_with_tool_call():
    """Own: default truncated finish with an open tool call closes it and reports tool_use."""
    events, s = run_stream(
        [
            tool_chunk([{"index": 0, "id": "call_t", "function": {"name": "Bash", "arguments": '{"command":'}}]),
            tool_chunk([{"index": 0, "function": {"arguments": '"ls"}'}}]),
        ]
    )
    starts = stream_tool_use_starts(events)
    assert len(starts) == 1
    assert json.loads(input_json_by_block(events)[starts[0]["index"]]) == {"command": "ls"}
    assert message_delta(events)["delta"]["stop_reason"] == "tool_use"
    assert s.truncated is True
    _assert_well_formed(events)


def test_own_finish_on_fresh_stream_default():
    """Own: default finish() on a stream that received nothing emits a complete empty message."""
    s = OpenAIToClaudeStream("client-model")
    events = s.finish()
    assert types_of(events) == ["message_start", "message_delta", "message_stop"]
    assert events[0]["message"]["model"] == "client-model"
    assert s.truncated is True
    assert s.finish() == []


def test_own_finish_without_finish_reason_error_option():
    """Own: error_on_truncated_stream=True: blocks closed, error event last, no message_delta/stop."""
    s = OpenAIToClaudeStream("", options={"error_on_truncated_stream": True})
    events = []
    events += s.feed(_chunk("chatcmpl-own-5", "m", {"reasoning_content": "hmm"}))
    events += s.feed(_chunk("chatcmpl-own-5", "m", {"content": "Partial"}))
    flushed = s.finish()
    events += flushed
    assert flushed[-1] == {"type": "error", "error": {"type": "api_error", "message": "Upstream stream ended without a terminal marker"}}
    assert "message_delta" not in types_of(events) and "message_stop" not in types_of(events)
    opened = [e["index"] for e in events if e["type"] == "content_block_start"]
    closed = [e["index"] for e in events if e["type"] == "content_block_stop"]
    assert sorted(opened) == sorted(closed) == [0, 1]
    assert s.truncated is True
    assert s.upstream_error["code"] == "stream_early_eof"
    assert s.finish() == []


def test_own_finish_after_finish_reason_is_not_truncated():
    """Own: a finish_reason followed by finish() (no usage) is a normal end: not truncated, no error even with the option."""
    events, s = run_stream(
        [_chunk("chatcmpl-own-6", "m", {"content": "ok"}), _chunk("chatcmpl-own-6", "m", {}, "length")],
        options={"error_on_truncated_stream": True},
    )
    assert message_delta(events)["delta"]["stop_reason"] == "max_tokens"
    assert s.truncated is False
    assert s.upstream_error is None
    _assert_well_formed(events)


def test_own_model_argument_wins_over_upstream():
    """Own: the constructor model is reported in message_start; empty model keeps the upstream one."""
    events, _ = run_stream([_chunk("chatcmpl-own-7", "upstream-x", {"content": "a"}, "stop")], model="claude-sonnet")
    assert events[0]["message"]["model"] == "claude-sonnet"
    events, _ = run_stream([_chunk("chatcmpl-own-7", "upstream-x", {"content": "a"}, "stop")])
    assert events[0]["message"]["model"] == "upstream-x"
    # A stripped id shorter than 8 characters is replaced; a longer one is kept.
    assert events[0]["message"]["id"].startswith("msg_")
    events, _ = run_stream([_chunk("chatcmpl-abcdefgh12", "upstream-x", {"content": "a"}, "stop")])
    assert events[0]["message"]["id"] == "abcdefgh12"


# ══════════════════════════════════════════════════════════════════════════
# Response helpers and their wiring (xml/dsml/dots tool calls, think tags, shims, markdown boundary…)
# ══════════════════════════════════════════════════════════════════════════
# ── shared stream helpers ────────────────────────────────────────────────
def run_chunks(stream: OpenAIToClaudeStream, chunks: list[Any], flush: bool = False) -> list[dict]:
    events: list[dict] = []
    for chunk in chunks:
        events.extend(stream.feed(chunk))
    if flush:
        events.extend(stream.finish())
    return events


def text_deltas(events: list[dict]) -> list[str]:
    return [
        e["delta"].get("text", "")
        for e in events
        if e.get("type") == "content_block_delta" and e.get("delta", {}).get("type") == "text_delta"
    ]


def text_of(events: list[dict]) -> str:
    return "".join(text_deltas(events))


def tool_use_starts(events: list[dict]) -> list[dict]:
    return [
        e
        for e in events
        if e.get("type") == "content_block_start" and e.get("content_block", {}).get("type") == "tool_use"
    ]


def input_json_deltas(events: list[dict]) -> list[dict]:
    return [
        e for e in events if e.get("type") == "content_block_delta" and e.get("delta", {}).get("type") == "input_json_delta"
    ]


def block_shape(events: list[dict]) -> list[list[Any]]:
    out = []
    for e in events:
        cb = e.get("content_block") or {}
        delta = e.get("delta") or {}
        out.append([e["type"], cb.get("type") or delta.get("type")])
    return out


# ═════════════════════════════════════════════════════════════════════════
# xml-tool-calls.test.ts
# ═════════════════════════════════════════════════════════════════════════
def test_xml_complete_mixed_tool_formats_preserve_text_and_order():
    """xml-tool-calls.test.ts: complete mixed tool formats preserve text and tool order"""
    result = extract_xml_invoke_blocks(
        'before<invoke name="first"><parameter name="x"> value </parameter></invoke>'
        '<tool_call>{"tool_name":"second","parameters":{"count":2}}</tool_call>'
        'TOOL_CALL third: {"nested":{"text":"brace } and \\"quote\\""}}after',
        {},
    )
    assert result["cleaned"] == "beforeafter"
    assert [{"name": tc["name"], "args": tc["args"]} for tc in result["tool_calls"]] == [
        {"name": "first", "args": {"x": "value"}},
        {"name": "second", "args": {"count": 2}},
        {"name": "third", "args": {"nested": {"text": 'brace } and "quote"'}}},
    ]
    assert re.fullmatch(r"toolu_xml_\d+_0", result["tool_calls"][0]["id"])
    assert re.fullmatch(r"toolu_txt_\d+_2", result["tool_calls"][2]["id"])


@pytest.mark.parametrize(
    "first,second",
    [
        ('<invoke name="tool"><parameter name="x">', "v</parameter></invoke>tail"),
        ('<tool_call>{"name":"tool","arguments":', '{"x":"v"}}</tool_call>tail'),
        ('TOOL_CALL tool: {"x":', '"v"}tail'),
    ],
)
def test_xml_incomplete_bodies_buffered_and_consumed_once(first, second):
    """xml-tool-calls.test.ts: incomplete bodies are buffered and consumed once on the next chunk"""
    state: dict = {}
    assert extract_xml_invoke_blocks("prefix" + first, state) == {"cleaned": "prefix", "tool_calls": []}
    assert state["_xml_invoke_buffer"] == first
    result = extract_xml_invoke_blocks(second, state)
    assert result["cleaned"] == "tail"
    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0]["args"] == {"x": "v"}
    assert state["_xml_invoke_buffer"] == ""


def test_xml_malformed_json_visible_and_string_arguments_decoded():
    """xml-tool-calls.test.ts: malformed complete JSON remains visible and string arguments are decoded"""
    malformed = "<tool_call>{bad}</tool_call> TOOL_CALL bad: {bad}"
    assert extract_xml_invoke_blocks(malformed, {}) == {"cleaned": malformed, "tool_calls": []}
    payload = json.dumps({"name": "tool", "arguments": json.dumps({"flag": True})})
    result = extract_xml_invoke_blocks(f"<tool_call>{payload}</tool_call>", {})
    assert result["tool_calls"][0]["args"] == {"flag": True}


# ═════════════════════════════════════════════════════════════════════════
# dsml-tool-calls.test.ts
# ═════════════════════════════════════════════════════════════════════════
FW = "\uff5c"


def test_dsml_complete_block_becomes_tool_call():
    """dsml-tool-calls.test.ts: complete <｜DSML｜:Tool>...</｜DSML｜:Tool> becomes a tool call"""
    content = f"<{FW}DSML{FW}:Read>\n<path>images/omniroute.png</path>\n</{FW}DSML{FW}:Read>"
    result = parse_dsml_tool_calls(content)
    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0]["function"]["name"] == "Read"
    assert json.loads(result["tool_calls"][0]["function"]["arguments"]) == {"path": "images/omniroute.png"}
    assert result["content"].strip() == ""


def test_dsml_stray_closing_markers_stripped():
    """dsml-tool-calls.test.ts: stray closing DSML markers are stripped from content"""
    content = f"</{FW}DSML{FW}parameter>\n</{FW}DSML{FW}invoke>\n</{FW}DSML{FW}tool_calls>"
    result = parse_dsml_tool_calls(content)
    assert len(result["tool_calls"]) == 0
    assert result["content"].strip() == ""


def test_dsml_mixed_ascii_and_dsml_closers_stripped():
    """dsml-tool-calls.test.ts: mixed ASCII + DSML closing markers are stripped"""
    content = f"</parameter>\n</invoke>\n</{FW}DSML{FW}tool_calls>"
    result = parse_dsml_tool_calls(content)
    assert len(result["tool_calls"]) == 0
    assert result["content"].strip() == ""


def test_dsml_closers_after_echoed_prompt_removed():
    """dsml-tool-calls.test.ts: closing markers trailing an echoed prompt are removed"""
    echo = "# Harness CWD note\n\nsome echoed text.\n"
    content = f"{echo}</{FW}DSML{FW}parameter>\n</{FW}DSML{FW}invoke>\n</{FW}DSML{FW}tool_calls>"
    result = parse_dsml_tool_calls(content)
    assert len(result["tool_calls"]) == 0
    assert result["content"] == echo
    assert "DSML" not in result["content"]


def test_dsml_no_markers_passes_through():
    """dsml-tool-calls.test.ts: content with no DSML markers passes through unchanged"""
    content = "Hello, this is a normal response with no markers."
    result = parse_dsml_tool_calls(content)
    assert len(result["tool_calls"]) == 0
    assert result["content"] == content


def test_dsml_partial_opener_held_back():
    """dsml-tool-calls.test.ts: partial opening marker at the tail is held back (streaming-safe)"""
    content = f"normal text <{FW}DSML{FW}:Wri"
    result = parse_dsml_tool_calls(content)
    assert len(result["tool_calls"]) == 0
    assert result["content"] == "normal text "
    assert result["holdback"] == "<" + FW + "DSML" + FW + ":Wri"


# ═════════════════════════════════════════════════════════════════════════
# dots-tool-calls.test.ts
# ═════════════════════════════════════════════════════════════════════════
DOTS_JSON_BLOCK = '<dots_function_call>{"name":"search","arguments":{"query":"tables"}}</dots_function_call>'
DOTS_INVOKE_BLOCK = (
    '<dots_function_call><invoke name="get_weather"><parameter name="city">Boston</parameter></invoke>'
    "</dots_function_call>"
)


def test_dots_has_dots_tool_calls():
    """dots-tool-calls.test.ts: hasDotsToolCalls: detects <dots_function_call>"""
    assert has_dots_tool_calls('<dots_function_call>{"name":"x","arguments":{}}</dots_function_call>') is True
    assert has_dots_tool_calls("hello world") is False


def test_dots_pure_json_fallback():
    """dots-tool-calls.test.ts: pure JSON fallback becomes tool call"""
    result = parse_dots_tool_calls(DOTS_JSON_BLOCK)
    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0]["function"]["name"] == "search"
    assert json.loads(result["tool_calls"][0]["function"]["arguments"]) == {"query": "tables"}
    assert result["content"].strip() == ""


def test_dots_structured_invoke_with_parameters():
    """dots-tool-calls.test.ts: structured invoke with parameters"""
    content = """<dots_function_call>
  <invoke name="get_current_weather">
    <parameter name="city">Boston</parameter>
    <parameter name="unit">celsius</parameter>
  </invoke>
</dots_function_call>"""
    result = parse_dots_tool_calls(content)
    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0]["function"]["name"] == "get_current_weather"
    assert json.loads(result["tool_calls"][0]["function"]["arguments"]) == {"city": "Boston", "unit": "celsius"}
    assert result["content"].strip() == ""


def test_dots_multiple_calls_in_order():
    """dots-tool-calls.test.ts: multiple calls in order"""
    content = (
        '<dots_function_call>{"name":"a","arguments":{"x":1}}</dots_function_call>'
        '<dots_function_call>{"name":"b","arguments":{"y":2}}</dots_function_call>'
    )
    result = parse_dots_tool_calls(content)
    assert [tc["function"]["name"] for tc in result["tool_calls"]] == ["a", "b"]


def test_dots_unknown_tool_stays_content():
    """dots-tool-calls.test.ts: unknown tool name stays as content"""
    content = '<dots_function_call>{"name":"unknown_tool","arguments":{}}</dots_function_call>'
    result = parse_dots_tool_calls(content, tools=[{"function": {"name": "known_tool"}}])
    assert len(result["tool_calls"]) == 0
    assert "unknown_tool" in result["content"]


def test_dots_malformed_unclosed_held_back():
    """dots-tool-calls.test.ts: malformed/unclosed kept as text"""
    content = '<dots_function_call>{"name":"broken"'
    result = parse_dots_tool_calls(content)
    assert len(result["tool_calls"]) == 0
    assert result["holdback"] == content
    assert result["content"].strip() == ""


def test_dots_best_effort_typing_without_schemas():
    """dots-tool-calls.test.ts: best-effort typing without schemas keeps scalars raw"""
    content = '<dots_function_call>{"name":"test","arguments":{"count":3,"active":true}}</dots_function_call>'
    result = parse_dots_tool_calls(content)
    assert len(result["tool_calls"]) == 1
    args = json.loads(result["tool_calls"][0]["function"]["arguments"])
    assert args["count"] == 3
    assert args["active"] is True


def test_dots_strip_blocks():
    """dots-tool-calls.test.ts: stripDotsToolCallBlocks: removes blocks"""
    result = strip_dots_tool_call_blocks('hello <dots_function_call>{"name":"x","arguments":{}}</dots_function_call> world')
    assert "dots_function_call" not in result
    assert "hello" in result
    assert "world" in result


def test_dots_anthropic_shaped_tools_are_declared():
    """dots-tool-calls.test.ts: Anthropic-shaped tools (name/input_schema) are declared tools"""
    result = parse_dots_tool_calls(
        DOTS_INVOKE_BLOCK,
        tools=[{"name": "get_weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}],
    )
    assert len(result["tool_calls"]) == 1
    assert result["tool_calls"][0]["function"]["name"] == "get_weather"
    assert json.loads(result["tool_calls"][0]["function"]["arguments"]) == {"city": "Boston"}
    assert result["content"] == ""


@pytest.mark.parametrize("tool", [{"name": "search"}, {"type": "function", "function": {"name": "search"}}])
def test_dots_declared_tool_without_schema_parses(tool):
    """dots-tool-calls.test.ts: a declared tool without any schema still parses"""
    result = parse_dots_tool_calls(DOTS_JSON_BLOCK, tools=[tool])
    assert len(result["tool_calls"]) == 1
    assert result["content"] == ""


def test_dots_tool_name_resolves_to_declared_spelling():
    """dots-tool-calls.test.ts: tool name resolves to the declared spelling"""
    result = parse_dots_tool_calls(DOTS_JSON_BLOCK, tools=[{"name": "Search"}])
    assert result["tool_calls"][0]["function"]["name"] == "Search"


def test_dots_input_schema_types_coerce_parameters():
    """dots-tool-calls.test.ts: Anthropic input_schema types coerce parameters"""
    block = (
        '<dots_function_call><invoke name="count"><parameter name="n">7</parameter>'
        '<parameter name="on">true</parameter></invoke></dots_function_call>'
    )
    result = parse_dots_tool_calls(
        block,
        tools=[
            {
                "name": "count",
                "input_schema": {"type": "object", "properties": {"n": {"type": "integer"}, "on": {"type": "boolean"}}},
            }
        ],
    )
    assert json.loads(result["tool_calls"][0]["function"]["arguments"]) == {"n": 7, "on": True}


def test_dots_unknown_tool_kept_verbatim_anthropic_shape():
    """dots-tool-calls.test.ts: unknown tool is kept verbatim for Anthropic-shaped tools too"""
    result = parse_dots_tool_calls(DOTS_JSON_BLOCK, tools=[{"name": "other"}])
    assert len(result["tool_calls"]) == 0
    assert result["content"] == DOTS_JSON_BLOCK


@pytest.mark.parametrize("partial", ["<", "<dots_func", "<dots_function_call", '<dots_function_call id="1"'])
def test_dots_trailing_partial_opener_held_back(partial):
    """dots-tool-calls.test.ts: a trailing partial opener is held back, not returned as content"""
    result = parse_dots_tool_calls(f"Hi {partial}")
    assert result["content"] == "Hi "
    assert result["holdback"] == partial
    assert len(result["tool_calls"]) == 0


@pytest.mark.parametrize("text", ["a < b", "<div>", "Hi <dots_functions>", "x <dotsy"])
def test_dots_text_that_cannot_start_opener_not_held(text):
    """dots-tool-calls.test.ts: text that cannot start an opener is not held back"""
    result = parse_dots_tool_calls(text)
    assert result["content"] == text
    assert result["holdback"] == ""


@pytest.mark.parametrize("text", ["Use <dots_function_call> to call tools.", "Hi <dots_func"])
def test_dots_final_parse_keeps_unclosed_as_content(text):
    """dots-tool-calls.test.ts: final parse keeps an unclosed block and a partial opener as content"""
    result = parse_dots_tool_calls(text, final=True)
    assert result["content"] == text
    assert result["holdback"] == ""


# ═════════════════════════════════════════════════════════════════════════
# dots-tool-calls-wired.test.ts (openai-to-claude stream; responseSanitizer parts skipped)
# ═════════════════════════════════════════════════════════════════════════
def run_dots_stream(client_tools: list, chunks: list[str]) -> list[dict]:
    """The TS ``runStream``: content chunks, then a finish chunk carrying usage."""
    stream = OpenAIToClaudeStream("gpt-test", options={"provider": "openai", "client_tools": client_tools})
    events: list[dict] = []
    for content in chunks:
        events.extend(
            stream.feed(
                {"id": "chatcmpl-dots", "model": "gpt-test", "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}]}
            )
        )
    events.extend(
        stream.feed(
            {
                "id": "chatcmpl-dots",
                "model": "gpt-test",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
            }
        )
    )
    return events


DOTS_TOOL_SHAPES = [
    ("OpenAI-shaped", [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]),
    ("Anthropic-shaped", [{"name": "get_weather", "input_schema": {"type": "object"}}]),
    ("schema-less", [{"name": "get_weather"}]),
]


@pytest.mark.parametrize("label,tools", DOTS_TOOL_SHAPES, ids=[s[0] for s in DOTS_TOOL_SHAPES])
def test_dots_wired_markup_becomes_tool_use_and_never_leaks(label, tools):
    """dots-tool-calls-wired.test.ts: Claude stream: dots markup becomes a tool_use with ${label} client tools and never leaks"""
    events = run_dots_stream(tools, [DOTS_INVOKE_BLOCK])
    assert len(tool_use_starts(events)) == 1
    assert tool_use_starts(events)[0]["content_block"]["name"] == "get_weather"
    assert text_of(events) == ""
    assert "dots_function_call" not in text_of(events)


def test_dots_wired_block_split_across_chunks():
    """dots-tool-calls-wired.test.ts: Claude stream: a dots block split across chunks is held back, then parsed"""
    events = run_dots_stream(
        DOTS_TOOL_SHAPES[1][1],
        [
            'Checking. <dots_function_call><invoke name="get_weather">',
            '<parameter name="city">Boston</parameter></invoke></dots_function_call>',
        ],
    )
    assert len(tool_use_starts(events)) == 1
    assert text_of(events) == "Checking. "


@pytest.mark.parametrize(
    "label,chunks",
    [
        ("mid-name", ["Hi <dots_func", "tion_call>" + DOTS_INVOKE_BLOCK[len("<dots_function_call>"):]]),
        ("before '>'", ["Hi <dots_function_call", DOTS_INVOKE_BLOCK[len("<dots_function_call"):]]),
    ],
)
def test_dots_wired_opener_split_never_leaks(label, chunks):
    """dots-tool-calls-wired.test.ts: Claude stream: an opener split ${label} across chunks never leaks markup"""
    events = run_dots_stream(DOTS_TOOL_SHAPES[1][1], chunks)
    assert len(tool_use_starts(events)) == 1
    assert text_of(events) == "Hi "


def test_dots_wired_partial_opener_released_at_end():
    """dots-tool-calls-wired.test.ts: Claude stream: a held-back partial opener is released when the stream ends"""
    assert text_of(run_dots_stream([], ["Compare a <dots_func"])) == "Compare a <dots_func"


def test_dots_wired_undeclared_tool_not_tool_use():
    """dots-tool-calls-wired.test.ts: Claude stream: dots markup for an undeclared tool is not turned into a tool_use"""
    events = run_dots_stream(
        [{"name": "other_tool"}], ['<dots_function_call>{"name":"get_weather","arguments":{}}</dots_function_call>']
    )
    assert len(tool_use_starts(events)) == 0


def test_dots_wired_unclosed_block_released_as_text():
    """dots-tool-calls-wired.test.ts: Claude stream: an unclosed dots block is released as text when the stream ends"""
    prose = "Use <dots_function_call> to call tools."
    assert text_of(run_dots_stream([], [prose])) == prose


@pytest.mark.parametrize("args", ['"city=Boston"', '"[1,2]"', "[1,2]", "42"])
def test_dots_wired_non_object_json_arguments_stay_text(args):
    """dots-tool-calls-wired.test.ts: Claude stream: JSON-fallback arguments that are not a JSON object stay as text, no throw"""
    block = f'<dots_function_call>{{"name":"get_weather","arguments":{args}}}</dots_function_call>'
    events = run_dots_stream([{"name": "get_weather"}], [block])
    assert len(tool_use_starts(events)) == 0
    assert text_of(events) == block


def test_dots_wired_string_arguments_holding_object_become_input():
    """dots-tool-calls-wired.test.ts: Claude stream: JSON-fallback string arguments holding a JSON object become the tool input"""
    block = '<dots_function_call>{"name":"get_weather","arguments":"{\\"city\\":\\"Boston\\"}"}</dots_function_call>'
    events = run_dots_stream([{"name": "get_weather"}], [block])
    assert len(tool_use_starts(events)) == 1
    assert tool_use_starts(events)[0]["content_block"]["input"] == {"city": "Boston"}
    assert text_of(events) == ""


# Analogues of the skipped «OpenAI sanitizer» cases on the Python non-streaming
# Claude path, whose text recovery (recover_text_tool_calls) runs the same parsers.
def test_dots_nonstream_analogue_markup_becomes_tool_use():
    """dots-tool-calls-wired.test.ts: analogue of «OpenAI sanitizer: dots markup in content becomes tool_calls»"""
    out = openai_to_claude_response(
        {
            "id": "chatcmpl-dots",
            "object": "chat.completion",
            "created": 1,
            "model": "gpt-test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": f"Sure. {DOTS_INVOKE_BLOCK}"}, "finish_reason": "stop"}],
        },
        "",
        options={"client_tools": [{"name": "get_weather"}]},
    )
    assert out["stop_reason"] == "tool_use"
    assert out["content"][0] == {"type": "text", "text": "Sure. "}
    tool = [b for b in out["content"] if b["type"] == "tool_use"]
    assert len(tool) == 1 and tool[0]["name"] == "get_weather" and tool[0]["input"] == {"city": "Boston"}


@pytest.mark.parametrize("content", ["Use <dots_function_call> to call tools.", "Compare a <dots_func"])
def test_dots_nonstream_analogue_unclosed_stays_content(content):
    """dots-tool-calls-wired.test.ts: analogue of «an unclosed dots block or partial opener in a whole body stays as content»"""
    out = openai_to_claude_response(
        {
            "id": "chatcmpl-dots",
            "object": "chat.completion",
            "model": "gpt-test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        },
        "",
    )
    assert out["content"] == [{"type": "text", "text": content}]
    assert out["stop_reason"] == "end_turn"


# ═════════════════════════════════════════════════════════════════════════
# think-tag-parser.test.ts
# ═════════════════════════════════════════════════════════════════════════
def test_think_streaming_parser_preserves_text_across_every_pair_of_boundaries():
    """think-tag-parser.test.ts: streaming parser preserves text across every pair of chunk boundaries"""
    text = "before<think>reasoning</think>after"
    for first in range(len(text) + 1):
        for second in range(first, len(text) + 1):
            ctx = ThinkState(True)
            content = ""
            reasoning = ""
            for chunk in (text[:first], text[first:second], text[second:]):
                result = process_streaming_think_delta(chunk, ctx)
                content += result["content_delta"] or ""
                reasoning += result["reasoning_delta"] or ""
            flushed = flush_think_buffer(ctx)
            assert content + (flushed["content_delta"] or "") == "beforeafter"
            assert reasoning + (flushed["reasoning_delta"] or "") == "reasoning"


def test_think_extract_returns_reasoning_and_cleaned_content():
    """think-tag-parser.test.ts: extractThinkTags returns reasoning and cleaned content"""
    assert extract_think_tags("Hello <think>step 1</think> world") == {"reasoning": "step 1", "content": "Hello  world"}


def test_think_extract_multiple_blocks_and_unclosed():
    """think-tag-parser.test.ts: extractThinkTags concatenates multiple think blocks and handles unclosed tags"""
    assert extract_think_tags("A <think>first</think> B <think>second</think> C") == {
        "reasoning": "first\nsecond",
        "content": "A  B  C",
    }
    assert extract_think_tags("prefix <think>unfinished reasoning") == {
        "reasoning": "unfinished reasoning",
        "content": "prefix",
    }


def test_think_streaming_split_tags():
    """think-tag-parser.test.ts: processStreamingThinkDelta extracts content and reasoning across split tags"""
    ctx = ThinkState(True)
    assert process_streaming_think_delta("Hello <thi", ctx) == {"reasoning_delta": None, "content_delta": "Hell"}
    assert process_streaming_think_delta("nk>plan</th", ctx) == {"reasoning_delta": None, "content_delta": "o "}
    assert process_streaming_think_delta("ink> world", ctx) == {"reasoning_delta": "plan", "content_delta": None}
    assert ctx.inside_think is False
    assert ctx.buffer == " world"
    assert flush_think_buffer(ctx) == {"reasoning_delta": None, "content_delta": " world"}


def test_think_contains_or_may_end_with_open_tag():
    """think-tag-parser.test.ts: containsOrMayEndWithThinkOpenTag flags a chunk ending on any partial open tag"""
    for partial in ["<", "<t", "<th", "<thi", "<thin", "<think"]:
        assert contains_or_may_end_with_think_open_tag(f"answer {partial}") is True, partial
    assert contains_or_may_end_with_think_open_tag("plain answer") is False


def test_think_open_tag_split_across_deltas_in_stream():
    """think-tag-parser.test.ts: applyThinkTag buffers an open tag split as '<think' + '>' across deltas.

    applyThinkTag itself is not ported; its role is played by the stream's inline
    think split (parse_think_tags=True), so the case is checked through the stream.
    """
    stream = OpenAIToClaudeStream("m", options={"parse_think_tags": True})
    first = stream.feed({"id": "chatcmpl-think-split", "choices": [{"index": 0, "delta": {"content": "<think"}}]})
    assert text_deltas(first) == []  # "<think" emitted nothing visible
    second = stream.feed({"choices": [{"index": 0, "delta": {"content": ">plan</think>answer"}}]})
    thinking = [e["delta"]["thinking"] for e in second if e.get("delta", {}).get("type") == "thinking_delta"]
    assert thinking == ["plan"]
    assert text_deltas(second) == []  # "answer" is still buffered by the parser
    rest = stream.feed({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})
    assert text_deltas(rest) == ["answer"]


def test_think_partial_closing_tag_buffered_inside_think():
    """think-tag-parser.test.ts: processStreamingThinkDelta keeps partial closing tags buffered while inside think"""
    ctx = ThinkState(True)
    ctx.inside_think = True
    assert process_streaming_think_delta("reasoning</th", ctx) == {"reasoning_delta": "reason", "content_delta": None}
    assert ctx.buffer == "ing</th"


def test_think_flush_buffer_by_state():
    """think-tag-parser.test.ts: flushThinkBuffer returns remaining content or reasoning based on parser state"""
    content_ctx = ThinkState(True)
    content_ctx.buffer = "tail"
    reasoning_ctx = ThinkState(True)
    reasoning_ctx.inside_think = True
    reasoning_ctx.buffer = "tail-thought"
    assert flush_think_buffer(content_ctx) == {"reasoning_delta": None, "content_delta": "tail"}
    assert flush_think_buffer(reasoning_ctx) == {"reasoning_delta": "tail-thought", "content_delta": None}
    assert flush_think_buffer(ThinkState(True)) == {"reasoning_delta": None, "content_delta": None}


# ═════════════════════════════════════════════════════════════════════════
# tool-call-arguments.test.ts
# ═════════════════════════════════════════════════════════════════════════
def accumulate(fragments: list[str]) -> str:
    acc = ""
    for frag in fragments:
        acc = append_tool_call_argument_delta(acc, frag)
    return acc


def test_args_concatenates_incremental_fragments():
    """tool-call-arguments.test.ts: appendToolCallArgumentDelta concatenates incremental fragments verbatim"""
    assert accumulate(['{"q":"hel', 'lo"}']) == '{"q":"hello"}'


def test_args_preserves_repeated_characters():
    """tool-call-arguments.test.ts: preserves repeated characters across fragment boundaries (#3701 anti-truncation)"""
    assert accumulate(['{"a":"', "x", "x", '"}']) == '{"a":"xx"}'
    assert accumulate(['{"cmd":"l', 'l -l"}']) == '{"cmd":"ll -l"}'
    assert accumulate(['{"path":"/a/bb', 'b/c"}']) == '{"path":"/a/bbb/c"}'


def test_args_dedups_identical_snapshot():
    """tool-call-arguments.test.ts: appendToolCallArgumentDelta dedups an identical full-snapshot repeat"""
    args = json.dumps({"command": "find /tmp -name test.txt"})
    assert append_tool_call_argument_delta(args, args) == args


def test_args_replaces_growing_snapshot():
    """tool-call-arguments.test.ts: appendToolCallArgumentDelta replaces a growing full snapshot instead of concatenating"""
    assert append_tool_call_argument_delta('{"a"', '{"a":1}') == '{"a":1}'
    assert append_tool_call_argument_delta('{"command":"ec', '{"command":"echo hi"}') == '{"command":"echo hi"}'


def test_args_empty_and_non_string_inputs():
    """tool-call-arguments.test.ts: appendToolCallArgumentDelta handles empty / non-string inputs"""
    assert append_tool_call_argument_delta("", "x") == "x"
    assert append_tool_call_argument_delta("x", "") == "x"
    assert append_tool_call_argument_delta(None, "x") == "x"  # TS undefined
    assert append_tool_call_argument_delta("x", None) == "x"
    assert append_tool_call_argument_delta(None, None) == ""
    assert append_tool_call_argument_delta(42, "x") == "x"


# ═════════════════════════════════════════════════════════════════════════
# tool-call-shim-schema-repair.test.ts
# ═════════════════════════════════════════════════════════════════════════
REPAIR_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "meta": {"type": "object", "properties": {"labels": {"type": "array"}}},
        "steps": {"type": "array", "items": {"type": "object", "properties": {"args": {"type": "array"}}}},
        "either": {"type": ["string", "array"]},
        "maybeList": {"type": ["array", "null"]},
    },
}


def js(value: Any) -> str:
    """JSON.stringify spacing."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def run_repair(args: Any, schema: Any = REPAIR_SCHEMA) -> Any:
    return json.loads(apply_tool_call_shim_to_buffer("create_task", js(args), schema))


def test_repair_decodes_stringified_array():
    """tool-call-shim-schema-repair.test.ts: repairToolArguments: decodes a stringified array when the schema says array"""
    assert json.loads(repair_tool_arguments(js({"tags": '["a","b"]'}), REPAIR_SCHEMA)) == {"tags": ["a", "b"]}


def test_repair_unregistered_tool_repaired_from_schema():
    """tool-call-shim-schema-repair.test.ts: applyToolCallShimToBuffer: a tool without a registered shim is repaired from its schema"""
    assert run_repair({"tags": '["a"]', "meta": '{"labels":["x"]}'}) == {"tags": ["a"], "meta": {"labels": ["x"]}}


def test_repair_never_touches_string_typed_parameter():
    """tool-call-shim-schema-repair.test.ts: never touches a string-typed parameter, even when the text looks like JSON"""
    raw = js({"title": '["not","a","list"]'})
    assert repair_tool_arguments(raw, REPAIR_SCHEMA) == raw
    assert apply_tool_call_shim_to_buffer("create_task", raw, REPAIR_SCHEMA) == raw


def test_repair_never_decodes_when_string_allowed():
    """tool-call-shim-schema-repair.test.ts: never decodes when the schema also allows a string"""
    raw = js({"either": '["a"]'})
    assert repair_tool_arguments(raw, REPAIR_SCHEMA) == raw


def test_repair_decodes_array_or_null():
    """tool-call-shim-schema-repair.test.ts: decodes when the schema allows array or null"""
    assert run_repair({"maybeList": "[1,2]"}) == {"maybeList": [1, 2]}


@pytest.mark.parametrize("args", [{"tags": "not json"}, {"tags": '{"a":1}'}, {"meta": "[1]"}, {"tags": ""}])
def test_repair_keeps_text_not_parsing_to_declared_type(args):
    """tool-call-shim-schema-repair.test.ts: keeps the text when the string does not parse to the declared type"""
    raw = js(args)
    assert repair_tool_arguments(raw, REPAIR_SCHEMA) == raw


def test_repair_recurses_into_nested():
    """tool-call-shim-schema-repair.test.ts: recurses into nested arrays and objects"""
    out = run_repair({"steps": [{"args": '["ls","-l"]'}, {"args": ["pwd"]}]})
    assert out["steps"] == [{"args": ["ls", "-l"]}, {"args": ["pwd"]}]


def test_repair_unwraps_whole_arguments_string_once():
    """tool-call-shim-schema-repair.test.ts: unwraps a whole-arguments JSON string once, then repairs fields"""
    raw = js(js({"tags": '["a"]', "title": "t"}))
    assert json.loads(repair_tool_arguments(raw, REPAIR_SCHEMA)) == {"tags": ["a"], "title": "t"}


@pytest.mark.parametrize("raw", [js("hello"), js("[1]"), "not json", "", "[1]"])
def test_repair_keeps_whole_string_not_object(raw):
    """tool-call-shim-schema-repair.test.ts: keeps the text when the whole-arguments string is not an object"""
    assert repair_tool_arguments(raw, REPAIR_SCHEMA) == raw


def test_repair_byte_for_byte_when_nothing_to_repair():
    """tool-call-shim-schema-repair.test.ts: returns the original text byte for byte when nothing needs repair"""
    raw = '{ "id": 25999999999999999,  "tags": ["a"] }'
    assert repair_tool_arguments(raw, REPAIR_SCHEMA) == raw


def test_repair_without_schema_returns_original():
    """tool-call-shim-schema-repair.test.ts: returns the original text without a schema"""
    raw = js({"tags": '["a"]'})
    assert repair_tool_arguments(raw, None) == raw
    assert apply_tool_call_shim_to_buffer("create_task", raw) == raw


def test_repair_registered_shim_runs_after_schema_repair():
    """tool-call-shim-schema-repair.test.ts: a registered shim still runs after the schema repair"""
    pr_schema = {"type": "object", "properties": {"findings": {"type": "array"}}}
    out = json.loads(apply_tool_call_shim_to_buffer("submit_pr_review", js({"findings": '[{"t":1}]'}), pr_schema))
    assert out["findings"] == [{"t": 1}]
    assert out["functionalChanges"] == []


def test_repair_has_tool_call_shim_schema_opts_in():
    """tool-call-shim-schema-repair.test.ts: hasToolCallShim: a schema with array/object parameters opts a tool in"""
    assert has_tool_call_shim("create_task") is False
    assert has_tool_call_shim("create_task", REPAIR_SCHEMA) is True
    assert has_tool_call_shim("create_task", {"properties": {"title": {"type": "string"}}}) is False


def test_repair_zero_argument_call_emits_empty_object():
    """tool-call-shim-schema-repair.test.ts: applyToolCallShimToBuffer: a zero-argument call without a registered shim emits {}"""
    assert apply_tool_call_shim_to_buffer("create_task", "", REPAIR_SCHEMA) == "{}"
    assert apply_tool_call_shim_to_buffer("create_task", "", None) == "{}"
    assert apply_tool_call_shim_to_buffer("create_task", '{"title":"t"}', REPAIR_SCHEMA) == '{"title":"t"}'


# ═════════════════════════════════════════════════════════════════════════
# translator-tool-call-shim.test.ts
# ═════════════════════════════════════════════════════════════════════════
def shim(name: str, args: Any) -> Any:
    return json.loads(apply_tool_call_shim_to_buffer(name, args if isinstance(args, str) else js(args)))


def test_shim_has_tool_call_shim_registered():
    """translator-tool-call-shim.test.ts: hasToolCallShim: returns true for registered shims"""
    assert has_tool_call_shim("Read") is True
    assert has_tool_call_shim("submit_pr_review") is True
    assert has_tool_call_shim("some_other_tool") is False
    assert has_tool_call_shim("") is False
    assert has_tool_call_shim(None) is False  # undefined and null


def test_shim_coerce_to_array():
    """translator-tool-call-shim.test.ts: coerceToArray cases (arrays, null/undefined, object, empty string,
    stringified array, unparseable string, stringified non-array)"""
    assert _coerce_to_array([]) == []
    assert _coerce_to_array([{"a": 1}]) == [{"a": 1}]
    assert _coerce_to_array(None) == []
    assert _coerce_to_array({}) == []
    assert _coerce_to_array({"a": 1}) == []
    assert _coerce_to_array("") == []
    assert _coerce_to_array("[]") == []
    assert _coerce_to_array('[{"title":"x"}]') == [{"title": "x"}]
    assert _coerce_to_array("not json") == []
    assert _coerce_to_array("{") == []
    assert _coerce_to_array('{"a":1}') == []
    assert _coerce_to_array('"a string"') == []


def test_shim_read_pages_handling():
    """translator-tool-call-shim.test.ts: applyToolCallShimToBuffer: Read removes empty pages but preserves valid ranges"""
    assert shim("Read", {"file_path": "/etc/hosts", "offset": 1, "limit": 5, "pages": ""}) == {
        "file_path": "/etc/hosts",
        "filePath": "/etc/hosts",
        "offset": 1,
        "limit": 5,
    }
    assert shim("Read", {"file_path": "/tmp/a.pdf", "pages": []}) == {"file_path": "/tmp/a.pdf", "filePath": "/tmp/a.pdf"}
    assert shim("Read", {"file_path": "/tmp/a.pdf", "pages": "1-5"}) == {
        "file_path": "/tmp/a.pdf",
        "filePath": "/tmp/a.pdf",
        "pages": "1-5",
    }


def test_shim_read_clamps_limit():
    """translator-tool-call-shim.test.ts: Read clamps limit to 2000 (non-Anthropic models)"""
    assert shim("Read", {"file_path": "/etc/hosts", "limit": 99999999999})["limit"] == 2000


def test_shim_read_drops_non_positive_limit():
    """translator-tool-call-shim.test.ts: Read drops non-positive limit"""
    assert "limit" not in shim("Read", {"file_path": "/etc/hosts", "limit": 0})
    assert "limit" not in shim("Read", {"file_path": "/etc/hosts", "limit": -50})


def test_shim_read_clamps_negative_offset():
    """translator-tool-call-shim.test.ts: Read clamps negative offset to 0"""
    assert shim("Read", {"file_path": "/etc/hosts", "offset": -5})["offset"] == 0


def test_shim_read_coerces_numeric_strings():
    """translator-tool-call-shim.test.ts: Read coerces numeric-string limit/offset"""
    out = shim("Read", {"file_path": "/etc/hosts", "limit": "100", "offset": "5"})
    assert out["limit"] == 100
    assert out["offset"] == 5


def test_shim_read_keeps_file_path_alias_declared():
    """translator-tool-call-shim.test.ts: Read keeps filePath for clients that declare it"""
    out = shim("read", {"filePath": "/repo/a.ts", "offset": 1, "limit": 5})
    assert out["filePath"] == "/repo/a.ts"
    assert out["file_path"] == "/repo/a.ts"
    assert out["offset"] == 1
    assert out["limit"] == 5


def test_shim_read_path_alias():
    """translator-tool-call-shim.test.ts: Read keeps path alias for clients that declare it"""
    out = shim("Read", {"path": "/repo/a.ts"})
    assert out["filePath"] == "/repo/a.ts"
    assert out["file_path"] == "/repo/a.ts"
    assert "path" not in out


def test_shim_read_mirrors_file_path():
    """translator-tool-call-shim.test.ts: Read mirrors filePath when only file_path is present"""
    assert shim("Read", {"file_path": "/repo/a.ts"}) == {"file_path": "/repo/a.ts", "filePath": "/repo/a.ts"}


def test_shim_read_strips_pages_non_pdf():
    """translator-tool-call-shim.test.ts: Read strips pages for non-PDF files"""
    assert "pages" not in shim("Read", {"file_path": "/etc/hosts", "pages": "1-3"})


def test_shim_read_strips_malformed_pages_on_pdf():
    """translator-tool-call-shim.test.ts: Read strips malformed pages even on PDFs"""
    assert "pages" not in shim("Read", {"file_path": "/tmp/doc.pdf", "pages": "abc"})


def test_shim_read_single_page_pdf():
    """translator-tool-call-shim.test.ts: Read accepts a single page on PDFs"""
    assert shim("Read", {"file_path": "/tmp/doc.PDF", "pages": "7"})["pages"] == "7"


def test_shim_read_combined_absurd_args():
    """translator-tool-call-shim.test.ts: Read combined absurd args from non-Anthropic model"""
    out = shim("Read", {"file_path": "F:/repo/file.js", "offset": -5, "limit": 25999999999999999, "pages": ""})
    assert out == {"file_path": "F:/repo/file.js", "filePath": "F:/repo/file.js", "offset": 0, "limit": 2000}


def test_shim_pr_review_valid_arrays_preserved():
    """translator-tool-call-shim.test.ts: submit_pr_review with valid arrays preserved"""
    out = shim("submit_pr_review", {"summary": "ok", "functionalChanges": [{"description": "x"}], "findings": [{"title": "y"}]})
    assert out["summary"] == "ok"
    assert out["functionalChanges"] == [{"description": "x"}]
    assert out["findings"] == [{"title": "y"}]


def test_shim_pr_review_missing_keys_injected():
    """translator-tool-call-shim.test.ts: submit_pr_review missing both keys -> arrays injected"""
    out = shim("submit_pr_review", {"summary": "no findings"})
    assert out["summary"] == "no findings"
    assert out["functionalChanges"] == []
    assert out["findings"] == []


@pytest.mark.parametrize(
    "args",
    [
        {"functionalChanges": None, "findings": []},
        {"functionalChanges": [], "findings": {}},
        {"functionalChanges": [], "findings": ""},
        {"functionalChanges": [], "findings": "[]"},
    ],
)
def test_shim_pr_review_bad_values_replaced(args):
    """translator-tool-call-shim.test.ts: submit_pr_review with functionalChanges=null / findings={} / findings='' / findings='[]'"""
    out = shim("submit_pr_review", args)
    assert out["functionalChanges"] == []
    assert out["findings"] == []


def test_shim_pr_review_stringified_array_parsed():
    """translator-tool-call-shim.test.ts: submit_pr_review with stringified array of objects parsed"""
    assert shim("submit_pr_review", {"functionalChanges": [], "findings": '[{"title":"x"}]'})["findings"] == [{"title": "x"}]


@pytest.mark.parametrize("raw", ["", "{broken"])
def test_shim_pr_review_empty_or_unparseable_buffer(raw):
    """translator-tool-call-shim.test.ts: submit_pr_review with empty buffer / unparseable buffer -> empty arrays"""
    out = json.loads(apply_tool_call_shim_to_buffer("submit_pr_review", raw))
    assert out["functionalChanges"] == []
    assert out["findings"] == []


def test_shim_non_shimmed_passes_raw():
    """translator-tool-call-shim.test.ts: non-shimmed tool passes raw through"""
    assert apply_tool_call_shim_to_buffer("some_other_tool", '{"x":1}') == '{"x":1}'


def _tool_stream_chunks(chunk_id: str, model: str, name: str, args: str) -> list[dict]:
    return [
        {
            "id": chunk_id,
            "model": model,
            "choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": name, "arguments": ""}}]}}],
        },
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": args}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    ]


def test_shim_stream_read_emits_cleaned_input_at_finish():
    """translator-tool-call-shim.test.ts: streaming: Read suppresses raw pages delta and emits cleaned input at finish"""
    events = run_chunks(
        OpenAIToClaudeStream("codex/gpt-5.5-high"),
        _tool_stream_chunks("chatcmpl-read", "codex/gpt-5.5-high", "Read", '{"file_path":"/etc/hosts","offset":1,"limit":5,"pages":""}'),
        flush=True,
    )
    deltas = input_json_deltas(events)
    assert len(deltas) == 1
    assert '"pages"' not in deltas[0]["delta"]["partial_json"]
    assert json.loads(deltas[0]["delta"]["partial_json"]) == {
        "file_path": "/etc/hosts",
        "filePath": "/etc/hosts",
        "offset": 1,
        "limit": 5,
    }


def test_shim_stream_read_mirrors_file_path():
    """translator-tool-call-shim.test.ts: streaming: Read mirrors filePath when the model emits file_path (#17294)"""
    events = run_chunks(
        OpenAIToClaudeStream("cc-main"),
        _tool_stream_chunks("chatcmpl-kilo", "cc-main", "read", '{"file_path":"/repo/a.ts"}'),
        flush=True,
    )
    deltas = input_json_deltas(events)
    assert len(deltas) == 1
    data = json.loads(deltas[0]["delta"]["partial_json"])
    assert data["filePath"] == "/repo/a.ts"
    assert data["file_path"] == "/repo/a.ts"


def test_shim_stream_pr_review_corrective_delta():
    """translator-tool-call-shim.test.ts: streaming: submit_pr_review with missing arrays gets corrective delta at finish"""
    events = run_chunks(
        OpenAIToClaudeStream("xiaomi-mimo/mimo-v2.5-pro"),
        _tool_stream_chunks("chatcmpl-1", "xiaomi-mimo/mimo-v2.5-pro", "submit_pr_review", '{"summary":"no findings"}'),
        flush=True,
    )
    deltas = input_json_deltas(events)
    assert not [d for d in deltas if d["delta"]["partial_json"] == '{"summary":"no findings"}']
    assert len(deltas) == 1
    final = json.loads(deltas[0]["delta"]["partial_json"])
    assert final["summary"] == "no findings"
    assert final["functionalChanges"] == []
    assert final["findings"] == []
    corrective_idx = events.index(deltas[0])
    stop_idx = next(i for i, e in enumerate(events) if e["type"] == "content_block_stop" and e["index"] == deltas[0]["index"])
    assert corrective_idx < stop_idx


def test_shim_stream_non_shimmed_streams_partials():
    """translator-tool-call-shim.test.ts: streaming: non-shimmed tool still streams partials through"""
    events = run_chunks(OpenAIToClaudeStream("x"), _tool_stream_chunks("chatcmpl-1", "x", "some_other_tool", '{"x":1}'), flush=True)
    deltas = input_json_deltas(events)
    assert len(deltas) == 1
    assert deltas[0]["delta"]["partial_json"] == '{"x":1}'


# ═════════════════════════════════════════════════════════════════════════
# tool-call-schema-wiring.test.ts (openai-to-claude parts)
# ═════════════════════════════════════════════════════════════════════════
WIRING_SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}}},
}
WIRING_STRINGIFIED = js({"title": "t", "tags": '["a","b"]'})


def test_wiring_stream_repairs_stringified_array_for_unregistered_tool():
    """tool-call-schema-wiring.test.ts: streaming OpenAI -> Claude repairs a stringified array for an unregistered tool"""
    stream = OpenAIToClaudeStream("m", options={"tool_schemas": {"create_task": WIRING_SCHEMA}})
    events = run_chunks(
        stream,
        [
            {
                "id": "x",
                "choices": [
                    {"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "create_task", "arguments": WIRING_STRINGIFIED}}]}}
                ],
            },
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        ],
        flush=True,  # TS feeds null
    )
    joined = "".join(d["delta"]["partial_json"] for d in input_json_deltas(events))
    assert json.loads(joined) == {"title": "t", "tags": ["a", "b"]}


def test_wiring_json_repairs_stringified_array_for_unregistered_tool():
    """tool-call-schema-wiring.test.ts: JSON OpenAI -> Claude repairs a stringified array for an unregistered tool

    TS goes through translateNonStreamingClientResponse with clientRequestBody.tools;
    here the client's tools are passed as client_tools.
    """
    out = openai_to_claude_response(
        {
            "id": "x",
            "object": "chat.completion",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "create_task", "arguments": WIRING_STRINGIFIED}}],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        },
        "test-model",
        options={"client_tools": [{"name": "create_task", "input_schema": WIRING_SCHEMA}]},
    )
    tool = next(b for b in out["content"] if b["type"] == "tool_use")
    assert tool["input"] == {"title": "t", "tags": ["a", "b"]}


# ═════════════════════════════════════════════════════════════════════════
# finish-reason-spii-image-safety.test.ts (only openAIFinishReasonToClaudeStopReason)
# ═════════════════════════════════════════════════════════════════════════
def test_finish_content_filter_reads_as_refusal():
    """finish-reason-spii-image-safety.test.ts: a Gemini SPII block reads as a Claude refusal after normalization

    normalizeOpenAICompatibleFinishReason("SPII") is not ported; its output
    ("content_filter", asserted by the other case of that file) is fed directly.
    """
    assert openai_finish_reason_to_claude_stop_reason("content_filter") == "refusal"


# ═════════════════════════════════════════════════════════════════════════
# stream-markdown-token-boundary.test.ts (splitMarkdownBoundary + OpenAI -> Claude)
# ═════════════════════════════════════════════════════════════════════════
@pytest.mark.parametrize(
    "text,emit,hold",
    [
        ("Hello world", "Hello world", ""),  # no boundary emits everything
        ("Use `git", "Use ", "`git"),  # defers single trailing backtick in opener context
        ("code ``", "code ", "``"),  # defers two trailing backticks
        ("\n```p", "\n", "```p"),  # defers fence opener plus partial language
        ("\n```text/x-c", "\n", "```text/x-c"),  # defers fence info containing CommonMark punctuation
        ("code\n```", "code\n```", ""),  # emits plain triple backticks unchanged
        ("This is *", "This is ", "*"),  # defers single trailing asterisk in opener context
        ("code`", "code`", ""),  # does not defer closing delimiter after alphanumerics
        ("`(foo)`", "`(foo)`", ""),  # does not defer a matched closing backtick after punctuation
        ("(foo)`", "(foo)", "`"),  # conservatively defers an unmatched backtick after punctuation
        ("``(foo)`", "``(foo)", "`"),  # keeps different backtick run lengths distinct
        ("Hello, ", "Hello, ", ""),  # preserves whitespace boundaries
    ],
)
def test_md_split_markdown_boundary(text, emit, hold):
    """stream-markdown-token-boundary.test.ts: splitMarkdownBoundary unit cases (the twelve listed inline)"""
    result = split_markdown_boundary(text)
    assert result["emit"] == emit
    assert result["hold"] == hold


def md_chunk(chunk_id: str, content: str | None = None, finish: str | None = None, usage: dict | None = None, **delta) -> dict:
    d = dict(delta)
    if content is not None:
        d["content"] = content
    chunk = {"id": chunk_id, "model": "gpt-4.1", "choices": [{"index": 0, "delta": d, "finish_reason": finish}]}
    if usage is not None:
        chunk["usage"] = usage
    return chunk


def test_md_stream_code_fence_language_not_split():
    """stream-markdown-token-boundary.test.ts: OpenAI to Claude: code fence language is not split across chunks"""
    s = OpenAIToClaudeStream("gpt-4.1")
    events = run_chunks(
        s,
        [
            md_chunk("chatcmpl-md1", "Here is code:\n\n```p"),
            md_chunk("chatcmpl-md1", "ython\nprint(1)\n```", "stop", {"prompt_tokens": 2, "completion_tokens": 10, "total_tokens": 12}),
        ],
    )
    assert text_deltas(events) == ["Here is code:\n\n", "```python\nprint(1)\n```"]


def test_md_stream_bold_marker_not_split():
    """stream-markdown-token-boundary.test.ts: OpenAI to Claude: bold marker is not split across chunks"""
    events = run_chunks(
        OpenAIToClaudeStream("gpt-4.1"),
        [
            md_chunk("chatcmpl-md2", "This is **"),
            md_chunk("chatcmpl-md2", "bold** text", "stop", {"prompt_tokens": 2, "completion_tokens": 5, "total_tokens": 7}),
        ],
    )
    assert text_deltas(events) == ["This is ", "**bold** text"]


def test_md_stream_flushes_held_boundary_on_finish():
    """stream-markdown-token-boundary.test.ts: OpenAI to Claude: flushes held boundary on finish"""
    events = run_chunks(
        OpenAIToClaudeStream("gpt-4.1"),
        [
            md_chunk("chatcmpl-md3", "inline `code"),
            md_chunk("chatcmpl-md3", None, "stop", {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}),
        ],
    )
    assert text_deltas(events) == ["inline ", "`code"]


def test_md_stream_finish_flushes_fully_held_boundary():
    """stream-markdown-token-boundary.test.ts: OpenAI to Claude: finish flushes a fully-held boundary before message stop"""
    s = OpenAIToClaudeStream("gpt-4.1")
    events = run_chunks(s, [md_chunk("chatcmpl-held-finish", "`"), md_chunk("chatcmpl-held-finish", None, "stop")], flush=True)
    assert text_deltas(events) == ["`"]
    assert s.md_buffer == ""
    assert [e["type"] for e in events[1:]] == [
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]


def test_md_stream_tool_call_flushes_fully_held_boundary():
    """stream-markdown-token-boundary.test.ts: OpenAI to Claude: tool call flushes a fully-held boundary before tool use"""
    s = OpenAIToClaudeStream("gpt-4.1")
    events = run_chunks(
        s,
        [
            md_chunk("chatcmpl-held-tool", "`"),
            md_chunk(
                "chatcmpl-held-tool",
                None,
                "tool_calls",
                tool_calls=[{"index": 0, "id": "call_held_tool", "function": {"name": "bash", "arguments": '{"command":"pwd"}'}}],
            ),
        ],
        flush=True,
    )
    assert text_deltas(events) == ["`"]
    assert s.md_buffer == ""
    content = [e for e in events if e["type"].startswith("content_block_")]
    assert block_shape(content) == [
        ["content_block_start", "text"],
        ["content_block_delta", "text_delta"],
        ["content_block_stop", None],
        ["content_block_start", "tool_use"],
        ["content_block_delta", "input_json_delta"],
        ["content_block_stop", None],
    ]


def test_md_stream_reasoning_flushes_fully_held_boundary():
    """stream-markdown-token-boundary.test.ts: OpenAI to Claude: reasoning flushes a fully-held boundary before thinking"""
    s = OpenAIToClaudeStream("gpt-4.1")
    events = run_chunks(
        s, [md_chunk("chatcmpl-held-reasoning", "`"), md_chunk("chatcmpl-held-reasoning", None, reasoning_content="Thinking")]
    )
    assert text_deltas(events) == ["`"]
    assert s.md_buffer == ""
    assert block_shape(events[1:]) == [
        ["content_block_start", "text"],
        ["content_block_delta", "text_delta"],
        ["content_block_stop", None],
        ["content_block_start", "thinking"],
        ["content_block_delta", "thinking_delta"],
    ]


def test_md_stream_extends_held_code_span():
    """stream-markdown-token-boundary.test.ts: OpenAI to Claude: extends a held code span across multiple chunks"""
    s = OpenAIToClaudeStream("gpt-4.1")
    contents = ["`", "c", "ode` body"]
    events = run_chunks(s, [md_chunk("chatcmpl-multistep", c, "stop" if i == 2 else None) for i, c in enumerate(contents)])
    assert text_deltas(events) == ["`code` body"]
    assert s.md_buffer == ""


def test_md_stream_punctuation_adjacent_closer_from_prior_chunk():
    """stream-markdown-token-boundary.test.ts: OpenAI to Claude: emits punctuation-adjacent closer opened in a prior chunk"""
    contents = ["Use `foo ", "(bar)`", " done"]
    events = run_chunks(
        OpenAIToClaudeStream("gpt-4.1"),
        [md_chunk("chatcmpl-cross-chunk-code", c, "stop" if i == 2 else None) for i, c in enumerate(contents)],
    )
    assert text_deltas(events) == contents


def test_md_stream_longer_fence_closer_restores_inline_parsing():
    """stream-markdown-token-boundary.test.ts: OpenAI to Claude: longer fence closer restores inline code parsing"""
    s = OpenAIToClaudeStream("gpt-4.1")
    contents = ["```\nfoo\n", "````\n", "`(bar)`", " done"]
    events = run_chunks(s, [md_chunk("chatcmpl-long-fence-close", c) for c in contents])
    assert text_deltas(events) == contents
    assert s.md_fence_run == 0


def test_md_stream_shorter_fence_does_not_close_longer():
    """stream-markdown-token-boundary.test.ts: OpenAI to Claude: shorter fence run does not close a longer fence"""
    s = OpenAIToClaudeStream("gpt-4.1")
    contents = ["````\nfoo\n", "```\n", "`(bar)`", " done"]
    events = run_chunks(s, [md_chunk("chatcmpl-short-fence-close", c) for c in contents])
    assert text_deltas(events) == contents
    assert s.md_fence_run == 4


def test_md_stream_escaped_backticks_ignored():
    """stream-markdown-token-boundary.test.ts: OpenAI to Claude: ignores escaped backticks while tracking cross-chunk code spans"""
    events = run_chunks(OpenAIToClaudeStream("gpt-4.1"), [md_chunk("chatcmpl-escaped-code", c) for c in ["\\` foo `bar", "`"]])
    assert text_deltas(events) == ["\\` foo ", "`bar`"]


def test_md_stream_backslash_does_not_escape_code_span_closer():
    """stream-markdown-token-boundary.test.ts: OpenAI to Claude: backslash does not escape a code span closing backtick"""
    events = run_chunks(
        OpenAIToClaudeStream("gpt-4.1"), [md_chunk("chatcmpl-code-backslash", c) for c in ["`foo\\`", "(bar)`", " done"]]
    )
    assert text_deltas(events) == ["`foo\\`", "(bar)", "` done"]


def test_md_stream_escaped_opener_split_after_backslash():
    """stream-markdown-token-boundary.test.ts: OpenAI to Claude: escaped opener is equivalent when split after backslash"""
    split_state = OpenAIToClaudeStream("gpt-4.1")
    split_events = run_chunks(split_state, [md_chunk("chatcmpl-split-escape", c) for c in ["\\", "` foo ", "(bar)`"]])
    joined_state = OpenAIToClaudeStream("gpt-4.1")
    joined_events = run_chunks(joined_state, [md_chunk("chatcmpl-joined-escape", c) for c in ["\\` foo ", "(bar)`"]])
    assert "".join(text_deltas(split_events)) == "".join(text_deltas(joined_events))
    assert split_state.md_buffer == "`"
    assert split_state.md_buffer == joined_state.md_buffer
    assert (split_state.md_code_span_run or 0) == (joined_state.md_code_span_run or 0)


def test_md_stream_literal_backtick_runs_inside_longer_spans():
    """stream-markdown-token-boundary.test.ts: OpenAI to Claude: ignores literal backtick runs inside longer code spans"""
    events = run_chunks(OpenAIToClaudeStream("gpt-4.1"), [md_chunk("chatcmpl-nested-code", c) for c in ["`` ` `` `foo", "`"]])
    assert text_deltas(events) == ["`` ` `` ", "`foo`"]


def test_md_stream_whitespace_between_chunks_preserved():
    """stream-markdown-token-boundary.test.ts: OpenAI to Claude: whitespace between chunks is still preserved"""
    events = run_chunks(
        OpenAIToClaudeStream("gpt-4.1"),
        [
            md_chunk("chatcmpl-space", "Hello, "),
            md_chunk("chatcmpl-space", "world.", "stop", {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}),
        ],
    )
    assert text_deltas(events) == ["Hello, ", "world."]
    assert "".join(text_deltas(events)) == "Hello, world."


# ═════════════════════════════════════════════════════════════════════════
# directive-preamble-strip.test.ts (createDirectivePreambleStripper)
# ═════════════════════════════════════════════════════════════════════════
HELPERS_DIRECTIVE = (
    "Respond ONLY in the same language as the user message. "
    "Put all planning, reasoning, and chain-of-thought in the reasoning_content "
    "field, never in the content field. Do not repeat or translate your response "
    "in another language."
)


def test_directive_single_chunk_full_preamble():
    """directive-preamble-strip.test.ts: strips a single-chunk full directive preamble"""
    strip = DirectivePreambleStripper(HELPERS_DIRECTIVE)
    assert strip(HELPERS_DIRECTIVE + "\n\n안녕하세요. 준비된 답변입니다.") == "\n\n안녕하세요. 준비된 답변입니다."


def test_directive_split_across_chunks():
    """directive-preamble-strip.test.ts: strips directive split across streaming chunks"""
    strip = DirectivePreambleStripper(HELPERS_DIRECTIVE)
    assert strip(HELPERS_DIRECTIVE[:10]) == ""
    assert strip(HELPERS_DIRECTIVE[10:40]) == ""
    assert strip(HELPERS_DIRECTIVE[40:90]) == ""
    assert strip(HELPERS_DIRECTIVE[90:120]) == ""
    assert strip(HELPERS_DIRECTIVE[120:] + "\n\n후반부") == "\n\n후반부"


def test_directive_divergence_flushes_matched_prefix():
    """directive-preamble-strip.test.ts: flushes matched prefix as real content when stream diverges from directive"""
    strip = DirectivePreambleStripper(HELPERS_DIRECTIVE)
    assert strip("Respond ONLY in the sam") == ""
    assert strip("x") == "Respond ONLY in the samx"


def test_directive_never_matching_passes_through():
    """directive-preamble-strip.test.ts: passes content through untouched when it never matches the directive"""
    strip = DirectivePreambleStripper(HELPERS_DIRECTIVE)
    assert strip("안녕하세요. 일반적인 응답입니다.") == "안녕하세요. 일반적인 응답입니다."


def test_directive_exact_full_stream_no_trailing_text():
    """directive-preamble-strip.test.ts: handles exact full-directive stream with no trailing text"""
    strip = DirectivePreambleStripper(HELPERS_DIRECTIVE)
    assert strip(HELPERS_DIRECTIVE[:50]) == ""
    assert strip(HELPERS_DIRECTIVE[50:]) == ""


def test_directive_subsequent_chunks_pass_through():
    """directive-preamble-strip.test.ts: subsequent chunks pass through untouched once directive is consumed"""
    strip = DirectivePreambleStripper(HELPERS_DIRECTIVE)
    assert strip(HELPERS_DIRECTIVE) == ""
    assert strip("\n\n후반부") == "\n\n후반부"
    assert strip("추가 텍스트") == "추가 텍스트"


def test_directive_empty_is_noop():
    """directive-preamble-strip.test.ts: empty directive behaves as no-op passthrough"""
    assert DirectivePreambleStripper("")("text") == "text"


# ═════════════════════════════════════════════════════════════════════════
# reasoning-placeholder-strip.test.ts
# ═════════════════════════════════════════════════════════════════════════
def test_placeholder_leading_space_not_trimmed():
    """reasoning-placeholder-strip.test.ts: a plain word-token chunk with a leading space is NOT trimmed"""
    assert strip_internal_reasoning_placeholder(" en") == " en"
    assert strip_internal_reasoning_placeholder(" riktig") == " riktig"


def test_placeholder_trailing_space_not_trimmed():
    """reasoning-placeholder-strip.test.ts: a plain word-token chunk with a trailing space is NOT trimmed"""
    assert strip_internal_reasoning_placeholder("Bilden ") == "Bilden "


def test_placeholder_reassembled_chunks_keep_spaces():
    """reasoning-placeholder-strip.test.ts: reassembling word-token chunks preserves inter-word spaces"""
    chunks = ["Bilden", " är", " en", " riktig", " JPEG", " nu"]
    assert "".join(strip_internal_reasoning_placeholder(c) for c in chunks) == "Bilden är en riktig JPEG nu"


def test_placeholder_exact_collapses_to_empty():
    """reasoning-placeholder-strip.test.ts: a chunk that IS exactly the placeholder collapses to empty string"""
    assert strip_internal_reasoning_placeholder(NON_ANTHROPIC_THINKING_PLACEHOLDER) == ""
    assert strip_internal_reasoning_placeholder(f"  {NON_ANTHROPIC_THINKING_PLACEHOLDER}  ") == ""


def test_placeholder_mixed_in_text_stripped():
    """reasoning-placeholder-strip.test.ts: a chunk with the placeholder mixed into real text strips it"""
    assert strip_internal_reasoning_placeholder(f"foo {NON_ANTHROPIC_THINKING_PLACEHOLDER} bar") == "foo  bar"


@pytest.mark.parametrize("chunk", [" ", "\t", "\n", "\n\n", "\r\n"])
def test_placeholder_whitespace_only_chunks_unchanged(chunk):
    """reasoning-placeholder-strip.test.ts: standalone whitespace-only chunks pass through byte-for-byte"""
    assert strip_internal_reasoning_placeholder(chunk) == chunk


def test_placeholder_empty_stays_empty():
    """reasoning-placeholder-strip.test.ts: an empty string stays empty"""
    assert strip_internal_reasoning_placeholder("") == ""


# ═════════════════════════════════════════════════════════════════════════
# claude-format-declared-tool-casing.test.ts (restoreDeclaredToolName /
# findDeclaredToolName / openai-to-claude; the canonical Claude Code upgrade is not ported)
# ═════════════════════════════════════════════════════════════════════════
def anthropic_tools(names: list[str]) -> list[dict]:
    return [{"name": n, "description": "d", "input_schema": {"type": "object", "properties": {}}} for n in names]


def openai_tools(names: list[str]) -> list[dict]:
    return [{"type": "function", "function": {"name": n, "parameters": {"type": "object"}}} for n in names]


def test_casing_keeps_declared_lowercase():
    """claude-format-declared-tool-casing.test.ts: keeps a lowercase name the client declared lowercase, with or without a map"""
    for name in ["read", "bash", "edit", "write", "grep", "glob"]:
        assert restore_declared_tool_name(name, None, anthropic_tools([name])) == name
        assert restore_declared_tool_name(name, {}, anthropic_tools([name])) == name


def test_casing_downcases_pascal_echo():
    """claude-format-declared-tool-casing.test.ts: downcases an upstream PascalCase echo to the declared lowercase spelling"""
    assert restore_declared_tool_name("Read", None, anthropic_tools(["read"])) == "read"
    assert restore_declared_tool_name("Bash", None, openai_tools(["bash"])) == "bash"


def test_casing_declared_pascal_wins():
    """claude-format-declared-tool-casing.test.ts: keeps Claude Code working: declared PascalCase wins over an upstream downcase (#7926)"""
    assert restore_declared_tool_name("read", None, anthropic_tools(["Read"])) == "Read"
    assert restore_declared_tool_name("croncreate", None, anthropic_tools(["CronCreate"])) == "CronCreate"


def test_casing_identity_ledger_never_pins():
    """claude-format-declared-tool-casing.test.ts: an identity echo in the alias ledger never pins a declared name below its own casing (#11085 shape)"""
    assert restore_declared_tool_name("croncreate", {"croncreate": "croncreate"}, anthropic_tools(["CronCreate"])) == "CronCreate"
    assert restore_declared_tool_name("read", {"read": "read"}, anthropic_tools(["read"])) == "read"


def test_casing_non_identity_ledger_wins():
    """claude-format-declared-tool-casing.test.ts: a non-identity alias ledger hit still wins (sanitized Gemini name -> original)"""
    ledger = {"mcp_srv_tool_ab12": "mcp__srv__tool"}
    assert restore_declared_tool_name("mcp_srv_tool_ab12", ledger, anthropic_tools(["mcp__srv__tool"])) == "mcp__srv__tool"


def test_casing_undeclared_names():
    """claude-format-declared-tool-casing.test.ts: falls back to the legacy canonical upgrade only for names the client never declared

    Only the non-Claude-Code assertion is ported (zz_fetch_doc unchanged). The
    read -> Read canonical upgrade is a deliberate difference: an undeclared name is
    returned as the upstream sent it.
    """
    assert restore_declared_tool_name("zz_fetch_doc", None, None) == "zz_fetch_doc"
    # Deliberate difference (no claudeCodeToolRemapper): TS returns "Read" for these.
    assert restore_declared_tool_name("read", None, anthropic_tools(["zz_fetch_doc"])) == "read"
    assert restore_declared_tool_name("read", None, None) == "read"
    assert restore_declared_tool_name("read", None, []) == "read"


def test_casing_find_declared_both_shapes():
    """claude-format-declared-tool-casing.test.ts: findDeclaredToolName reads both Anthropic and OpenAI tool shapes"""
    assert find_declared_tool_name(anthropic_tools(["read"]), "Read") == "read"
    assert find_declared_tool_name(openai_tools(["read"]), "Read") == "read"
    assert find_declared_tool_name(openai_tools(["read"]), "read") == "read"
    assert find_declared_tool_name(anthropic_tools(["read"]), "write") is None
    assert find_declared_tool_name("nope", "read") is None


def _casing_chunk(name: str) -> dict:
    return {
        "id": "chatcmpl-1",
        "choices": [
            {
                "index": 0,
                "delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": name, "arguments": "{}"}}]},
                "finish_reason": None,
            }
        ],
    }


def _tool_names(events: list[dict]) -> list[str]:
    return [e["content_block"]["name"] for e in tool_use_starts(events)]


@pytest.mark.parametrize(
    "declared,echoed,expected",
    [
        ("read", "read", "read"),  # OpenCode declared `read`: an upstream `read` echo stays `read`
        ("read", "Read", "read"),  # OpenCode declared `read`: an upstream `Read` echo comes back as `read`
        ("Read", "read", "Read"),  # Claude Code declared `Read`: an upstream `read` echo comes back as `Read`
    ],
)
def test_casing_stream(declared, echoed, expected):
    """claude-format-declared-tool-casing.test.ts: openai-to-claude streaming cases"""
    stream = OpenAIToClaudeStream("m", options={"client_tools": anthropic_tools([declared])})
    assert _tool_names(stream.feed(_casing_chunk(echoed))) == [expected]


def _casing_response(name: str) -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": "gpt-5.6-luna",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": name, "arguments": '{"path":"a.ts"}'}}],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _nonstream_tool_names(out: dict) -> list[str]:
    return [b["name"] for b in out["content"] if b["type"] == "tool_use"]


@pytest.mark.parametrize("echoed", ["read", "Read"])
def test_casing_nonstream_opencode(echoed):
    """claude-format-declared-tool-casing.test.ts: non-streaming: OpenCode declared `read`: upstream `read` stays `read`, upstream `Read` becomes `read`"""
    out = openai_to_claude_response(
        _casing_response(echoed), "", options={"requested_thinking": False, "client_tools": anthropic_tools(["read"])}
    )
    assert _nonstream_tool_names(out) == ["read"]


def test_casing_nonstream_claude_code():
    """claude-format-declared-tool-casing.test.ts: non-streaming: Claude Code declared `Read`: upstream `read` becomes `Read`"""
    out = openai_to_claude_response(
        _casing_response("read"), "", options={"requested_thinking": False, "client_tools": anthropic_tools(["Read"])}
    )
    assert _nonstream_tool_names(out) == ["Read"]


# ═════════════════════════════════════════════════════════════════════════
# cache-write-openai-shape.test.ts (cacheWriteUsage helpers and openai-to-claude usage)
# The TS cases use tokenAccounting/usageTracking/usageExtractor/cacheUsageMeta, which
# are not ported; the same alias shapes are checked on read_cache_write_usage and on
# the stream's usage harvest (whose cacheCreateTokens is readCacheWriteUsage().total,
# or null for a top-level cache_write_tokens alias alone, as in openai-to-claude.ts:355).
# ═════════════════════════════════════════════════════════════════════════
@pytest.mark.parametrize(
    "usage",
    [
        # prompt_tokens_details.cache_creation_tokens (claude-to-openai #2215 shape)
        {"prompt_tokens": 5000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 0, "cache_creation_tokens": 1911}},
        # input_tokens_details.cache_write_tokens (codex-chatgpt-web bridge shape)
        {"prompt_tokens": 5000, "completion_tokens": 100, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 1911}},
        # top-level cache_write_tokens (devin-desktop / OpenRouter shape)
        {"prompt_tokens": 5, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 0}, "cache_write_tokens": 1911},
    ],
)
def test_cache_write_alias_shapes_read(usage):
    """cache-write-openai-shape.test.ts: tokenAccounting alias coverage (three shapes) via readCacheWriteUsage"""
    assert read_cache_write_usage(usage)["total"] == 1911


def test_cache_write_reported_zero_stays_zero():
    """cache-write-openai-shape.test.ts: reported-zero cache_write_tokens stays 0, never null"""
    usage = {"prompt_tokens": 5, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0}}
    assert read_cache_write_usage(usage)["total"] == 0


def test_cache_write_plain_usage_is_null():
    """cache-write-openai-shape.test.ts: plain gpt/codex usage (no cache-write concept) still returns null"""
    usage = {
        "prompt_tokens": 54042,
        "completion_tokens": 8000,
        "prompt_tokens_details": {"cached_tokens": 53221},
        "completion_tokens_details": {"reasoning_tokens": 6433},
    }
    assert read_cache_write_usage(usage)["total"] is None


def _stream_usage(usage: dict) -> dict:
    s = OpenAIToClaudeStream("m")
    s.feed({"id": "chatcmpl-cache-usage", "choices": [{"index": 0, "delta": {"content": "hi"}}]})
    events = s.feed({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": usage})
    return next(e for e in events if e["type"] == "message_delta")["usage"]


@pytest.mark.parametrize(
    "usage",
    [
        {"prompt_tokens": 5000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 0, "cache_creation_tokens": 1911}},
        {"prompt_tokens": 5000, "completion_tokens": 100, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 1911}},
    ],
)
def test_cache_write_stream_keeps_nested_cache_creation(usage):
    """cache-write-openai-shape.test.ts: extractUsage (streaming chunk) keeps cache creation nested in
    prompt_tokens_details / input_tokens_details — checked on the openai-to-claude message_delta usage"""
    out = _stream_usage(usage)
    assert out["cache_creation_input_tokens"] == 1911
    assert out["input_tokens"] == 5000 - 1911
    assert out["output_tokens"] == 100


def test_cache_write_stream_does_not_invent_cache_creation():
    """cache-write-openai-shape.test.ts: does not invent a cache-creation field when the provider omits it (stream usage)"""
    out = _stream_usage({"prompt_tokens": 10, "completion_tokens": 2})
    assert "cache_creation_input_tokens" not in out
    assert out == {"input_tokens": 10, "output_tokens": 2}


def test_cache_write_nonstream_keeps_prompt_details_cache_creation():
    """cache-write-openai-shape.test.ts: extractUsageFromResponse keeps cache creation from an OpenAI-shaped body —
    checked on the openai-to-claude JSON usage (convertOpenAINonStreamingToClaude reads
    prompt_tokens_details.cache_creation_tokens, responseTranslator.ts:994)"""
    out = openai_to_claude_response(
        {
            "id": "chatcmpl-cache",
            "object": "chat.completion",
            "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 0, "cache_creation_tokens": 1911}},
        },
        "",
    )
    assert out["usage"]["cache_creation_input_tokens"] == 1911
    assert out["usage"]["input_tokens"] == 5000 - 1911
    assert out["usage"]["cache_read_input_tokens"] == 0


def test_cache_write_nonstream_does_not_invent_cache_creation():
    """cache-write-openai-shape.test.ts: does not invent a cache-creation field when the provider omits it (JSON usage)"""
    out = openai_to_claude_response(
        {
            "id": "chatcmpl-cache",
            "object": "chat.completion",
            "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        },
        "",
    )
    assert out["usage"] == {"input_tokens": 10, "output_tokens": 2}


# ═════════════════════════════════════════════════════════════════════════
# Not ported (see the report):
# - think-tag-parser.test.ts «hasThinkTags detects opening tags»: hasThinkTags not ported.
# - dots-tool-calls-wired.test.ts «OpenAI sanitizer: …» (5 cases): responseSanitizer not ported
#   (analogues on the Claude JSON path above).
# - finish-reason-spii-image-safety.test.ts «SPII/IMAGE_SAFETY map to content_filter»:
#   normalizeOpenAICompatibleFinishReason not ported.
# - empty-finish-reason-16701.test.ts (all 4): normalizeOpenAICompatibleFinishReason(String) and
#   sanitizeStreamingChunk not ported; none touch openAIFinishReasonToClaudeStopReason/isAbortFinishReason.
# - stream-markdown-token-boundary.test.ts «Gemini to Claude: …» (11 cases): gemini-to-claude not ported.
# - claude-format-declared-tool-casing.test.ts: «baseline: restoreClaudeToolName», «no client tools on
#   the state: legacy canonical behaviour», «without client tools the legacy upgrade still applies»
#   (canonical Claude Code upgrade not ported), gemini-to-claude cases (2).
# - cache-write-openai-shape.test.ts: normalizeUsage (2), buildCacheUsageLogMeta (3),
#   extractUsageFromResponse top-level alias and Responses-API completed event: usage
#   tracking / logging / Responses API not ported.
# ═════════════════════════════════════════════════════════════════════════

