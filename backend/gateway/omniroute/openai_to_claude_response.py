"""Ported from OmniRoute (https://github.com/cheaper-inference/OmniRoute, MIT, Copyright (c) 2026 Cheaper Inference — Diego Souza), open-sse/translator/response/openai-to-claude.ts at e78369b.

OpenAI Chat Completions answer -> Anthropic Messages answer, streaming and not.

The streaming state machine is ``openai-to-claude.ts``; the non-streaming
conversion is ``convertOpenAINonStreamingToClaude`` of
``open-sse/handlers/responseTranslator.ts``. Also ported, as private helpers:
``translator/helpers/{xmlToolCalls,toolCallShim,markdownBoundary,chatCacheRead,
schemaCoercion (sanitizeToolId)}.ts``, ``utils/{thinkTagParser,finishReason,
toolCallArguments,dsmlToolCalls,dotsToolCalls,directivePreambleStripper
(the directive stripper),reasoningPlaceholder,reasoningFields,cacheWriteUsage,
pickCacheCreationTokens}.ts``, ``services/declaredToolCasing.ts`` (without the
Claude Code canonical-name upgrade) and ``handlers/responseSanitizer/reasoning.ts``
(the route gate for textual ``<think>`` tags).
"""
from __future__ import annotations

import html
import json
import math
import re
import time
import uuid
from typing import Any, Callable, Iterator, Optional

JsonRecord = dict[str, Any]
# (tool name, the call as written, the answer's text before it) -> whether it is a real call.
AcceptCall = Callable[[Any, str, "list[str]"], bool]


# ── JavaScript semantics helpers ─────────────────────────────────────────
def _truthy(value: Any) -> bool:
    """JavaScript truthiness: empty lists/dicts are truthy, 0/""/None/NaN are not."""
    if value is None or value is False:
        return False
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return value != 0 and not (isinstance(value, float) and math.isnan(value))
    if isinstance(value, str):
        return value != ""
    return True


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _record(value: Any) -> JsonRecord:
    return value if isinstance(value, dict) else {}


def _json_dumps(value: Any) -> str:
    """``JSON.stringify`` spacing: compact separators, raw unicode."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _json_loads(text: str) -> Any:
    """``JSON.parse``: raises ValueError on invalid JSON (no NaN/Infinity)."""

    def reject(value: str) -> Any:
        raise ValueError(f"invalid JSON constant {value}")

    return json.loads(text, parse_constant=reject)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _first(*values: Any) -> Any:
    """``a ?? b ?? c``: the first value that is not None."""
    for value in values:
        if value is not None:
            return value
    return None


# ── utils/finishReason.ts ────────────────────────────────────────────────
_CLAUDE_STOP_REASONS = frozenset({"end_turn", "max_tokens", "stop_sequence", "tool_use", "pause_turn", "refusal"})
_OPENAI_TO_CLAUDE_STOP_REASONS = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    # A safety block is a refusal, not a completed turn.
    "content_filter": "refusal",
}
# Abort reasons (Gemini MALFORMED_FUNCTION_CALL…): an aborted tool call must not
# present to the client as a clean completion.
_ABORT_FINISH_REASONS = frozenset(
    {"malformed_function_call", "unexpected_tool_call", "finish_reason_unspecified", "other", "language", "no_image"}
)


def is_abort_finish_reason(value: Any) -> bool:
    return isinstance(value, str) and value.lower() in _ABORT_FINISH_REASONS


def openai_finish_reason_to_claude_stop_reason(reason: Any) -> str:
    """OpenAI ``finish_reason`` -> Anthropic ``stop_reason``."""
    if not isinstance(reason, str) or not reason:
        return "end_turn"
    mapped = _OPENAI_TO_CLAUDE_STOP_REASONS.get(reason)
    if mapped:
        return mapped
    if reason in _CLAUDE_STOP_REASONS:
        return reason
    return "tool_use" if is_abort_finish_reason(reason) else "end_turn"


# ── utils/reasoningPlaceholder.ts ────────────────────────────────────────
NON_ANTHROPIC_THINKING_PLACEHOLDER = "(prior reasoning summary unavailable)"


def is_internal_reasoning_placeholder(value: Any) -> bool:
    return isinstance(value, str) and value.strip() == NON_ANTHROPIC_THINKING_PLACEHOLDER


def strip_internal_reasoning_placeholder(value: str) -> str:
    """Strip the internal replay sentinel from visible content.

    Leading/trailing spaces of a streamed delta are meaningful: only collapse to ""
    when the placeholder was the whole content.
    """
    if NON_ANTHROPIC_THINKING_PLACEHOLDER not in value:
        return value
    stripped = value.replace(NON_ANTHROPIC_THINKING_PLACEHOLDER, "")
    return "" if stripped.strip() == "" else stripped


# ── utils/reasoningFields.ts ─────────────────────────────────────────────
def _non_empty_string(value: Any) -> str:
    return value if isinstance(value, str) and len(value) > 0 else ""


def _reasoning_details_text(value: Any) -> str:
    details = _record(value).get("reasoning_details")
    if not isinstance(details, list):
        return ""
    out = []
    for detail in details:
        item = _record(detail)
        out.append(_non_empty_string(item.get("text")) or _non_empty_string(item.get("content")))
    return "".join(out)


def get_any_reasoning_value(value: Any) -> str:
    """Reasoning text from any alias: reasoning_content, reasoning, reasoning_text, thinking, thought, reasoning_details[]."""
    record = _record(value)
    readable = _non_empty_string(record.get("reasoning_content")) or _non_empty_string(record.get("reasoning"))
    unsupported = (
        _non_empty_string(record.get("reasoning_text"))
        or _non_empty_string(record.get("thinking"))
        or _non_empty_string(record.get("thought"))
        or _reasoning_details_text(record)
    )
    return readable or unsupported


# ── handlers/responseSanitizer/reasoning.ts (route gate) ─────────────────
def _is_antigravity_reasoning_route(provider_id: str, model_id: str) -> bool:
    return (
        "antigravity" in provider_id
        or provider_id == "agy"
        or "antigravity/" in model_id
        or model_id.startswith("agy/")
    )


def _is_textual_reasoning_tag_native_route(provider_id: str, model_id: str) -> bool:
    route_id = f"{provider_id}/{model_id}"
    return bool(
        re.search(r"deepseek[-_/]?r1\b", route_id)
        or re.search(r"r1[-_/]?distill\b", route_id)
        or re.search(r"(?:^|[/:_-])qwq(?:[/._:-]|$)", route_id)
        or re.search(r"(?:^|[/_-])k3(?:[/._:-]|$)", model_id)
        or (provider_id in ("minimax", "minimax-cn") and re.search(r"minimax[-_]?m3\b", model_id))
        or (provider_id not in ("minimax", "minimax-cn") and re.search(r"minimax[-_]?m3\b", route_id))
    )


def should_parse_textual_reasoning_tags(provider: Any = None, model: Any = None) -> bool:
    """Routes whose upstream uses textual ``<think>`` tags as its native reasoning channel."""
    provider_id = provider.lower() if isinstance(provider, str) else ""
    model_id = model.lower() if isinstance(model, str) else ""
    return not _is_antigravity_reasoning_route(provider_id, model_id) and _is_textual_reasoning_tag_native_route(
        provider_id, model_id
    )


# ── utils/thinkTagParser.ts ──────────────────────────────────────────────
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
_THINK_OPEN_PARTIALS = tuple(THINK_OPEN[: i + 1] for i in range(len(THINK_OPEN) - 1))


class ThinkState:
    """Mutable streaming-parse context for one stream."""

    def __init__(self, enabled: bool, model: Optional[str] = None) -> None:
        self.enabled = enabled
        self.inside_think = False
        self.buffer = ""
        self.active = False
        self.model = model


def contains_or_may_end_with_think_open_tag(value: str) -> bool:
    """A full ``<think>`` open tag, or a trailing prefix of one that must keep buffering."""
    return THINK_OPEN in value or any(value.endswith(p) for p in _THINK_OPEN_PARTIALS)


def extract_think_tags(text: Optional[str]) -> JsonRecord:
    """Split ``<think>…</think>`` blocks out of a whole text: ``{reasoning, content}``."""
    if not text or THINK_OPEN not in text:
        return {"reasoning": None, "content": text or ""}
    reasoning = ""
    content = text
    iterations = 0
    while THINK_OPEN in content and iterations < 10:
        open_idx = content.index(THINK_OPEN)
        close_idx = content.find(THINK_CLOSE, open_idx)
        if close_idx == -1:
            # Unclosed think tag: everything after <think> is reasoning.
            reasoning += content[open_idx + len(THINK_OPEN):]
            content = content[:open_idx]
            break
        think_content = content[open_idx + len(THINK_OPEN): close_idx]
        reasoning += ("\n" if reasoning else "") + think_content
        content = content[:open_idx] + content[close_idx + len(THINK_CLOSE):]
        iterations += 1
    return {"reasoning": reasoning.strip() or None, "content": content.strip()}


def _consume_safe_tag_prefix(ctx: ThinkState, tag: str) -> str:
    if len(ctx.buffer) <= len(tag):
        return ""
    keep = len(tag) - 1
    safe = ctx.buffer[:-keep]
    ctx.buffer = ctx.buffer[-keep:]
    return safe


def process_streaming_think_delta(delta: str, ctx: ThinkState) -> JsonRecord:
    """Feed one streamed text chunk; returns ``{reasoning_delta, content_delta}`` (None when empty)."""
    ctx.buffer += delta
    reasoning_delta = ""
    content_delta = ""
    while ctx.buffer:
        if ctx.inside_think:
            close_idx = ctx.buffer.find(THINK_CLOSE)
            if close_idx == -1:
                reasoning_delta += _consume_safe_tag_prefix(ctx, THINK_CLOSE)
                break
            reasoning_delta += ctx.buffer[:close_idx]
            ctx.buffer = ctx.buffer[close_idx + len(THINK_CLOSE):]
            ctx.inside_think = False
        else:
            open_idx = ctx.buffer.find(THINK_OPEN)
            if open_idx == -1:
                content_delta += _consume_safe_tag_prefix(ctx, THINK_OPEN)
                break
            content_delta += ctx.buffer[:open_idx]
            ctx.buffer = ctx.buffer[open_idx + len(THINK_OPEN):]
            ctx.inside_think = True
    return {"reasoning_delta": reasoning_delta or None, "content_delta": content_delta or None}


def flush_think_buffer(ctx: ThinkState) -> JsonRecord:
    """Release what the parser still holds at the end of the stream."""
    if not ctx.buffer:
        return {"reasoning_delta": None, "content_delta": None}
    remaining = ctx.buffer
    ctx.buffer = ""
    if ctx.inside_think:
        return {"reasoning_delta": remaining or None, "content_delta": None}
    return {"reasoning_delta": None, "content_delta": remaining or None}


# ── helpers/schemaCoercion.ts (sanitizeToolId) ───────────────────────────
def sanitize_tool_id(tool_id: Optional[str]) -> str:
    """A tool_use id Anthropic accepts; mints a random one when there is none."""
    if not tool_id:
        return f"tool_{str(uuid.uuid4()).replace('-', '_')}"
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "_", tool_id)
    return sanitized or f"tool_{str(uuid.uuid4()).replace('-', '_')}"


# ── services/declaredToolCasing.ts ───────────────────────────────────────
def _declared_name_of(tool: Any) -> str:
    item = _record(tool)
    fn = _record(item.get("function"))
    fn_name = fn.get("name").strip() if isinstance(fn.get("name"), str) else ""
    if fn_name:
        return fn_name
    return item.get("name").strip() if isinstance(item.get("name"), str) else ""


def find_declared_tool_name(request_tools: Any, name: str) -> Optional[str]:
    """The spelling the request's tools[] declares for ``name`` (exact, then case-insensitive)."""
    if not isinstance(request_tools, list):
        return None
    lower = name.lower()
    case_insensitive: Optional[str] = None
    for tool in request_tools:
        declared = _declared_name_of(tool)
        if not declared:
            continue
        if declared == name:
            return declared
        if case_insensitive is None and declared.lower() == lower:
            case_insensitive = declared
    return case_insensitive


def _alias_ledger_name(mapping: dict[str, str], raw_name: str) -> Optional[str]:
    exact = mapping.get(raw_name)
    if isinstance(exact, str) and exact != raw_name:
        return exact
    lower = raw_name.lower()
    for sanitized, original in mapping.items():
        if sanitized.lower() != lower and original.lower() != lower:
            continue
        return original if original != raw_name else None
    return None


def restore_declared_tool_name(raw_name: str, tool_name_map: Any, client_tools: Any) -> str:
    """Tool name for an Anthropic client: alias ledger, then the request's declared casing.

    OmniRoute then upgrades known Claude Code tools to their canonical spelling
    (``claudeCodeToolRemapper``); that step is not ported, so an undeclared name is
    returned as the upstream sent it.
    """
    if not raw_name:
        return raw_name
    mapping = tool_name_map if isinstance(tool_name_map, dict) and tool_name_map else None
    aliased = _alias_ledger_name(mapping, raw_name) if mapping else None
    if aliased is not None:
        return aliased
    declared = find_declared_tool_name(client_tools, raw_name)
    if declared is not None:
        return declared
    return raw_name


# ── utils/toolCallArguments.ts ───────────────────────────────────────────
def _normalize_incoming_fragment(incoming: Any) -> str:
    if isinstance(incoming, str):
        return incoming
    if incoming is None:
        return ""
    if isinstance(incoming, (dict, list)):
        try:
            return _json_dumps(incoming)
        except (TypeError, ValueError):
            return ""
    return ""


def append_tool_call_argument_delta(current: Any, incoming: Any) -> str:
    """Accumulate streamed tool-call ``arguments`` without corrupting them.

    Incremental deltas are appended verbatim; a full snapshot (an identical repeat, or a
    growing superset starting with everything seen) replaces. An already-parsed object
    is serialized instead of being dropped.
    """
    existing = current if isinstance(current, str) else ""
    nxt = _normalize_incoming_fragment(incoming)
    if not nxt:
        return existing
    if nxt == existing:
        return existing
    grows = not existing or nxt.startswith(existing)
    return nxt if grows else existing + nxt


# ── helpers/toolCallShim.ts ──────────────────────────────────────────────
READ_MAX_LIMIT = 2000
_READ_PATH_KEYS = ("file_path", "filePath", "path")


def _coerce_to_array(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if value is None:
        return []
    if isinstance(value, str):
        if value == "":
            return []
        try:
            parsed = _json_loads(value)
        except ValueError:
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def find_tool_call_schema(name: str, schemas: Optional[dict[str, JsonRecord]]) -> Optional[JsonRecord]:
    """Exact spelling wins; restored tool names may differ only in case."""
    if not schemas:
        return None
    exact = schemas.get(name)
    if exact:
        return exact
    for key, schema in schemas.items():
        if key.lower() == (name or "").lower():
            return schema
    return None


def _is_valid_pdf_pages_arg(file_path: Any, pages: Any) -> bool:
    return (
        isinstance(file_path, str)
        and file_path.lower().endswith(".pdf")
        and isinstance(pages, str)
        and re.fullmatch(r"\d+(?:-\d+)?", pages) is not None
    )


def _sanitize_file_path_arg(args: JsonRecord, schema: Optional[JsonRecord]) -> None:
    properties = schema.get("properties") if isinstance(schema, dict) else None
    declared = [k for k in _READ_PATH_KEYS if k in properties] if isinstance(properties, dict) else []

    def is_path(value: Any) -> bool:
        return isinstance(value, str) and len(value) > 0

    path = next((args.get(k) for k in [*declared, *_READ_PATH_KEYS] if is_path(args.get(k))), None)
    if not path:
        return
    if declared:
        for key in _READ_PATH_KEYS:
            if key in declared:
                if not is_path(args.get(key)):
                    args[key] = path
            else:
                args.pop(key, None)
        return
    # No recognizable client path schema: mirror into file_path and filePath, drop `path`.
    args["file_path"] = path
    args["filePath"] = path
    if isinstance(args.get("path"), str):
        del args["path"]


def _sanitize_read_args(args: JsonRecord, schema: Optional[JsonRecord]) -> None:
    _sanitize_file_path_arg(args, schema)
    # Some non-Anthropic models stringify every number.
    if isinstance(args.get("limit"), str) and re.fullmatch(r"\d+", args["limit"]):
        args["limit"] = int(args["limit"])
    if isinstance(args.get("offset"), str) and re.fullmatch(r"-?\d+", args["offset"]):
        args["offset"] = int(args["offset"])
    if _is_number(args.get("limit")):
        limit = args["limit"]
        if limit > READ_MAX_LIMIT:
            args["limit"] = READ_MAX_LIMIT
        if limit < 1:
            del args["limit"]
    if _is_number(args.get("offset")) and args["offset"] < 0:
        args["offset"] = 0
    if "pages" in args:
        target = _first(args.get("file_path"), args.get("filePath"), args.get("path"))
        if not _is_valid_pdf_pages_arg(target, args["pages"]):
            del args["pages"]


def _declared_types(schema: Any) -> list[str]:
    stype = _record(schema).get("type")
    if isinstance(stype, str):
        return [stype]
    return [t for t in stype if isinstance(t, str)] if isinstance(stype, list) else []


def _declares_structured_property(schema: Optional[JsonRecord]) -> bool:
    props = _record(_record(schema).get("properties"))
    for prop in props.values():
        types = _declared_types(prop)
        if "string" not in types and ("array" in types or "object" in types):
            return True
    return False


_UNDEFINED = object()


def _decode_structured_string(value: str, types: list[str]) -> Any:
    want_array = "array" in types
    want_object = "object" in types
    if "string" in types or not (want_array or want_object):
        return _UNDEFINED
    try:
        parsed = _json_loads(value)
    except ValueError:
        return _UNDEFINED
    if isinstance(parsed, list):
        return parsed if want_array else _UNDEFINED
    return parsed if isinstance(parsed, dict) and want_object else _UNDEFINED


def _repair_value(value: Any, schema: Any, changed: list[bool]) -> Any:
    if isinstance(value, str):
        parsed = _decode_structured_string(value, _declared_types(schema))
        if parsed is _UNDEFINED:
            return value
        changed[0] = True
        return _repair_value(parsed, schema, changed)
    if isinstance(value, list):
        items = _record(schema).get("items")
        return [_repair_value(v, items, changed) for v in value] if isinstance(items, dict) else value
    props = _record(schema).get("properties")
    if not isinstance(value, dict) or not isinstance(props, dict):
        return value
    out = dict(value)
    for key in props:
        if key in out:
            out[key] = _repair_value(out[key], props[key], changed)
    return out


def repair_tool_arguments(raw: str, schema: Optional[JsonRecord] = None) -> str:
    """Repair arguments a model sent as JSON-in-a-string (``"tags":"[\\"a\\"]"``).

    A whole-arguments string is unwrapped once; then each value is decoded only where
    the declared schema says array/object. Returns ``raw`` byte for byte when there is
    no schema, no repair, or any doubt.
    """
    if not schema or not raw:
        return raw
    changed = [False]
    try:
        value = _json_loads(raw)
        if isinstance(value, str):
            value = _json_loads(value)
            if not isinstance(value, dict):
                return raw
            changed[0] = True
    except ValueError:
        return raw
    repaired = _repair_value(value, schema, changed)
    return _json_dumps(repaired) if changed[0] else raw


def _read_shim(value: Any, schema: Optional[JsonRecord]) -> Any:
    # Claude Code's Read rejects bad params and retries: clamp oversized limits, negative
    # offsets, stringified numbers and stray `pages` on non-PDF files.
    if not isinstance(value, dict):
        return value
    patched = dict(value)
    _sanitize_read_args(patched, schema)
    return patched


def _submit_pr_review_shim(value: Any, _schema: Optional[JsonRecord]) -> Any:
    if not isinstance(value, dict):
        return value
    patched = dict(value)
    for key in ("functionalChanges", "findings"):
        patched[key] = _coerce_to_array(patched.get(key))
    return patched


_TOOL_SHIMS: dict[str, Callable[[Any, Optional[JsonRecord]], Any]] = {
    "Read": _read_shim,
    "submit_pr_review": _submit_pr_review_shim,
}


def _resolve_tool_call_shim(name: Any) -> Optional[Callable[[Any, Optional[JsonRecord]], Any]]:
    if not isinstance(name, str) or not name:
        return None
    if name in _TOOL_SHIMS:
        return _TOOL_SHIMS[name]
    lower = name.lower()
    for key, fn in _TOOL_SHIMS.items():
        if key.lower() == lower:
            return fn
    return None


def has_tool_call_shim(name: Any, schema: Optional[JsonRecord] = None) -> bool:
    """True for registered shims, or when ``schema`` declares array/object parameters to repair."""
    return _resolve_tool_call_shim(name) is not None or _declares_structured_property(schema)


def apply_tool_call_shim_to_buffer(name: str, raw: str, schema: Optional[JsonRecord] = None) -> str:
    """Corrected JSON for a tool call's assembled arguments (``{}`` for an empty buffer)."""
    shim = _resolve_tool_call_shim(name)
    if shim is None:
        return repair_tool_arguments(raw, schema) if raw else "{}"
    raw = repair_tool_arguments(raw, schema)
    try:
        parsed = _json_loads(raw) if raw else {}
    except ValueError:
        parsed = {}
    return _json_dumps(shim(parsed, schema))


# ── helpers/xmlToolCalls.ts ──────────────────────────────────────────────
_CANDIDATE_PATTERNS = (
    ("invoke", re.compile(r'<invoke\s+name="([^"]*)"\s*>')),
    ("tool_call_tag", re.compile(r"<tool_call>")),
    ("tool_call_text", re.compile(r"TOOL_CALL\s+([A-Za-z0-9_]+):\s*")),
)
_XML_PARAM_OPEN_RE = re.compile(r'<parameter\s+name="([^"]*)"[^>]*>')
_XML_PARAM_CLOSE_RE = re.compile(r"</parameter>")


MAX_CALL_ARGS = 100  # arguments, and different names left open; past that it is no tool call


def _closed_blocks(text: str, opener: re.Pattern[str], closer: Callable[[re.Match[str]], re.Pattern[str]]) -> Iterator[tuple[str, str, str]]:
    """``(name, value, whole)`` of each ``<opener>value</closer>``, left to right: what ``opener(.*?)closer`` finds,
    in linear time. An opener whose closer never comes is looked for once, not from every other opener (a 100 KB
    answer full of them stopped the router for 11 s)."""
    pos, found, missing = 0, 0, set()
    while found < MAX_CALL_ARGS and len(missing) < MAX_CALL_ARGS and (start := opener.search(text, pos)) is not None:
        close = closer(start)
        end = None if close.pattern in missing else close.search(text, start.end())
        if end is None:
            missing.add(close.pattern)
            pos = start.end()
            continue
        yield start.group(1), text[start.end(): end.start()], text[start.start(): end.end()]
        found, pos = found + 1, end.end()


class _Candidates:
    """The next textual tool call of ``text``, left to right. Each pattern is searched again only once its last match
    is behind: looking for the three from every call to the end was quadratic (1 MB of calls stopped the router 18 s)."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._next = {ctype: pattern.search(text) for ctype, pattern in _CANDIDATE_PATTERNS}

    def earliest(self, pos: int) -> Optional[tuple[str, re.Match[str]]]:
        """The first one that starts at ``pos`` or later; ``pos`` never goes back."""
        found: Optional[tuple[str, re.Match[str]]] = None
        for ctype, pattern in _CANDIDATE_PATTERNS:
            match = self._next[ctype]
            if match is not None and match.start() < pos:
                match = self._next[ctype] = pattern.search(self._text, pos)
            if match is not None and (found is None or match.start() < found[1].start()):
                found = (ctype, match)
        return found


# The three below read the call that starts at ``start`` and return where it ends in ``text``.
def _parse_invoke_block(text: str, start: re.Match[str], call_index: int) -> Optional[JsonRecord]:
    end = text.find("</invoke>", start.start())
    if end == -1:
        return None
    inner_xml = text[start.end(): end]
    args = {n: v.strip() for n, v, _ in _closed_blocks(inner_xml, _XML_PARAM_OPEN_RE, lambda _m: _XML_PARAM_CLOSE_RE)}
    return {
        "end": end + len("</invoke>"),
        "tool_call": {"id": f"toolu_xml_{_now_ms()}_{call_index}", "name": start.group(1), "args": args},
    }


def _parse_tool_call_tag(text: str, start: re.Match[str], call_index: int) -> Optional[JsonRecord]:
    close = text.find("</tool_call>", start.end())
    if close == -1:
        return None
    inner_json = text[start.end(): close].strip()
    end = close + len("</tool_call>")
    try:
        parsed = _json_loads(inner_json)
        if parsed is None:
            raise ValueError("null tool call")
        if not isinstance(parsed, dict):
            return {"end": end}
        name = parsed.get("name") if _truthy(parsed.get("name")) else (parsed.get("tool_name") if _truthy(parsed.get("tool_name")) else "")
        raw_args = next((parsed[k] for k in ("arguments", "args", "parameters") if _truthy(parsed.get(k))), {})
        args = _json_loads(raw_args) if isinstance(raw_args, str) else raw_args
        if not name:
            return {"end": end}
        return {"end": end, "tool_call": {"id": f"toolu_txt_{_now_ms()}_{call_index}", "name": name, "args": args}}
    except ValueError:
        return {"end": end, "passthrough": True}


_JSON_TOKEN_RE = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"|["{}]', re.DOTALL)


def _find_json_object_end(text: str, pos: int) -> int:
    """Index just past the first balanced top-level JSON object from ``pos``, or -1 while still open."""
    depth = 0
    for token in _JSON_TOKEN_RE.finditer(text, pos):  # runs again on every streamed delta: whole strings at a time
        kind = token.group()
        if kind == '"':
            return -1  # a string still open
        if kind == "{":
            depth += 1
        elif kind == "}":
            depth -= 1
            if depth == 0:
                return token.end()
        if depth > MAX_CALL_ARGS:
            return len(text)  # not an object any tool takes: its JSON won't parse, so it stays as text
    return -1


def _parse_tool_call_text(text: str, start: re.Match[str], call_index: int) -> Optional[JsonRecord]:
    end = _find_json_object_end(text, start.end())
    if end == -1:
        return None
    try:
        args = _json_loads(text[start.end(): end])
        return {"end": end, "tool_call": {"id": f"toolu_txt_{_now_ms()}_{call_index}", "name": start.group(1), "args": args}}
    except ValueError:
        return {"end": end, "passthrough": True}


_CANDIDATE_PARSERS = {"invoke": _parse_invoke_block, "tool_call_tag": _parse_tool_call_tag, "tool_call_text": _parse_tool_call_text}


def extract_xml_invoke_blocks(text: str, state: JsonRecord, accept: Optional[AcceptCall] = None) -> JsonRecord:
    """Pull textual tool calls (``<invoke name=…>``, ``<tool_call>{json}</tool_call>``,
    ``TOOL_CALL name: {json}``) out of text, keeping an incomplete body in
    ``state["_xml_invoke_buffer"]`` for the next chunk. Returns ``{cleaned, tool_calls}``.
    """
    tool_calls: list[JsonRecord] = []
    text = (state.get("_xml_invoke_buffer") or "") + text
    state["_xml_invoke_buffer"] = ""
    cleaned: list[str] = []
    candidates, pos = _Candidates(text), 0
    while (first := candidates.earliest(pos)) is not None:
        ctype, match = first
        cleaned.append(text[pos: match.start()])
        consumed = _CANDIDATE_PARSERS[ctype](text, match, len(tool_calls))
        if consumed is None:
            state["_xml_invoke_buffer"] = text[match.start():]
            pos = len(text)
            break
        pos = consumed["end"]
        whole = text[match.start(): pos]
        if consumed.get("passthrough"):
            cleaned.append(whole)
        call = consumed.get("tool_call")
        if call and accept is not None and not accept(call["name"], whole, cleaned):
            cleaned.append(whole)
        elif call:
            tool_calls.append(call)
    cleaned.append(text[pos:])
    return {"cleaned": "".join(cleaned), "tool_calls": tool_calls}


# ── utils/dsmlToolCalls.ts ───────────────────────────────────────────────
# DeepSeek-V4-Flash sometimes writes tool calls as text between full-width-pipe
# (U+FF5C) markers, ``<｜DSML｜:Read><path>x</path></｜DSML｜:Read>``, or leaves only
# stray closing markers after truncating one. ASCII pipes are accepted too.
_FW = "[｜|]"
_DSML_OPEN_RE = re.compile(rf"<{_FW}DSML{_FW}:(\w+)([^>]{{0,1000}})>", re.IGNORECASE | re.ASCII)
_DSML_TAG_OPEN_RE = re.compile(r"<(\w+)>", re.ASCII)
_DSML_PARAM_OPEN_RE = re.compile(r'<parameter\s+name="([^"]*)"[^>]*>', re.IGNORECASE)
_DSML_PARAM_CLOSE_RE = re.compile(r"</parameter>", re.IGNORECASE)
_DSML_STRAY_CLOSE_RE = re.compile(
    rf"</{_FW}DSML{_FW}(?:tool_calls|invoke|parameter)\s*>\n*|</(?:parameter|invoke)>\n*", re.IGNORECASE
)
_DSML_PARTIAL_OPEN_RE = re.compile(rf"(<{_FW}DSML{_FW}[^<]*)\Z", re.IGNORECASE)
_DSML_DETECT_RE = re.compile(r"[/]?[｜|]DSML[｜|]")


def _dsml_close_re(name: str) -> re.Pattern[str]:
    return re.compile(rf"</{_FW}DSML{_FW}:{re.escape(name)}\s*>", re.IGNORECASE)


def has_dsml_tool_calls(text: Any) -> bool:
    return isinstance(text, str) and bool(text) and _DSML_DETECT_RE.search(text) is not None


def _parse_dsml_args(inner: str) -> JsonRecord:
    """Named ``<parameter name="x">`` children win; bare ``<tag>value</tag>`` children use the tag name."""
    args: JsonRecord = {}
    consumed: list[str] = []
    for name, value, whole in _closed_blocks(inner, _DSML_PARAM_OPEN_RE, lambda _m: _DSML_PARAM_CLOSE_RE):
        args[name] = value.strip()
        consumed.append(whole)
    for name, value, whole in _closed_blocks(inner, _DSML_TAG_OPEN_RE, lambda m: re.compile(f"</{m.group(1)}>")):
        if any(whole in c for c in consumed):
            continue
        args[name] = value.strip()
        consumed.append(whole)
    return args


def parse_dsml_tool_calls(text: str, accept: Optional[AcceptCall] = None) -> JsonRecord:
    """Complete DSML blocks -> OpenAI tool calls; stray closers removed; a partial
    opener at the tail is returned as ``holdback``. Returns ``{content, tool_calls, holdback}``.
    """
    if not text or not isinstance(text, str):
        return {"content": text or "", "tool_calls": [], "holdback": ""}
    tool_calls: list[JsonRecord] = []
    cleaned: list[str] = []
    pos = 0
    while pos < len(text):
        open_match = _DSML_OPEN_RE.search(text, pos)
        if open_match is None:
            tail = _DSML_STRAY_CLOSE_RE.sub("", text[pos:])
            holdback = ""
            partial = _DSML_PARTIAL_OPEN_RE.search(tail)
            if partial:
                holdback = partial.group(1)
                tail = tail[: partial.start()]
            cleaned.append(tail)
            return {"content": "".join(cleaned), "tool_calls": tool_calls, "holdback": holdback}
        cleaned.append(_DSML_STRAY_CLOSE_RE.sub("", text[pos: open_match.start()]))
        tool_name = open_match.group(1)
        close_match = _dsml_close_re(tool_name).search(text, open_match.end())
        if close_match is None:
            # Opener without its closer: hold it back rather than leak the marker.
            return {"content": "".join(cleaned), "tool_calls": tool_calls, "holdback": text[open_match.start():]}
        pos = close_match.end()
        raw = text[open_match.start(): pos]
        if accept is not None and not accept(tool_name, raw, cleaned):
            cleaned.append(raw)
            continue
        args = _parse_dsml_args(text[open_match.end(): close_match.start()])
        tool_calls.append(
            {
                "id": f"call_dsml_{uuid.uuid4().hex[:10]}",
                "type": "function",
                "function": {"name": tool_name, "arguments": _json_dumps(args)},
            }
        )
    return {"content": "".join(cleaned), "tool_calls": tool_calls, "holdback": ""}


# ── utils/dotsToolCalls.ts ───────────────────────────────────────────────
# Dots Studio models write tool calls as ``<dots_function_call>`` blocks holding an
# ``<invoke name=…>`` with ``<parameter>`` tags, or a JSON object.
_DOTS_OPEN_RE = re.compile(r"<dots_function_call\b[^>]*>", re.IGNORECASE)
_DOTS_CLOSE_RE = re.compile(r"</dots_function_call>", re.IGNORECASE)
_DOTS_OPEN_TAG = "<dots_function_call"
_DOTS_UNCLOSED_OPEN_RE = re.compile(r"<dots_function_call(?:\s[^<>]*)?\Z", re.IGNORECASE)
_DOTS_INVOKE_OPEN_RE = re.compile(r'<invoke\s+name="([^"]+)"[^>]*>', re.IGNORECASE)
_DOTS_INVOKE_CLOSE_RE = re.compile(r"</invoke>", re.IGNORECASE)
_DOTS_PARAM_OPEN_RE = re.compile(r'<parameter\s+name="([^"]+)"[^>]*>', re.IGNORECASE)
_DOTS_PARAM_CLOSE_RE = re.compile(r"</parameter>", re.IGNORECASE)


def _try_parse_json(text: str, fallback: Any) -> Any:
    try:
        return _json_loads(text)
    except ValueError:
        return fallback


def _js_parse_int(text: str) -> Optional[int]:
    match = re.match(r"\s*([+-]?\d+)", text)
    return int(match.group(1)) if match else None


def _js_parse_float(text: str) -> Optional[float]:
    match = re.match(r"\s*([+-]?(?:\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?))", text)
    if not match:
        return None
    return _js_number(float(match.group(1)))


def _js_number(value: float) -> Any:
    """A float as JavaScript would serialize it: integral values without ``.0``."""
    return int(value) if math.isfinite(value) and value.is_integer() else value


def _coerce_untyped(value: str) -> Any:
    trimmed = value.strip()
    if (trimmed.startswith("{") and trimmed.endswith("}")) or (trimmed.startswith("[") and trimmed.endswith("]")):
        return _try_parse_json(trimmed, value)
    if trimmed.startswith('"') and trimmed.endswith('"'):
        return _try_parse_json(trimmed, trimmed[1:-1])
    if trimmed == "true":
        return True
    if trimmed == "false":
        return False
    if trimmed == "null":
        return None
    if re.fullmatch(r"-?\d+", trimmed):
        return int(trimmed)
    if re.fullmatch(r"-?\d+\.\d+", trimmed):
        return _js_number(float(trimmed))
    return value


def _coerce_typed(value: str, stype: Any) -> Any:
    trimmed = value.strip()
    if stype in ("integer", "number"):
        number = _js_parse_int(trimmed) if stype == "integer" else _js_parse_float(trimmed)
        return value if number is None else number
    if stype == "boolean":
        if trimmed == "true":
            return True
        if trimmed == "false":
            return False
        return value
    if stype == "null":
        return None
    if stype in ("array", "object"):
        return _try_parse_json(trimmed, value)
    return value


def _coerce_dots_value(value: str, schema: Any) -> Any:
    if not isinstance(schema, dict):
        return _coerce_untyped(value)
    return _coerce_typed(value, schema.get("type"))


def _resolve_schema_ref(schema: Any, defs: JsonRecord) -> Any:
    if not isinstance(schema, dict) or not isinstance(schema.get("$ref"), str):
        return schema
    ref = schema["$ref"]
    for prefix in ("#/$defs/", "#/definitions/"):
        if ref.startswith(prefix):
            return defs.get(ref[len(prefix):]) or schema
    return schema


def _get_parameter_schema(root_schema: Any, param_name: str, defs: JsonRecord) -> Any:
    if not isinstance(root_schema, dict):
        return None
    schema = _record(_resolve_schema_ref(root_schema, defs))
    param_schema = _record(schema.get("properties")).get(param_name)
    if not param_schema:
        return None
    return _resolve_schema_ref(param_schema, defs)


def _collect_defs(schema: Any, defs: JsonRecord) -> None:
    if not isinstance(schema, dict):
        return
    for key in ("$defs", "definitions"):
        group = schema.get(key)
        if isinstance(group, dict):
            defs.update(group)
    for key in ("anyOf", "oneOf", "allOf"):
        branches = schema.get(key)
        if isinstance(branches, list):
            for branch in branches:
                _collect_defs(branch, defs)


def has_dots_tool_calls(text: Any) -> bool:
    return isinstance(text, str) and bool(text) and re.search(r"<dots_function_call\b", text, re.IGNORECASE) is not None


def _dots_partial_opener_start(text: str) -> int:
    unclosed = _DOTS_UNCLOSED_OPEN_RE.search(text)
    if unclosed:
        return unclosed.start()
    last_lt = text.rfind("<")
    if last_lt == -1:
        return -1
    return last_lt if _DOTS_OPEN_TAG.startswith(text[last_lt:].lower()) else -1


def needs_dots_parsing(text: Any) -> bool:
    """A dots block, or a trailing partial opener, that a streamed delta must not leak."""
    if not isinstance(text, str) or not text:
        return False
    return has_dots_tool_calls(text) or _dots_partial_opener_start(text) != -1


def strip_dots_tool_call_blocks(text: Any) -> Any:
    if not isinstance(text, str) or not text:
        return text
    stripped = re.sub(r"<dots_function_call\b[^>]*>.*?</dots_function_call>", "", text, flags=re.IGNORECASE | re.DOTALL)
    return re.sub(r"\n{3,}", "\n\n", stripped).strip()


def _schema_of_tool(tool: Any) -> Any:
    item = _record(tool)
    if not item:
        return None
    fn = _record(item.get("function"))
    return _first(fn.get("parameters"), item.get("input_schema"), item.get("parameters"))


def parse_dots_tool_calls(
    text: str, *, tools: Optional[list[Any]] = None, final: bool = False, accept: Optional[AcceptCall] = None
) -> JsonRecord:
    """Complete dots blocks -> OpenAI tool calls (``{content, tool_calls, holdback}``).

    With ``tools`` declared, unknown tool names stay as content and parameters are typed
    from the schemas. Incomplete blocks are held back while streaming; with
    ``final=True`` they stay in the content.
    """
    if not text or not isinstance(text, str):
        return {"content": text or "", "tool_calls": [], "holdback": ""}
    declared = tools if isinstance(tools, list) else []
    schemas: dict[str, Any] = {}
    defs: JsonRecord = {}
    for tool in declared:
        name = _declared_name_of(tool)
        schema = _schema_of_tool(tool)
        if not name or not schema:
            continue
        schemas[name] = schema
        _collect_defs(schema, defs)

    def resolve_name(name: str) -> Optional[str]:
        if not declared:
            return name
        return find_declared_tool_name(declared, name)

    def make_call(name: str, args: str) -> JsonRecord:
        return {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function", "function": {"name": name, "arguments": args}}

    def parse_invoke_body(inner: str) -> Any:
        invoke = _DOTS_INVOKE_OPEN_RE.search(inner)
        if invoke is None:
            return None
        tool_name = resolve_name(invoke.group(1))
        if tool_name is None:
            return _UNDEFINED
        invoke_end = _DOTS_INVOKE_CLOSE_RE.search(inner)
        invoke_inner = inner[invoke.end(): invoke_end.start()] if invoke_end else ""
        args = {
            param: _coerce_dots_value(value, _get_parameter_schema(schemas.get(tool_name), param, defs))
            for param, value, _ in _closed_blocks(invoke_inner, _DOTS_PARAM_OPEN_RE, lambda _m: _DOTS_PARAM_CLOSE_RE)
        }
        return make_call(tool_name, _json_dumps(args))

    def parse_json_body(inner: str) -> Optional[JsonRecord]:
        start, end = inner.find("{"), inner.rfind("}")
        if start == -1 or end < start:
            return None
        parsed = _try_parse_json(inner[start: end + 1], None)
        if not isinstance(parsed, dict):
            return None
        raw_name = parsed.get("name") if _truthy(parsed.get("name")) else _record(parsed.get("function")).get("name")
        if not isinstance(raw_name, str) or not raw_name:
            return None
        tool_name = resolve_name(raw_name)
        if tool_name is None:
            return None
        raw_args = next((parsed[k] for k in ("arguments", "args", "parameters") if _truthy(parsed.get(k))), {})
        args = _try_parse_json(raw_args, None) if isinstance(raw_args, str) else raw_args
        if not isinstance(args, dict):
            return None
        return make_call(tool_name, _json_dumps(args))

    tool_calls: list[JsonRecord] = []
    cleaned: list[str] = []
    pos = 0
    while pos < len(text):
        open_match = _DOTS_OPEN_RE.search(text, pos)
        if open_match is None:
            tail = text[pos:]
            start = -1 if final else _dots_partial_opener_start(tail)
            if start == -1:
                return {"content": "".join(cleaned) + tail, "tool_calls": tool_calls, "holdback": ""}
            return {"content": "".join(cleaned) + tail[:start], "tool_calls": tool_calls, "holdback": tail[start:]}
        cleaned.append(text[pos: open_match.start()])
        close_match = _DOTS_CLOSE_RE.search(text, open_match.end())
        if close_match is None:
            block = text[open_match.start():]
            if final:
                return {"content": "".join(cleaned) + block, "tool_calls": tool_calls, "holdback": ""}
            return {"content": "".join(cleaned), "tool_calls": tool_calls, "holdback": block}
        inner = text[open_match.end(): close_match.start()]
        pos = close_match.end()
        call = parse_invoke_body(inner)
        if call is None:
            call = parse_json_body(inner)
        raw = open_match.group(0) + inner + close_match.group(0)
        if isinstance(call, dict) and (accept is None or accept(call["function"]["name"], raw, cleaned)):
            tool_calls.append(call)
        else:  # unparseable, undeclared or refused: keep as content
            cleaned.append(raw)
    return {"content": "".join(cleaned), "tool_calls": tool_calls, "holdback": ""}


# ── helpers/markdownBoundary.ts ──────────────────────────────────────────
# A chunk boundary inside a Markdown token (```lang, **) would render broken until the
# next delta: an incomplete trailing token is held back and emitted with the next chunk.
MAX_HOLD_CHARS = 32
_FENCE_SUFFIX_RE = re.compile(r"(?<!`)(`{1,2}[A-Za-z0-9_+#-]*|`{3,}[^`\r\n]+)\Z")
_EMPH_SUFFIX_RE = re.compile(r"(?<!\*)\*{1,3}\Z")


def _is_opener_context(text: str, suffix_start: int) -> bool:
    if suffix_start <= 0:
        return True
    return re.match(r"[A-Za-z0-9_]", text[suffix_start - 1]) is None


def _scan_backtick_state(
    text: str,
    initial_run: int,
    initial_trailing_backslash: bool,
    initial_fence_run: int,
    initial_fence_opening: bool,
    initial_fence_closing_run: int,
    initial_line_indent: int,
) -> JsonRecord:
    open_run = initial_run
    fence_run = initial_fence_run
    fence_opening = initial_fence_opening
    fence_closing_run = initial_fence_closing_run
    line_indent = initial_line_indent
    backslashes = 1 if open_run == 0 and fence_run == 0 and initial_trailing_backslash else 0
    n = len(text)
    index = 0

    def run_end_from(i: int) -> int:
        j = i + 1
        while j < n and text[j] == "`":
            j += 1
        return j

    while index < n:
        char = text[index]
        if fence_opening:
            if char in ("\n", "\r"):
                fence_opening = False
                line_indent = 0
            elif char == "`" and line_indent == -1:
                end = run_end_from(index)
                fence_run += end - index
                index = end
                continue
            elif char == "`":
                open_run = fence_run
                fence_run = 0
                fence_opening = False
                continue
            else:
                line_indent = 4
            index += 1
            continue

        if fence_closing_run:
            if char in ("\n", "\r"):
                fence_run = 0
                fence_closing_run = 0
                line_indent = 0
            elif char == "`" and line_indent == -1:
                end = run_end_from(index)
                fence_closing_run += end - index
                index = end
                continue
            elif char in (" ", "\t"):
                line_indent = 4
            else:
                fence_closing_run = 0
                line_indent = 4
            index += 1
            continue

        if fence_run:
            if char in ("\n", "\r"):
                line_indent = 0
                index += 1
                continue
            if char == " " and line_indent < 4:
                line_indent += 1
                index += 1
                continue
            if char == "`" and line_indent <= 3:
                end = run_end_from(index)
                run_length = end - index
                if run_length >= fence_run:
                    fence_closing_run = run_length
                    line_indent = -1
                else:
                    line_indent = 4
                index = end
                continue
            line_indent = 4
            index += 1
            continue

        if char != "`":
            if char in ("\n", "\r"):
                line_indent = 0
            elif char == " " and line_indent < 4:
                line_indent += 1
            else:
                line_indent = 4
            if open_run == 0:
                backslashes = backslashes + 1 if char == "\\" else 0
            index += 1
            continue
        if open_run == 0 and backslashes % 2 == 1:
            backslashes = 0
            line_indent = 4
            index += 1
            continue
        end = run_end_from(index)
        run_length = end - index
        if open_run == 0 and run_length >= 3 and line_indent <= 3:
            fence_run = run_length
            fence_opening = True
            line_indent = -1
        elif open_run == 0:
            open_run = run_length
        elif open_run == run_length:
            open_run = 0
        if not fence_opening:
            line_indent = 4
        backslashes = 0
        index = end

    return {
        "backtick_run": open_run,
        "trailing_backslash": open_run == 0 and fence_run == 0 and backslashes % 2 == 1,
        "fence_run": fence_run,
        "fence_opening": fence_opening,
        "fence_closing_run": fence_closing_run,
        "line_indent": line_indent,
    }


def split_markdown_boundary(
    text: str,
    prior_backtick_run: int = 0,
    prior_trailing_backslash: bool = False,
    prior_fence_run: int = 0,
    prior_fence_opening: bool = False,
    prior_fence_closing_run: int = 0,
    prior_line_indent: int = 0,
) -> JsonRecord:
    """Split ``text`` into ``emit`` and a trailing incomplete Markdown token to ``hold``."""
    if not text:
        return {"emit": "", "hold": ""}
    prior = (
        prior_backtick_run,
        prior_trailing_backslash,
        prior_fence_run,
        prior_fence_opening,
        prior_fence_closing_run,
        prior_line_indent,
    )

    fence_match = _FENCE_SUFFIX_RE.search(text)
    if fence_match:
        suffix = fence_match.group(0)
        suffix_start = len(text) - len(suffix)
        run_length = len(re.match(r"`+", suffix).group(0)) if suffix.startswith("`") else 0
        scanned = _scan_backtick_state(text[:suffix_start], *prior)
        open_run = scanned["backtick_run"]
        closes_known_run = open_run == run_length
        may_complete_known_run = open_run > run_length
        if (
            len(suffix) <= MAX_HOLD_CHARS
            and scanned["fence_run"] == 0
            and not closes_known_run
            and (may_complete_known_run or _is_opener_context(text, suffix_start))
        ):
            emit = text[: -len(suffix)]
            return {"emit": emit, "hold": suffix, **_scan_backtick_state(emit, *prior)}

    emph_match = _EMPH_SUFFIX_RE.search(text)
    if emph_match:
        suffix = emph_match.group(0)
        if _is_opener_context(text, len(text) - len(suffix)):
            emit = text[: -len(suffix)]
            return {"emit": emit, "hold": suffix, **_scan_backtick_state(emit, *prior)}

    return {"emit": text, "hold": "", **_scan_backtick_state(text, *prior)}


# ── utils/directivePreambleStripper.ts (createDirectivePreambleStripper) ──
class DirectivePreambleStripper:
    """Drop a known directive when the stream starts by echoing it, across chunk boundaries.

    Call it per chunk; it returns what may be emitted. Text still matching a prefix of
    the directive is held; on divergence it is released with the rest. ``flush()`` at
    the end releases a prefix that never completed.
    """

    def __init__(self, directive: str) -> None:
        self.directive = directive
        self.done = not directive
        self.position = 0

    def __call__(self, text: str) -> str:
        if self.done or text == "":
            return text
        directive = self.directive
        i = 0
        while self.position < len(directive) and i < len(text):
            if text[i] == directive[self.position]:
                self.position += 1
                i += 1
            else:
                self.done = True
                return directive[: self.position] + text
        if self.position == len(directive):
            self.done = True
            return text[i:]
        return ""

    def flush(self) -> str:
        if self.done:
            return ""
        self.done = True
        held = self.directive[: self.position]
        self.position = 0
        return held


# ── helpers/chatCacheRead.ts, utils/cacheWriteUsage.ts, pickCacheCreationTokens.ts ──
def _usable_token_counter(value: Any) -> bool:
    return _is_number(value) and math.isfinite(value) and value >= 0


def _js_to_number(value: Any) -> float:
    if _is_number(value) and math.isfinite(value):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = float(value.strip())
        except ValueError:
            return 0
        return parsed if math.isfinite(parsed) else 0
    return 0


def _legacy_cache_read(value: Any) -> Any:
    # Only the legacy Chat fields accept numeric strings; a string zero is not a reported zero.
    if isinstance(value, str):
        number = _js_to_number(value)
        return number if number else None
    return value


def read_chat_cache_read_counter(value: Any) -> Optional[float]:
    """Cached prompt tokens under any of the aliases Chat upstreams use."""
    usage = _record(value)
    for candidate in (
        _legacy_cache_read(_record(usage.get("prompt_tokens_details")).get("cached_tokens")),
        _legacy_cache_read(usage.get("cached_tokens")),
        _record(usage.get("input_tokens_details")).get("cached_tokens"),
        usage.get("cache_read_input_tokens"),
    ):
        if _usable_token_counter(candidate):
            return candidate
    return None


def _counter(value: Any) -> Optional[float]:
    return value if _usable_token_counter(value) else None


def _total_counter(value: Any) -> Optional[float]:
    if isinstance(value, str) and value.strip() != "":
        try:
            value = float(value)
            if value.is_integer():
                value = int(value)
        except ValueError:
            return None
    return _counter(value)


def _cache_write_sources(value: Any) -> tuple[JsonRecord, Any, Any]:
    usage = _record(value)
    prompt = _record(usage.get("prompt_tokens_details"))
    inp = _record(usage.get("input_tokens_details"))
    raw_total = _first(
        usage.get("cache_creation_input_tokens"),
        prompt.get("cache_creation_tokens"),
        inp.get("cache_creation_tokens"),
        prompt.get("cache_creation_input_tokens"),
        inp.get("cache_creation_input_tokens"),
        prompt.get("cache_write_tokens"),
        inp.get("cache_write_tokens"),
        usage.get("cache_write_tokens"),
        usage.get("cacheCreation"),
        usage.get("cache_created_input_tokens"),  # DigitalOcean Chat Completions
    )
    raw_tiers = _first(usage.get("cache_creation"), prompt.get("cache_creation"), inp.get("cache_creation"))
    return usage, raw_total, raw_tiers


_TIER_KEYS = ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")


def read_cache_write_usage(value: Any) -> JsonRecord:
    """Provider-reported cache-write total and 5m/1h tiers, with a consistency status.

    OmniRoute's internal ``usage_evidence`` metadata is not ported.
    """
    usage, raw_total, raw_tiers = _cache_write_sources(value)
    tiers = _record(raw_tiers)
    five = _counter(tiers.get("ephemeral_5m_input_tokens"))
    hour = _counter(tiers.get("ephemeral_1h_input_tokens"))
    total_sum = (five or 0) + (hour or 0)
    total = _total_counter(raw_total)
    if total is None and raw_total is None and five is not None and hour is not None and math.isfinite(total_sum):
        total = total_sum
    invalid = (
        (raw_total is not None and _total_counter(raw_total) is None)
        or (raw_tiers is not None and not isinstance(raw_tiers, dict))
        or any(tiers.get(k) is not None and _counter(tiers.get(k)) is None for k in _TIER_KEYS)
        or usage.get("cache_creation_tier_status") == "invalid"
        or not math.isfinite(total_sum)
    )
    inconsistent = usage.get("cache_creation_tier_status") == "inconsistent" or (
        total is not None and (total_sum > total or (five is not None and hour is not None and total_sum != total))
    )
    if invalid:
        status = "invalid"
    elif inconsistent:
        status = "inconsistent"
    elif five is not None and hour is not None:
        status = "reported"
    elif five is not None or hour is not None:
        status = "partial"
    else:
        status = "unknown"
    return {
        "total": total,
        "five_minute": five,
        "one_hour": hour,
        "unknown": None if total is None else (total if invalid or inconsistent else total - total_sum),
        "status": status,
    }


def cache_creation_fields(value: Any) -> JsonRecord:
    """The cache-write fields of a usage block, rebuilt (tiers, total, status)."""
    _usage, _raw_total, raw_tiers = _cache_write_sources(value)
    diagnostic = read_cache_write_usage(value)
    bad = diagnostic["status"] in ("invalid", "inconsistent")
    if raw_tiers is None:
        return {"cache_creation_tier_status": diagnostic["status"]} if bad else {}
    tiers = dict(_record(raw_tiers))
    for key in _TIER_KEYS:
        if _counter(tiers.get(key)) is None:
            tiers.pop(key, None)
    out: JsonRecord = {"cache_creation": tiers}
    if diagnostic["total"] is not None:
        out["cache_creation_input_tokens"] = diagnostic["total"]
    if bad:
        out["cache_creation_tier_status"] = diagnostic["status"]
    return out


def merge_cache_creation_fields(previous: Any, incoming: Any) -> JsonRecord:
    """Merge cumulative cache-write receipts: missing buckets never erase valid ones."""
    before = cache_creation_fields(previous)
    nxt = cache_creation_fields(incoming)
    merged: JsonRecord = {**before, **nxt}
    if "cache_creation" in before or "cache_creation" in nxt:
        merged["cache_creation"] = {**_record(before.get("cache_creation")), **_record(nxt.get("cache_creation"))}
        total = _total_counter(_cache_write_sources(incoming)[1])
        if total is None:
            total = _total_counter(_cache_write_sources(previous)[1])
        if total is not None:
            merged["cache_creation_input_tokens"] = total
    statuses = (read_cache_write_usage(previous)["status"], read_cache_write_usage(incoming)["status"])
    if "invalid" in statuses:
        merged["cache_creation_tier_status"] = "invalid"
    elif "inconsistent" in statuses:
        merged["cache_creation_tier_status"] = "inconsistent"
    return cache_creation_fields(merged)


def _nested_named_write(usage: JsonRecord) -> Any:
    prompt = _record(usage.get("prompt_tokens_details"))
    inp = _record(usage.get("input_tokens_details"))
    return _first(
        prompt.get("cache_creation_tokens"),
        inp.get("cache_creation_tokens"),
        prompt.get("cache_creation_input_tokens"),
        inp.get("cache_creation_input_tokens"),
    )


def _is_top_level_cache_write_only(usage: Any) -> bool:
    """A top-level ``cache_write_tokens`` alias alone has no verified inclusion contract."""
    if not isinstance(usage, dict) or not _truthy(usage.get("cache_write_tokens")):
        return False
    prompt = _record(usage.get("prompt_tokens_details"))
    inp = _record(usage.get("input_tokens_details"))
    return (
        usage.get("cache_creation_input_tokens") is None
        and _nested_named_write(usage) is None
        and _first(prompt.get("cache_write_tokens"), inp.get("cache_write_tokens")) is None
    )


def _first_number(*candidates: Any) -> float:
    for value in candidates:
        if _is_number(value):
            return value
    return 0


def _read_usage_counters(usage: JsonRecord) -> JsonRecord:
    """Prompt/output/cache counters under Chat (prompt_tokens…) or Responses (input_tokens…) naming."""
    prompt_details = _record(usage.get("prompt_tokens_details"))
    input_details = _record(usage.get("input_tokens_details"))
    in_prompt = _first(prompt_details.get("cache_creation_in_prompt"), input_details.get("cache_creation_in_prompt"))
    return {
        "prompt_tokens": _first_number(usage.get("prompt_tokens"), usage.get("input_tokens")),
        "output_tokens": _first_number(usage.get("completion_tokens"), usage.get("output_tokens")),
        "cache_read": read_chat_cache_read_counter(usage),
        "cache_create": None if _is_top_level_cache_write_only(usage) else read_cache_write_usage(usage)["total"],
        "write_in_prompt": in_prompt is not False,
        "reasoning_tokens": _first_number(
            _first(
                _record(usage.get("completion_tokens_details")).get("reasoning_tokens"),
                _record(usage.get("output_tokens_details")).get("reasoning_tokens"),
                usage.get("reasoning_tokens"),
            )
        ),
    }


def _to_claude_client_usage(usage: Optional[JsonRecord]) -> JsonRecord:
    """Client-facing usage: the accounting-only ``reasoning_tokens`` is not Anthropic's shape."""
    if not usage:
        return {"input_tokens": 0, "output_tokens": 0}
    if "reasoning_tokens" not in usage:
        return usage
    return {k: v for k, v in usage.items() if k != "reasoning_tokens"}


# ── Options ──────────────────────────────────────────────────────────────
def _tool_schema_map(tools: Any) -> Optional[dict[str, JsonRecord]]:
    """name -> parameters schema of a tools[] list, Anthropic or OpenAI shape."""
    if not isinstance(tools, list):
        return None
    out: dict[str, JsonRecord] = {}
    for tool in tools:
        item = _record(tool)
        if not item:
            continue
        fn = _record(item.get("function"))
        name = fn.get("name") if isinstance(fn.get("name"), str) else (item.get("name") if isinstance(item.get("name"), str) else "")
        name = name.strip()
        if not name:
            continue
        schema = _first(fn.get("parameters"), item.get("parameters"), item.get("input_schema"))
        if isinstance(schema, dict):
            out[name] = schema
    return out or None


# ── OmniLLm: which tool calls written as text are really calls (not in OmniRoute) ─────────────
# Per answer, tool calls looked at (taken or not) and characters read for it, since each look reads the answer so far:
# the rest stay as text.
MAX_TEXT_TOOL_CALLS = 32
MAX_TEXT_LOOKED_AT = 2_000_000
#: What Claude Code's Read (``12→``) and ``grep -n`` (``file:12:``, ``file-12-`` around a match) put before each line.
_LINE_NUMBER_RE = re.compile(r"^(?: *\d+[\t→:-]|[^\n:]+:\d+:|[^\n:]+?-\d+-)", re.MULTILINE)
MAX_QUOTE_STEPS = 200_000  # comparisons per answer; past them the text is taken as a quotation
MAX_QUOTE_GAP = 4  # lines in a row that add nothing to a quotation: blank ones, with only their tool's prefix
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_BLANK_LINE_RE = re.compile(r"\n[ \t]*\n")
_TILDE_FENCE_RE = re.compile(r"^ {0,3}~~~", re.MULTILINE)


def _unescape(text: str) -> str:
    """``text`` without entities, JSON escapes (some APIs write ``<`` as ``\\u003c``) or terminal colours."""
    # `(?<!\\)`: a run of backslashes is tried once, not from each of them (quadratic).
    text = re.sub(r"(?<!\\)\\+u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), text)
    text = _ANSI_RE.sub("", text)
    return re.sub(r"(?<!\\)\\+t", "\t", re.sub(r"(?<!\\)\\+[nr]", "\n", html.unescape(text)))


def _squash(text: str) -> str:
    """Only the letters and digits: neither blanks nor the marks of a diff (``+``) or a quotation (``> ``) count."""
    return "".join(re.findall(r"[^\W_]+", text))


class _Quotable:
    """What the client sent, to tell whether a tool call the model wrote only quotes it."""

    def __init__(self, sent: str) -> None:
        sent = _unescape(sent)
        self._lines = "\n".join(filter(None, map(_squash, sent.split("\n")))) + "\n"
        self._whole = (self._lines.replace("\n", ""), _squash(_LINE_NUMBER_RE.sub("", sent)))
        self._steps = 0

    def has(self, raw: str) -> bool:
        raw = _unescape(raw)
        pieces = {_squash(raw), _squash(_LINE_NUMBER_RE.sub("", raw))}
        return any(piece in whole for piece in pieces for whole in self._whole) or any(map(self._in_lines, pieces))

    def _in_lines(self, piece: str) -> bool:
        """Whether ``piece`` is the ends of lines sent one after another, each with whatever its tool put in front (git
        blame, a log, ``grep -r``…). Each line takes all it can: the next one is content with less."""
        first = ""  # a line that ends as ``piece`` begins (or has its first 46 characters): code full of `tool_call(` has none
        for char in reversed(piece[6:46]):
            first = f"(?:\\n|{char}{first})"
        sent = self._lines
        for begin in re.finditer(f"{piece[:6]}(?={first})", sent):
            at = begin.start()
            end = sent.find("\n", at, at + len(piece))
            pos, blank = end - at, 0
            self._steps += 1 + (pos if end != -1 else len(piece)) // 64
            if self._steps > MAX_QUOTE_STEPS:
                return True
            if end == -1 or not piece.startswith(sent[at:end]):
                continue
            while blank <= MAX_QUOTE_GAP and end + 1 < len(sent):
                if self._steps > MAX_QUOTE_STEPS:
                    return True
                start, end = end + 1, sent.find("\n", end + 1)
                self._steps += 1 + (end - start) // 64
                if len(piece) - pos <= end - start and sent.find(piece[pos:], start, end) != -1:
                    return True
                taken = self._taken(piece, pos, start, end)
                pos, blank = pos + taken, 0 if taken else blank + 1
        return False

    def _taken(self, piece: str, pos: int, start: int, end: int) -> int:
        """How much of ``piece`` from ``pos`` the line between ``start`` and ``end`` ends with."""
        at = self._lines.find(piece[pos], max(start, end - len(piece) + pos), end)
        while at != -1 and self._steps <= MAX_QUOTE_STEPS:
            self._steps += 1 + (end - at) // 64
            if piece.startswith(self._lines[at:end], pos):
                return end - at
            at = self._lines.find(piece[pos], at + 1, end)
        return 0


def _ends_inside_code(text: str) -> bool:
    """Whether ``text`` ends inside a Markdown fence, or a code span (one never crosses a blank line)."""
    if _scan_backtick_state(text, 0, False, 0, False, 0, 0)["fence_run"] or len(_TILDE_FENCE_RE.findall(text)) % 2:
        return True
    return bool(_scan_backtick_state(_BLANK_LINE_RE.split(text)[-1], 0, False, 0, False, 0, 0)["backtick_run"])


class _Options:
    """The values OmniRoute reads from request state, provider registry or environment."""

    def __init__(self, options: Optional[JsonRecord]) -> None:
        opts = options or {}
        self.requested_thinking: Optional[bool] = opts.get("requested_thinking")
        self.client_tools: Any = opts.get("client_tools")
        schemas = opts.get("tool_schemas")
        self.tool_schemas: Optional[dict[str, JsonRecord]] = (
            schemas if isinstance(schemas, dict) else _tool_schema_map(self.client_tools)
        )
        name_map = opts.get("tool_name_map")
        self.tool_name_map: Optional[dict[str, str]] = name_map if isinstance(name_map, dict) else None
        self.provider: Any = opts.get("provider")
        self.parse_think_tags: Optional[bool] = opts.get("parse_think_tags")
        directive = opts.get("system_instruction_append")
        self.directive: str = directive.strip() if isinstance(directive, str) else ""
        self.terminal_reasoning_recovery = opts.get("terminal_reasoning_recovery") is True
        self.error_on_truncated_stream = opts.get("error_on_truncated_stream") is True
        self.recover_text_tool_calls = opts.get("recover_text_tool_calls", True) is not False
        self.client_messages: Any = opts.get("client_messages")
        self._quotable: Optional[_Quotable] = None
        self._text_calls = 0
        self._looked_at = 0

    def is_call(self, name: Any, raw: str, cleaned: list[str], before: str = "") -> bool:
        """Whether a tool call written as text is the model's own: to a tool the client declared, outside code (the
        answer so far is ``before`` and the pieces of ``cleaned``, joined only if it is needed) and not a copy of
        what the client sent (a model quoting a README must not run what the README says)."""
        if not isinstance(name, str) or self._text_calls >= MAX_TEXT_TOOL_CALLS:
            return False
        if isinstance(self.client_tools, list) and find_declared_tool_name(self.client_tools, name) is None:
            return False
        so_far = before + "".join(cleaned)
        self._text_calls += 1
        self._looked_at += len(so_far)
        if self._looked_at > MAX_TEXT_LOOKED_AT or _ends_inside_code(so_far):
            return False
        if isinstance(self.client_messages, list):
            if self._quotable is None:
                sent = [m.get("content") for m in self.client_messages if isinstance(m, dict) and m.get("role") == "user"]
                self._quotable = _Quotable(json.dumps(sent, ensure_ascii=False))
            if self._quotable.has(raw):
                return False
        return True

    def think_enabled(self, model: Any) -> bool:
        if self.parse_think_tags is not None:
            return bool(self.parse_think_tags)
        return should_parse_textual_reasoning_tags(self.provider, model if isinstance(model, str) else None)


_OPTIONS_DOC = """
    ``options`` (all optional):

    * ``requested_thinking`` (None): the client's thinking intent. ``False`` (opted out)
      suppresses thinking blocks, and a reasoning-only answer is relayed as text;
      ``True``/``None`` relay reasoning as a thinking block.
    * ``client_tools`` (None): the client request's ``tools`` list. Restores the declared
      spelling of tool names, scopes Dots tool calls, and gives the schemas for argument
      repair (JSON-in-a-string decoding, Claude Code ``Read`` clamping).
    * ``recover_text_tool_calls`` (True): turn tool calls written as text into ``tool_use``. False: they stay as text.
    * ``client_messages`` (None): the client request's ``messages``; a textual call already there is a quotation.
    * ``tool_schemas`` (None): ``{name: schema}``, overrides the ones from ``client_tools``.
    * ``tool_name_map`` (None): ``{sent_name: original_name}`` aliases.
    * ``parse_think_tags`` (None): split ``<think>…</think>`` in ``content`` into
      reasoning. None decides from ``provider`` and the model name like OmniRoute
      (DeepSeek-R1, QwQ, K3, MiniMax-M3 routes).
    * ``provider`` (None): the provider id used by that route gate.
    * ``system_instruction_append`` (None): the directive the request translator
      appended; an echo of it at the start of the answer is stripped.
"""


# ── Non-streaming: handlers/responseTranslator.ts ────────────────────────
class MalformedToolCallArgumentsError(ValueError):
    """The upstream emitted tool-call arguments that are not a JSON object."""

    code = "malformed_tool_call_arguments"

    def __init__(self) -> None:
        super().__init__("Tool-call arguments must be a JSON object")


def _parse_tool_call_arguments(raw: Any) -> JsonRecord:
    if not _truthy(raw):
        return {}
    parsed = raw
    if isinstance(raw, str):
        try:
            parsed = _json_loads(raw)
        except ValueError as exc:
            raise MalformedToolCallArgumentsError() from exc
    if not isinstance(parsed, dict):
        raise MalformedToolCallArgumentsError()
    return parsed


def _parse_tool_use_input(name: str, raw: Any, schema: Optional[JsonRecord]) -> JsonRecord:
    parsed = _parse_tool_call_arguments(raw)
    if not schema or not has_tool_call_shim(name, schema):
        return parsed
    return _json_loads(apply_tool_call_shim_to_buffer(name, _json_dumps(parsed), schema))


def _recover_text_in_message(message: JsonRecord, opts: _Options, model: Any) -> JsonRecord:
    """Apply the streaming path's text recovery to a whole message (not in OmniRoute's JSON path).

    Inline ``<think>`` reasoning (gated like the stream) and textual tool calls (DSML,
    Dots, XML ``<invoke>``/``<tool_call>``/``TOOL_CALL``) when the message carries no
    structured ``tool_calls``.
    """
    content = message.get("content")
    if not isinstance(content, str) or not content:
        return message
    message = dict(message)
    if opts.think_enabled(model) and THINK_OPEN in content and not get_any_reasoning_value(message):
        ctx = ThinkState(True)
        parsed = process_streaming_think_delta(content, ctx)
        flushed = flush_think_buffer(ctx)
        reasoning = (parsed["reasoning_delta"] or "") + (flushed["reasoning_delta"] or "")
        content = (parsed["content_delta"] or "") + (flushed["content_delta"] or "")
        message["content"] = content
        if reasoning:
            message["reasoning_content"] = reasoning
    if not opts.recover_text_tool_calls or _truthy(message.get("tool_calls")):
        return message
    calls: list[JsonRecord] = []
    text = content
    if has_dsml_tool_calls(text):
        dsml = parse_dsml_tool_calls(text, opts.is_call)
        # An unclosed opener can no longer complete: it stays as text, as at stream end.
        text = dsml["content"] + dsml["holdback"]
        calls.extend(dsml["tool_calls"])
    if has_dots_tool_calls(text):
        dots = parse_dots_tool_calls(text, tools=opts.client_tools if isinstance(opts.client_tools, list) else [], final=True,
                                     accept=opts.is_call)
        text = dots["content"]
        calls.extend(dots["tool_calls"])
    state: JsonRecord = {}
    xml = extract_xml_invoke_blocks(text, state, opts.is_call)
    text = xml["cleaned"] + (state.get("_xml_invoke_buffer") or "")
    for tc in xml["tool_calls"]:
        calls.append({"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": _json_dumps(tc["args"])}})
    if calls:
        # Empty, not None: no "(empty response)" block next to the recovered tool_use.
        message["content"] = text if text.strip() else ""
        message["tool_calls"] = calls
    return message


def openai_to_claude_response(data: JsonRecord, model: str, *, options: Optional[JsonRecord] = None) -> JsonRecord:
    """Convert a non-streaming OpenAI ``chat.completion`` into an Anthropic ``message``.

    ``model`` is the name reported to the client (the upstream's when empty). Raises
    ``MalformedToolCallArgumentsError`` when a tool call's arguments are not a JSON object.

    Beyond OmniRoute's JSON path, the text recovery of the streaming path runs on the
    message (``recover_text_tool_calls``, default True; ``parse_think_tags``).
    """
    opts = _Options(options)
    choices = data.get("choices") if isinstance(data, dict) else None
    is_choices_list = isinstance(choices, list)
    if not is_choices_list and _record(data).get("object") != "chat.completion":
        return data  # does not look like OpenAI: return as is

    choice = _record(choices[0]) if is_choices_list and choices else {}
    message = _record(choice.get("message"))
    message = _recover_text_in_message(message, opts, data.get("model") or model)

    content: list[JsonRecord] = []
    has_text_or_reasoning = False
    reasoning_text = get_any_reasoning_value(message)
    if is_internal_reasoning_placeholder(reasoning_text):
        reasoning_text = ""
    # requested_thinking False: no thinking block; a reasoning-only answer is relayed as
    # text so the answer is not empty. None keeps the "always a thinking block" relay.
    suppress_thinking = opts.requested_thinking is False
    if reasoning_text and not suppress_thinking:
        has_text_or_reasoning = True
        content.append({"type": "thinking", "thinking": reasoning_text, "signature": ""})

    tool_calls = message.get("tool_calls")
    has_tool_calls = isinstance(tool_calls, list) and len(tool_calls) > 0

    refusal = message.get("refusal")
    msg_content = message.get("content")
    if isinstance(refusal, str) and refusal:
        has_text_or_reasoning = True
        if isinstance(msg_content, str) and msg_content:
            content.append({"type": "text", "text": msg_content})
        content.append({"type": "text", "text": refusal})
    elif msg_content is not None:
        has_text_or_reasoning = True
        resolved = msg_content if isinstance(msg_content, str) else ""
        resolved = strip_internal_reasoning_placeholder(resolved)
        if opts.directive:
            stripper = DirectivePreambleStripper(opts.directive)
            resolved = stripper(resolved) + stripper.flush()
        # #15764: no placeholder text block next to tool_use when the text is empty.
        if resolved != "" or not has_tool_calls:
            content.append({"type": "text", "text": "(empty response)" if resolved == "" else resolved})
    elif suppress_thinking and reasoning_text:
        has_text_or_reasoning = True
        content.append({"type": "text", "text": reasoning_text})
    elif not has_text_or_reasoning:
        content.append({"type": "text", "text": "(empty response)"})

    if isinstance(tool_calls, list):
        for tool in tool_calls:
            tool_obj = _record(tool)
            fn = _record(tool_obj.get("function"))
            raw_id = tool_obj.get("id") if isinstance(tool_obj.get("id"), str) and tool_obj.get("id") else None
            name = restore_declared_tool_name(
                fn.get("name") if isinstance(fn.get("name"), str) else "", opts.tool_name_map, opts.client_tools
            )
            schema = find_tool_call_schema(name, opts.tool_schemas)
            content.append(
                {
                    "type": "tool_use",
                    "id": sanitize_tool_id(raw_id),
                    "name": name,
                    "input": _parse_tool_use_input(name, fn.get("arguments"), schema),
                }
            )

    mapped = openai_finish_reason_to_claude_stop_reason(choice.get("finish_reason"))
    # #18270: "stop" together with tool_calls must still be tool_use, or the agent loop stops.
    stop_reason = "tool_use" if has_tool_calls and mapped == "end_turn" else mapped

    usage_src = _record(data.get("usage"))
    prompt_tokens = _js_to_number(usage_src.get("prompt_tokens"))
    output_tokens = _js_to_number(usage_src.get("completion_tokens"))
    prompt_details = _record(usage_src.get("prompt_tokens_details"))
    reported_cache_read = read_chat_cache_read_counter(usage_src)
    cached_tokens = max(0, min(prompt_tokens, reported_cache_read or 0))
    # A cache write reported outside the prompt (cache_creation_in_prompt false) is not
    # part of prompt_tokens; a write inside it cannot exceed the uncached part.
    write_in_prompt = prompt_details.get("cache_creation_in_prompt") is not False
    reported_creation = _js_to_number(prompt_details.get("cache_creation_tokens"))
    cache_creation = max(0, min(prompt_tokens - cached_tokens, reported_creation) if write_in_prompt else reported_creation)
    input_tokens = max(0, prompt_tokens - cached_tokens - (cache_creation if write_in_prompt else 0))

    usage: JsonRecord = {**cache_creation_fields(usage_src), "input_tokens": input_tokens, "output_tokens": output_tokens}
    # A reported zero is evidence of no cached input, not an unknown count.
    if reported_cache_read == 0 or cached_tokens > 0:
        usage["cache_read_input_tokens"] = cached_tokens
    if cache_creation > 0:
        usage["cache_creation_input_tokens"] = cache_creation

    return {
        "id": data["id"] if isinstance(data.get("id"), str) else f"msg_{_now_ms()}",
        "type": "message",
        "role": "assistant",
        "model": model or (data["model"] if isinstance(data.get("model"), str) else "claude"),
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": usage,
    }


openai_to_claude_response.__doc__ = (openai_to_claude_response.__doc__ or "") + _OPTIONS_DOC


# ── Streaming: translator/response/openai-to-claude.ts ───────────────────
EARLY_EOF_MESSAGE = "Upstream stream ended without a terminal marker"


class _ToolCall:
    """One streamed tool call: identity, arguments buffer and Claude block state."""

    def __init__(self, tc: JsonRecord, incoming_name: str, schemas: Optional[dict[str, JsonRecord]]) -> None:
        tc_id = tc.get("id") if _truthy(tc.get("id")) else None
        # An id-less call still needs an addressable tool_use id; a real id arriving
        # before the block opens wins.
        self.id = sanitize_tool_id(tc_id)
        self.upstream_id = tc_id or ""
        self.synthetic_id = not tc_id
        self.name = incoming_name
        self.block_index: Optional[int] = None
        # Shimmed tools buffer their raw args and emit one corrected input_json_delta at stop.
        self.shimmed = has_tool_call_shim(incoming_name, find_tool_call_schema(incoming_name, schemas)) if incoming_name else False
        self.arg_buffer = ""
        self.start_emitted = False
        # Arguments arrived before any id/name: hold them until the call is known.
        self.awaiting_identity = not tc_id and not incoming_name


class OpenAIToClaudeStream:
    """OpenAI ``chat.completion.chunk`` objects in, Anthropic SSE event dicts out.

    ``feed(chunk)`` takes one parsed chunk and returns the events it produces (each a
    dict with its ``type``; the SSE ``event:`` name is that type). ``finish()`` is
    called once the upstream sent ``[DONE]`` or closed: it closes what is open and
    emits ``message_delta`` + ``message_stop`` exactly once.

    A finish_reason chunk without usage is held until the usage arrives (a trailing
    ``{"choices": [], "usage": …}`` chunk) or ``finish()``, so ``message_delta``
    carries the real counts. When the stream ends without any finish_reason,
    ``truncated`` is set and the turn is closed as ``end_turn`` (``tool_use`` with tool
    calls); with ``error_on_truncated_stream`` an Anthropic ``error`` event is emitted
    instead, as OmniRoute does.
    """

    def __init__(self, model: str, *, options: Optional[JsonRecord] = None) -> None:
        self.model = model
        self.opts = _Options(options)
        self.truncated = False
        self.message_start_sent = False
        self.message_id = ""
        self.next_block_index = 0
        self.tool_calls: dict[int, _ToolCall] = {}
        self._tool_idx_remap: dict[int, int] = {}
        self._tool_key_seq = -1
        self.usage: Optional[JsonRecord] = None
        self.finish_reason: Optional[str] = None
        self.claude_finish_emitted = False
        self.pending_finish_choice: Optional[JsonRecord] = None
        self.upstream_error: Optional[JsonRecord] = None
        self.think_state: Optional[ThinkState] = None
        self.thinking_block_started = False
        self.thinking_block_index = 0
        self.text_block_started = False
        self.text_block_closed = False
        self.text_block_index = 0
        self.deferred_thinking: Optional[str] = None
        self.reasoning_accum = ""
        self.pending_xml_tool_calls: list[JsonRecord] = []
        self.xml_state: JsonRecord = {"_xml_invoke_buffer": ""}
        self.visible = ""  # the answer's text so far, to tell a call from one shown inside code
        self.dsml_holdback: Optional[str] = None
        self.dots_holdback: Optional[str] = None
        self.directive_stripper: Optional[DirectivePreambleStripper] = None
        self._reset_markdown()

    def _reset_markdown(self) -> None:
        self.md_buffer = ""
        self.md_code_span_run = 0
        self.md_trailing_backslash = False
        self.md_fence_run = 0
        self.md_fence_opening = False
        self.md_fence_closing_run = 0
        self.md_line_indent = 0

    # ── public API ───────────────────────────────────────────────────────
    def feed(self, chunk: JsonRecord) -> list[JsonRecord]:
        if not isinstance(chunk, dict):
            return []
        return self._process(chunk)

    def finish(self) -> list[JsonRecord]:
        if self.claude_finish_emitted or self.upstream_error:
            return []
        if self.pending_finish_choice is not None:
            return self._process(None)
        self.truncated = True
        if self.opts.error_on_truncated_stream:
            return self._flush_truncated()  # nothing at all when nothing was started
        events: list[JsonRecord] = []
        if not self.message_start_sent:
            events.extend(self._message_start({}))
        self.pending_finish_choice = {"index": 0, "delta": {}, "finish_reason": "stop"}
        return events + self._process(None)

    # ── block helpers ────────────────────────────────────────────────────
    def _start_text_block(self, results: list[JsonRecord]) -> None:
        self.text_block_index = self.next_block_index
        self.next_block_index += 1
        self.text_block_started = True
        self.text_block_closed = False
        results.append({"type": "content_block_start", "index": self.text_block_index, "content_block": {"type": "text", "text": ""}})

    def _text_delta(self, results: list[JsonRecord], text: str) -> None:
        results.append({"type": "content_block_delta", "index": self.text_block_index, "delta": {"type": "text_delta", "text": text}})

    def _stop_thinking_block(self, results: list[JsonRecord]) -> None:
        if not self.thinking_block_started:
            return
        results.append({"type": "content_block_stop", "index": self.thinking_block_index})
        self.thinking_block_started = False

    def _emit_thinking_delta(self, results: list[JsonRecord], text: str) -> None:
        if not self.thinking_block_started:
            self.thinking_block_index = self.next_block_index
            self.next_block_index += 1
            self.thinking_block_started = True
            results.append(
                {
                    "type": "content_block_start",
                    "index": self.thinking_block_index,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                }
            )
        results.append({"type": "content_block_delta", "index": self.thinking_block_index, "delta": {"type": "thinking_delta", "thinking": text}})

    def _flush_deferred_thinking(self, results: list[JsonRecord]) -> None:
        text = self.deferred_thinking
        if not text:
            return
        self.deferred_thinking = None
        self._emit_thinking_delta(results, text)
        self._stop_thinking_block(results)

    def _flush_markdown_buffer(self, results: list[JsonRecord]) -> None:
        buffered = self.md_buffer
        self._reset_markdown()
        if not buffered:
            return
        if not self.text_block_started:
            self._start_text_block(results)
        if not self.text_block_closed:
            self._text_delta(results, buffered)
            self.visible += buffered

    def _stop_text_block(self, results: list[JsonRecord]) -> None:
        self._flush_markdown_buffer(results)
        if not self.text_block_started or self.text_block_closed:
            return
        self.text_block_closed = True
        results.append({"type": "content_block_stop", "index": self.text_block_index})
        self.text_block_started = False

    # ── tool-call keying ─────────────────────────────────────────────────
    # OpenAI streams key tool-call fragments by `index`, make `id` optional and let a
    # provider reuse an index for a second call: a NEW call on an occupied index gets a
    # fresh negative key and the upstream index is remapped to it.
    @staticmethod
    def _is_distinct_tool_call(existing: _ToolCall, tc: JsonRecord, incoming_name: str) -> bool:
        if _truthy(tc.get("id")):
            return bool(existing.upstream_id) and tc["id"] != existing.upstream_id
        return bool(incoming_name and existing.name and incoming_name != existing.name and existing.arg_buffer)

    def _resolve_tool_call_key(self, tc: JsonRecord, incoming_name: str) -> int:
        upstream_idx = tc["index"] if _is_number(tc.get("index")) else 0
        key = self._tool_idx_remap.get(upstream_idx, upstream_idx)
        existing = self.tool_calls.get(key)
        if existing is None or not self._is_distinct_tool_call(existing, tc, incoming_name):
            return key
        fresh = self._tool_key_seq
        self._tool_key_seq = fresh - 1
        self._tool_idx_remap[upstream_idx] = fresh
        return fresh

    def _adopt_tool_call_identity(self, info: _ToolCall, tc: JsonRecord, incoming_name: str) -> None:
        tc_id = tc.get("id") if _truthy(tc.get("id")) else None
        if tc_id and not info.start_emitted and (info.synthetic_id or not info.id):
            info.id = sanitize_tool_id(tc_id)
            info.upstream_id = tc_id
            info.synthetic_id = False
        if incoming_name and not info.start_emitted and not info.name:
            info.name = incoming_name
            info.shimmed = has_tool_call_shim(incoming_name, find_tool_call_schema(incoming_name, self.opts.tool_schemas))
        if tc_id or incoming_name:
            info.awaiting_identity = False

    def _ensure_tool_block_index(self, info: _ToolCall, results: list[JsonRecord]) -> None:
        if info.block_index is not None:
            return
        self._stop_thinking_block(results)
        self._stop_text_block(results)
        info.block_index = self.next_block_index
        self.next_block_index += 1

    def _emit_tool_use_start(self, info: _ToolCall, results: list[JsonRecord]) -> None:
        """content_block_start, then the arguments held before the block opened."""
        self._ensure_tool_block_index(info, results)
        info.start_emitted = True
        results.append(
            {
                "type": "content_block_start",
                "index": info.block_index,
                "content_block": {"type": "tool_use", "id": info.id, "name": info.name or "", "input": {}},
            }
        )
        if info.arg_buffer and not info.shimmed:
            results.append(
                {"type": "content_block_delta", "index": info.block_index, "delta": {"type": "input_json_delta", "partial_json": info.arg_buffer}}
            )

    # ── truncation ───────────────────────────────────────────────────────
    def _close_blocks_for_error(self, results: list[JsonRecord]) -> None:
        self._stop_thinking_block(results)
        self._stop_text_block(results)
        for info in self.tool_calls.values():
            if not info.start_emitted or info.block_index is None:
                continue
            results.append({"type": "content_block_stop", "index": info.block_index})
        self._flush_deferred_thinking(results)

    def _flush_truncated(self) -> list[JsonRecord]:
        """EOF without a finish_reason is a truncated turn: close blocks, end with an error."""
        if not self.message_start_sent or self.claude_finish_emitted or self.upstream_error:
            return []
        self.claude_finish_emitted = True
        results: list[JsonRecord] = []
        self._close_blocks_for_error(results)
        self.upstream_error = {"status": 502, "type": "server_error", "code": "stream_early_eof", "message": EARLY_EOF_MESSAGE}
        results.append({"type": "error", "error": {"type": "api_error", "message": EARLY_EOF_MESSAGE}})
        return results

    # ── usage ────────────────────────────────────────────────────────────
    def _track_usage(self, chunk: JsonRecord) -> None:
        """Harvest usage from any chunk, including trailing usage-only ``choices: []`` ones."""
        raw = chunk.get("usage")
        if not isinstance(raw, dict):
            return
        c = _read_usage_counters(raw)
        # #2215 reports cache creation outside prompt_tokens.
        input_tokens = max(
            0,
            c["prompt_tokens"] - (c["cache_read"] or 0) - ((c["cache_create"] or 0) if c["write_in_prompt"] else 0),
        )
        self.usage = {
            **merge_cache_creation_fields(self.usage, raw),
            "input_tokens": input_tokens,
            "output_tokens": c["output_tokens"],
        }
        if c["cache_read"] is not None:
            self.usage["cache_read_input_tokens"] = c["cache_read"]
        if c["cache_create"] is not None:
            self.usage["cache_creation_input_tokens"] = c["cache_create"]
        # Reasoning is already part of output_tokens; kept for accounting, stripped from
        # the client payload.
        if c["reasoning_tokens"] > 0:
            self.usage["reasoning_tokens"] = c["reasoning_tokens"]

    # ── text extraction ──────────────────────────────────────────────────
    def _split_inline_think(self, content: Any, model: Any, finishing: bool) -> Optional[JsonRecord]:
        """Split ``<think>…</think>`` inlined in content (gated route) into reasoning."""
        if self.think_state is None:
            if not isinstance(content, str) or not content:
                return None
            self.think_state = ThinkState(self.opts.think_enabled(model), model if isinstance(model, str) else None)
        ctx = self.think_state
        if not ctx.enabled:
            return None
        next_content = ""
        reasoning = ""
        if isinstance(content, str) and content:
            if ctx.active or contains_or_may_end_with_think_open_tag(content):
                ctx.active = True
                parsed = process_streaming_think_delta(content, ctx)
                reasoning += parsed["reasoning_delta"] or ""
                next_content += parsed["content_delta"] or ""
            else:
                next_content = content
        if finishing and ctx.active:
            flushed = flush_think_buffer(ctx)
            reasoning += flushed["reasoning_delta"] or ""
            next_content += flushed["content_delta"] or ""
        if not ctx.active:
            return None
        return {"content": next_content, "reasoning": reasoning}

    def _extract_dots(self, text: str, before: str = "") -> tuple[str, list[JsonRecord]]:
        pending = self.dots_holdback
        self.dots_holdback = None
        text = pending + text if pending else text
        if not needs_dots_parsing(text):
            return text, []
        tools = self.opts.client_tools if isinstance(self.opts.client_tools, list) else []
        result = parse_dots_tool_calls(text, tools=tools, accept=lambda n, raw, t: self.opts.is_call(n, raw, t, before))
        if result["holdback"]:
            self.dots_holdback = result["holdback"]
        calls = [
            {"id": tc["id"], "name": tc["function"]["name"], "args": _json_loads(tc["function"]["arguments"])}
            for tc in result["tool_calls"]
        ]
        return result["content"], calls

    def _message_start(self, chunk: JsonRecord) -> list[JsonRecord]:
        self.message_start_sent = True
        raw_id = chunk.get("id")
        message_id = raw_id.replace("chatcmpl-", "", 1) if isinstance(raw_id, str) else ""
        if not message_id:
            message_id = f"msg_{_now_ms()}"
        if message_id == "chat" or len(message_id) < 8:
            extend = _record(chunk.get("extend_fields"))
            message_id = extend.get("requestId") or extend.get("traceId") or f"msg_{_now_ms()}"
        self.message_id = message_id
        upstream_model = chunk.get("model") if _truthy(chunk.get("model")) else None
        self.reported_model = self.model or upstream_model or "unknown"
        self.next_block_index = 0
        return [
            {
                "type": "message_start",
                "message": {
                    "id": self.message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.reported_model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            }
        ]

    # ── the state machine ────────────────────────────────────────────────
    def _process(self, chunk: Optional[JsonRecord]) -> list[JsonRecord]:
        results: list[JsonRecord] = []
        chunk_usage = chunk.get("usage") if chunk else None
        has_chunk_usage = isinstance(chunk_usage, dict)

        # Usage is harvested before the choices guard: many upstreams send it on a
        # trailing usage-only chunk shaped {"choices": [], "usage": {...}} (#11817).
        if chunk:
            self._track_usage(chunk)

        choices = chunk.get("choices") if chunk else None
        chunk_choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
        flushing_pending_finish = chunk_choice is None and self.pending_finish_choice is not None
        choice = chunk_choice or self.pending_finish_choice
        if not choice:
            return []
        if flushing_pending_finish:
            self.pending_finish_choice = None
        # The deferred choice's fragments were emitted when it arrived; replaying its delta
        # would duplicate the last input_json_delta.
        delta = None if flushing_pending_finish else _record(choice.get("delta"))

        if not self.message_start_sent:
            results.extend(self._message_start(chunk or {}))

        finish_reason = choice.get("finish_reason")
        inline_think = self._split_inline_think(
            delta.get("content") if delta else None,
            (chunk or {}).get("model") or getattr(self, "reported_model", self.model),
            _truthy(finish_reason) and not self.claude_finish_emitted,
        )
        content = inline_think["content"] if inline_think else (delta.get("content") if delta else None)

        # reasoning_content (GLM, DeepSeek…), the `reasoning` alias, or reasoning_details[].
        reasoning: Any = None
        if delta:
            reasoning = delta.get("reasoning_content") if _truthy(delta.get("reasoning_content")) else delta.get("reasoning")
            if not _truthy(reasoning) and isinstance(delta.get("reasoning_details"), list):
                parts = []
                for detail in delta["reasoning_details"]:
                    if isinstance(detail, dict):
                        text = detail.get("text") if _truthy(detail.get("text")) else detail.get("content")
                        if isinstance(text, str) and text:
                            parts.append(text)
                if parts:
                    reasoning = "".join(parts)
        if inline_think and inline_think["reasoning"]:
            reasoning = (reasoning if isinstance(reasoning, str) else "") + inline_think["reasoning"]
        if isinstance(reasoning, str) and reasoning != "" and not is_internal_reasoning_placeholder(reasoning):
            # requested_thinking False: suppress the block, keep the text for the
            # reasoning-only fallback; True/None: relay a thinking block.
            if self.opts.requested_thinking is False:
                self.reasoning_accum += reasoning
            elif self.tool_calls and self.opts.terminal_reasoning_recovery:
                # Claude SDKs dispatch a block when it stops: defer thinking that arrives
                # while tool blocks are open until they close.
                self.deferred_thinking = (self.deferred_thinking or "") + reasoning
            else:
                self._stop_text_block(results)
                self._emit_thinking_delta(results, reasoning)

        # Refusal text is literal output, never input for the textual tool-call parsers.
        refusal = delta.get("refusal") if delta else None
        if isinstance(refusal, str) and refusal:
            if not self.text_block_started:
                self._start_text_block(results)
            self._text_delta(results, refusal)

        if _truthy(content) and isinstance(content, str):
            self._process_content(content, results)

        if delta and isinstance(delta.get("tool_calls"), list):
            self._process_tool_call_deltas(delta["tool_calls"], results)

        if _truthy(finish_reason) and not self.claude_finish_emitted:
            if not has_chunk_usage and not flushing_pending_finish:
                if self.upstream_error and self.deferred_thinking:
                    self.claude_finish_emitted = True
                    self._close_blocks_for_error(results)
                    return results
                # Hold the terminal events until the usage arrives (or finish()).
                self.pending_finish_choice = choice
                return results
            self._emit_finish(choice, results)
        return results

    def _process_content(self, content: str, results: list[JsonRecord]) -> None:
        stripped = strip_internal_reasoning_placeholder(content)
        if not stripped:
            return
        # A model may echo the appended system directive at the start of its reply.
        if self.opts.directive and self.directive_stripper is None:
            self.directive_stripper = DirectivePreambleStripper(self.opts.directive)
        scrubbed = self.directive_stripper(stripped) if self.directive_stripper else stripped
        if scrubbed:
            self._stop_thinking_block(results)

        # Markdown boundary text held from the previous chunk goes back in front before
        # searching for XML tool calls.
        buffered_prefix = self.md_buffer
        self.md_buffer = ""
        if not self.opts.recover_text_tool_calls:
            self._emit_text(buffered_prefix + scrubbed, results)
            return
        # An unfinished call comes after that held text.
        self.xml_state["_xml_invoke_buffer"] = buffered_prefix + (self.xml_state.get("_xml_invoke_buffer") or "")
        before = self.visible + self.xml_state["_xml_invoke_buffer"]

        # DSML tool calls (DeepSeek-V4-Flash) first; a partial opener at the tail is held.
        dsml_content = scrubbed
        if self.dsml_holdback:
            dsml_content = self.dsml_holdback + dsml_content
            self.dsml_holdback = None
        dsml_calls: list[JsonRecord] = []
        if has_dsml_tool_calls(dsml_content):
            dsml = parse_dsml_tool_calls(dsml_content, lambda n, raw, t: self.opts.is_call(n, raw, t, before))
            dsml_content = dsml["content"]
            if dsml["holdback"]:
                self.dsml_holdback = dsml["holdback"]
            dsml_calls = [
                {"id": tc["id"], "name": tc["function"]["name"], "args": _json_loads(tc["function"]["arguments"])}
                for tc in dsml["tool_calls"]
            ]

        # Dots Studio <dots_function_call> markup.
        dots_content, dots_calls = self._extract_dots(dsml_content, before)

        # XML <invoke> / <tool_call> / TOOL_CALL blocks some models emit as text.
        xml = extract_xml_invoke_blocks(dots_content, self.xml_state, lambda n, raw, t: self.opts.is_call(n, raw, t, self.visible))
        xml_calls = xml["tool_calls"]
        if xml_calls or dsml_calls or dots_calls:
            self._stop_text_block(results)
            self.pending_xml_tool_calls.extend([*xml_calls, *dsml_calls, *dots_calls])
        self._emit_text(xml["cleaned"], results)

    def _emit_text(self, text: str, results: list[JsonRecord]) -> None:
        if not text:
            return  # nothing visible in this delta: the Markdown state stays as it was
        split = split_markdown_boundary(
            text,
            self.md_code_span_run,
            self.md_trailing_backslash,
            self.md_fence_run,
            self.md_fence_opening,
            self.md_fence_closing_run,
            self.md_line_indent,
        )
        self.md_buffer = split["hold"]
        self.md_code_span_run = split.get("backtick_run") or 0
        self.md_trailing_backslash = split.get("trailing_backslash") is True
        self.md_fence_run = split.get("fence_run") or 0
        self.md_fence_opening = split.get("fence_opening") is True
        self.md_fence_closing_run = split.get("fence_closing_run") or 0
        self.md_line_indent = split.get("line_indent") or 0

        if split["emit"]:
            if not self.text_block_started:
                self._start_text_block(results)
            self._text_delta(results, split["emit"])
            self.visible += split["emit"]

    def _process_tool_call_deltas(self, tool_calls: list[Any], results: list[JsonRecord]) -> None:
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = _record(tc.get("function"))
            raw_name = fn.get("name") if isinstance(fn.get("name"), str) else ""
            incoming_name = restore_declared_tool_name(raw_name, self.opts.tool_name_map, self.opts.client_tools)
            idx = self._resolve_tool_call_key(tc, incoming_name)
            arguments = fn.get("arguments")

            # Register on the first fragment carrying an id, a name or arguments. Some
            # upstreams (GLM) stream id and name in separate chunks; content_block_start
            # waits for the name since it cannot be patched afterwards (#2077).
            if idx not in self.tool_calls and (_truthy(tc.get("id")) or incoming_name or _truthy(arguments)):
                self.tool_calls[idx] = _ToolCall(tc, incoming_name, self.opts.tool_schemas)

            info = self.tool_calls.get(idx)
            if info is not None:
                self._adopt_tool_call_identity(info, tc, incoming_name)
                if not info.awaiting_identity:
                    self._ensure_tool_block_index(info, results)
                # Start once there is a name; arguments without any name start the block
                # anyway (empty name) so the input_json_delta stays well-formed.
                if (
                    not info.start_emitted
                    and not info.awaiting_identity
                    and (info.name or arguments is not None or info.arg_buffer)
                ):
                    self._emit_tool_use_start(info, results)

            if _truthy(arguments) and info is not None:
                existing = info.arg_buffer
                next_args = append_tool_call_argument_delta(existing, arguments)
                grown = len(next_args) - len(existing)
                if isinstance(arguments, str):
                    delta_str = arguments[len(arguments) - grown:] if grown > 0 else ""
                else:
                    delta_str = next_args[len(existing):]
                info.arg_buffer = next_args
                if not info.start_emitted or info.shimmed or not delta_str:
                    continue  # held until the block opens, or (shimmed) one delta at finish
                results.append(
                    {"type": "content_block_delta", "index": info.block_index, "delta": {"type": "input_json_delta", "partial_json": delta_str}}
                )

    def _emit_finish(self, choice: JsonRecord, results: list[JsonRecord]) -> None:
        self.claude_finish_emitted = True
        self._stop_thinking_block(results)

        # Release what the strippers and textual tool-call parsers still hold: no later
        # chunk can complete it, so it was prose.
        flushed = (
            (self.directive_stripper.flush() if self.directive_stripper else "")
            + (self.xml_state.get("_xml_invoke_buffer") or "")
            + (self.dsml_holdback or "")
            + (self.dots_holdback or "")
        )
        self.xml_state["_xml_invoke_buffer"] = ""
        self.dsml_holdback = None
        self.dots_holdback = None
        if flushed:
            if not self.text_block_started or self.text_block_closed:
                self._start_text_block(results)
            self._text_delta(results, flushed)

        # Reasoning-only answer of a client that opted out of thinking: relay it as text
        # (Claude Code's autocompact reads a text block). Not when there are tool calls.
        if not self.text_block_started and self.reasoning_accum and self.opts.requested_thinking is False and not self.tool_calls:
            self._start_text_block(results)
            self._text_delta(results, self.reasoning_accum)

        self._stop_text_block(results)

        finish_reason = choice.get("finish_reason")
        for info in self.tool_calls.values():
            # A call whose name/args never arrived still needs its start before the stop.
            if not info.start_emitted:
                self._emit_tool_use_start(info, results)
            # Shimmed tools: one corrective input_json_delta. A refusal does not release
            # the buffered arguments: the block closes empty.
            if info.shimmed and finish_reason != "content_filter":
                patched = apply_tool_call_shim_to_buffer(
                    info.name, info.arg_buffer or "", find_tool_call_schema(info.name, self.opts.tool_schemas)
                )
                results.append(
                    {"type": "content_block_delta", "index": info.block_index, "delta": {"type": "input_json_delta", "partial_json": patched}}
                )
            results.append({"type": "content_block_stop", "index": info.block_index})

        self._flush_deferred_thinking(results)

        # Tool calls recovered from text (XML, DSML, Dots).
        xml_calls = self.pending_xml_tool_calls
        for tc in xml_calls:
            block_index = self.next_block_index
            self.next_block_index += 1
            results.append(
                {
                    "type": "content_block_start",
                    "index": block_index,
                    "content_block": {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": restore_declared_tool_name(tc["name"], self.opts.tool_name_map, self.opts.client_tools),
                        "input": tc["args"],
                    },
                }
            )
            results.append({"type": "content_block_stop", "index": block_index})

        # #18270: "stop" with tool calls must still be tool_use, or the agent loop stops.
        has_tool_calls = bool(xml_calls) or bool(self.tool_calls)
        override = (
            "tool_calls"
            if has_tool_calls and openai_finish_reason_to_claude_stop_reason(finish_reason) == "end_turn"
            else finish_reason
        )
        self.finish_reason = override
        results.append(
            {
                "type": "message_delta",
                "delta": {"stop_reason": openai_finish_reason_to_claude_stop_reason(override)},
                "usage": _to_claude_client_usage(self.usage),
            }
        )
        results.append({"type": "message_stop"})


OpenAIToClaudeStream.__init__.__doc__ = _OPTIONS_DOC + """
    * ``terminal_reasoning_recovery`` (False): defer reasoning that arrives while tool
      blocks are open until they close (OmniRoute's feature flag).
    * ``error_on_truncated_stream`` (False): end a stream without finish_reason with an
      Anthropic ``error`` event, as OmniRoute does, instead of a clean ``message_stop``.
"""
