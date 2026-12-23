"""Ported from OmniRoute (https://github.com/cheaper-inference/OmniRoute, MIT, Copyright (c) 2026 Cheaper Inference — Diego Souza), open-sse/translator/request/claude-to-openai.ts at e78369b.

Anthropic Messages request -> OpenAI Chat Completions request.

Also ported, as private helpers: ``helpers/maxTokensHelper.ts`` (adjustMaxTokens),
``helpers/claudeOutputFormat.ts``, ``helpers/toolStrict.ts`` (chatStrictFrom),
``helpers/toolArguments.ts`` (createToolHistoryError) and, from
``utils/reasoningContentInjector.ts``, the placeholder ``reasoning_content`` echo.

Where the TypeScript reads OmniRoute's provider registry, credentials or environment,
the value comes from ``options`` instead (see ``claude_to_openai_request``).
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Optional

# config/constants.ts
DEFAULT_MAX_TOKENS = 64000
DEFAULT_MIN_TOKENS = 32000

# config/serviceTier.ts
OPENAI_SERVICE_TIERS = frozenset({"auto", "default", "flex", "priority", "scale"})

# Anthropic's "standard_only" has no OpenAI twin beyond "default"; "fast" is the alias
# the Codex billing/executor path already accepts.
CLAUDE_TO_OPENAI_SERVICE_TIER = {"standard_only": "default", "fast": "priority"}

TOOL_CHOICE_ANY = "any"

# utils/reasoningContentInjector.ts
REASONING_ECHO_PLACEHOLDER = " "

JsonRecord = dict[str, Any]


class ToolHistoryError(ValueError):
    """A 400 admission error (``createToolHistoryError``): the request cannot be sent."""

    def __init__(self, message: str, error_type: str) -> None:
        super().__init__(message)
        self.status_code = 400
        self.error_type = error_type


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


def _is_record(value: Any) -> bool:
    return isinstance(value, dict)


def _js_str(value: Any) -> str:
    """Interpolate like a JS template literal for the values that matter here."""
    if value is None:
        return "undefined"
    if isinstance(value, str):
        return value
    return json_dumps(value)


def json_dumps(value: Any) -> str:
    """``JSON.stringify`` spacing: compact separators, raw unicode."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


# ── helpers/maxTokensHelper.ts ───────────────────────────────────────────
def _as_js_number(value: Any) -> Any:
    if _is_number(value):
        return value
    if isinstance(value, str):
        try:
            return float(value.strip()) if value.strip() else 0
        except ValueError:
            return value
    return value


def adjust_max_tokens(body: JsonRecord, *, honor_explicit_cap: bool = False) -> Any:
    """Adjust max_tokens: raise to the tool floor unless an explicit cap is honored."""
    requested = body.get("max_tokens")
    if requested is None:
        requested = body.get("max_completion_tokens")
    max_tokens = requested if _truthy(requested) else DEFAULT_MAX_TOKENS
    has_explicit_cap = _is_number(requested) and requested > 0

    tools = body.get("tools")
    if not (honor_explicit_cap and has_explicit_cap) and isinstance(tools, list) and len(tools) > 0:
        numeric = _as_js_number(max_tokens)
        if _is_number(numeric) and numeric < DEFAULT_MIN_TOKENS:
            max_tokens = DEFAULT_MIN_TOKENS

    numeric = _as_js_number(max_tokens)
    if not _is_number(numeric):
        return max_tokens
    result = max(1, numeric)
    if isinstance(result, float) and result.is_integer():
        return int(result)
    return result


# ── helpers/claudeOutputFormat.ts ────────────────────────────────────────
def read_claude_output_schema(body: JsonRecord) -> Optional[JsonRecord]:
    """Schema of ``output_config.format`` (or legacy ``output_format``) when it is json_schema."""
    output_config = body.get("output_config")
    current = output_config.get("format") if isinstance(output_config, dict) and "format" in output_config else ...
    fmt = body.get("output_format", ...) if current is ... else current
    if fmt is ...:
        return None
    if isinstance(fmt, dict) and fmt.get("type") == "json_schema" and isinstance(fmt.get("schema"), dict):
        return fmt["schema"]
    return None


_NESTED_SCHEMA_KEYS = ("items", "anyOf", "oneOf", "allOf", "prefixItems")
_SCHEMA_DEFINITION_KEYS = ("$defs", "definitions")


def _object_properties_of(schema: JsonRecord) -> Optional[JsonRecord]:
    props = schema.get("properties")
    return props if isinstance(props, dict) else None


def _is_closed_object_schema(schema: JsonRecord) -> bool:
    """An object schema is strict-ready when it is closed and requires every property."""
    properties = _object_properties_of(schema)
    if schema.get("type") != "object" and properties is None:
        return True
    if schema.get("additionalProperties") is not False:
        return False
    # A set: with a list, a schema of n properties cost n² on the event loop.
    listed = schema.get("required")
    required = {name for name in listed if isinstance(name, str)} if isinstance(listed, list) else set()
    return all(key in required for key in (properties or {}))


def _child_schemas_of(schema: JsonRecord) -> list[Any]:
    children: list[Any] = list((_object_properties_of(schema) or {}).values())
    for key in _NESTED_SCHEMA_KEYS:
        if key in schema:
            children.append(schema[key])
    for key in _SCHEMA_DEFINITION_KEYS:
        defs = schema.get(key)
        if isinstance(defs, dict):
            children.extend(defs.values())
    return children


def is_openai_strict_compatible_schema(schema: Any, depth: int = 0) -> bool:
    """Whether OpenAI strict structured outputs accept this schema.

    Every object must close ``additionalProperties`` and list all its properties in
    ``required``. Anthropic allows optional properties, so a schema valid there can
    still be a 400 on an OpenAI strict request; those are sent non-strict instead.
    """
    if depth > 64:
        return False
    if isinstance(schema, list):
        return all(is_openai_strict_compatible_schema(item, depth + 1) for item in schema)
    if not isinstance(schema, dict):
        return True
    if not _is_closed_object_schema(schema):
        return False
    return all(is_openai_strict_compatible_schema(child, depth + 1) for child in _child_schemas_of(schema))


# ── helpers/toolStrict.ts ────────────────────────────────────────────────
def chat_strict_from(tool: Any) -> JsonRecord:
    """Claude/Responses -> Chat: only boolean ``strict`` values carry over."""
    if isinstance(tool, dict) and isinstance(tool.get("strict"), bool):
        return {"strict": tool["strict"]}
    return {}


# ── claude-to-openai.ts ──────────────────────────────────────────────────
_BILLING_HEADER_RE = re.compile(r"x-anthropic-billing-header:[^\n]*(?:\r?\n)?", re.IGNORECASE)


def strip_anthropic_billing_header(text: Any) -> str:
    """Drop the rotating ``x-anthropic-billing-header:`` line Anthropic puts atop system prompts.

    Forwarded to a non-Anthropic upstream it leaks into the prompt and, since it changes
    per request, destroys prompt-cache hits.
    """
    if not isinstance(text, str):
        return ""
    match = _BILLING_HEADER_RE.match(text)
    return text[match.end():] if match else text


def normalize_tool_schema(schema: Any) -> JsonRecord:
    """OpenAI strict mode requires ``properties: {}`` on object schemas, even zero-argument ones."""
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    if schema.get("type") == "object" and not _truthy(schema.get("properties")):
        return {**schema, "properties": {}}
    return schema


def _normalize_openai_reasoning_effort(effort: Any) -> Optional[str]:
    if not isinstance(effort, str):
        return None
    normalized = effort.strip().lower()
    return normalized or None


def _is_adaptive_effort(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() == "auto"


def _last_system_directive_effort(messages: Any) -> Optional[str]:
    """The turn's effort: the last role=system directive that carries one.

    Claude Code sends mid-conversation system directives; the top-level
    ``output_config`` is only the cached default.
    """
    if not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "system":
            continue
        output_config = message.get("output_config")
        effort = _normalize_openai_reasoning_effort(
            output_config.get("effort") if isinstance(output_config, dict) else None
        )
        if effort:
            return effort
    return None


def hoist_system_directive_effort(body: Any) -> Any:
    """Move the last system directive's effort to the top-level ``output_config.effort``.

    OmniRoute runs this before the translator so that thinking-mode rules see the turn's
    effort. The directives give up their copy so it is not read twice.
    """
    if not isinstance(body, dict):
        return body
    effort = _last_system_directive_effort(body.get("messages"))
    if not effort:
        return body
    messages = []
    for message in body["messages"]:
        if not isinstance(message, dict) or message.get("role") != "system" or not _truthy(message.get("output_config")):
            messages.append(message)
            continue
        output_config = dict(message["output_config"]) if isinstance(message["output_config"], dict) else {}
        output_config.pop("effort", None)
        messages.append({**message, "output_config": output_config})
    top = body.get("output_config")
    output_config = {**(top if isinstance(top, dict) else {}), "effort": effort}
    return {**body, "messages": messages, "output_config": output_config}


def _resolve_openai_service_tier(tier: Any, forward: bool) -> Optional[str]:
    """Client service_tier to keep across the pivot, or None to drop it."""
    if not isinstance(tier, str) or not forward:
        return None
    normalized = tier.strip().lower()
    mapped = CLAUDE_TO_OPENAI_SERVICE_TIER.get(normalized, normalized)
    return mapped if mapped in OPENAI_SERVICE_TIERS else None


def _regroup_tool_messages(messages: list[JsonRecord]) -> list[JsonRecord]:
    """Put every role:"tool" message right after the assistant whose tool_calls issued it.

    Claude Code can issue parallel tool_use in one turn and have the results arrive in
    separate user turns with text in between; OpenAI-compatible upstreams reject a tool
    message stranded after a user message. Tool messages answering no tool_call are
    dropped. An id is only unique within one assistant turn (agents reuse ``call_0``), so
    each result pairs with the oldest assistant that still lacks one for that id.
    """
    open_assistants_by_call_id: dict[str, list[int]] = {}
    for idx, msg in enumerate(messages):
        if msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list):
            for tc in msg["tool_calls"]:
                tc_id = tc.get("id") if isinstance(tc, dict) else None
                if not _truthy(tc_id):
                    continue
                open_assistants_by_call_id.setdefault(_js_str(tc_id), []).append(idx)

    tools_by_assistant: dict[int, dict[str, JsonRecord]] = {}
    for msg in messages:
        if msg.get("role") != "tool":
            continue
        raw_id = msg.get("tool_call_id")
        call_id = "" if raw_id is None else _js_str(raw_id)
        queue = open_assistants_by_call_id.get(call_id) if call_id else None
        if not queue:
            continue  # orphan or already paired -> drop
        assistant_idx = queue.pop(0)
        group = tools_by_assistant.setdefault(assistant_idx, {})
        group.setdefault(call_id, msg)

    out: list[JsonRecord] = []
    for idx, msg in enumerate(messages):
        if msg.get("role") == "tool":
            continue  # moved into its assistant's group
        out.append(msg)
        if msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list):
            group = tools_by_assistant.get(idx)
            if group:
                for tc in msg["tool_calls"]:
                    tc_id = tc.get("id") if isinstance(tc, dict) else None
                    tool = group.get(_js_str(tc_id)) if _truthy(tc_id) else None
                    if tool:
                        out.append(tool)
    return out


def _fix_missing_tool_responses(messages: list[JsonRecord]) -> None:
    """Every tool_call needs a response on OpenAI: add placeholders for the unanswered ones."""
    i = 0
    while i < len(messages):
        msg = messages[i]
        tool_calls = msg.get("tool_calls")
        if msg.get("role") == "assistant" and _truthy(tool_calls) and isinstance(tool_calls, list) and tool_calls:
            tool_call_ids = [tc.get("id") if isinstance(tc, dict) else None for tc in tool_calls]
            responded: set[Any] = set()
            insert_position = i + 1
            for j in range(i + 1, len(messages)):
                next_msg = messages[j]
                if next_msg.get("role") == "tool" and _truthy(next_msg.get("tool_call_id")):
                    responded.add(next_msg["tool_call_id"])
                    insert_position = j + 1
                else:
                    break
            missing = [tc_id for tc_id in tool_call_ids if tc_id not in responded]
            if missing:
                responses = [{"role": "tool", "tool_call_id": tc_id, "content": "[No response received]"} for tc_id in missing]
                messages[insert_position:insert_position] = responses
                i = insert_position + len(responses) - 1
        i += 1


def _convert_claude_document_block(
    block: Any, preserve_cache_control: bool = False, preserve_document_urls: bool = False
) -> Optional[JsonRecord]:
    """A Claude ``document`` block as an OpenAI content part.

    A base64 document (Claude Code sends PDFs this way) becomes the Chat Completions
    ``file`` part. Plain-text and URL documents become text, since OpenAI ``file`` parts
    only carry base64 data.
    """
    if not isinstance(block, dict):
        return None
    source = block.get("source") if isinstance(block.get("source"), dict) else {}
    title = block["title"] if isinstance(block.get("title"), str) and block["title"] else None
    part: Optional[JsonRecord] = None
    data = source.get("data")

    if source.get("type") == "base64" and isinstance(data, str) and data:
        media_type = source.get("media_type") if _truthy(source.get("media_type")) else "application/pdf"
        file: JsonRecord = {"file_data": f"data:{_js_str(media_type)};base64,{data}"}
        if title:
            file["filename"] = title
        part = {"type": "file", "file": file}
    elif source.get("type") == "text" and isinstance(data, str) and data:
        part = {"type": "text", "text": f"[{title}]\n{data}" if title else data}
    elif source.get("type") == "url" and isinstance(source.get("url"), str) and source["url"]:
        url = source["url"]
        if preserve_document_urls:
            if title:
                filename = title if re.search(r"\.pdf$", title, re.IGNORECASE) else f"{title}.pdf"
            else:
                filename = "attachment.pdf"
            part = {"type": "file", "file": {"file_data": url, "filename": filename}}
        else:
            label = f": {title}" if title else ""
            part = {"type": "text", "text": f"[Document{label}] {url}"}

    if part is not None and preserve_cache_control and "cache_control" in block:
        part["cache_control"] = block["cache_control"]
    return part


def _sanitize_block_type(block_type: str) -> str:
    return re.sub(r"[^a-z0-9_-]", "", block_type.lower())[:64]


def _build_omitted_blocks_notice(types: list[str]) -> str:
    """Notice for Claude block types OpenAI Chat cannot carry.

    Only the sanitized, capped block type is echoed, never block data, so a crafted
    ``type`` string cannot smuggle instructions into the prompt.
    """
    safe = dict.fromkeys(_sanitize_block_type(t) or "unsupported" for t in types)  # in order, once each
    return "\n".join(f"[{t} block omitted: not supported on this route]" for t in safe)


def _text_or_parts(parts: list[JsonRecord], keep_marked: bool) -> Any:
    """One plain text part collapses to a string, unless it carries a kept cache marker."""
    single = len(parts) == 1 and parts[0].get("type") == "text"
    if single and not (keep_marked and "cache_control" in parts[0]):
        return parts[0].get("text")
    return parts


def _image_part(source: JsonRecord) -> Optional[JsonRecord]:
    if source.get("type") == "base64":
        return {"type": "image_url", "image_url": {"url": f"data:{_js_str(source.get('media_type'))};base64,{_js_str(source.get('data'))}"}}
    if source.get("type") == "url" and isinstance(source.get("url"), str):
        return {"type": "image_url", "image_url": {"url": source["url"]}}
    return None


def _convert_claude_message(
    msg: JsonRecord,
    preserve_cache_control: bool = False,
    preserve_document_urls: bool = False,
    keep_lone_marked_part: bool = False,
) -> Any:
    """One Claude message as one OpenAI message, a list of messages, or None."""
    raw_role = msg.get("role")
    # A mid-conversation system turn keeps its role (#6954).
    if raw_role in ("user", "tool"):
        role = "user"
    elif raw_role == "system":
        role = "system"
    else:
        role = "assistant"

    content = msg.get("content")
    # A content that is one bare block object (not a list) is that one block.
    if isinstance(content, dict) and _truthy(content):
        content = [content]

    if isinstance(content, str):
        return {"role": role, "content": content}

    if not isinstance(content, list):
        return None

    parts: list[JsonRecord] = []
    tool_calls: list[JsonRecord] = []
    tool_results: list[JsonRecord] = []
    omitted_types: list[str] = []
    reasoning_content: Optional[str] = None

    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            text_part: JsonRecord = {"type": "text"}
            if "text" in block:
                text_part["text"] = block["text"]
            # Carry the client's cache_control breakpoint to caching-capable providers (#2069).
            if preserve_cache_control and "cache_control" in block:
                text_part["cache_control"] = block["cache_control"]
            parts.append(text_part)
        elif btype == "image":
            source = block.get("source") if isinstance(block.get("source"), dict) else {}
            image = _image_part(source)
            if image:
                parts.append(image)
        elif btype == "document":
            document_part = _convert_claude_document_block(block, preserve_cache_control, preserve_document_urls)
            if document_part:
                parts.append(document_part)
        elif btype == "thinking":
            thinking = block.get("thinking")
            text = block.get("text")
            reasoning_content = thinking if _truthy(thinking) else (text if _truthy(text) else "")
        elif btype == "redacted_thinking":
            if reasoning_content is None:
                reasoning_content = ""
        elif btype == "tool_use":
            raw_input = block.get("input")
            call: JsonRecord = {"type": "function"}
            if "id" in block:
                call = {"id": block["id"], "type": "function"}
            function: JsonRecord = {}
            if "name" in block:
                function["name"] = block["name"]
            function["arguments"] = raw_input if isinstance(raw_input, str) else json_dumps(raw_input if _truthy(raw_input) else {})
            call["function"] = function
            tool_calls.append(call)
        elif btype == "tool_result":
            result_content = ""
            block_content = block.get("content")
            if isinstance(block_content, str):
                result_content = block_content
            elif isinstance(block_content, list):
                # Text stays in the tool message; images and documents are lifted into a
                # following user turn, since OpenAI `tool` messages cannot carry them.
                text_parts: list[str] = []
                has_image = False
                has_document = False
                for c in block_content:
                    if not isinstance(c, dict):
                        continue
                    ctype = c.get("type")
                    source = c.get("source") if isinstance(c.get("source"), dict) else {}
                    if ctype == "text":
                        text_parts.append(c["text"] if isinstance(c.get("text"), str) else "")
                    elif ctype == "image" and source.get("type") == "base64":
                        parts.append(_image_part(source))  # type: ignore[arg-type]
                        has_image = True
                    elif ctype == "image" and source.get("type") == "url" and _truthy(source.get("url")):
                        parts.append({"type": "image_url", "image_url": {"url": source["url"]}})
                        has_image = True
                    elif ctype == "document":
                        document_part = _convert_claude_document_block(c, False, preserve_document_urls)
                        if document_part and document_part.get("type") == "text":
                            text_parts.append(document_part["text"])
                        elif document_part:
                            parts.append(document_part)
                            has_document = True
                joined = "\n".join(text_parts)
                if joined:
                    result_content = joined
                elif has_image:
                    result_content = "[tool returned an image; see attached]"
                elif has_document:
                    result_content = "[tool returned a document; see attached]"
                else:
                    result_content = json_dumps(block_content)
            elif _truthy(block_content):
                result_content = json_dumps(block_content)

            # The OpenAI tool role has no is_error field (strict upstreams reject unknown
            # message fields): keep the failure visible with a marker.
            if block.get("is_error") is True:
                result_content = f"[tool_error: true]\n{result_content}" if result_content else "[tool_error: true]"

            tool_results.append({"role": "tool", "tool_call_id": block.get("tool_use_id"), "content": result_content})
        else:
            if isinstance(btype, str) and btype:
                omitted_types.append(btype)

    if tool_results:
        if parts:
            return [*tool_results, {"role": "user", "content": _text_or_parts(parts, keep_lone_marked_part)}]
        return tool_results

    if tool_calls:
        result: JsonRecord = {"role": "assistant"}
        if parts:
            result["content"] = _text_or_parts(parts, keep_lone_marked_part)
        result["tool_calls"] = tool_calls
        if reasoning_content is not None:
            result["reasoning_content"] = reasoning_content
        return result

    if parts:
        result = {"role": role, "content": _text_or_parts(parts, keep_lone_marked_part)}
        if reasoning_content is not None and role == "assistant":
            result["reasoning_content"] = reasoning_content
        return result

    if len(content) == 0:
        result = {"role": role, "content": ""}
        if reasoning_content is not None and role == "assistant":
            result["reasoning_content"] = reasoning_content
        return result

    if reasoning_content is not None and role == "assistant":
        return {"role": role, "content": "", "reasoning_content": reasoning_content}

    # Only unsupported blocks: keep the turn with a notice instead of silently deleting it.
    if omitted_types:
        return {"role": role, "content": _build_omitted_blocks_notice(omitted_types)}

    return None


def _convert_tool_choice(choice: Any) -> Any:
    if not _truthy(choice):
        return "auto"
    if isinstance(choice, str):
        return choice
    ctype = choice.get("type") if isinstance(choice, dict) else None
    if ctype == "auto":
        return "auto"
    if ctype == "none":
        return "none"
    if ctype == TOOL_CHOICE_ANY:
        return "required"
    if ctype == "tool":
        return {"type": "function", "function": {"name": choice.get("name")}}
    return "auto"


def _is_claude_server_web_search_tool(tool: Any) -> bool:
    """Anthropic's web-search server tool: ``{type: "web_search_YYYYMMDD", name: "web_search"}``."""
    return (
        isinstance(tool, dict)
        and tool.get("name") == "web_search"
        and isinstance(tool.get("type"), str)
        and re.fullmatch(r"web_search_\d{8}", tool["type"]) is not None
    )


def inject_reasoning_content_placeholder(body: JsonRecord) -> JsonRecord:
    """Give every assistant message without reasoning a placeholder ``reasoning_content``.

    Thinking-mode upstreams (DeepSeek V4, Kimi, MiniMax, MiMo…) answer 400 unless
    ``reasoning_content`` is echoed on every assistant message of the history.
    A message carrying ``reasoning_content`` or its ``reasoning`` alias is left alone:
    serde-based upstreams would reject a duplicate field.
    """
    messages = body.get("messages")
    if not isinstance(messages, list):
        return body

    def carries(value: Any) -> bool:
        if isinstance(value, str):
            return len(value.strip()) > 0
        return isinstance(value, list) and len(value) > 0

    modified = False
    out = []
    for message in messages:
        if (
            isinstance(message, dict)
            and message.get("role") == "assistant"
            and not carries(message.get("reasoning_content"))
            and not carries(message.get("reasoning"))
        ):
            modified = True
            out.append({**message, "reasoning_content": REASONING_ECHO_PLACEHOLDER})
        else:
            out.append(message)
    return {**body, "messages": out} if modified else body


def claude_to_openai_request(
    body: JsonRecord,
    model: str,
    *,
    stream: bool = False,
    options: Optional[JsonRecord] = None,
) -> JsonRecord:
    """Translate an Anthropic Messages request body into an OpenAI Chat Completions body.

    ``options`` (all optional) replaces what OmniRoute reads from credentials, the
    provider registry or the environment:

    * ``preserve_cache_control`` (False): keep the client's ``cache_control`` markers
      on system and message blocks, for OpenAI-format providers that honor them.
    * ``tool_cache_control`` (False): with ``preserve_cache_control``, also keep them on
      tools (OpenRouter documents that shape).
    * ``keep_lone_marked_text_part`` (False): with ``preserve_cache_control``, a lone
      text part carrying a marker keeps its list form instead of collapsing to a string
      (OpenRouter and custom OpenAI-compatible connections).
    * ``preserve_document_urls`` (False): URL documents become ``file`` parts instead of
      text (a provider that fetches them).
    * ``system_instruction_append`` (None): text appended to the system message
      (``OMNIROUTE_SYSTEM_INSTRUCTION_APPEND``). Pair it with the same option on the
      response translator, which strips an echo of it.
    * ``ensure_user_turn`` (False): append a ``(continue)`` user turn when none is
      left (GLM-family gateways reject a messages array without one).
    * ``forward_service_tier`` (False): keep ``service_tier`` (mapped to OpenAI's
      values); only for targets known to accept it (OpenAI, Azure OpenAI).
    * ``adaptive_effort`` (None): the ``reasoning_effort`` to send when the client asked
      for adaptive thinking (``thinking.type == "adaptive"`` or
      ``reasoning_effort == "auto"``). OmniRoute resolves this later; None leaves it unset.
    * ``reasoning_content_echo`` (False): put a placeholder ``reasoning_content`` on
      assistant messages without one (DeepSeek/Kimi thinking modes require the echo).
    * ``drop_server_web_search`` (False): drop Anthropic's ``web_search_YYYYMMDD``
      server tool. By default it degrades, as in OmniRoute, to a plain ``web_search``
      function with no parameters.

    Raises ``ToolHistoryError`` (status 400) when no message is left to send.
    """
    opts = options or {}
    preserve_cache_control = opts.get("preserve_cache_control") is True
    tool_cache_control = bool(opts.get("tool_cache_control"))
    keep_lone_marked_part = bool(opts.get("keep_lone_marked_text_part"))
    preserve_document_urls = bool(opts.get("preserve_document_urls"))

    result: JsonRecord = {"model": model, "messages": [], "stream": stream}
    messages_out: list[JsonRecord] = result["messages"]

    if _truthy(body.get("max_tokens")):
        result["max_tokens"] = adjust_max_tokens(body, honor_explicit_cap=True)

    if "temperature" in body:
        result["temperature"] = body["temperature"]
    if "top_p" in body:
        result["top_p"] = body["top_p"]
    if "stop_sequences" in body:
        result["stop"] = body["stop_sequences"]

    output_schema = read_claude_output_schema(body)
    if output_schema:
        result["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "structured_output",
                "schema": output_schema,
                "strict": is_openai_strict_compatible_schema(output_schema),
            },
        }

    system = body.get("system")
    if _truthy(system):
        # Keep the list-of-blocks shape only when preserving cache markers and the client
        # tagged a system block; otherwise join into the string generic providers expect.
        system_has_cache_control = (
            preserve_cache_control
            and isinstance(system, list)
            and any(isinstance(s, dict) and "cache_control" in s for s in system)
        )
        if system_has_cache_control:
            system_content: Any = []
            for s in system:
                if isinstance(s, str):
                    system_content.append({"type": "text", "text": strip_anthropic_billing_header(s)})
                    continue
                raw_text = s.get("text") if isinstance(s, dict) and _truthy(s.get("text")) else ""
                block: JsonRecord = {"type": "text", "text": strip_anthropic_billing_header(raw_text)}
                if isinstance(s, dict) and "cache_control" in s:
                    block["cache_control"] = s["cache_control"]
                system_content.append(block)
        elif isinstance(system, list):
            texts = [
                strip_anthropic_billing_header(s.get("text") if isinstance(s, dict) and _truthy(s.get("text")) else "")
                for s in system
            ]
            system_content = "\n".join(t for t in texts if t)
        else:
            system_content = strip_anthropic_billing_header(system)

        if system_has_cache_control or system_content:
            messages_out.append({"role": "system", "content": system_content})

    # DeepSeek-V4 and similar models drift into English planning in `content`; an
    # operator-configured directive is appended to the system message to curb it.
    system_append = opts.get("system_instruction_append")
    system_append = system_append.strip() if isinstance(system_append, str) else ""
    if system_append:
        sys_msg = next((m for m in messages_out if m.get("role") == "system"), None)
        if sys_msg is not None:
            if isinstance(sys_msg.get("content"), str):
                sys_msg["content"] = sys_msg["content"] + "\n\n" + system_append
            elif isinstance(sys_msg.get("content"), list):
                sys_msg["content"].append({"type": "text", "text": system_append})
            else:
                sys_msg["content"] = system_append
        else:
            messages_out.insert(0, {"role": "system", "content": system_append})

    raw_messages = body.get("messages")
    if isinstance(raw_messages, list):
        for msg in raw_messages:
            if not isinstance(msg, dict):
                continue
            converted = _convert_claude_message(msg, preserve_cache_control, preserve_document_urls, keep_lone_marked_part)
            if not converted:
                continue
            # Claude Code hook contexts arrive as role:"system" mid-array: valid for
            # Anthropic, but OpenAI-compatible upstreams reject a system turn after the
            # first message. Demote every system at index > 0 to "user", content intact.
            if isinstance(converted, list):
                for out in converted:
                    if out.get("role") == "system" and messages_out:
                        out["role"] = "user"
                messages_out.extend(converted)
            else:
                if converted.get("role") == "system" and messages_out:
                    converted["role"] = "user"
                messages_out.append(converted)

    # #4714 / #4385: tool results next to their assistant turn, orphans dropped, then
    # placeholders for any tool_call left unanswered.
    messages_out = _regroup_tool_messages(messages_out)
    _fix_missing_tool_responses(messages_out)
    result["messages"] = messages_out

    if opts.get("ensure_user_turn") is True and not any(isinstance(m, dict) and m.get("role") == "user" for m in messages_out):
        messages_out.append({"role": "user", "content": "(continue)"})

    # Nothing left to send (no message, or a lone tool_result without its tool_use):
    # an empty `messages` only fails upstream, so refuse it here.
    if not messages_out and isinstance(raw_messages, list):
        raise ToolHistoryError(
            "No message of the request can be sent upstream: a tool_result needs the tool_use that it answers",
            "invalid_request_error",
        )

    tools = body.get("tools")
    if _truthy(tools) and isinstance(tools, list):
        normalized_tools: list[JsonRecord] = []
        for tool in tools:
            if opts.get("drop_server_web_search") and _is_claude_server_web_search_tool(tool):
                continue
            if not isinstance(tool, dict):
                continue
            name = tool["name"].strip() if isinstance(tool.get("name"), str) else ""
            if not name:
                continue  # skip tools with an empty/invalid name
            converted_tool: JsonRecord = {
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool["description"] if isinstance(tool.get("description"), str) else "",
                    "parameters": normalize_tool_schema(tool.get("input_schema")),
                    **chat_strict_from(tool),
                },
            }
            if preserve_cache_control and tool_cache_control and "cache_control" in tool:
                converted_tool["cache_control"] = tool["cache_control"]
            normalized_tools.append(converted_tool)
        if normalized_tools:
            result["tools"] = normalized_tools

    tool_choice = body.get("tool_choice")
    if _truthy(tool_choice):
        result["tool_choice"] = _convert_tool_choice(tool_choice)
        # Claude carries the single-call restriction on tool_choice.
        if isinstance(tool_choice, dict) and tool_choice.get("disable_parallel_tool_use") is True:
            result["parallel_tool_calls"] = False

    # Reasoning effort. Priority: system directive / output_config.effort > enabled
    # thinking budget > explicit opt-out. Budget buckets match OmniRoute's reverse mapping.
    output_config = body.get("output_config")
    output_effort = (
        _last_system_directive_effort(raw_messages)
        or _normalize_openai_reasoning_effort(output_config.get("effort") if isinstance(output_config, dict) else None)
        or ""
    )
    thinking = body.get("thinking") if isinstance(body.get("thinking"), dict) else {}
    if output_effort:
        result["reasoning_effort"] = output_effort
    elif thinking.get("type") == "enabled" and _is_number(thinking.get("budget_tokens")):
        budget = thinking["budget_tokens"]
        if budget <= 0:
            pass  # disabled: leave reasoning_effort unset
        elif budget <= 1024:
            result["reasoning_effort"] = "low"
        elif budget <= 10240:
            result["reasoning_effort"] = "medium"
        elif budget < 131072:
            result["reasoning_effort"] = "high"
        else:
            result["reasoning_effort"] = "xhigh"
    elif thinking.get("type") == "disabled" or _normalize_openai_reasoning_effort(body.get("reasoning_effort")) == "none":
        result["reasoning_effort"] = "none"
    elif (thinking.get("type") == "adaptive" or _is_adaptive_effort(body.get("reasoning_effort"))) and isinstance(
        opts.get("adaptive_effort"), str
    ) and opts["adaptive_effort"]:
        result["reasoning_effort"] = opts["adaptive_effort"]

    service_tier = _resolve_openai_service_tier(body.get("service_tier"), opts.get("forward_service_tier") is True)
    if service_tier:
        result["service_tier"] = service_tier

    if opts.get("reasoning_content_echo") is True:
        result = inject_reasoning_content_placeholder(result)

    return result
