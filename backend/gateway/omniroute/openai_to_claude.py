"""Ported from OmniRoute (https://github.com/cheaper-inference/OmniRoute, MIT, Copyright (c) 2026 Cheaper Inference — Diego Souza), open-sse/translator/request/openai-to-claude.ts (and openai-to-claude/*.ts, helpers/maxTokensHelper.ts, helpers/jsonUtil.ts, helpers/claudeToolResultText.ts, the Claude parts of helpers/schemaCoercion.ts and helpers/claudeHelper.ts) at e78369b.

OpenAI Chat Completions request → Anthropic Messages request.

Covers system/developer hoisting, role merging, tool_result separation and
adjacency repair, id-less tool results, tool-id sanitising, image / file /
document blocks, tool declarations (function, bare and custom shapes, root
schema unions), ``tool_choice`` / ``allowed_tools`` / ``parallel_tool_calls``,
history-only tool stubs, ``response_format``, ``max_tokens`` rules, extended
thinking (manual budget and adaptive effort) fitted to the output cap, prompt
cache markers and the restore of signed thinking blocks kept by
:mod:`claude_thinking_store`.

Deliberately not ported (see the module docstring of the package report):
the Claude Code OAuth ``proxy_`` tool prefix and every other Claude Code
impersonation path, Kimi/Copilot/DigitalOcean/Antigravity/Vertex quirks, and
the OmniRoute registry. Registry lookups are replaced by ``options`` (see
:func:`openai_to_claude_request`).

One deliberate change: tool names Anthropic rejects (``^[a-zA-Z0-9_-]{1,64}$``)
are sent under a deterministic legal alias (``<safe prefix>_<sha256[:12]>``,
the same scheme OmniRoute uses after its OAuth prefix) and the alias → original
map is returned under the ``"_tool_name_map"`` key, which the caller must pop
before sending the body and pass to the response translator. Legal names are
sent unchanged and no map is returned.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import uuid
from collections import Counter, deque
from typing import Any, Iterable, Optional

from .claude_thinking_store import ClaudeThinkingStore, default_store

# ── constants (open-sse/config/constants.ts) ──────────────────────────────
DEFAULT_MAX_TOKENS = 64000
# Minimum max tokens for tool calling (to prevent truncated arguments).
DEFAULT_MIN_TOKENS = 32000
PROVIDER_MAX_TOKENS: dict[str, int] = {
    "groq": 16384,
    "openai": 16384,
    "anthropic": 65536,
    "gemini": 65536,
    "sensenova": 65536,
}

# Anthropic constraints for the thinking + max_tokens contract.
MIN_CLAUDE_THINKING_BUDGET = 1024
MIN_RESPONSE_ROOM = 1024

ADAPTIVE_EFFORT_LEVELS = frozenset({"low", "medium", "high", "xhigh", "max"})
# Safe manual budget when adaptive thinking must be downgraded to `enabled`.
ADAPTIVE_DOWNGRADE_BUDGET = 1024
EFFORT_BUDGETS: dict[str, int] = {"low": 1024, "medium": 10240, "high": 131072, "max": 131072}

CLAUDE_TOOL_NAME_MAX = 64
_LEGAL_TOOL_NAME = re.compile(r"^[a-zA-Z0-9_-]+$")
_STUB_TOOL_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")
_ILLEGAL_TOOL_CHARS = re.compile(r"[^a-zA-Z0-9_-]")
CLAUDE_TOOL_CHOICE_REQUIRED = "any"

CLAUDE_ROOT_UNION_KEYWORDS = ("anyOf", "oneOf", "allOf")

# `[\s\S]` not `.`: MIME-wrapped base64 (some Python and Java clients) has line breaks.
_DATA_URL_RE = re.compile(r"^data:([^;]+);base64,([\s\S]+)$")
_WHITESPACE = re.compile(r"\s+")
_HTTP_URL = re.compile(r"^https?://", re.IGNORECASE)

# Model-family parsing (open-sse/config/providerModels.ts).
_CLAUDE_MODEL_PATTERN = re.compile(r"(?:^|[/._-])claude(?:[._-]|$)")
_CLAUDE_FAMILY_VERSION = re.compile(r"^claude[._-]([a-z]+)(?:[._-](\d{1,2})(?:[._-](\d{1,2}))?)?(?=[._-]|$)")
_CLAUDE_LEGACY_ID = re.compile(r"^claude[._-]\d")
_CLAUDE_MAX_EFFORT_MIN_VERSION = {"fable": 0, "mythos": 0, "opus": 406, "sonnet": 406, "haiku": 505}
_CLAUDE_MAX_EFFORT_EXCLUDED = {"sonnet:505"}


# ── small JS-semantics helpers ────────────────────────────────────────────
def _truthy(value: Any) -> bool:
    """JavaScript truthiness: empty dicts and lists are truthy, 0/""/None/NaN are not."""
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


def _to_number(value: Any) -> float:
    """``Number(value) || 0`` for the values that reach the budget maths."""
    if _is_number(value):
        return float(value) if math.isfinite(value) else 0.0
    if isinstance(value, str) and value.strip():
        try:
            parsed = float(value.strip())
        except ValueError:
            return 0.0
        return parsed if math.isfinite(parsed) else 0.0
    return 0.0


def _int(value: float) -> int | float:
    return int(value) if float(value).is_integer() else value


def safe_parse_json(value: Any, fallback: Any) -> Any:
    """Non-string input passes through; a JSON string is parsed; on error ``fallback``."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return fallback


# ── model capabilities (registry replacements) ────────────────────────────
def _claude_family_version(model: Any) -> Optional[tuple[str, Optional[int]]]:
    """``("opus", 407)`` for ``claude-opus-4-7``; version None when the id carries none."""
    if not isinstance(model, str) or not model:
        return None
    normalized = model.lower()
    match = _CLAUDE_MODEL_PATTERN.search(normalized)
    if not match:
        return None
    scoped = re.sub(r"^[/._-]", "", normalized[match.start() :])
    if _CLAUDE_LEGACY_ID.match(scoped):
        return ("legacy", None)
    family = _CLAUDE_FAMILY_VERSION.match(scoped)
    if not family:
        return None
    if family.group(2) is None:
        return (family.group(1), None)
    return (family.group(1), int(family.group(2)) * 100 + int(family.group(3) or 0))


def supports_claude_max_effort(model: Any) -> bool:
    """Port of ``supportsClaudeMaxEffort`` (Fable/Mythos, Opus/Sonnet 4.6+, Haiku 5.5+)."""
    if not isinstance(model, str) or not model:
        return False
    normalized = model.lower()
    match = _CLAUDE_MODEL_PATTERN.search(normalized)
    if not match:
        return False
    scoped = re.sub(r"^[/._-]", "", normalized[match.start() :])
    if _CLAUDE_LEGACY_ID.match(scoped):
        return False
    family = _CLAUDE_FAMILY_VERSION.match(scoped)
    min_version = _CLAUDE_MAX_EFFORT_MIN_VERSION.get(family.group(1)) if family else None
    if min_version is None or family is None or family.group(2) is None:
        return True
    version = int(family.group(2)) * 100 + int(family.group(3) or 0)
    if f"{family.group(1)}:{version}" in _CLAUDE_MAX_EFFORT_EXCLUDED:
        return False
    return version >= min_version


def is_adaptive_thinking_only(model: Any) -> bool:
    """Heuristic for OmniRoute's ``modelSpecs`` flag: models that reject manual thinking.

    Opus 4.7+, Sonnet 5+, Fable and Mythos. Override with ``options["adaptive_thinking_only"]``.
    """
    parsed = _claude_family_version(model)
    if not parsed:
        return False
    family, version = parsed
    if family in ("fable", "mythos"):
        return True
    if version is None:
        return False
    if family == "opus":
        return version >= 407
    if family == "sonnet":
        return version >= 500
    return False


def supports_xhigh_effort(model: Any) -> bool:
    """Heuristic for the registry's ``supportsXHighEffort`` on Claude models.

    True for adaptive-only models and Haiku 5.5+, False for other dated Claude
    families, True for anything unknown (the registry's opt-out default).
    """
    parsed = _claude_family_version(model)
    if not parsed:
        return True
    family, version = parsed
    if is_adaptive_thinking_only(model):
        return True
    if family == "haiku" and version is not None:
        return version >= 505
    if family in ("opus", "sonnet", "haiku", "legacy"):
        return False
    return True


# ── max_tokens (helpers/maxTokensHelper.ts) ───────────────────────────────
def adjust_max_tokens(
    body: dict[str, Any],
    *,
    honor_explicit_cap: bool = False,
    default_max_tokens: int = DEFAULT_MAX_TOKENS,
    default_min_tokens: int = DEFAULT_MIN_TOKENS,
) -> int | float:
    requested = body.get("max_tokens")
    if requested is None:
        requested = body.get("max_completion_tokens")
    max_tokens = _to_number(requested) if _truthy(requested) else 0
    if not max_tokens:
        max_tokens = default_max_tokens
    has_explicit_cap = _is_number(requested) and requested > 0
    tools = body.get("tools")
    if not (honor_explicit_cap and has_explicit_cap) and isinstance(tools, list) and tools:
        if max_tokens < default_min_tokens:
            max_tokens = default_min_tokens
    return _int(max(1, max_tokens))


def fit_thinking_to_max_tokens(
    caller_max_tokens: float,
    thinking: Optional[dict[str, Any]],
    output_cap: Optional[int],
) -> tuple[int | float, Optional[dict[str, Any]]]:
    """Fit the thinking budget within the model's output cap (``thinkingBudget.ts``).

    Keeps the caller's max_tokens as response room (floored to 1024), targets
    ``room + budget`` capped at ``output_cap``, shrinks the budget to fit, and
    drops thinking when the cap leaves less than Anthropic's 1024 minimum.
    """
    requested_budget = _to_number(thinking.get("budget_tokens")) if thinking else 0

    def clamp_caller() -> int | float:
        value = max(caller_max_tokens, 1)
        return _int(value if output_cap is None else min(value, output_cap))

    if not thinking or requested_budget <= 0:
        return clamp_caller(), thinking

    response_room = max(caller_max_tokens, MIN_RESPONSE_ROOM)
    target = (
        response_room + requested_budget
        if output_cap is None
        else min(response_room + requested_budget, output_cap)
    )
    fitted = target - response_room
    if fitted < MIN_CLAUDE_THINKING_BUDGET and response_room > MIN_RESPONSE_ROOM:
        fitted = min(requested_budget, target - MIN_RESPONSE_ROOM)
    if fitted < MIN_CLAUDE_THINKING_BUDGET:
        # Keep the caller's explicit cap; only the model cap may lower it.
        return clamp_caller(), None
    adjusted = dict(thinking)
    if fitted < requested_budget:
        adjusted["budget_tokens"] = _int(fitted)
    return _int(target), adjusted


def _output_cap(provider: str, options: dict[str, Any]) -> Optional[int]:
    """Model output cap combined with the provider's API cap (``safeCapMaxOutputTokens``)."""
    model_cap = options.get("max_output_tokens")
    cap = model_cap if _is_number(model_cap) and model_cap > 0 else None
    if "provider_max_tokens" in options:
        provider_cap = options["provider_max_tokens"]
    else:
        provider_cap = PROVIDER_MAX_TOKENS.get(provider) if provider else None
    if not (_is_number(provider_cap) and provider_cap > 0):
        return cap
    return provider_cap if cap is None else min(cap, provider_cap)


# ── thinking config (openai-to-claude/thinkingConfig.ts) ──────────────────
def _option_or(options: dict[str, Any], key: str, default: Any) -> Any:
    value = options.get(key)
    return default if value is None else value


def claude_thinking_from_openai_request(
    body: dict[str, Any], model: str, options: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    """Map ``thinking`` / ``reasoning_effort`` to ``{"thinking": ..., "effort": ...}``.

    The budget is the requested one, before :func:`fit_thinking_to_max_tokens`.
    """
    options = options or {}
    adaptive_only = bool(_option_or(options, "adaptive_thinking_only", is_adaptive_thinking_only(model)))
    default_budget = options.get("default_thinking_budget")
    thinking = body.get("thinking")
    if isinstance(thinking, dict):
        thinking_type = thinking.get("type") if _truthy(thinking.get("type")) else "enabled"
        if thinking_type == "adaptive" and not adaptive_only:
            # A model that only accepts manual thinking: downgrade to `enabled`.
            caller_budget = _to_number(thinking.get("budget_tokens"))
            safe_budget = (
                (caller_budget if caller_budget > 0 else 0)
                or (default_budget if _truthy(default_budget) else 0)
                or ADAPTIVE_DOWNGRADE_BUDGET
            )
            return {"thinking": {"type": "enabled", "budget_tokens": _int(safe_budget)}}
        # `enabled` needs a positive budget_tokens (a DeepSeek/GLM-style bare shape is a 400).
        budget_tokens = thinking.get("budget_tokens")
        if thinking_type == "enabled" and not (_to_number(budget_tokens) > 0):
            budget_tokens = default_budget if _truthy(default_budget) else ADAPTIVE_DOWNGRADE_BUDGET
        out: dict[str, Any] = {"type": thinking_type}
        if _truthy(budget_tokens):
            out["budget_tokens"] = budget_tokens
        if _truthy(thinking.get("max_tokens")):
            out["max_tokens"] = thinking["max_tokens"]
        return {"thinking": out}

    effort_raw = body.get("reasoning_effort")
    if not _truthy(effort_raw):
        return {}
    effort = str(effort_raw).lower()
    if effort == "max" and not _option_or(options, "supports_max_effort", supports_claude_max_effort(model)):
        effort = "high"
    if effort == "xhigh" and not _option_or(options, "supports_xhigh_effort", supports_xhigh_effort(model)):
        effort = "high"
    if adaptive_only:
        # Manual budgets are a hard 400 there: steer every level through output_config.effort.
        return {"thinking": {"type": "adaptive"}, "effort": effort} if effort in ADAPTIVE_EFFORT_LEVELS else {}
    if effort in ("max", "xhigh"):
        return {"thinking": {"type": "adaptive"}, "effort": effort}
    budget = EFFORT_BUDGETS.get(effort)
    return {"thinking": {"type": "enabled", "budget_tokens": budget}} if budget else {}


# ── tool schemas and ids (helpers/schemaCoercion.ts) ──────────────────────
def sanitize_tool_id(tool_id: Any) -> str:
    if not _truthy(tool_id):
        return f"tool_{str(uuid.uuid4()).replace('-', '_')}"
    sanitized = _ILLEGAL_TOOL_CHARS.sub("_", str(tool_id))
    return sanitized or f"tool_{str(uuid.uuid4()).replace('-', '_')}"


def has_root_level_schema_union(schema: Any) -> bool:
    return isinstance(schema, dict) and any(k in schema for k in CLAUDE_ROOT_UNION_KEYWORDS)


def _union_branch_can_be_object(branch: dict[str, Any]) -> bool:
    if "type" not in branch:
        return True
    btype = branch["type"]
    if isinstance(btype, str):
        return btype == "object"
    if isinstance(btype, list):
        return "object" in btype
    return False


def _merge_required(target: list[str], seen: set[str], branch_required: Any) -> None:
    if not isinstance(branch_required, list):
        return
    for name in branch_required:
        if isinstance(name, str) and name not in seen:
            seen.add(name)
            target.append(name)


def normalize_claude_tool_input_schema(schema: Any) -> Any:
    """Flatten a root-level anyOf/oneOf/allOf, which Anthropic refuses outright.

    Object-compatible branches contribute their properties (root and first branch
    win on a collision), the root is pinned to ``type: object`` and only ``allOf``
    contributes ``required``. Schemas without a root union are returned as is.
    """
    if not has_root_level_schema_union(schema):
        return schema
    result = dict(schema)
    properties = dict(schema["properties"]) if isinstance(schema.get("properties"), dict) else {}
    required: list[str] = []
    seen: set[str] = set()
    _merge_required(required, seen, schema.get("required"))
    for keyword in CLAUDE_ROOT_UNION_KEYWORDS:
        if keyword not in result:
            continue
        branches = result.pop(keyword)
        if not isinstance(branches, list):
            continue
        for branch in branches:
            if not isinstance(branch, dict) or not _union_branch_can_be_object(branch):
                continue
            if isinstance(branch.get("properties"), dict):
                for name, prop in branch["properties"].items():
                    if name not in properties:
                        properties[name] = prop
            if keyword == "allOf":
                _merge_required(required, seen, branch.get("required"))
    result["type"] = "object"
    result["properties"] = properties
    if required:
        result["required"] = required
    return result


def unwrap_openai_tool_definition(tool: dict[str, Any]) -> dict[str, Any]:
    """The record holding a tool's name/description/schema (spec, bare and custom shapes)."""
    source = tool["custom"] if tool.get("type") == "custom" and isinstance(tool.get("custom"), dict) else tool
    fn = source.get("function")
    if fn is None:
        return source
    return fn if isinstance(fn, dict) else {}


def claude_tool_name(name: str) -> str:
    """Wire name for a client tool: unchanged when legal, else ``<safe prefix>_<sha256[:12]>``."""
    if len(name) <= CLAUDE_TOOL_NAME_MAX and _LEGAL_TOOL_NAME.match(name):
        return name
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]
    room = CLAUDE_TOOL_NAME_MAX - len(digest) - 1
    return f"{_ILLEGAL_TOOL_CHARS.sub('_', name)[:room]}_{digest}"


# ── tool results (openai-to-claude/sanitizeToolResultId.ts, toolResultAdjacency.ts) ──
def sanitize_tool_result_id(raw_id: Any) -> Optional[str]:
    """None for a falsy id (keeps the orphan guard), else sanitised like ``tool_use.id``."""
    if not _truthy(raw_id):
        return None
    return sanitize_tool_id(raw_id if isinstance(raw_id, str) else str(raw_id))


class PendingToolIds:
    """The latest assistant turn's tool_use ids still without a result, oldest first. Constant time per result
    (a list cost n² for n parallel calls)."""

    def __init__(self, ids: Iterable[str] = ()) -> None:
        self._queue = deque(ids)
        self._left = Counter(self._queue)
        self._answered: Counter[str] = Counter()

    def answer(self, tool_use_id: str) -> None:
        """Drop the oldest pending occurrence of this id, if any."""
        if self._left[tool_use_id] > 0:
            self._left[tool_use_id] -= 1
            self._answered[tool_use_id] += 1

    def pop_oldest(self) -> Optional[str]:
        while self._queue:
            oldest = self._queue.popleft()
            if self._answered[oldest] > 0:
                self._answered[oldest] -= 1
                continue
            self._left[oldest] -= 1
            return oldest
        return None


def resolve_tool_result_id(raw_id: Any, pending_tool_use_ids: PendingToolIds) -> Optional[str]:
    """Resolve against the previous assistant turn's unanswered ids (mutated in place, FIFO)."""
    sanitized = sanitize_tool_result_id(raw_id)
    if sanitized:
        pending_tool_use_ids.answer(sanitized)
        return sanitized
    return pending_tool_use_ids.pop_oldest()


def unpaired_claude_tool_result_text(tool_use_id: str, content: Any) -> dict[str, str]:
    blocks = content if isinstance(content, list) else [content]
    parts: list[str] = []
    for block in blocks:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
    text = "\n".join(parts)
    label = f"[Unpaired tool result {tool_use_id or 'unknown'}]"
    return {"type": "text", "text": f"{label}\n{text}" if text else label}


def enforce_tool_result_adjacency(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Move each tool_result right after the assistant turn holding its tool_use.

    A tool_use id is only unique within one turn, so every occurrence is queued and
    each result consumes the oldest assistant still lacking it. Unmatched results
    become ``[Unpaired tool result <id>]`` text.
    """
    assistants_by_id: dict[str, deque[dict[str, Any]]] = {}
    for msg in messages:
        if msg.get("role") != "assistant" or not isinstance(msg.get("content"), list):
            continue
        for block in msg["content"]:
            if block.get("type") != "tool_use" or not _truthy(block.get("id")):
                continue
            assistants_by_id.setdefault(str(block["id"]), deque()).append(msg)

    results_by_assistant: dict[int, dict[str, dict[str, Any]]] = {}  # assistant turn → tool_use id → its result
    stripped: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
            stripped.append(msg)
            continue
        remaining: list[dict[str, Any]] = []
        for block in msg["content"]:
            if block.get("type") != "tool_result":
                remaining.append(block)
                continue
            tool_use_id = block.get("tool_use_id") if isinstance(block.get("tool_use_id"), str) else ""
            queue = assistants_by_id.get(tool_use_id) if tool_use_id else None
            assistant = queue.popleft() if queue else None
            matched = False
            if assistant is not None:
                grouped = results_by_assistant.setdefault(id(assistant), {})
                if tool_use_id not in grouped:
                    grouped[tool_use_id] = block
                    matched = True
            if not matched:
                remaining.append(unpaired_claude_tool_result_text(tool_use_id, block.get("content")))
        if remaining:
            stripped.append({**msg, "content": remaining})

    reordered: list[dict[str, Any]] = []
    for msg in stripped:
        reordered.append(msg)
        if msg.get("role") != "assistant" or not isinstance(msg.get("content"), list):
            continue
        grouped = results_by_assistant.get(id(msg), {})
        adjacent = [
            grouped[str(block["id"])]
            for block in msg["content"]
            if block.get("type") == "tool_use" and _truthy(block.get("id")) and str(block["id"]) in grouped
        ]
        if adjacent:
            reordered.append({"role": "user", "content": adjacent})
    return reordered


# ── content helpers ───────────────────────────────────────────────────────
def extract_openai_image_url(image_url: Any) -> str:
    if isinstance(image_url, str):
        return image_url
    if isinstance(image_url, dict) and isinstance(image_url.get("url"), str):
        return image_url["url"]
    return ""


def url_to_claude_image_block(url: Any) -> Optional[dict[str, Any]]:
    if not isinstance(url, str):
        return None
    trimmed = url.strip()
    if not trimmed:
        return None
    match = _DATA_URL_RE.match(trimmed)
    if match:
        return {
            "type": "image",
            "source": {"type": "base64", "media_type": match.group(1), "data": _WHITESPACE.sub("", match.group(2))},
        }
    return {"type": "image", "source": {"type": "url", "url": trimmed}}


def openai_image_part_to_claude_block(part: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Claude image block for an OpenAI ``image_url`` or AI-SDK ``image`` part, else None."""
    ptype = part.get("type")
    if ptype == "image_url":
        return url_to_claude_image_block(extract_openai_image_url(part.get("image_url")))
    if ptype == "image":
        if isinstance(part.get("source"), dict):
            return {"type": "image", "source": part["source"]}
        if isinstance(part.get("image"), str):
            return url_to_claude_image_block(part["image"])
    return None


def normalize_tool_result_images(content: Any) -> Any:
    """Rewrite image parts inside tool_result content (nested tool_results recurse)."""
    if not isinstance(content, list):
        return content
    out: list[Any] = []
    for block in content:
        if not isinstance(block, dict):
            out.append(block)
            continue
        image = openai_image_part_to_claude_block(block)
        if image:
            out.append(image)
        elif block.get("type") == "tool_result" and isinstance(block.get("content"), list):
            out.append({**block, "content": normalize_tool_result_images(block["content"])})
        else:
            out.append(block)
    return out


def hoist_nested_tool_result_cache_control(content: Any) -> tuple[Any, Any]:
    """Strip cache_control markers inside ``tool_result.content`` and return the first one.

    Anthropic rejects cache_control inside tool_result content; it belongs on the block.
    Returns ``(content, marker or None)``.
    """
    if not isinstance(content, list):
        return content, None
    marker: Any = None
    found = False
    cleaned: list[Any] = []
    for block in content:
        if not isinstance(block, dict) or "cache_control" not in block or block["cache_control"] is None:
            cleaned.append(block)
            continue
        found = True
        rest = {k: v for k, v in block.items() if k != "cache_control"}
        if marker is None:
            marker = block["cache_control"]
        cleaned.append(rest)
    return (cleaned if found else content), marker


def strip_empty_text_blocks(content: Any) -> list[Any]:
    """Drop empty text blocks (Anthropic 400s on them), recursing into tool_result content."""
    if not isinstance(content, list):
        return [] if content is None else content
    out: list[Any] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            text = block.get("text")
            if text == "" or text is None:
                continue
        if isinstance(block, dict) and block.get("type") == "tool_result" and isinstance(block.get("content"), list):
            block = {**block, "content": strip_empty_text_blocks(block["content"])}
        out.append(block)
    return out


def _wrap_bare_content_block(content: Any) -> Any:
    return [content] if isinstance(content, dict) else content


def normalize_content_to_string(content: Any) -> str:
    """Text of a string or array-of-blocks content (text blocks joined by newlines)."""
    if not _truthy(content):
        return ""
    if isinstance(content, str):
        return content
    blocks = _wrap_bare_content_block(content)
    if isinstance(blocks, list):
        return "\n".join(
            str(b.get("text") if b.get("text") is not None else "")
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(c.get("text")) if c.get("text") is not None else ""
            for c in content
            if isinstance(c, dict) and c.get("type") == "text"
        )
    return ""


def _parse_tool_input(args: Any) -> dict[str, Any]:
    parsed = safe_parse_json(args, None)
    return parsed if isinstance(parsed, dict) else {}


def _cache_control(ttl: Optional[str]) -> dict[str, str]:
    return {"type": "ephemeral", "ttl": ttl} if ttl else {"type": "ephemeral"}


# ── tool_choice ───────────────────────────────────────────────────────────
def _extract_allowed_tools(choice: Any) -> Optional[dict[str, Any]]:
    """OpenAI ``allowed_tools`` (Chat or Responses shape) → ``{required, names, kept}``."""
    if not isinstance(choice, dict) or choice.get("type") != "allowed_tools":
        return None
    spec = choice["allowed_tools"] if isinstance(choice.get("allowed_tools"), dict) else choice
    names: set[str] = set()
    for entry in spec.get("tools") if isinstance(spec.get("tools"), list) else []:
        if not isinstance(entry, dict):
            continue
        fn = entry.get("function")
        name = fn.get("name") if isinstance(fn, dict) and fn.get("name") is not None else entry.get("name")
        if isinstance(name, str) and name.strip():
            names.add(name.strip())
    return {"required": spec.get("mode") == "required", "names": names, "kept": []}


def _convert_allowed_tools_choice(allowed: dict[str, Any]) -> dict[str, Any]:
    if not allowed["required"]:
        return {"type": "auto"}
    if len(allowed["kept"]) == 1:
        return {"type": "tool", "name": allowed["kept"][0]}
    return {"type": CLAUDE_TOOL_CHOICE_REQUIRED}


def _convert_openai_tool_choice(choice: Any) -> dict[str, Any]:
    if not _truthy(choice):
        return {"type": "auto"}
    if isinstance(choice, dict) and _truthy(choice.get("type")):
        ctype = choice["type"]
        fn = choice.get("function")
        if ctype == "function" and isinstance(fn, dict) and _truthy(fn.get("name")):
            return {"type": "tool", "name": fn["name"]}
        if ctype == "auto":
            return {"type": "auto"}
        if ctype == "none":
            return {"type": "none"}
        if ctype in ("required", "any"):
            return {"type": CLAUDE_TOOL_CHOICE_REQUIRED}
        if ctype == "tool" and _truthy(choice.get("name")):
            return choice
        return {"type": "auto"}
    if choice == "auto":
        return {"type": "auto"}
    if choice == "none":
        return {"type": "none"}
    if choice == "required":
        return {"type": CLAUDE_TOOL_CHOICE_REQUIRED}
    if isinstance(choice, dict) and _truthy(choice.get("function")):
        fn = choice["function"]
        return {"type": "tool", "name": fn.get("name") if isinstance(fn, dict) else None}
    return {"type": "auto"}


# ── messages ──────────────────────────────────────────────────────────────
def _tool_result_block(tool_use_id: str, content: Any, is_error: Any, explicit_marker: Any) -> dict[str, Any]:
    # T02 + #9692: drop empty text and convert image parts inside the result.
    normalized = normalize_tool_result_images(strip_empty_text_blocks(content) if isinstance(content, list) else content)
    hoisted, nested_marker = hoist_nested_tool_result_cache_control(normalized)
    marker = explicit_marker if explicit_marker is not None else nested_marker
    block: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": hoisted,
        # Strict Anthropic parsers want a boolean on every tool_result.
        "is_error": is_error if is_error is not None else False,
    }
    if marker is not None:
        block["cache_control"] = marker
    return block


def _file_part_blocks(part: dict[str, Any]) -> list[dict[str, Any]]:
    """OpenAI ``file`` part → Claude document (PDF/URL) or image block; others are skipped."""
    file = part.get("file") if isinstance(part.get("file"), dict) else {}
    file_data = file.get("file_data") if _truthy(file.get("file_data")) else file.get("data")
    title = {"title": file["filename"]} if _truthy(file.get("filename")) else {}
    match = _DATA_URL_RE.match(file_data) if isinstance(file_data, str) else None
    if match:
        media_type = match.group(1)
        source = {"type": "base64", "media_type": media_type, "data": _WHITESPACE.sub("", match.group(2))}
        if media_type == "application/pdf":
            return [{"type": "document", "source": source, **title}]
        if media_type.startswith("image/"):
            return [{"type": "image", "source": source}]
        return []
    if isinstance(file_data, str) and _HTTP_URL.match(file_data):
        return [{"type": "document", "source": {"type": "url", "url": file_data}, **title}]
    return []


def _content_blocks_from_message(
    msg: dict[str, Any],
    *,
    pending_tool_use_ids: PendingToolIds,
    thinking_type: Optional[str],
    restore: Optional[dict[str, Any]],
) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    role = msg.get("role")

    if role == "tool":
        tool_use_id = resolve_tool_result_id(msg.get("tool_call_id"), pending_tool_use_ids)
        if not tool_use_id:
            return blocks
        blocks.append(_tool_result_block(tool_use_id, msg.get("content"), msg.get("is_error"), msg.get("cache_control")))
        return blocks

    if role == "user":
        content = _wrap_bare_content_block(msg.get("content"))
        if isinstance(content, str):
            if content:
                blocks.append({"type": "text", "text": content})
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "text" and _truthy(part.get("text")):
                    blocks.append({"type": "text", "text": part["text"]})
                elif ptype == "tool_result":
                    # An id-less result pairs with the oldest pending tool_use.
                    tool_use_id = resolve_tool_result_id(part.get("tool_use_id"), pending_tool_use_ids)
                    if not tool_use_id:
                        continue
                    blocks.append(
                        _tool_result_block(tool_use_id, part.get("content"), part.get("is_error"), part.get("cache_control"))
                    )
                elif ptype in ("image_url", "image"):
                    image = openai_image_part_to_claude_block(part)
                    if image:
                        blocks.append(image)
                elif ptype == "file" and isinstance(part.get("file"), dict) and (
                    _truthy(part["file"].get("file_data")) or _truthy(part["file"].get("data"))
                ):
                    blocks.extend(_file_part_blocks(part))
        return blocks

    if role != "assistant":
        return blocks

    content = msg.get("content")
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "text" and _truthy(part.get("text")):
                blocks.append({"type": "text", "text": part["text"]})
            elif ptype in ("thinking", "redacted_thinking"):
                # A thinking block without a signature (foreign provider, or reasoning text
                # turned into a block) can't be replayed to Anthropic: drop it, never
                # fabricate a signature.
                if ptype == "thinking" and not _truthy(part.get("signature")):
                    continue
                if ptype == "redacted_thinking" and part.get("data") == "":
                    continue
                blocks.append(dict(part))
            elif ptype == "tool_use":
                name = part.get("name")
                if isinstance(name, str) and name.strip():
                    blocks.append(
                        {"type": "tool_use", "id": sanitize_tool_id(part.get("id")), "name": name, "input": part.get("input")}
                    )
    elif _truthy(content):
        text = content if isinstance(content, str) else _extract_text_content(content)
        if text:
            blocks.append({"type": "text", "text": text})

    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if not isinstance(tc, dict) or tc.get("type") != "function":
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            fn_name = fn.get("name")
            if not isinstance(fn_name, str) or not fn_name.strip():
                continue
            blocks.append(
                {
                    "type": "tool_use",
                    "id": sanitize_tool_id(tc.get("id")),
                    "name": claude_tool_name(fn_name),
                    "input": _parse_tool_input(fn.get("arguments")),
                }
            )

    # Signed-thinking continuity: put back the signed blocks Claude produced for this
    # tool turn, each run before the tool_use it preceded. Only for manual thinking
    # (`enabled`), when the client sent no thinking block of its own and no tool id of
    # the turn is ambiguous. reasoning_content is never turned into a block.
    has_thinking = any(b.get("type") in ("thinking", "redacted_thinking") for b in blocks)
    own_ids = [str(b["id"]) for b in blocks if b.get("type") == "tool_use"]
    if (
        restore is not None
        and thinking_type == "enabled"
        and own_ids
        and not has_thinking
        and not any(i in restore["ambiguous_ids"] for i in own_ids)
    ):
        store: ClaudeThinkingStore = restore["store"]
        segments = store.restore_blocks(
            own_ids, provider=restore["provider"], model=restore["model"], connection_id=restore["connection_id"]
        )
        cursor = 0
        for segment in segments or []:
            owner = next(
                (
                    i
                    for i, b in enumerate(blocks)
                    if i >= cursor and b.get("type") == "tool_use" and b.get("id") == segment["tool_use_id"]
                ),
                -1,
            )
            if owner < 0:
                continue
            signed = segment["blocks"]
            blocks[cursor:cursor] = signed
            cursor = owner + len(signed) + 1
    return blocks


# ── entry point ───────────────────────────────────────────────────────────
def openai_to_claude_request(
    body: dict[str, Any],
    model: str,
    *,
    stream: bool = False,
    provider: str = "anthropic",
    connection_id: str = "",
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Translate an OpenAI Chat Completions body into an Anthropic Messages body.

    ``provider`` and ``connection_id`` bind restored signed thinking (see
    :mod:`claude_thinking_store`); without a connection id nothing is restored.
    ``body`` is not modified.

    ``options`` (all optional) replaces OmniRoute's registry lookups:

    * ``max_output_tokens``: the model's output cap (default: unknown, no cap).
    * ``provider_max_tokens``: the provider's API cap (default
      ``PROVIDER_MAX_TOKENS[provider]``, 65536 for ``anthropic``; None disables it).
    * ``default_max_tokens`` (64000) and ``default_min_tokens`` (32000, the floor
      with tools when the client sets no cap).
    * ``adaptive_thinking_only``, ``supports_max_effort``, ``supports_xhigh_effort``:
      override the model-name heuristics.
    * ``default_thinking_budget``: budget for ``thinking:{type:"enabled"}`` without
      one (default 1024).
    * ``system_cache_ttl`` (``"1h"``) and ``tail_cache_ttl`` (None = 5 minutes):
      TTL of the cache markers on system/tools and on the last assistant turn.
    * ``restore_thinking`` (True): restore signed thinking blocks from the store.
    * ``thinking_store``: a :class:`ClaudeThinkingStore` (default: the shared one).

    When a tool name had to be aliased, the result carries ``"_tool_name_map"``
    (alias → original): pop it before sending and give it to the response side.
    """
    options = options or {}
    provider = provider or ""
    tool_name_map: dict[str, str] = {}
    system_ttl = options.get("system_cache_ttl", "1h")
    tail_ttl = options.get("tail_cache_ttl")

    result: dict[str, Any] = {
        "model": model,
        # An explicit OpenAI cap is a hard limit (e.g. 1-token prompt-cache warm requests).
        "max_tokens": adjust_max_tokens(
            body,
            honor_explicit_cap=True,
            default_max_tokens=options.get("default_max_tokens", DEFAULT_MAX_TOKENS),
            default_min_tokens=options.get("default_min_tokens", DEFAULT_MIN_TOKENS),
        ),
        "stream": stream,
        "messages": [],
    }

    # Sampling. Anthropic rejects temperature together with top_p, and with thinking
    # (dropped below). OmniRoute's OAuth-only forced-thinking strip is not ported.
    if body.get("temperature") is not None:
        result["temperature"] = body["temperature"]
    elif body.get("top_p") is not None:
        result["top_p"] = body["top_p"]
    # `stop: null` means "no stop"; `[null]` would be a 400.
    stop = body.get("stop")
    stop_sequences = [s for s in (stop if isinstance(stop, list) else [stop]) if isinstance(s, str) and s]
    if stop_sequences:
        result["stop_sequences"] = stop_sequences

    # Thinking, computed before the messages so the restore knows whether it is on.
    mapped = claude_thinking_from_openai_request(body, model, options)
    if mapped.get("thinking"):
        result["thinking"] = mapped["thinking"]
    if mapped.get("effort"):
        result["output_config"] = {**result.get("output_config", {}), "effort": mapped["effort"]}

    # Forced tools and extended thinking cannot be combined.
    requested_allowed = _extract_allowed_tools(body.get("tool_choice"))
    thinking_choice = (
        _convert_allowed_tools_choice(requested_allowed)
        if requested_allowed
        else _convert_openai_tool_choice(body.get("tool_choice"))
    )
    forced_type = thinking_choice.get("type") if isinstance(thinking_choice, dict) else None
    if _truthy(forced_type) and forced_type not in ("auto", "none"):
        result.pop("thinking", None)

    # Fit the budget within the output cap and keep max_tokens > budget_tokens.
    max_tokens, thinking = fit_thinking_to_max_tokens(
        _to_number(result["max_tokens"]) or 0, result.get("thinking"), _output_cap(provider, options)
    )
    result["max_tokens"] = max_tokens
    if thinking is None:
        result.pop("thinking", None)
    else:
        result["thinking"] = thinking

    # Final guard: Claude rejects temperature whenever extended thinking is enabled.
    if result.get("thinking") and result["thinking"].get("type") != "disabled" and "temperature" in result:
        del result["temperature"]

    thinking_type = result["thinking"].get("type") if isinstance(result.get("thinking"), dict) else None
    thinking_enabled = bool(result.get("thinking")) and thinking_type != "disabled"

    system_parts: list[str] = []
    raw_messages = body.get("messages")
    if isinstance(raw_messages, list):
        messages = [m for m in raw_messages if isinstance(m, dict)]
        # System and developer turns go to the Claude system field.
        for msg in messages:
            if msg.get("role") in ("system", "developer"):
                content = msg.get("content")
                text = content if isinstance(content, str) else normalize_content_to_string(content)
                if text:  # an empty system text block is a 400
                    system_parts.append(text)
        non_system = [m for m in messages if m.get("role") not in ("system", "developer")]

        # tool_call ids repeated on several assistant turns make the store's entry
        # ambiguous (it holds only the newest generation): skip the restore for them.
        counts: dict[str, int] = {}
        for m in non_system:
            for tc in m.get("tool_calls") if isinstance(m.get("tool_calls"), list) else []:
                tc_id = tc.get("id") if isinstance(tc, dict) and isinstance(tc.get("id"), str) else ""
                if tc_id:
                    counts[tc_id] = counts.get(tc_id, 0) + 1
        restore: Optional[dict[str, Any]] = None
        if thinking_enabled and options.get("restore_thinking", True):
            restore = {
                "store": options.get("thinking_store") or default_store,
                "provider": provider,
                "model": model,
                "connection_id": connection_id,
                "ambiguous_ids": {i for i, n in counts.items() if n > 1},
            }

        current_role: Optional[str] = None
        current_parts: list[dict[str, Any]] = []

        def flush() -> None:
            nonlocal current_parts
            if current_role and current_parts:
                result["messages"].append({"role": current_role, "content": current_parts})
                current_parts = []

        # tool_use ids of the latest assistant turn still waiting for a result.
        pending = PendingToolIds()
        for msg in non_system:
            new_role = "user" if msg.get("role") in ("user", "tool") else "assistant"
            blocks = _content_blocks_from_message(
                msg, pending_tool_use_ids=pending, thinking_type=thinking_type, restore=restore
            )
            if new_role == "assistant":
                pending = PendingToolIds(str(b["id"]) for b in blocks if b.get("type") == "tool_use")
            has_tool_use = any(b.get("type") == "tool_use" for b in blocks)
            tool_results = [b for b in blocks if b.get("type") == "tool_result"]

            # CRITICAL: tool_result goes in its own user message right after tool_use.
            if tool_results:
                others = [b for b in blocks if b.get("type") != "tool_result"]
                flush()
                result["messages"].append({"role": "user", "content": tool_results})
                if others:
                    current_role = new_role
                    current_parts.extend(others)
                continue

            if current_role != new_role:
                flush()
                current_role = new_role
            current_parts.extend(blocks)
            if has_tool_use:
                flush()
        flush()

        # Assistant messages left empty (every tool_use skipped) are dropped.
        result["messages"] = [
            m for m in result["messages"] if not (m["role"] == "assistant" and not m["content"])
        ]
        result["messages"] = enforce_tool_result_adjacency(result["messages"])

        # Cache breakpoint on the last assistant block.
        for message in reversed(result["messages"]):
            if message["role"] == "assistant" and message["content"]:
                message["content"][-1] = {**message["content"][-1], "cache_control": _cache_control(tail_ttl)}
                break

    allowed_tools = _extract_allowed_tools(body.get("tool_choice"))

    raw_tools = body.get("tools")
    if isinstance(raw_tools, list):
        translated: list[dict[str, Any]] = []
        for tool in raw_tools:
            # A null (or non-object) entry is dropped instead of failing the request.
            if not isinstance(tool, dict):
                continue
            data = unwrap_openai_tool_definition(tool)
            original = data.get("name").strip() if isinstance(data.get("name"), str) else ""
            if not original:
                continue
            wire = claude_tool_name(original)
            if wire != original:
                tool_name_map[wire] = original
            raw_schema = (
                data["parameters"]
                if _truthy(data.get("parameters"))
                else data["input_schema"]
                if _truthy(data.get("input_schema"))
                else {"type": "object", "properties": {}, "required": []}
            )
            # Anthropic requires `properties` on an object schema.
            if isinstance(raw_schema, dict) and raw_schema.get("type") == "object" and not _truthy(raw_schema.get("properties")):
                raw_schema = {**raw_schema, "properties": {}}
            entry: dict[str, Any] = {
                "name": wire,
                "description": data.get("description") if _truthy(data.get("description")) else "",
                "input_schema": copy.deepcopy(normalize_claude_tool_input_schema(raw_schema)),
            }
            if data.get("strict") is True:
                entry["strict"] = True
            translated.append(entry)
        result["tools"] = translated

        # `allowed_tools` narrows the declared tools (Claude has no equivalent choice).
        if allowed_tools:
            def original_of(t: dict[str, Any]) -> str:
                return tool_name_map.get(t["name"], t["name"])

            allowed = [t for t in result["tools"] if original_of(t) in allowed_tools["names"]]
            if allowed:
                result["tools"] = allowed
                allowed_tools["kept"] = [original_of(t) for t in allowed]

        # Cache breakpoint on the last tool that is not defer_loading.
        for t in reversed(result["tools"]):
            if not t.get("defer_loading"):
                t["cache_control"] = _cache_control(system_ttl)
                break

    if allowed_tools:
        result["tool_choice"] = _convert_allowed_tools_choice(allowed_tools)
    elif _truthy(body.get("tool_choice")):
        result["tool_choice"] = _convert_openai_tool_choice(body["tool_choice"])
    # A forced tool must use the wire name `tools` declares.
    forced = result.get("tool_choice")
    if isinstance(forced, dict) and forced.get("type") == "tool":
        wire = claude_tool_name(str(forced.get("name")))
        if wire in tool_name_map:
            result["tool_choice"] = {**forced, "name": wire}

    # parallel_tool_calls:false ↔ tool_choice.disable_parallel_tool_use (only with tools, not on none).
    if body.get("parallel_tool_calls") is False and result.get("tools"):
        choice = result.get("tool_choice") if isinstance(result.get("tool_choice"), dict) else {"type": "auto"}
        if choice.get("type") != "none":
            result["tool_choice"] = {**choice, "disable_parallel_tool_use": True}

    # History tool_use blocks without declared tools are a 400 ("must define tools"):
    # declare each one as a stub and forbid calling it.
    if not result.get("tools"):
        stub_names: dict[str, None] = {}  # in order, once each
        for message in result["messages"]:
            for block in message["content"] if isinstance(message.get("content"), list) else []:
                name = str(block.get("name"))
                if block.get("type") == "tool_use" and _STUB_TOOL_NAME.match(name):
                    stub_names[name] = None
        if stub_names:
            result["tools"] = [
                {
                    "name": name,
                    "description": "Called earlier in this conversation; not available now.",
                    "input_schema": {"type": "object", "properties": {}},
                }
                for name in stub_names
            ]
            result["tool_choice"] = {"type": "none"}

    # response_format has no Claude equivalent: instruct through the system prompt.
    fmt = body.get("response_format")
    if isinstance(fmt, dict):
        json_schema = fmt.get("json_schema") if isinstance(fmt.get("json_schema"), dict) else {}
        if fmt.get("type") == "json_schema" and _truthy(json_schema.get("schema")):
            schema_json = json.dumps(json_schema["schema"], indent=2, ensure_ascii=False)
            system_parts.append(
                "You must respond with valid JSON that strictly follows this JSON schema:\n"
                f"```json\n{schema_json}\n```\n"
                "Respond ONLY with the JSON object, no other text and no markdown code fences."
            )
        elif fmt.get("type") == "json_object":
            system_parts.append(
                "You must respond with valid JSON. Respond ONLY with a JSON object, "
                "no other text and no markdown code fences."
            )

    # System: role messages plus a native `body.system` (array or string) when present.
    native_system = body.get("system")
    if system_parts:
        system_block = {"type": "text", "text": "\n".join(system_parts), "cache_control": _cache_control(system_ttl)}
        if isinstance(native_system, list):
            result["system"] = [*native_system, system_block]
        elif isinstance(native_system, str) and native_system:
            result["system"] = [{"type": "text", "text": native_system}, system_block]
        else:
            result["system"] = [system_block]
    elif _truthy(native_system):
        result["system"] = native_system if isinstance(native_system, list) else [{"type": "text", "text": str(native_system)}]

    if tool_name_map:
        result["_tool_name_map"] = tool_name_map

    # An all-system request would leave `messages` empty, which is a 400.
    if not result["messages"]:
        result["messages"].append({"role": "user", "content": [{"type": "text", "text": "."}]})

    return result
