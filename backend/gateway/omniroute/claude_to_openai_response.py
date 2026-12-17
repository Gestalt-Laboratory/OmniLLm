"""Ported from OmniRoute (https://github.com/cheaper-inference/OmniRoute, MIT, Copyright (c) 2026 Cheaper Inference — Diego Souza), open-sse/translator/response/claude-to-openai.ts (with the Claude branch of open-sse/handlers/responseTranslator.ts, utils/cacheWriteUsage.ts, utils/usageEvidence.ts, utils/thinkTagParser.ts, handlers/responseSanitizer/reasoning.ts and utils/streamRetainedBudget.ts) at e78369b.

Anthropic Messages response → OpenAI Chat Completions response.

* :func:`claude_to_openai_response` converts a complete (non-streaming) body.
* :class:`ClaudeToOpenAIStream` converts parsed Anthropic SSE events into
  ``chat.completion.chunk`` dicts, one event at a time.

Both keep the signed thinking blocks of a tool turn in
:mod:`claude_thinking_store` (bound to provider + model + connection) so the
request translator can restore them on the next turn; the client never sees a
signature. Usage follows OmniRoute's contract: cache reads count in
``prompt_tokens``, cache writes do not (they go to
``prompt_tokens_details.cache_creation_tokens`` with
``cache_creation_in_prompt: false``), and thinking tokens are surfaced as
``reasoning_tokens`` without being added twice. Models known to leak inline
``<think>`` tags through an Anthropic-compatible API (MiniMax M3, DeepSeek R1,
QwQ…) get them moved to ``reasoning_content``.
"""
from __future__ import annotations

import json
import math
import re
import time
from typing import Any, Optional

from .claude_thinking_store import ClaudeThinkingStore, default_store

DEFAULT_MAX_STREAM_RETAINED_CHARS = 64 * 1024 * 1024


# ── stop reasons ──────────────────────────────────────────────────────────
def convert_stop_reason(reason: Any) -> str:
    """Claude ``stop_reason`` → OpenAI ``finish_reason`` (streaming path)."""
    return {
        "end_turn": "stop",
        "max_tokens": "length",
        "tool_use": "tool_calls",
        "stop_sequence": "stop",
        "refusal": "content_filter",
        "model_context_window_exceeded": "length",
    }.get(reason if isinstance(reason, str) else "", "stop")


_OPENAI_FINISH_REASONS = {"stop", "length", "tool_calls", "content_filter", "function_call"}
_SAFETY_FINISH_REASONS = {
    "safety", "recitation", "blocklist", "prohibited_content", "content_filtered",
    "policy_violation", "malformed_response", "spii", "image_safety",
}
_CLAUDE_TO_OPENAI_FINISH = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "pause_turn": "stop",
    "refusal": "content_filter",
    "tool_use": "tool_calls",
    "model_context_window_exceeded": "length",
}


def normalize_finish_reason(value: Any, fallback: str = "stop") -> str:
    """``normalizeOpenAICompatibleFinishReasonString`` (non-streaming path)."""
    if not isinstance(value, str) or not value.strip():
        return fallback
    normalized = value.lower()
    if normalized in _OPENAI_FINISH_REASONS:
        return normalized
    if normalized == "max_tokens":
        return "length"
    if normalized in _SAFETY_FINISH_REASONS:
        return "content_filter"
    return _CLAUDE_TO_OPENAI_FINISH.get(normalized, normalized)


# ── cache-write usage (utils/cacheWriteUsage.ts) ──────────────────────────
def _record(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _counter(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def _total_counter(value: Any) -> Optional[float]:
    """The aggregate also accepts numeric strings (non-standard upstreams)."""
    if isinstance(value, str) and value.strip():
        try:
            parsed = float(value.strip())
        except ValueError:
            return None
        if math.isfinite(parsed) and parsed.is_integer():
            parsed = int(parsed)
        return _counter(parsed)
    return _counter(value)


def _first_present(*values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def _cache_sources(value: Any) -> tuple[dict[str, Any], Any, Any]:
    usage = _record(value)
    prompt = _record(usage.get("prompt_tokens_details"))
    inp = _record(usage.get("input_tokens_details"))
    raw_total = _first_present(
        usage.get("cache_creation_input_tokens"),
        prompt.get("cache_creation_tokens"),
        inp.get("cache_creation_tokens"),
        prompt.get("cache_creation_input_tokens"),
        inp.get("cache_creation_input_tokens"),
        prompt.get("cache_write_tokens"),
        inp.get("cache_write_tokens"),
        usage.get("cache_write_tokens"),
        usage.get("cacheCreation"),
        usage.get("cache_created_input_tokens"),
    )
    raw_tiers = _first_present(usage.get("cache_creation"), prompt.get("cache_creation"), inp.get("cache_creation"))
    return usage, raw_total, raw_tiers


def _usage_evidence_unknown_cache_creation(value: Any) -> bool:
    """True when an explicit ``usage_evidence`` marks cache creation as unknown."""
    obj = _record(value)
    evidence = _record(_first_present(obj.get("usage_evidence"), obj.get("usageEvidence"), obj))
    for field in ("input", "output", "cacheRead", "cacheCreation"):
        if str(_record(evidence.get(field)).get("source")) not in ("reported", "estimated", "unknown"):
            return False
    return _record(evidence.get("cacheCreation")).get("source") == "unknown"


def read_cache_write_usage(value: Any) -> dict[str, Any]:
    """Provider-reported cache-write tiers: ``{total, fiveMinute, oneHour, unknown, status}``."""
    usage, raw_total, raw_tiers = _cache_sources(value)
    tiers = _record(raw_tiers)
    five = _counter(tiers.get("ephemeral_5m_input_tokens"))
    hour = _counter(tiers.get("ephemeral_1h_input_tokens"))
    total_sum = (five or 0) + (hour or 0)
    if _usage_evidence_unknown_cache_creation(value):
        total = None
    else:
        total = _total_counter(raw_total)
        if total is None and raw_total is None and five is not None and hour is not None and math.isfinite(total_sum):
            total = total_sum
    invalid = (
        (raw_total is not None and _total_counter(raw_total) is None)
        or (raw_tiers is not None and not isinstance(raw_tiers, dict))
        or any(
            tiers.get(k) is not None and _counter(tiers.get(k)) is None
            for k in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
        )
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
        "fiveMinute": five,
        "oneHour": hour,
        "unknown": None if total is None else (total if invalid or inconsistent else total - total_sum),
        "status": status,
    }


def cache_creation_fields(value: Any) -> dict[str, Any]:
    """Only this feature's fields (``cache_creation`` tiers, total, status), rebuilt."""
    _, _, raw_tiers = _cache_sources(value)
    diagnostic = read_cache_write_usage(value)
    bad_status = diagnostic["status"] in ("invalid", "inconsistent")
    if raw_tiers is None:
        return {"cache_creation_tier_status": diagnostic["status"]} if bad_status else {}
    tiers = dict(_record(raw_tiers))
    for key in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens"):
        if key in tiers and _counter(tiers[key]) is None:
            del tiers[key]
    out: dict[str, Any] = {"cache_creation": tiers}
    if diagnostic["total"] is not None:
        out["cache_creation_input_tokens"] = diagnostic["total"]
    if bad_status:
        out["cache_creation_tier_status"] = diagnostic["status"]
    return out


def merge_cache_creation_fields(previous: Any, incoming: Any) -> dict[str, Any]:
    """Merge cumulative receipts: missing/invalid buckets never erase valid evidence."""
    before = cache_creation_fields(previous)
    nxt = cache_creation_fields(incoming)
    merged: dict[str, Any] = {**before, **nxt}
    if "cache_creation" in before or "cache_creation" in nxt:
        merged["cache_creation"] = {**_record(before.get("cache_creation")), **_record(nxt.get("cache_creation"))}
        total = _total_counter(_cache_sources(incoming)[1])
        if total is None:
            total = _total_counter(_cache_sources(previous)[1])
        if total is not None:
            merged["cache_creation_input_tokens"] = total
    statuses = [read_cache_write_usage(previous)["status"], read_cache_write_usage(incoming)["status"]]
    if "invalid" in statuses:
        merged["cache_creation_tier_status"] = "invalid"
    elif "inconsistent" in statuses:
        merged["cache_creation_tier_status"] = "inconsistent"
    return cache_creation_fields(merged)


# ── inline <think> tags (responseSanitizer/reasoning.ts, thinkTagParser.ts) ──
_REASONING_TAGS = "think|thinking|thought|internal_thought"
_THINK_TAG_RE = re.compile(rf"<({_REASONING_TAGS})\b[^>]*>([\s\S]*?)</\1>", re.IGNORECASE)
_REASONING_CLOSE_RE = re.compile(rf"</({_REASONING_TAGS})>", re.IGNORECASE)
_REASONING_FRAGMENT_RE = re.compile(rf"</?({_REASONING_TAGS})\b[^>]*>", re.IGNORECASE)
_CONTENT_OPEN_RE = re.compile(r"<content\b[^>]*>", re.IGNORECASE)
_UNCLOSED_REASONING_RE = re.compile(rf"<({_REASONING_TAGS})(?:\s[^>]*)?(?:>|\r?\n)([\s\S]*)$", re.IGNORECASE)


def should_parse_textual_reasoning_tags(provider: Any = None, model: Any = None) -> bool:
    """Models known to put their reasoning inline as ``<think>…</think>`` text."""
    provider_id = provider.lower() if isinstance(provider, str) else ""
    model_id = model.lower() if isinstance(model, str) else ""
    if "antigravity" in provider_id or provider_id == "agy" or "antigravity/" in model_id or model_id.startswith("agy/"):
        return False
    route = f"{provider_id}/{model_id}"
    minimax_provider = provider_id in ("minimax", "minimax-cn")
    return bool(
        re.search(r"deepseek[-_/]?r1\b", route)
        or re.search(r"r1[-_/]?distill\b", route)
        or re.search(r"(?:^|[/:_-])qwq(?:[/._:-]|$)", route)
        or re.search(r"(?:^|[/_-])k3(?:[/._:-]|$)", model_id)
        or (minimax_provider and re.search(r"minimax[-_]?m3\b", model_id))
        or (not minimax_provider and re.search(r"minimax[-_]?m3\b", route))
    )


def _clean_reasoning_fragment(text: str) -> str:
    return _REASONING_FRAGMENT_RE.sub("", text).strip()


def extract_thinking_from_content(text: Any) -> tuple[str, Optional[str]]:
    """Split ``<think>`` blocks out of a complete text: ``(content, thinking or None)``."""
    if not text or not isinstance(text, str):
        return (text or "", None)
    parts: list[str] = []
    found = False

    def take(match: re.Match[str]) -> str:
        nonlocal found
        found = True
        inner = match.group(2).strip()
        if inner:
            parts.append(inner)
        return ""

    cleaned = _THINK_TAG_RE.sub(take, text)
    if not found:
        close = _REASONING_CLOSE_RE.search(cleaned)
        if close and close.start() > 0:
            suffix = cleaned[close.end() :]
            if _CONTENT_OPEN_RE.search(suffix):
                thinking = _clean_reasoning_fragment(cleaned[: close.start()])
                if thinking:
                    return (suffix.strip(), thinking)
    unclosed = _UNCLOSED_REASONING_RE.search(cleaned)
    if unclosed:
        found = True
        reasoning = (unclosed.group(2) or "").strip()
        if reasoning:
            parts.append(reasoning)
        prefix = cleaned[: unclosed.start()]
        cleaned = "" if re.fullmatch(r"(?:\s|§\d+§)*", prefix) else prefix
    if not found:
        return (text, None)
    content_open = _CONTENT_OPEN_RE.search(cleaned)
    if content_open and content_open.start() > 0:
        prefix = _clean_reasoning_fragment(cleaned[: content_open.start()])
        if prefix:
            parts.insert(0, prefix)
        cleaned = cleaned[content_open.start() :]
    return (cleaned.strip(), "\n\n".join(parts) if parts else None)


_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_THINK_OPEN_PARTIALS = tuple(_THINK_OPEN[: i + 1] for i in range(len(_THINK_OPEN) - 1))


class _ThinkTagState:
    """Streaming ``<think>`` splitter (``initThinkState`` / ``applyThinkTag`` / ``flushThinkBuffer``)."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.active = False
        self.inside = False
        self.buffer = ""

    @staticmethod
    def _safe_prefix(buffer: str, tag: str) -> tuple[str, str]:
        if len(buffer) <= len(tag):
            return "", buffer
        keep = len(tag) - 1
        return buffer[:-keep], buffer[-keep:]

    def _process(self, delta: str) -> tuple[str, str]:
        self.buffer += delta
        reasoning = ""
        content = ""
        while self.buffer:
            if self.inside:
                idx = self.buffer.find(_THINK_CLOSE)
                if idx == -1:
                    safe, self.buffer = self._safe_prefix(self.buffer, _THINK_CLOSE)
                    reasoning += safe
                    break
                reasoning += self.buffer[:idx]
                self.buffer = self.buffer[idx + len(_THINK_CLOSE) :]
                self.inside = False
            else:
                idx = self.buffer.find(_THINK_OPEN)
                if idx == -1:
                    safe, self.buffer = self._safe_prefix(self.buffer, _THINK_OPEN)
                    content += safe
                    break
                content += self.buffer[:idx]
                self.buffer = self.buffer[idx + len(_THINK_OPEN) :]
                self.inside = True
        return reasoning, content

    def apply(self, text: str) -> Optional[tuple[str, str]]:
        """``(reasoning, content)`` when the text was parsed, None to pass it through."""
        if not self.enabled:
            return None
        if not self.active and not (_THINK_OPEN in text or text.endswith(_THINK_OPEN_PARTIALS)):
            return None
        self.active = True
        return self._process(text)

    def flush(self) -> tuple[str, str]:
        remaining, self.buffer = self.buffer, ""
        return (remaining, "") if self.inside else ("", remaining)


# ── non-streaming ─────────────────────────────────────────────────────────
def _to_finite(value: Any) -> float:
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return value if math.isfinite(value) else 0
    if isinstance(value, str) and value.strip():
        try:
            parsed = float(value.strip())
        except ValueError:
            return 0
        if not math.isfinite(parsed):
            return 0
        return int(parsed) if parsed.is_integer() else parsed
    return 0


def _first_positive(*values: Any) -> float:
    for value in values:
        parsed = _to_finite(value)
        if parsed > 0:
            return parsed
    return 0


def claude_to_openai_response(
    data: dict[str, Any],
    model: str,
    *,
    provider: str = "anthropic",
    connection_id: str = "",
    tool_name_map: Optional[dict[str, str]] = None,
    thinking_store: Optional[ClaudeThinkingStore] = None,
    retain_thinking: bool = True,
) -> dict[str, Any]:
    """Convert a complete Anthropic Messages response into a ``chat.completion``.

    The response's own ``model`` wins (``model`` is the fallback), as in OmniRoute.
    ``tool_name_map`` is the ``_tool_name_map`` returned by the request translator.
    """
    root = data if isinstance(data, dict) else {}
    if retain_thinking:
        # Keep the signed blocks of this tool turn for the next request (best effort).
        (thinking_store or default_store).store_from_response(
            root, provider=provider, model=model, connection_id=connection_id
        )
    names = tool_name_map or {}
    text = ""
    thinking = ""
    tool_calls: list[dict[str, Any]] = []
    now = int(time.time())
    for block in root.get("content") if isinstance(root.get("content"), list) else []:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            text += block.get("text") if isinstance(block.get("text"), str) else ""
        elif btype == "thinking":
            thinking += block.get("thinking") if isinstance(block.get("thinking"), str) else ""
        elif btype == "tool_use":
            raw_name = block.get("name") if isinstance(block.get("name"), str) else ""
            block_id = block.get("id")
            tool_calls.append(
                {
                    "id": block_id if isinstance(block_id, str) and block_id else f"call_{now * 1000}_{len(tool_calls)}",
                    "type": "function",
                    "function": {
                        "name": names.get(raw_name, raw_name),
                        "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False, separators=(",", ":")),
                    },
                }
            )

    # Models that leak inline <think> markup in their text blocks.
    if text and should_parse_textual_reasoning_tags(None, root.get("model")):
        text, extracted = extract_thinking_from_content(text)
        if extracted:
            thinking = f"{thinking}\n\n{extracted}" if thinking else extracted

    message: dict[str, Any] = {"role": "assistant"}
    if text:
        message["content"] = text
    if thinking:
        message["reasoning_content"] = thinking
    if tool_calls:
        message["tool_calls"] = tool_calls
    if "content" not in message:
        message["content"] = ""

    root_id = root.get("id")
    root_model = root.get("model")
    result: dict[str, Any] = {
        "id": f"chatcmpl-{root_id if isinstance(root_id, str) and root_id else int(time.time() * 1000)}",
        "object": "chat.completion",
        "created": now,
        "model": root_model if isinstance(root_model, str) and root_model else (model or "claude"),
        "choices": [
            {"index": 0, "message": message, "finish_reason": normalize_finish_reason(root.get("stop_reason"), "stop")}
        ],
    }

    usage = _record(root.get("usage"))
    if usage:
        cached = _to_finite(usage.get("cache_read_input_tokens"))
        cache_creation = _to_finite(usage.get("cache_creation_input_tokens"))
        prompt = _to_finite(usage.get("input_tokens")) + cached
        completion = _to_finite(usage.get("output_tokens"))
        reasoning = _first_positive(
            _record(usage.get("output_tokens_details")).get("thinking_tokens"),
            _record(usage.get("completion_tokens_details")).get("reasoning_tokens"),
            usage.get("reasoning_tokens"),
        )
        usage_out: dict[str, Any] = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }
        if reasoning > 0:
            usage_out["reasoning_tokens"] = reasoning
            usage_out["completion_tokens_details"] = {"reasoning_tokens": reasoning}
        if cached > 0 or cache_creation > 0:
            details: dict[str, Any] = {**cache_creation_fields(usage)}
            if cached > 0:
                details["cached_tokens"] = cached
            if cache_creation > 0:
                details["cache_creation_tokens"] = cache_creation
                details["cache_creation_in_prompt"] = False
            usage_out["prompt_tokens_details"] = details
        result["usage"] = {**usage_out, **cache_creation_fields(usage)}
    return result


# ── streaming ─────────────────────────────────────────────────────────────
def _number_or(value: Any, fallback: Any) -> Any:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else fallback


class ClaudeToOpenAIStream:
    """Anthropic SSE events in, OpenAI ``chat.completion.chunk`` dicts out.

    Feed each parsed ``data:`` JSON object to :meth:`feed`; call :meth:`finish`
    once the upstream ends (it emits the finish chunk if ``message_stop`` never
    came); the caller appends ``data: [DONE]``. ``error`` and ``ping`` events
    produce nothing: the caller handles upstream errors.

    ``include_usage`` (OpenAI ``stream_options.include_usage``) keeps the usage
    OmniRoute attaches to the finish chunk; without it usage is left out.
    ``emit_think_close_marker`` re-enables OmniRoute's legacy ``</think>`` content
    marker after reasoning (off by default, as in OmniRoute since #8245).
    """

    def __init__(
        self,
        model: str,
        *,
        include_usage: bool = False,
        provider: str = "anthropic",
        connection_id: str = "",
        tool_name_map: Optional[dict[str, str]] = None,
        thinking_store: Optional[ClaudeThinkingStore] = None,
        retain_thinking: bool = True,
        emit_think_close_marker: bool = False,
        max_retained_chars: int = DEFAULT_MAX_STREAM_RETAINED_CHARS,
    ) -> None:
        self.model = model
        self.include_usage = include_usage
        self.provider = provider
        self.connection_id = connection_id
        self.tool_name_map = tool_name_map or {}
        self.thinking_store = thinking_store or default_store
        self.retain_thinking = retain_thinking
        self.suppress_think_close = not emit_think_close_marker
        self.max_retained_chars = max_retained_chars

        self.message_id: str = f"msg_{int(time.time() * 1000)}"
        self.started = False
        self.tool_call_index = 0
        # Claude content-block index → OpenAI tool call (with accumulated arguments).
        self.tool_calls: dict[int, dict[str, Any]] = {}
        self.thinking_blocks: dict[int, dict[str, str]] = {}
        self.thinking_flushed = False
        self.think_state = _ThinkTagState(False)
        self.in_thinking_block = False
        self.current_block_index: Any = None
        self.pending_think_close = False
        self.usage: Optional[dict[str, Any]] = None
        self.finish_reason: Optional[str] = None
        self.finish_reason_sent = False
        self._retained = 0
        self.retained_budget_exceeded = False

    # ── helpers ───────────────────────────────────────────────────────────
    def _charge(self, n: int) -> bool:
        """Per-stream cap on the text kept in memory (arguments, thinking, signatures)."""
        if self.retained_budget_exceeded:
            return False
        if n <= 0:
            return True
        if self._retained + n > self.max_retained_chars:
            self.retained_budget_exceeded = True
            return False
        self._retained += n
        return True

    def _chunk(self, delta: dict[str, Any], finish_reason: Optional[str] = None) -> dict[str, Any]:
        return {
            "id": f"chatcmpl-{self.message_id}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }

    def _flush_thinking_continuity(self) -> None:
        if self.thinking_flushed:
            return
        self.thinking_flushed = True
        if not self.retain_thinking or not self.thinking_blocks or not self.tool_calls:
            return
        indexed: list[tuple[int, dict[str, Any]]] = [
            *self.thinking_blocks.items(),
            *((i, {"type": "tool_use", "id": tc.get("id")}) for i, tc in self.tool_calls.items()),
        ]
        indexed.sort(key=lambda item: item[0])
        self.thinking_store.store_blocks(
            [block for _, block in indexed],
            provider=self.provider,
            model=self.model,
            connection_id=self.connection_id,
        )

    def _openai_usage(self) -> dict[str, Any]:
        usage = self.usage or {}
        prompt = usage.get("input_tokens") or 0
        completion = usage.get("output_tokens") or 0
        cached = usage.get("cache_read_input_tokens") or 0
        creation = usage.get("cache_creation_input_tokens") or 0
        out: dict[str, Any] = {
            **cache_creation_fields(usage),
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }
        if _number_or(usage.get("reasoning_tokens"), None) is not None:
            out["reasoning_tokens"] = usage["reasoning_tokens"]
            out["completion_tokens_details"] = {"reasoning_tokens": usage["reasoning_tokens"]}
        if cached > 0 or creation > 0:
            details: dict[str, Any] = {**cache_creation_fields(usage)}
            if cached > 0:
                details["cached_tokens"] = cached
            if creation > 0:
                details["cache_creation_tokens"] = creation
                details["cache_creation_in_prompt"] = False
            out["prompt_tokens_details"] = details
        return out

    def _finish_chunk(self, finish_reason: str) -> dict[str, Any]:
        chunk = self._chunk({}, finish_reason)
        if self.include_usage and isinstance(self.usage, dict):
            chunk["usage"] = self._openai_usage()
        self.finish_reason_sent = True
        return chunk

    # ── event handlers ────────────────────────────────────────────────────
    def _message_start(self, event: dict[str, Any], out: list[dict[str, Any]]) -> None:
        message = _record(event.get("message"))
        if isinstance(message.get("id"), str) and message["id"]:
            self.message_id = message["id"]
        if isinstance(message.get("model"), str) and message["model"]:
            self.model = message["model"]
        self.started = True
        self.tool_call_index = 0
        self.thinking_blocks = {}
        self.thinking_flushed = False
        # Some Anthropic-compatible models put their reasoning inline as <think> text.
        self.think_state = _ThinkTagState(should_parse_textual_reasoning_tags(self.provider, self.model))
        start = message.get("usage")
        if isinstance(start, dict):
            input_tokens = _number_or(start.get("input_tokens"), _number_or(start.get("prompt_tokens"), 0))
            output_tokens = _number_or(start.get("output_tokens"), _number_or(start.get("completion_tokens"), 0))
            cache_read = _number_or(start.get("cache_read_input_tokens"), 0)
            cache_creation = _number_or(start.get("cache_creation_input_tokens"), 0)
            if input_tokens > 0 or output_tokens > 0 or cache_read > 0 or cache_creation > 0:
                billable = input_tokens + cache_read
                self.usage = {
                    **cache_creation_fields(start),
                    "prompt_tokens": billable,
                    "completion_tokens": output_tokens,
                    "input_tokens": billable,
                    "output_tokens": output_tokens,
                }
                if cache_read > 0:
                    self.usage["cache_read_input_tokens"] = cache_read
                if cache_creation > 0:
                    self.usage["cache_creation_input_tokens"] = cache_creation
        out.append(self._chunk({"role": "assistant"}))

    def _content_block_start(self, event: dict[str, Any], out: list[dict[str, Any]]) -> None:
        block = _record(event.get("content_block"))
        index = event.get("index")
        btype = block.get("type")
        if btype == "thinking":
            self.thinking_blocks[index] = {
                "type": "thinking",
                "thinking": block["thinking"] if isinstance(block.get("thinking"), str) else "",
                "signature": block["signature"] if isinstance(block.get("signature"), str) else "",
            }
            self.in_thinking_block = True
            self.current_block_index = index
            # Empty reasoning_content signals the start of a thinking block.
            out.append(self._chunk({"reasoning_content": ""}))
        elif btype == "redacted_thinking":
            # Opaque to the client; kept only for continuity.
            self.thinking_blocks[index] = {"type": "redacted_thinking", "data": block.get("data")}
        elif btype == "tool_use":
            name = block.get("name")
            tool_call = {
                "index": self.tool_call_index,
                "id": block.get("id"),
                "type": "function",
                "function": {"name": self.tool_name_map.get(name, name) if isinstance(name, str) else name, "arguments": ""},
            }
            self.tool_call_index += 1
            self.tool_calls[index] = tool_call
            out.append(self._chunk({"tool_calls": [json.loads(json.dumps(tool_call))]}))

    def _content_block_delta(self, event: dict[str, Any], out: list[dict[str, Any]]) -> None:
        delta = _record(event.get("delta"))
        index = event.get("index")
        dtype = delta.get("type")
        if dtype == "text_delta" and delta.get("text"):
            # The deferred </think> marker goes right before the first text, never
            # before tool calls (#5123); suppressed unless explicitly enabled.
            if self.pending_think_close:
                if not self.suppress_think_close:
                    out.append(self._chunk({"content": "</think>"}))
                self.pending_think_close = False
            text = delta["text"]
            parsed = self.think_state.apply(text) if isinstance(text, str) else None
            if parsed is None:
                out.append(self._chunk({"content": text}))
                return
            reasoning, content = parsed
            if reasoning:
                out.append(self._chunk({"reasoning_content": reasoning}))
            if content:
                out.append(self._chunk({"content": content}))
        elif dtype == "thinking_delta" and delta.get("thinking"):
            tracked = self.thinking_blocks.get(index)
            if tracked and tracked["type"] == "thinking" and self._charge(len(delta["thinking"])):
                tracked["thinking"] += delta["thinking"]
            out.append(self._chunk({"reasoning_content": delta["thinking"]}))
        elif dtype == "signature_delta" and isinstance(delta.get("signature"), str):
            # Never sent to the client; kept only for continuity.
            tracked = self.thinking_blocks.get(index)
            if tracked and tracked["type"] == "thinking" and self._charge(len(delta["signature"])):
                tracked["signature"] += delta["signature"]
        elif dtype == "input_json_delta" and delta.get("partial_json"):
            tool_call = self.tool_calls.get(index)
            if tool_call and self._charge(len(delta["partial_json"])):
                tool_call["function"]["arguments"] += delta["partial_json"]
                out.append(
                    self._chunk(
                        {"tool_calls": [{"index": tool_call["index"], "function": {"arguments": delta["partial_json"]}}]}
                    )
                )

    def _content_block_stop(self, event: dict[str, Any], out: list[dict[str, Any]]) -> None:
        index = event.get("index")
        # Flush what the inline <think> parser still buffers so nothing is dropped.
        if self.think_state.active:
            reasoning, content = self.think_state.flush()
            if reasoning:
                out.append(self._chunk({"reasoning_content": reasoning}))
            if content:
                out.append(self._chunk({"content": content}))
        if self.in_thinking_block and index == self.current_block_index:
            # Deferred: a following tool_use must not get a stray </think> text chunk.
            self.pending_think_close = True
            self.in_thinking_block = False
        # A tool without parameters gets no input_json_delta: close it with "{}".
        stopped = self.tool_calls.get(index)
        if stopped and not stopped["function"]["arguments"]:
            stopped["function"]["arguments"] = "{}"
            out.append(self._chunk({"tool_calls": [{"index": stopped["index"], "function": {"arguments": "{}"}}]}))

    def _message_delta(self, event: dict[str, Any], out: list[dict[str, Any]]) -> None:
        usage = event.get("usage")
        if isinstance(usage, dict):
            previous = self.usage if isinstance(self.usage, dict) else {}
            prev_input = _number_or(previous.get("input_tokens"), _number_or(previous.get("prompt_tokens"), 0))
            prev_cache_read = _number_or(previous.get("cache_read_input_tokens"), 0)
            prev_cache_creation = _number_or(previous.get("cache_creation_input_tokens"), 0)
            input_tokens = _number_or(usage.get("input_tokens"), 0)
            output_tokens = _number_or(usage.get("output_tokens"), 0)
            thinking_tokens = _number_or(_record(usage.get("output_tokens_details")).get("thinking_tokens"), None)
            cache_read = _number_or(usage.get("cache_read_input_tokens"), 0)
            cache_creation = _number_or(usage.get("cache_creation_input_tokens"), 0)
            # #1426: cache reads are billed input; #2215: cache writes stay out of prompt_tokens.
            billable = (
                input_tokens + cache_read
                if input_tokens > 0 or cache_read > 0 or cache_creation > 0
                else prev_input
            )
            new_usage: dict[str, Any] = {
                **merge_cache_creation_fields(previous, usage),
                "prompt_tokens": billable,
                "completion_tokens": output_tokens,
                "input_tokens": billable,
                "output_tokens": output_tokens,
            }
            # Anthropic counts thinking inside output_tokens: surface it without adding it twice.
            if thinking_tokens is not None:
                new_usage["reasoning_tokens"] = thinking_tokens
                new_usage["completion_tokens_details"] = {"reasoning_tokens": thinking_tokens}
                new_usage["output_tokens_details"] = {"thinking_tokens": thinking_tokens}
            effective_read = cache_read or prev_cache_read
            effective_creation = cache_creation or prev_cache_creation
            if effective_read > 0:
                new_usage["cache_read_input_tokens"] = effective_read
            if effective_creation > 0 and "cache_creation_input_tokens" not in new_usage:
                new_usage["cache_creation_input_tokens"] = effective_creation
            self.usage = new_usage

        stop_reason = _record(event.get("delta")).get("stop_reason")
        if _truthy_str(stop_reason):
            self._flush_thinking_continuity()
            if self.pending_think_close and not self.tool_calls:
                if not self.suppress_think_close:
                    out.append(self._chunk({"content": "</think>"}))
                self.pending_think_close = False
            self.finish_reason = convert_stop_reason(stop_reason)
            out.append(self._finish_chunk(self.finish_reason))

    def _message_stop(self, out: list[dict[str, Any]]) -> None:
        self._flush_thinking_continuity()
        if not self.finish_reason_sent:
            finish = self.finish_reason or ("tool_calls" if self.tool_calls else "stop")
            out.append(self._finish_chunk(finish))

    # ── public API ────────────────────────────────────────────────────────
    def feed(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        """Translate one parsed Anthropic SSE event; returns zero or more chunks."""
        out: list[dict[str, Any]] = []
        if not isinstance(event, dict):
            return out
        etype = event.get("type")
        if etype == "message_start":
            self._message_start(event, out)
        elif etype == "content_block_start":
            self._content_block_start(event, out)
        elif etype == "content_block_delta":
            self._content_block_delta(event, out)
        elif etype == "content_block_stop":
            self._content_block_stop(event, out)
        elif etype == "message_delta":
            self._message_delta(event, out)
        elif etype == "message_stop":
            self._message_stop(out)
        return out

    def finish(self) -> list[dict[str, Any]]:
        """Final chunks when the upstream ended without ``message_stop`` (may be empty)."""
        out: list[dict[str, Any]] = []
        if not self.started:
            return out
        if self.finish_reason_sent:
            self._flush_thinking_continuity()
            return out
        if self.think_state.active:
            reasoning, content = self.think_state.flush()
            if reasoning:
                out.append(self._chunk({"reasoning_content": reasoning}))
            if content:
                out.append(self._chunk({"content": content}))
        self._message_stop(out)
        return out


def _truthy_str(value: Any) -> bool:
    return value is not None and value is not False and value != "" and value != 0
