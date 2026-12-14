"""Ported from OmniRoute (https://github.com/cheaper-inference/OmniRoute, MIT, Copyright (c) 2026 Cheaper Inference — Diego Souza), open-sse/services/claudeThinkingStore.ts at e78369b.

Claude signed-thinking continuity store.

When an Anthropic backend answers an OpenAI Chat Completions client, the client
only receives the reasoning TEXT (``reasoning_content``). The signed ``thinking``
/ ``redacted_thinking`` blocks Anthropic needs back on the next tool-loop turn
are lost. This store keeps the exact signed blocks server-side, keyed by the
``tool_use`` ids of the assistant turn that produced them and grouped by the
``tool_use`` each run preceded, so the request translator can put every block
back where Claude emitted it.

Invariants (same as the TypeScript original):

* Memory only, TTL and size bounded. Thinking text and signatures are never
  logged or persisted.
* Bound to provider + model + connection: a signature replayed to a different
  model, provider or account is a hard 400, so a binding mismatch restores
  nothing. An entry captured without a connection id is refused.
* All-or-nothing: a turn is stored only when every thinking-ish block is
  replayable (non-empty signature / data) and precedes a tool_use.

Differences from the TypeScript module: the store is a class (with a default
module-level instance and module-level wrapper functions), times are seconds
from an injectable clock, it is guarded by a lock because the router serves
requests from several threads, and ``isRestoredClaudeThinkingBlock`` (object
provenance used by OmniRoute's ``prepareClaudeRequest``) is not ported.
"""
from __future__ import annotations

import re
import threading
import time
from typing import Any, Callable, Optional

CLAUDE_THINKING_MEMORY_TTL_S = 60.0 * 60.0
MAX_CLAUDE_THINKING_ENTRIES = 1000
# Upper bound for one assistant turn (sum of thinking text + signature/data chars).
MAX_CLAUDE_THINKING_ENTRY_CHARS = 2 * 1024 * 1024
MAX_CLAUDE_THINKING_TOTAL_CHARS = 64 * 1024 * 1024

_DATED_SUFFIX = re.compile(r"-\d{8}$")


def _normalize_provider(provider: Any) -> str:
    return provider.strip().lower() if isinstance(provider, str) else ""


def normalize_claude_thinking_model(model: Any) -> str:
    """Undated, lower-case model id used for the binding.

    Anthropic echoes the dated snapshot (``claude-sonnet-4-5-20250929``) while the
    request may use the alias (``claude-sonnet-4-5``); both name the same model.
    """
    if not isinstance(model, str):
        return ""
    normalized = model.strip().lower()
    slash = normalized.rfind("/")
    if slash >= 0:
        normalized = normalized[slash + 1 :]
    return _DATED_SUFFIX.sub("", normalized)


def _normalize_block(block: Any) -> Optional[dict[str, str]]:
    if not isinstance(block, dict):
        return None
    if block.get("type") == "thinking":
        thinking = block.get("thinking")
        signature = block.get("signature")
        if not isinstance(thinking, str):
            return None
        if not isinstance(signature, str) or not signature:
            return None
        return {"type": "thinking", "thinking": thinking, "signature": signature}
    if block.get("type") == "redacted_thinking":
        data = block.get("data")
        if not isinstance(data, str) or not data:
            return None
        return {"type": "redacted_thinking", "data": data}
    return None


def _block_size(block: dict[str, str]) -> int:
    if block["type"] == "thinking":
        return len(block["thinking"]) + len(block["signature"])
    return len(block["data"])


def _clone_segments(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"tool_use_id": seg["tool_use_id"], "blocks": [dict(b) for b in seg["blocks"]]}
        for seg in segments
    ]


def _same_block(stored: dict[str, str], block: Any) -> bool:
    normalized = _normalize_block(block)
    if not normalized:
        return False
    if stored["type"] == "thinking":
        return normalized["type"] == "thinking" and normalized["signature"] == stored["signature"]
    return normalized["type"] == "redacted_thinking" and normalized["data"] == stored["data"]


class ClaudeThinkingStore:
    """In-memory, TTL- and size-bounded store of signed Claude thinking blocks."""

    def __init__(
        self,
        *,
        ttl_s: float = CLAUDE_THINKING_MEMORY_TTL_S,
        max_entries: int = MAX_CLAUDE_THINKING_ENTRIES,
        max_entry_chars: int = MAX_CLAUDE_THINKING_ENTRY_CHARS,
        max_total_chars: int = MAX_CLAUDE_THINKING_TOTAL_CHARS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self.max_entry_chars = max_entry_chars
        self.max_total_chars = max_total_chars
        self.clock = clock
        # Insertion-ordered: the first key is the oldest (Map semantics in the TS).
        self._entries: dict[str, dict[str, Any]] = {}
        self._total_chars = 0
        self._lock = threading.RLock()

    # ── internals ─────────────────────────────────────────────────────────
    def _delete_key(self, key: str) -> None:
        entry = self._entries.pop(key, None)
        if entry is not None:
            self._total_chars -= entry["size"]

    def _prune(self, now: float) -> None:
        for key in [k for k, e in self._entries.items() if e["expires_at"] <= now]:
            self._delete_key(key)
        while len(self._entries) > self.max_entries or self._total_chars > self.max_total_chars:
            oldest = next(iter(self._entries), None)
            if oldest is None:
                break
            self._delete_key(oldest)

    def _collect_segments(self, content: list[Any]) -> Optional[tuple[list[dict[str, Any]], int]]:
        """One segment per tool_use, each holding the signed blocks that preceded it.

        None when any thinking-ish block is not replayable, when thinking trails the
        last tool_use, when nothing is stored, or when the turn exceeds the entry cap.
        """
        segments: list[dict[str, Any]] = []
        pending: list[dict[str, str]] = []
        size = 0
        for block in content:
            record = block if isinstance(block, dict) else {}
            btype = record.get("type")
            if btype in ("thinking", "redacted_thinking"):
                normalized = _normalize_block(block)
                if not normalized:
                    return None
                pending.append(normalized)
                size += _block_size(normalized)
            elif btype == "tool_use" and isinstance(record.get("id"), str) and record.get("id"):
                segments.append({"tool_use_id": record["id"], "blocks": pending})
                pending = []
        if size == 0 or size > self.max_entry_chars or pending:
            return None
        if not segments:
            return None
        return segments, size

    # ── public API ────────────────────────────────────────────────────────
    def store_blocks(
        self, content: Any, *, provider: Any, model: Any, connection_id: Any = None
    ) -> bool:
        """Remember the signed thinking blocks of one assistant turn under each tool_use id."""
        normalized_model = normalize_claude_thinking_model(model)
        if not normalized_model or not isinstance(content, list):
            return False
        collected = self._collect_segments(content)
        if not collected:
            return False
        segments, size = collected
        # Signatures are scoped to the producing account (connection): an entry
        # without connection info has unknown provenance, so it is refused.
        conn = connection_id if isinstance(connection_id, str) else ""
        if not conn:
            return False
        with self._lock:
            now = self.clock()
            for seg in segments:
                key = seg["tool_use_id"]
                self._delete_key(key)
                self._entries[key] = {
                    "provider": _normalize_provider(provider),
                    "model": normalized_model,
                    "connection_id": conn,
                    "segments": _clone_segments(segments),
                    "size": size,
                    "expires_at": now + self.ttl_s,
                }
                self._total_chars += size
            self._prune(now)
        return True

    def store_from_response(
        self, response_body: Any, *, provider: Any, model: Any, connection_id: Any = None
    ) -> bool:
        """Non-streaming counterpart: the response's own ``model`` wins over the request model."""
        if not isinstance(response_body, dict):
            return False
        root_model = response_body.get("model")
        return self.store_blocks(
            response_body.get("content"),
            provider=provider,
            model=root_model if isinstance(root_model, str) and root_model else model,
            connection_id=connection_id,
        )

    def restore_blocks(
        self, tool_use_ids: Any, *, provider: Any, model: Any, connection_id: Any = None
    ) -> Optional[list[dict[str, Any]]]:
        """Fresh copies of the layout stored for the first tool_use id that hits, or None.

        Each segment is ``{"tool_use_id": str, "blocks": [signed blocks]}``.
        """
        ids = tool_use_ids if isinstance(tool_use_ids, list) else []
        normalized_model = normalize_claude_thinking_model(model)
        if not ids or not normalized_model:
            return None
        conn = connection_id if isinstance(connection_id, str) else ""
        with self._lock:
            self._prune(self.clock())
            normalized_provider = _normalize_provider(provider)
            for tool_use_id in ids:
                entry = self._entries.get(tool_use_id) if isinstance(tool_use_id, str) else None
                if entry is None:
                    continue
                if entry["provider"] != normalized_provider or entry["model"] != normalized_model:
                    return None
                if entry["connection_id"] != conn:
                    return None
                return _clone_segments(entry["segments"])
        return None

    def downgrade_restored(self, content: Any) -> Optional[list[Any]]:
        """Signature-recovery fallback: drop (and forget) every stored block in ``content``.

        Returns the content without those blocks, or None when it holds none. No
        placeholder is injected in their place.
        """
        with self._lock:
            if not isinstance(content, list) or not self._entries:
                return None
            all_blocks = [b for e in self._entries.values() for s in e["segments"] for b in s["blocks"]]
            restored = [blk for blk in content if any(_same_block(s, blk) for s in all_blocks)]
            if not restored:
                return None
            for key in [
                k
                for k, e in self._entries.items()
                if any(_same_block(s, blk) for seg in e["segments"] for s in seg["blocks"] for blk in restored)
            ]:
                self._delete_key(key)
            restored_ids = {id(b) for b in restored}
            return [blk for blk in content if id(blk) not in restored_ids]

    def forget_for_client_response(self, response_body: Any) -> None:
        """Drop what was stored for the tool calls of a client response (Chat or Responses shape)."""
        if not isinstance(response_body, dict):
            return
        ids: list[str] = []
        for choice in response_body.get("choices") or []:
            message = choice.get("message") if isinstance(choice, dict) else None
            tool_calls = message.get("tool_calls") if isinstance(message, dict) else None
            for tc in tool_calls if isinstance(tool_calls, list) else []:
                if isinstance(tc, dict) and isinstance(tc.get("id"), str):
                    ids.append(tc["id"])
        output = response_body.get("output")
        if not isinstance(output, list):
            inner = response_body.get("response")
            output = inner.get("output") if isinstance(inner, dict) else None
        for item in output if isinstance(output, list) else []:
            if isinstance(item, dict) and isinstance(item.get("call_id"), str):
                ids.append(item["call_id"])
        with self._lock:
            for key in ids:
                self._delete_key(key)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._total_chars = 0

    def size(self) -> int:
        with self._lock:
            self._prune(self.clock())
            return len(self._entries)


#: Process-wide store shared by the request and response translators.
default_store = ClaudeThinkingStore()


def store_claude_thinking_blocks(
    content: Any, *, provider: Any, model: Any, connection_id: Any = None
) -> bool:
    return default_store.store_blocks(content, provider=provider, model=model, connection_id=connection_id)


def store_claude_thinking_from_response(
    response_body: Any, *, provider: Any, model: Any, connection_id: Any = None
) -> bool:
    return default_store.store_from_response(
        response_body, provider=provider, model=model, connection_id=connection_id
    )


def restore_claude_thinking_blocks(
    tool_use_ids: Any, *, provider: Any, model: Any, connection_id: Any = None
) -> Optional[list[dict[str, Any]]]:
    return default_store.restore_blocks(tool_use_ids, provider=provider, model=model, connection_id=connection_id)


def downgrade_restored_claude_thinking(content: Any) -> Optional[list[Any]]:
    return default_store.downgrade_restored(content)


def forget_claude_thinking_for_client_response(response_body: Any) -> None:
    default_store.forget_for_client_response(response_body)


def clear_claude_thinking_store() -> None:
    default_store.clear()
