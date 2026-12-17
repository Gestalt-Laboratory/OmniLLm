"""Wire plumbing around the translators ported from OmniRoute (``backend/gateway/omniroute``).

The ported translators work on parsed JSON (one Anthropic event or one OpenAI
chunk at a time). This module turns upstream bytes into those objects, and their
output back into the SSE framing the client's API expects.
"""
from __future__ import annotations

import json
from typing import Any, Literal, Optional, Protocol

ANTHROPIC_VERSION = "2023-06-01"


def anthropic_messages_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    return f"{base}/messages" if base.endswith("/v1") else f"{base}/v1/messages"


def estimate_input_tokens(body: dict[str, Any]) -> int:
    """Rough count for ``/v1/messages/count_tokens``: ~4 characters per token."""
    return max(1, len(json.dumps(body, ensure_ascii=False)) // 4)


class SSEReader:
    """Splits a byte stream into the ``data:`` payloads of its SSE events (JSON or ``[DONE]``)."""

    def __init__(self) -> None:
        self._buf = b""

    def feed(self, chunk: bytes) -> list[Any]:
        self._buf += chunk.replace(b"\r\n", b"\n")
        out: list[Any] = []
        while b"\n" in self._buf:
            line, self._buf = self._buf.split(b"\n", 1)
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if not payload:
                continue
            if payload == b"[DONE]":
                out.append("[DONE]")
                continue
            try:
                out.append(json.loads(payload))
            except ValueError:
                continue
        return out


class _Translator(Protocol):
    def feed(self, item: dict[str, Any]) -> list[dict[str, Any]]: ...

    def finish(self) -> list[dict[str, Any]]: ...


def _sse(data: dict[str, Any], event: Optional[str] = None) -> bytes:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return (f"event: {event}\n" if event else "").encode("utf-8") + f"data: {payload}\n\n".encode("utf-8")


class StreamTranslator:
    """Upstream SSE bytes in, the client's SSE bytes out, through a ported translator.

    ``client="openai"``: ``inner`` is a ``ClaudeToOpenAIStream`` (Anthropic events in).
    ``client="anthropic"``: ``inner`` is an ``OpenAIToClaudeStream`` (OpenAI chunks in).
    Upstream errors inside the stream are relayed in the client's format, and the
    client always sees the model name it asked for.
    """

    def __init__(self, client: Literal["openai", "anthropic"], inner: _Translator, *, public_model: str) -> None:
        self.client = client
        self.inner = inner
        self.public_model = public_model
        self._reader = SSEReader()
        self._finished = False

    def _emit(self, items: list[dict[str, Any]]) -> bytes:
        out = b""
        for item in items:
            if self.client == "openai":
                if "model" in item:
                    item["model"] = self.public_model
                out += _sse(item)
            else:
                if item.get("type") == "message_start" and isinstance(item.get("message"), dict):
                    item["message"]["model"] = self.public_model
                out += _sse(item, event=str(item.get("type") or "message"))
        return out

    def feed(self, chunk: bytes) -> bytes:
        out = b""
        for item in self._reader.feed(chunk):
            if self._finished:
                break
            if item == "[DONE]":
                out += self._close()
                continue
            if not isinstance(item, dict):
                continue
            if self.client == "openai" and item.get("type") == "error":
                err = item.get("error") or {}
                out += _sse({"error": {"message": err.get("message", "Error del backend"), "type": err.get("type", "api_error")}})
                continue
            if self.client == "anthropic" and item.get("error") and not item.get("choices"):
                err = item["error"] if isinstance(item["error"], dict) else {"message": str(item["error"])}
                out += _sse({"type": "error", "error": {"type": "api_error", "message": err.get("message", "Error del backend")}}, event="error")
                continue
            out += self._emit(self.inner.feed(item))
        return out

    def _close(self) -> bytes:
        if self._finished:
            return b""
        self._finished = True
        out = self._emit(self.inner.finish())
        if self.client == "openai":
            out += b"data: [DONE]\n\n"
        return out

    def finish(self) -> bytes:
        return self._close()
