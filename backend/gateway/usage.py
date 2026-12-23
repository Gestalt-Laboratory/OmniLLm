"""Usage ledger of the model router: who used which model, for which project, how many tokens and at what cost.

Every request the router answers leaves one row in ``<data_dir>/gateway_usage.db`` (SQLite): the client (its key),
the person that key belongs to, the project, model, backend, privacy, status, duration and the tokens the backend
reported — or, when it reported none, an estimate, marked as such. Prompts and answers are never stored.

Costs are computed when the request ends, with the backend's tariff at that moment (``Tariff``): per million input,
cached and output tokens, plus an hourly rate for the time the backend spent on it. An external API gets its list
price; a local engine an internal rate (its GPU's hour, or a per-token figure), so local and paid use can be
compared. Changing a tariff never rewrites past rows.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import re
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Literal, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
LEDGER_FILE = "gateway_usage.db"

#: Header a client may send to say which project a request is for (when its key has no ``ck_project``).
PROJECT_HEADER = "x-omnillm-project"
_PROJECT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,79}$")

GroupBy = Literal["person", "project", "client", "model", "backend", "day", "month"]
GROUP_COLUMNS: dict[str, str] = {
    "person": "person",
    "project": "project",
    "client": "client_id",
    "model": "model",
    "backend": "backend",
    "day": "strftime('%Y-%m-%d', ts, 'unixepoch', 'localtime')",
    "month": "strftime('%Y-%m', ts, 'unixepoch', 'localtime')",
}
CSV_COLUMNS = (
    "ts", "client_id", "client_name", "person", "project", "model", "backend", "privacy", "confidential", "status",
    "ms", "api", "prompt_tokens", "output_tokens", "cache_read_tokens", "estimated", "cost", "currency",
)


class Tariff(BaseModel):
    """Price of a backend, in the router's currency. All zero = free (no cost recorded)."""

    #: Per million input (prompt) tokens not read from the cache.
    input_mtok: float = Field(default=0.0, ge=0)
    #: Per million input tokens read from the cache; None = same as ``input_mtok``.
    cached_mtok: Optional[float] = Field(default=None, ge=0)
    #: Per million output tokens.
    output_mtok: float = Field(default=0.0, ge=0)
    #: Per hour the backend spends answering (a local GPU's hourly cost, for instance).
    hour: float = Field(default=0.0, ge=0)

    def cost(self, prompt: int, cached: int, output: int, ms: float) -> float:
        cached = max(0, min(cached, prompt))
        cached_price = self.input_mtok if self.cached_mtok is None else self.cached_mtok
        total = (
            (prompt - cached) * self.input_mtok + cached * cached_price + output * self.output_mtok
        ) / 1_000_000 + max(0.0, ms) / 3_600_000 * self.hour
        return round(total, 8)


class UsageSettings(BaseModel):
    """Currency of every tariff and the local engine's tariff (external backends carry their own)."""

    currency: str = Field(default="EUR", min_length=1, max_length=8)
    local: Tariff = Field(default_factory=Tariff)
    #: Most that one account, and the whole router, may spend in a day, in that currency (0 = no limit).
    daily_cost_per_account: float = Field(default=0.0, ge=0)
    daily_cost_total: float = Field(default=0.0, ge=0)


def clean_project(value: str) -> str:
    """A project label from a header: a plain id (``vc-platform``, ``ck/opencode``), else ""."""
    clean = (value or "").strip()
    return clean if _PROJECT_RE.match(clean) else ""


class TokenCounter:
    """Reads the token usage a backend reports, in its own wire format, from a stream or a JSON answer.

    OpenAI-compatible: ``usage.prompt_tokens``/``completion_tokens`` (+ ``prompt_tokens_details.cached_tokens`` or
    ``prompt_cache_hit_tokens``) on the answer or the last stream chunk. Anthropic: ``message_start`` carries the input
    (``input_tokens`` + ``cache_read_input_tokens`` + ``cache_creation_input_tokens``) and ``message_delta`` the
    output. A stream without usage counts its content chunks as output tokens, flagged ``estimated``.
    """

    def __init__(self, api_format: str) -> None:
        self.api_format = api_format
        self.prompt = 0
        self.output = 0
        self.cached = 0
        self.reported = False
        self._chunks = 0
        self._buf = b""

    def _openai(self, data: dict[str, Any]) -> None:
        usage = data.get("usage")
        if isinstance(usage, dict):
            self.reported = True
            self.prompt = int(usage.get("prompt_tokens") or self.prompt or 0)
            self.output = int(usage.get("completion_tokens") or self.output or 0)
            details = usage.get("prompt_tokens_details")
            cached = details.get("cached_tokens") if isinstance(details, dict) else None
            self.cached = int(cached or usage.get("prompt_cache_hit_tokens") or self.cached or 0)
        for choice in data.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") or {}
            if isinstance(delta, dict) and (delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls")):
                self._chunks += 1

    def _anthropic_usage(self, usage: dict[str, Any]) -> None:
        self.reported = True
        if "input_tokens" in usage or "cache_read_input_tokens" in usage:
            read = int(usage.get("cache_read_input_tokens") or 0)
            created = int(usage.get("cache_creation_input_tokens") or 0)
            fresh = int(usage.get("input_tokens") or 0)
            if fresh or read or created:
                self.prompt = fresh + read + created
                self.cached = read
        if usage.get("output_tokens"):
            self.output = int(usage["output_tokens"])

    def _anthropic(self, data: dict[str, Any]) -> None:
        kind = data.get("type")
        if kind == "message_start" and isinstance(data.get("message"), dict):
            usage = data["message"].get("usage")
            if isinstance(usage, dict):
                self._anthropic_usage(usage)
        elif kind == "message_delta" and isinstance(data.get("usage"), dict):
            self._anthropic_usage(data["usage"])
        elif kind == "content_block_delta":
            self._chunks += 1
        elif kind == "message" and isinstance(data.get("usage"), dict):
            self._anthropic_usage(data["usage"])

    def _event(self, data: dict[str, Any]) -> None:
        if self.api_format == "anthropic":
            self._anthropic(data)
        else:
            self._openai(data)

    def feed(self, chunk: bytes) -> None:
        self._buf += chunk
        while b"\n" in self._buf:
            line, self._buf = self._buf.split(b"\n", 1)
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == b"[DONE]":
                continue
            try:
                data = json.loads(payload)
            except ValueError:
                continue
            if isinstance(data, dict):
                self._event(data)

    def json_answer(self, content: bytes) -> None:
        try:
            data = json.loads(content or b"{}")
        except ValueError:
            return
        if not isinstance(data, dict):
            return
        if self.api_format == "anthropic":
            if isinstance(data.get("usage"), dict):
                self._anthropic_usage(data["usage"])
        else:
            self._openai(data)

    @property
    def estimated(self) -> bool:
        return not self.reported and self._chunks > 0

    def totals(self, complete: bool = True) -> tuple[int, int, int, bool]:
        """(prompt, cached, output, estimated).

        ``complete=False``: the stream was cut before its end, so the final usage may be missing. Anthropic reports
        the input and a token or two of output at the start, OpenAI nothing until the last chunk: the output is then
        at least the chunks relayed, flagged ``estimated`` unless the backend had already reported that much.
        """
        if complete:
            output = self.output or (self._chunks if not self.reported else 0)
            return self.prompt, self.cached, output, self.estimated
        return self.prompt, self.cached, max(self.output, self._chunks), self._chunks > self.output or not self.prompt


_SCHEMA = """
CREATE TABLE IF NOT EXISTS usage (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    client_id TEXT NOT NULL,
    client_name TEXT NOT NULL DEFAULT '',
    person TEXT NOT NULL DEFAULT '',
    project TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    backend TEXT NOT NULL DEFAULT '',
    privacy TEXT NOT NULL DEFAULT '',
    confidential INTEGER NOT NULL DEFAULT 0,
    status INTEGER NOT NULL DEFAULT 0,
    ms REAL NOT NULL DEFAULT 0,
    api TEXT NOT NULL DEFAULT '',
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    estimated INTEGER NOT NULL DEFAULT 0,
    cost REAL NOT NULL DEFAULT 0,
    currency TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS usage_ts ON usage (ts);
"""


class UsageLedger:
    """Append-only usage rows in SQLite, safe to use from the router's threads."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._con = sqlite3.connect(str(self.path), check_same_thread=False, timeout=10)
        self._con.row_factory = sqlite3.Row
        try:
            with self._lock:
                try:
                    self._con.execute("PRAGMA journal_mode=WAL")
                except sqlite3.OperationalError:
                    pass  # some filesystems have no shared memory for WAL: SQLite's default journal then
                self._con.executescript(_SCHEMA)
                self._con.commit()
        except BaseException:
            self._con.close()
            raise

    def close(self) -> None:
        with self._lock:
            self._con.close()

    def add(self, row: dict[str, Any]) -> None:
        values = {col: row.get(col) for col in CSV_COLUMNS}
        values["ts"] = float(values["ts"] or time.time())
        for col in ("confidential", "estimated"):
            values[col] = 1 if values[col] else 0
        for col in ("client_id", "client_name", "person", "project", "model", "backend", "privacy", "api", "currency"):
            values[col] = str(values[col] or "")
        for col in ("status", "prompt_tokens", "output_tokens", "cache_read_tokens"):
            values[col] = int(values[col] or 0)
        for col in ("ms", "cost"):
            values[col] = float(values[col] or 0.0)
        cols = ", ".join(CSV_COLUMNS)
        marks = ", ".join(f":{c}" for c in CSV_COLUMNS)
        with self._lock:
            self._con.execute(f"INSERT INTO usage ({cols}) VALUES ({marks})", values)
            self._con.commit()

    def cost_since(self, since: float, client_id: str = "") -> float:
        sql, params = "SELECT COALESCE(SUM(cost), 0) FROM usage WHERE ts >= ?", [since]
        if client_id:
            sql, params = sql + " AND client_id = ?", [*params, client_id]
        with self._lock:
            return float(self._con.execute(sql, params).fetchone()[0])

    @staticmethod
    def _where(since: Optional[float], until: Optional[float], filters: dict[str, str]) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if since is not None:
            clauses.append("ts >= ?")
            params.append(since)
        if until is not None:
            clauses.append("ts < ?")
            params.append(until)
        for key, value in filters.items():
            column = GROUP_COLUMNS.get(key)
            if column and key not in ("day", "month") and value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", params

    def summary(
        self,
        group_by: Iterable[str] = ("person",),
        since: Optional[float] = None,
        until: Optional[float] = None,
        filters: Optional[dict[str, str]] = None,
    ) -> list[dict[str, Any]]:
        """Totals per group (requests, errors, tokens, cost, time), most expensive first, then most tokens."""
        keys = [g for g in group_by if g in GROUP_COLUMNS] or ["person"]
        select = ", ".join(f"{GROUP_COLUMNS[k]} AS {k}" for k in keys)
        where, params = self._where(since, until, filters or {})
        sql = (
            f"SELECT {select}, COUNT(*) AS requests, SUM(status >= 400) AS errors, "
            "SUM(prompt_tokens) AS prompt_tokens, SUM(output_tokens) AS output_tokens, "
            "SUM(cache_read_tokens) AS cache_read_tokens, SUM(estimated) AS estimated, "
            "ROUND(SUM(cost), 6) AS cost, ROUND(SUM(ms) / 1000.0, 1) AS seconds, "
            "GROUP_CONCAT(DISTINCT currency) AS currencies "
            f"FROM usage{where} GROUP BY {', '.join(GROUP_COLUMNS[k] for k in keys)} "
            "ORDER BY cost DESC, prompt_tokens + output_tokens DESC"
        )
        with self._lock:
            rows = self._con.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["currencies"] = [c for c in (item.get("currencies") or "").split(",") if c]
            out.append(item)
        return out

    def rows(self, since: Optional[float] = None, until: Optional[float] = None,
             filters: Optional[dict[str, str]] = None) -> list[dict[str, Any]]:
        where, params = self._where(since, until, filters or {})
        with self._lock:
            rows = self._con.execute(f"SELECT {', '.join(CSV_COLUMNS)} FROM usage{where} ORDER BY ts", params).fetchall()
        return [dict(r) for r in rows]

    def csv(self, since: Optional[float] = None, until: Optional[float] = None,
            filters: Optional[dict[str, str]] = None) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(CSV_COLUMNS)
        for row in self.rows(since, until, filters):
            out = dict(row)
            out["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(out["ts"]))
            writer.writerow(
                [_csv_safe(out[c]) for c in CSV_COLUMNS]
            )
        return buf.getvalue()


def _csv_safe(value: Any) -> Any:
    """Defuse spreadsheet formulas in text cells (a model or project name starting with `=`, `+`, `-`, `@`)."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def local_data_dir() -> Path:
    """OmniLLm's folder on this machine's own disk (for what SQLite can't keep on a network share)."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "omnillm"


def open_ledger(data_dir: Path, fallback_dir: Optional[Path] = None) -> Optional[UsageLedger]:
    """The ledger in ``data_dir``; if SQLite can't lock files there (a network share: SMB/CIFS, NFS…), in this
    machine's own data folder, one file per data folder; if neither works, None — the router keeps working, without
    a ledger, and says so in the log."""
    data_dir = Path(data_dir)
    try:
        return UsageLedger(data_dir / LEDGER_FILE)
    except (sqlite3.Error, OSError) as exc:
        first = exc
        try:  # connecting created an empty file it couldn't use
            if (data_dir / LEDGER_FILE).stat().st_size == 0:
                (data_dir / LEDGER_FILE).unlink()
        except OSError:
            pass
    tag = hashlib.sha256(str(data_dir.resolve()).encode("utf-8")).hexdigest()[:12]
    local = Path(fallback_dir) if fallback_dir is not None else local_data_dir()
    path = local / f"gateway_usage-{tag}.db"
    try:
        ledger = UsageLedger(path)
    except (sqlite3.Error, OSError) as exc:
        logger.warning("gateway: sin registro de consumo (%s en %s; %s en %s)", first, data_dir, exc, path)
        return None
    logger.warning("gateway: el registro de consumo va a %s: SQLite no puede usar %s (%s)", path, data_dir, first)
    return ledger
