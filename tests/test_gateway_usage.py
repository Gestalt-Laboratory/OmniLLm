"""Usage ledger of the router: tokens and cost per person, project, model and backend — never the text."""
from __future__ import annotations

import csv
import io
import json
import sqlite3
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.gateway import ActiveEngine, GatewayBackend, GatewayStore, create_gateway_app
from backend.gateway.management import create_gateway_router
from backend.gateway import usage as usage_mod
from backend.gateway.usage import Tariff, TokenCounter, UsageLedger, UsageSettings, clean_project, open_ledger
from micro_harness.secrets import SecretStore

ENGINE = ActiveEngine(base_url="http://127.0.0.1:8080", model="qwen4", api_key="", engine="strata")


# ── tariff and counter ───────────────────────────────────────────────────
def test_tariff_charges_input_cache_output_and_time() -> None:
    t = Tariff(input_mtok=2.0, cached_mtok=0.5, output_mtok=8.0, hour=3.6)
    # 1M prompt of which 400k cached, 100k output, 10 s.
    assert t.cost(1_000_000, 400_000, 100_000, 10_000) == pytest.approx(1.2 + 0.2 + 0.8 + 0.01)
    assert Tariff(input_mtok=1.0).cost(1000, 1000, 0, 0) == pytest.approx(0.001)  # cache at the input price
    assert Tariff().cost(10**9, 0, 10**9, 10**9) == 0.0


def test_counter_reads_openai_stream_usage_and_cache() -> None:
    c = TokenCounter("openai")
    c.feed(b'data: {"choices":[{"delta":{"content":"ho"}}]}\n\n')
    c.feed(b'data: {"choices":[],"usage":{"prompt_tokens":120,"completion_tokens":7,'
           b'"prompt_tokens_details":{"cached_tokens":100}}}\n\ndata: [DONE]\n\n')
    assert c.totals() == (120, 100, 7, False)


def test_counter_reads_anthropic_stream_split_across_chunks() -> None:
    c = TokenCounter("anthropic")
    start = json.dumps({"type": "message_start", "message": {"usage": {
        "input_tokens": 10, "cache_read_input_tokens": 90, "cache_creation_input_tokens": 5, "output_tokens": 1}}})
    payload = f"event: message_start\ndata: {start}\n\n".encode()
    c.feed(payload[:17])
    c.feed(payload[17:])
    c.feed(b'data: {"type":"content_block_delta","delta":{"text":"x"}}\n\n')
    c.feed(b'data: {"type":"message_delta","usage":{"output_tokens":42}}\n\n')
    assert c.totals() == (105, 90, 42, False)


def test_counter_reads_json_answers() -> None:
    o = TokenCounter("openai")
    o.json_answer(b'{"usage":{"prompt_tokens":5,"completion_tokens":3,"prompt_cache_hit_tokens":2}}')
    assert o.totals() == (5, 2, 3, False)
    a = TokenCounter("anthropic")
    a.json_answer(b'{"type":"message","usage":{"input_tokens":4,"output_tokens":9}}')
    assert a.totals() == (4, 0, 9, False)
    e = TokenCounter("openai")
    e.json_answer(b'{"data":[{"embedding":[0.1]}],"usage":{"prompt_tokens":11,"total_tokens":11}}')
    assert e.totals() == (11, 0, 0, False)


def test_a_stream_without_usage_is_estimated() -> None:
    c = TokenCounter("openai")
    c.feed(b'data: {"choices":[{"delta":{"content":"a"}}]}\n\ndata: {"choices":[{"delta":{"content":"b"}}]}\n\n')
    assert c.totals() == (0, 0, 2, True)


@pytest.mark.parametrize("raw,expected", [
    ("vc-platform", "vc-platform"), (" ck/opencode ", "ck/opencode"), ("", ""), ("a b", ""), ("=HYPERLINK(1)", ""),
    ("x" * 81, ""),
])
def test_project_header_is_a_plain_id(raw: str, expected: str) -> None:
    assert clean_project(raw) == expected


# ── ledger ───────────────────────────────────────────────────────────────
def _row(**kw):
    base = {"ts": 1_750_000_000.0, "client_id": "c", "person": "ana", "project": "p1", "model": "m", "backend": "local",
            "status": 200, "ms": 1000, "prompt_tokens": 100, "output_tokens": 10, "cost": 0.5, "currency": "EUR"}
    return base | kw


def test_ledger_groups_filters_and_exports(tmp_path: Path) -> None:
    led = UsageLedger(tmp_path / "u.db")
    led.add(_row())
    led.add(_row(person="ana", project="p2", cost=1.0))
    led.add(_row(person="luis", status=500, cost=0, prompt_tokens=0, output_tokens=0))
    led.add(_row(person="luis", model="=cmd|' /C calc'!A0", estimated=True, ts=1_760_000_000.0))
    by_person = {r["person"]: r for r in led.summary(["person"])}
    assert by_person["ana"]["requests"] == 2 and by_person["ana"]["cost"] == pytest.approx(1.5)
    assert by_person["luis"]["errors"] == 1 and by_person["luis"]["estimated"] == 1
    rows = led.summary(["person", "project"], filters={"person": "ana"})
    assert {(r["person"], r["project"]) for r in rows} == {("ana", "p1"), ("ana", "p2")}
    assert [r["requests"] for r in led.summary(["month"], since=1_755_000_000.0)] == [1]
    text = led.csv()
    parsed = list(csv.DictReader(io.StringIO(text)))
    assert len(parsed) == 4 and parsed[-1]["model"].startswith("'=")  # no formula in a spreadsheet
    assert "prompt" not in {k for k in parsed[0] if k not in ("prompt_tokens",)}


def test_ledger_never_has_a_text_column(tmp_path: Path) -> None:
    UsageLedger(tmp_path / "u.db")
    cols = {r[1] for r in sqlite3.connect(tmp_path / "u.db").execute("PRAGMA table_info(usage)")}
    assert not cols & {"messages", "prompt", "content", "answer", "body"}


# ── through the router ───────────────────────────────────────────────────
class Upstream:
    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "anthropic" in request.url.host:
            if body.get("stream"):
                sse = (
                    'event: message_start\ndata: {"type":"message_start","message":{"id":"m","role":"assistant",'
                    '"content":[],"model":"claude-x","usage":{"input_tokens":30,"output_tokens":1}}}\n\n'
                    'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
                    '"content_block":{"type":"text","text":""}}\n\n'
                    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
                    '"delta":{"type":"text_delta","text":"hola"}}\n\n'
                    'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
                    'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
                    '"usage":{"output_tokens":12}}\n\n'
                    'event: message_stop\ndata: {"type":"message_stop"}\n\n'
                ).encode()
                return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})
        if body.get("stream"):
            sse = b'data: {"choices":[{"delta":{"content":"ho"}}]}\n\ndata: {"choices":[{"delta":{"content":"la"}}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"object": "chat.completion", "choices": [{"message": {"content": "x"}}],
                                         "usage": {"prompt_tokens": 1000, "completion_tokens": 500}})


@pytest.fixture()
def gw(tmp_path: Path):
    store = GatewayStore(tmp_path, SecretStore("omnillm-test", tmp_path / ".secrets.json", use_os_keyring=False),
                         external_context=None)
    store.upsert_backend(GatewayBackend(id="pago", base_url="https://api.pago.example/v1", privacy="publico",
                                        models=["gpt-x"], tariff=Tariff(input_mtok=1.0, output_mtok=4.0)))
    store.upsert_backend(GatewayBackend(id="claude", base_url="https://api.anthropic.example", api_format="anthropic",
                                        privacy="publico", models=["claude-x"],
                                        tariff=Tariff(input_mtok=3.0, output_mtok=15.0)))
    store.set_usage_settings(UsageSettings(currency="EUR", local=Tariff(output_mtok=0.2)))
    _, ana = store.create_client("cli-ana", person="Ana")
    _, luis = store.create_client("cli-luis", person="Luis")
    store.update_client("cli-luis", ck_project="")
    ledger = UsageLedger(tmp_path / "gateway_usage.db")
    app = create_gateway_app(store, lambda: ENGINE, transport=httpx.MockTransport(Upstream()), usage=ledger)
    client = TestClient(app, base_url="http://127.0.0.1:7870")
    return client, store, ledger, app, {"ana": ana, "luis": luis}


def _auth(key: str, **extra: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}", **extra}


def test_each_request_leaves_tokens_cost_person_and_project(gw) -> None:
    client, store, ledger, _, keys = gw
    r = client.post("/v1/chat/completions", json={"model": "pago/gpt-x", "messages": [{"role": "user", "content": "x"}]},
                    headers=_auth(keys["ana"], **{"X-OmniLLm-Project": "vc-platform"}))
    assert r.status_code == 200
    r = client.post("/v1/chat/completions", json={"model": "omnillm", "stream": True, "messages": []},
                    headers=_auth(keys["luis"]))
    assert r.status_code == 200 and r.text
    r = client.post("/v1/messages", json={"model": "claude/claude-x", "max_tokens": 50, "stream": True,
                                          "messages": [{"role": "user", "content": "hola"}]},
                    headers=_auth(keys["ana"], **{"X-OmniLLm-Project": "proyecto-b"}))
    assert r.status_code == 200
    rows = ledger.rows()
    assert [(x["person"], x["project"], x["backend"]) for x in rows] == [
        ("Ana", "vc-platform", "pago"), ("Luis", "", "local"), ("Ana", "proyecto-b", "claude")]
    pago, local, claude = rows
    assert (pago["prompt_tokens"], pago["output_tokens"], pago["estimated"]) == (1000, 500, 0)
    assert pago["cost"] == pytest.approx(1000 * 1.0 / 1e6 + 500 * 4.0 / 1e6)
    assert local["estimated"] == 1 and local["output_tokens"] == 2 and local["prompt_tokens"] > 0
    assert local["cost"] == pytest.approx(2 * 0.2 / 1e6)
    assert (claude["prompt_tokens"], claude["output_tokens"]) == (30, 12)
    assert claude["cost"] == pytest.approx(30 * 3.0 / 1e6 + 12 * 15.0 / 1e6)
    assert all(x["currency"] == "EUR" for x in rows)
    # The prompts never reach the ledger.
    dump = json.dumps(rows)
    assert "hola" not in dump


def test_the_keys_project_wins_over_the_header(gw) -> None:
    client, store, ledger, _, keys = gw
    store.update_client("cli-ana", ck_project="proyecto-de-la-clave")
    client.post("/v1/chat/completions", json={"model": "pago/gpt-x", "messages": []},
                headers=_auth(keys["ana"], **{"X-OmniLLm-Project": "otro"}))
    assert ledger.rows()[-1]["project"] == "proyecto-de-la-clave"


def test_refused_requests_are_recorded_without_cost(gw) -> None:
    client, _, ledger, _, keys = gw
    r = client.post("/v1/chat/completions", json={"model": "nadie/sirve-esto"}, headers=_auth(keys["ana"]))
    assert r.status_code == 404
    row = ledger.rows()[-1]
    assert row["status"] == 404 and row["cost"] == 0 and row["prompt_tokens"] == 0


def test_a_ledger_failure_never_fails_the_request(gw, monkeypatch) -> None:
    client, _, ledger, _, keys = gw
    monkeypatch.setattr(ledger, "add", lambda row: (_ for _ in ()).throw(sqlite3.OperationalError("disk full")))
    r = client.post("/v1/chat/completions", json={"model": "pago/gpt-x", "messages": []}, headers=_auth(keys["ana"]))
    assert r.status_code == 200


def test_management_api_summarises_and_exports(gw) -> None:
    client, store, ledger, gw_app, keys = gw
    for _ in range(2):
        client.post("/v1/chat/completions", json={"model": "pago/gpt-x", "messages": []},
                    headers=_auth(keys["ana"], **{"X-OmniLLm-Project": "p1"}))
    client.post("/v1/chat/completions", json={"model": "pago/gpt-x", "messages": []}, headers=_auth(keys["luis"]))

    class Server:
        app = gw_app

    mgmt = FastAPI()
    mgmt.include_router(create_gateway_router(store, Server(), lambda: ENGINE), prefix="/api/gateway")
    api = TestClient(mgmt)
    body = api.get("/api/gateway/usage", params={"group_by": "person,project"}).json()
    assert body["currency"] == "EUR"
    assert {(r["person"], r["project"], r["requests"]) for r in body["rows"]} == {("Ana", "p1", 2), ("Luis", "", 1)}
    assert body["totals"]["requests"] == 3 and body["totals"]["cost"] == pytest.approx(3 * 0.003)
    assert api.get("/api/gateway/usage", params={"group_by": "persona"}).status_code == 400
    assert api.get("/api/gateway/usage", params={"since": "ayer"}).status_code == 400
    only = api.get("/api/gateway/usage", params={"group_by": "model", "person": "Luis"}).json()
    assert only["totals"]["requests"] == 1
    r = api.get("/api/gateway/usage.csv")
    assert r.headers["content-type"].startswith("text/csv") and r.text.count("\n") == 4
    settings = api.put("/api/gateway/usage/settings", json={"currency": "USD", "local": {"hour": 0.5}}).json()
    assert settings["currency"] == "USD" and store.get_usage_settings().local.hour == 0.5
    # Persons are set on the key.
    assert api.patch("/api/gateway/clients/cli-luis", json={"person": "Luis M."}).json()["person"] == "Luis M."


def test_a_backend_saved_without_tariff_keeps_its_price(gw) -> None:
    _, store, *_ = gw
    store.upsert_backend(GatewayBackend(id="pago", base_url="https://api.pago.example/v1", models=["gpt-x"]))
    assert store.get_backend("pago").tariff.output_mtok == 4.0
    assert store.tariff_for("local").output_mtok == 0.2


def test_rotating_a_key_keeps_its_person(gw) -> None:
    _, store, *_ = gw
    client, _ = store.rotate_client("cli-ana")
    assert client.person == "Ana"


def test_a_data_folder_sqlite_cant_lock_falls_back_to_local_disk(tmp_path: Path, monkeypatch) -> None:
    share, local = tmp_path / "red", tmp_path / "local"
    share.mkdir()
    real = usage_mod.UsageLedger

    def picky(path: Path) -> UsageLedger:
        if Path(path).parent == share:
            Path(path).touch()  # what sqlite3.connect leaves behind on a share without locks
            raise sqlite3.OperationalError("database is locked")
        return real(path)

    monkeypatch.setattr(usage_mod, "UsageLedger", picky)
    led = open_ledger(share, fallback_dir=local)
    assert led is not None and led.path.parent == local and led.path.name.startswith("gateway_usage-")
    assert not (share / "gateway_usage.db").exists()  # the empty file it couldn't use is gone
    led.add({"client_id": "c", "status": 200})
    assert len(led.rows()) == 1
    # Neither works: no ledger, and the router still starts.
    monkeypatch.setattr(usage_mod, "UsageLedger", lambda path: (_ for _ in ()).throw(sqlite3.OperationalError("no")))
    assert open_ledger(share, fallback_dir=local) is None


def test_the_same_data_folder_gets_the_same_local_ledger(tmp_path: Path, monkeypatch) -> None:
    share = tmp_path / "red"
    share.mkdir()
    real = usage_mod.UsageLedger
    monkeypatch.setattr(usage_mod, "UsageLedger",
                        lambda path: (_ for _ in ()).throw(sqlite3.OperationalError("locked"))
                        if Path(path).parent == share else real(path))
    a = open_ledger(share, fallback_dir=tmp_path / "local")
    b = open_ledger(share, fallback_dir=tmp_path / "local")
    assert a is not None and b is not None and a.path == b.path
