"""Fusion routing: a panel of models answers, a synthesizer writes the final answer. Fake backends only."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.gateway import ActiveEngine, GatewayBackend, GatewayStore, create_gateway_app
from backend.gateway import composite, fusion
from backend.gateway.models import GatewayRoute, RouteError
from micro_harness.secrets import SecretStore

ENGINE = ActiveEngine(base_url="http://127.0.0.1:8080", model="qwen4", api_key="engine-key", engine="strata")
PRIVATE = GatewayBackend(id="empresa", base_url="http://10.0.0.5:8000", privacy="privado", api_key="priv-key", models=["llama-70b", "mistral"])
PUBLIC = GatewayBackend(id="openrouter", base_url="https://openrouter.ai/api/v1", privacy="publico", api_key="pub-key", models=["gpt-x"])
CLAUDE = GatewayBackend(id="claude", base_url="https://api.anthropic.com", api_format="anthropic", privacy="publico", api_key="ant-key", models=["claude-x"])
DOWN = GatewayBackend(id="caido", base_url="http://down.invalid", privacy="privado", models=["m"])

TOOLS = [{"type": "function", "function": {"name": "leer", "parameters": {"type": "object", "properties": {}}}}]


# ── pure rules ───────────────────────────────────────────────────────────
def test_ad_hoc_spec_defaults() -> None:
    spec = composite.parse("fusion", {"fusion": {"models": ["a", "b", "a"]}}, [])
    assert spec.kind == "fusion" and spec.models == ["a", "b", "a"] and spec.synthesizer == "a" and spec.name == "fusion"
    assert composite.parse("empresa/llama-70b", {}, []) is None


@pytest.mark.parametrize("raw", [
    None,
    {"models": ["solo"]},
    {"models": [f"m{i}" for i in range(9)]},
    {"models": "a,b"},
    {"models": ["a", "fusion"]},
    {"models": ["a", "fallback/x"]},
    {"models": ["a", "b"], "synthesizer": "fusion/x"},
    {"models": ["a", "b"], "panel_max_tokens": 0},
    {"models": ["a", "b"], "panel_max_tokens": True},
    {"models": ["a", "b"], "otra": 1},
])
def test_bad_specs_are_400(raw: Any) -> None:
    with pytest.raises(RouteError) as e:
        composite.parse("fusion", {"fusion": raw}, [])
    assert e.value.status == 400 and e.value.code == "invalid_fusion"


def test_saved_routes_are_looked_up_by_kind_and_id() -> None:
    routes = [GatewayRoute(id="consejo", kind="fusion", models=["a", "b"], synthesizer="c"),
              GatewayRoute(id="apagada", kind="fusion", models=["a", "b"], enabled=False)]
    spec = composite.parse("fusion/Consejo", {}, routes)
    assert (spec.models, spec.synthesizer, spec.name) == (["a", "b"], "c", "fusion/consejo")
    for name in ("fusion/apagada", "fusion/nada", "fallback/consejo"):
        with pytest.raises(RouteError) as e:
            composite.parse(name, {}, routes)
        assert e.value.status == 404


def test_panel_body_never_streams_nor_calls_tools() -> None:
    body = {"model": "fusion", "fusion": {}, "stream": True, "stream_options": {"include_usage": True}, "n": 3,
            "tools": TOOLS, "tool_choice": "required", "parallel_tool_calls": True, "max_tokens": 500, "messages": []}
    out = fusion.panel_body(body, 100)
    assert out["stream"] is False and "stream_options" not in out and "n" not in out and "fusion" not in out
    assert out["tools"] == TOOLS and out["tool_choice"] == "none" and "parallel_tool_calls" not in out
    assert out["max_tokens"] == 100
    plain = fusion.panel_body({"model": "fusion", "messages": [], "tool_choice": "auto"}, 100)
    assert "tools" not in plain and "tool_choice" not in plain and plain["max_tokens"] == 100


def test_synth_body_puts_the_drafts_last_for_the_prefix_cache() -> None:
    drafts = [fusion.Draft("a", text="uno"), fusion.Draft("b", error="caído"), fusion.Draft("c", text="tres")]
    msgs = [{"role": "system", "content": "Eres X."}, {"role": "user", "content": "hola"}]
    # A synthesizer outside the panel: every draft, appended to the user's last message (the prefix is untouched).
    out = fusion.synth_body({"model": "fusion", "fusion": {}, "messages": msgs}, drafts, "z")
    assert out["model"] == "z" and "fusion" not in out
    assert out["messages"][0] == msgs[0] and len(out["messages"]) == 2
    last = out["messages"][-1]["content"]
    assert last.startswith("hola\n\n[OmniLLm fusion]") and "uno" in last and "tres" in last and "caído" not in last
    # A panel member: its own draft as its previous turn, then only the others'.
    own = fusion.synth_body({"messages": msgs}, drafts, "a")
    assert own["messages"][:2] == msgs and own["messages"][2] == {"role": "assistant", "content": "uno"}
    assert "tres" in own["messages"][3]["content"] and "uno" not in own["messages"][3]["content"]
    # After a tool result, a new user message at the end.
    tool = [*msgs, {"role": "tool", "tool_call_id": "1", "content": "r"}]
    after = fusion.synth_body({"messages": tool}, drafts, "z")
    assert after["messages"][:3] == tool and after["messages"][3]["role"] == "user"
    parts = fusion.synth_body({"messages": [{"role": "user", "content": [{"type": "text", "text": "S"}]}]}, drafts, "z")
    assert parts["messages"][0]["content"][0] == {"type": "text", "text": "S"} and len(parts["messages"][0]["content"]) == 2
    assert msgs[1] == {"role": "user", "content": "hola"}  # the client's body is not mutated


def test_drafts_lose_their_thinking() -> None:
    assert fusion.clean_text("<think>largo</think>\nhola") == "hola"
    assert fusion.clean_text("hola <THINK>sin cerrar") == "hola"


@pytest.mark.parametrize("text,ok", [
    ("APROBADO", True), ("**Aprobado.**", True), ("APROBADO: correcto y completo.", True),
    ("Aprobado en general, pero " + "x" * 100, False), ("Falta el caso n=0.", False), ("No APROBADO", False),
])
def test_review_verdict(text: str, ok: bool) -> None:
    assert fusion.is_approved(fusion.Draft("r", text=text)) is ok


def test_draft_from_answer() -> None:
    ok = fusion.draft_from_answer("a", {"choices": [{"message": {"content": [{"type": "text", "text": " hola "}]}}]})
    assert ok.ok and ok.text == "hola"
    assert not fusion.draft_from_answer("a", {"choices": [{"message": {"content": None, "tool_calls": [{}]}}]}).ok
    assert not fusion.draft_from_answer("a", {"error": "x"}).ok
    long = fusion.draft_from_answer("a", {"choices": [{"message": {"content": "x" * (fusion.MAX_DRAFT_CHARS + 10)}}]})
    assert long.text.endswith("[…recortado]")


# ── the proxy, with fake backends ────────────────────────────────────────
@dataclass
class Fake:
    """Answers per upstream model and per role (draft, synthesis, review, fix); records every call."""

    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    broken: set[str] = field(default_factory=set)
    synth_tool_call: bool = False
    solver_tool_call: bool = False
    #: What a reviewer answers, by upstream model (default: the verdict).
    reviews: dict[str, str] = field(default_factory=dict)

    def role(self, body: dict[str, Any]) -> str:
        blob = json.dumps([body.get("messages"), body.get("system", "")], ensure_ascii=False)
        if "respuesta_propuesta" in blob:
            return "review"
        if "Una revisión independiente" in blob:
            return "fix"
        if "[OmniLLm fusion]" in blob:
            return "synth"
        return "draft"

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append((str(request.url), body))
        model = body["model"]
        if request.url.host == "down.invalid":
            raise httpx.ConnectError("down", request=request)
        if model in self.broken:
            return httpx.Response(500, json={"error": {"message": f"{model} roto"}})
        role = self.role(body)
        text = {"synth": f"síntesis de {model}", "fix": f"corregida por {model}",
                "review": self.reviews.get(model, "APROBADO")}.get(role, f"<think>pienso</think>borrador de {model}")
        if request.url.path.endswith("/v1/messages"):  # Anthropic
            return httpx.Response(200, json={
                "id": "msg_1", "type": "message", "role": "assistant", "model": model,
                "content": [{"type": "text", "text": text}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 11, "output_tokens": 7},
            })
        if body.get("stream"):
            chunk = {"choices": [{"index": 0, "delta": {"content": text}}]}
            sse = f"data: {json.dumps(chunk, ensure_ascii=False)}\n\ndata: [DONE]\n\n".encode()
            return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})
        message: dict[str, Any] = {"role": "assistant", "content": text}
        tools_allowed = body.get("tools") and body.get("tool_choice") != "none"
        if tools_allowed and ((role == "synth" and self.synth_tool_call) or (role == "draft" and self.solver_tool_call)):
            message = {"role": "assistant", "content": None,
                       "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "leer", "arguments": "{}"}}]}
        return httpx.Response(200, json={
            "object": "chat.completion", "model": model,
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        })


def _store(tmp_path: Path) -> GatewayStore:
    return GatewayStore(tmp_path, SecretStore("omnillm-test", tmp_path / ".secrets.json", use_os_keyring=False))


@pytest.fixture()
def gw(tmp_path: Path):
    store = _store(tmp_path)
    for b in (PRIVATE, PUBLIC, CLAUDE, DOWN):
        store.upsert_backend(b)
    _, normal = store.create_client("opencode")
    _, nda = store.create_client("nda-agent", nda=True)
    fake = Fake()
    app = create_gateway_app(store, lambda: ENGINE, transport=httpx.MockTransport(fake))
    return TestClient(app, base_url="http://127.0.0.1:7870"), fake, {"normal": normal, "nda": nda}


def _auth(key: str, **extra: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}", **extra}


def _req(models: list[str], **body: Any) -> dict[str, Any]:
    return {"model": "fusion", "fusion": {"models": models}, "messages": [{"role": "user", "content": "¿2+2?"}], **body}


def test_fusion_runs_the_panel_then_the_synthesizer(gw) -> None:
    client, fake, keys = gw
    r = client.post("/v1/chat/completions", json=_req(["local/qwen4", "empresa/llama-70b"]), headers=_auth(keys["normal"]))
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"] == "síntesis de qwen4"  # synthesizer: the panel's first
    assert r.headers["x-omnillm-fusion"] == "local/qwen4,empresa/llama-70b"
    assert r.headers["x-omnillm-backend"] == "local"
    panel, synth = fake.calls[:2], fake.calls[2]
    assert len(fake.calls) == 3
    assert {b["model"] for _, b in panel} == {"qwen4", "llama-70b"}
    assert all(b["stream"] is False for _, b in panel)
    assert all("fusion" not in b for _, b in fake.calls)  # the option never goes upstream
    # The synthesizer (qwen4, on the panel) gets its own draft as its turn, without <think>, and the other draft.
    assert synth[1]["messages"][-2] == {"role": "assistant", "content": "borrador de qwen4"}
    note = synth[1]["messages"][-1]["content"]
    assert "borrador de llama-70b" in note and "qwen4" not in note and "pienso" not in note
    assert r.headers["x-omnillm-fusion-paso"] == "panel"
    # The backend's key, never the client's.
    assert all("omk_" not in json.dumps(b) for _, b in fake.calls)


def test_each_model_is_its_own_usage_row(gw) -> None:
    client, _, keys = gw
    client.post("/v1/chat/completions", json=_req(["local/qwen4", "empresa/llama-70b"], fusion={
        "models": ["local/qwen4", "empresa/llama-70b"], "synthesizer": "empresa/mistral"}),
        headers=_auth(keys["normal"], **{"X-OmniLLm-Project": "demo"}))
    rows = list(client.app.state.recent)
    assert [(e["model"], e["api"]) for e in rows[:2]] and len(rows) == 3
    panel = sorted((e["model"], e["backend"], e["api"]) for e in rows[:2])
    assert panel == [("empresa/llama-70b", "empresa", "openai·fusion:panel"), ("local/qwen4", "local", "openai·fusion:panel")]
    synth = rows[2]
    assert (synth["model"], synth["backend"], synth["api"]) == ("empresa/mistral", "empresa", "openai·fusion:sintesis")
    assert all(e["prompt_tokens"] == 20 and e["output_tokens"] == 5 and e["project"] == "demo" for e in rows)


def test_streaming_streams_only_the_synthesizer(gw) -> None:
    client, fake, keys = gw
    r = client.post("/v1/chat/completions", json=_req(["empresa/llama-70b", "empresa/mistral"], stream=True),
                    headers=_auth(keys["normal"]))
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert "síntesis de llama-70b" in r.text and r.text.endswith("data: [DONE]\n\n")
    assert [b.get("stream") for _, b in fake.calls] == [False, False, True]


def test_tools_reach_only_the_synthesizer(gw) -> None:
    client, fake, keys = gw
    fake.synth_tool_call = True
    r = client.post("/v1/chat/completions", json=_req(["empresa/llama-70b", "empresa/mistral"], tools=TOOLS, tool_choice="auto"),
                    headers=_auth(keys["normal"]))
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "leer"
    panel, synth = fake.calls[:2], fake.calls[2][1]
    assert all(b["tool_choice"] == "none" and b["tools"] == TOOLS for _, b in panel)
    assert synth["tool_choice"] == "auto" and synth["tools"] == TOOLS


def test_anthropic_panel_member_is_translated(gw) -> None:
    client, fake, keys = gw
    r = client.post("/v1/chat/completions", json=_req(["claude/claude-x", "empresa/llama-70b"], fusion={
        "models": ["claude/claude-x", "empresa/llama-70b"], "synthesizer": "empresa/llama-70b"}), headers=_auth(keys["normal"]))
    assert r.status_code == 200
    url, sent = next((u, b) for u, b in fake.calls if "anthropic" in u)
    assert url == "https://api.anthropic.com/v1/messages" and sent["model"] == "claude-x"
    assert "borrador de claude-x" in fake.calls[-1][1]["messages"][-1]["content"]
    row = next(e for e in client.app.state.recent if e["backend"] == "claude")
    assert (row["prompt_tokens"], row["output_tokens"], row["api"]) == (11, 7, "openai→anthropic·fusion:panel")


@pytest.mark.parametrize("models,synth", [
    (["empresa/llama-70b", "openrouter/gpt-x"], None),     # a public panel member
    (["empresa/llama-70b", "local/qwen4"], "gpt-x"),         # a public synthesizer
])
def test_nda_fusion_never_reaches_a_public_backend(gw, models: list[str], synth: Any) -> None:
    client, fake, keys = gw
    spec = {"models": models, **({"synthesizer": synth} if synth else {})}
    for headers in (_auth(keys["nda"]), _auth(keys["normal"], **{"X-OmniLLm-Confidencial": "1"})):
        r = client.post("/v1/chat/completions", json=_req(models, fusion=spec), headers=headers)
        assert r.status_code == 403 and r.json()["error"]["code"] == "confidential_violation"
    assert fake.calls == []  # refused before any call, panel included


def test_nda_fusion_with_private_models_works(gw) -> None:
    client, fake, keys = gw
    r = client.post("/v1/chat/completions", json=_req(["local/qwen4", "empresa/llama-70b"]), headers=_auth(keys["nda"]))
    assert r.status_code == 200 and r.headers["x-omnillm-privacy"] == "privado"
    assert all(e["confidential"] for e in client.app.state.recent)


def test_a_failed_panel_member_is_skipped(gw) -> None:
    client, fake, keys = gw
    fake.broken.add("mistral")
    r = client.post("/v1/chat/completions", json=_req(["empresa/llama-70b", "empresa/mistral", "caido/m"]),
                    headers=_auth(keys["normal"]))
    assert r.status_code == 200
    assert r.headers["x-omnillm-fusion"] == "empresa/llama-70b"
    assert r.headers["x-omnillm-fusion-fallidos"] == "empresa/mistral,caido/m"
    statuses = sorted(e["status"] for e in client.app.state.recent)
    assert statuses == [200, 200, 500, 502]


def test_no_draft_at_all_is_502(gw) -> None:
    client, fake, keys = gw
    fake.broken.update({"llama-70b", "mistral"})
    r = client.post("/v1/chat/completions", json=_req(["empresa/llama-70b", "empresa/mistral"]), headers=_auth(keys["normal"]))
    assert r.status_code == 502 and r.json()["error"]["code"] == "fusion_panel_failed"
    assert len(fake.calls) == 2  # the synthesizer is not called


def test_fusion_is_chat_only_and_validated(gw) -> None:
    client, fake, keys = gw
    r = client.post("/v1/embeddings", json={"model": "fusion", "fusion": {"models": ["a", "b"]}, "input": "x"},
                    headers=_auth(keys["normal"]))
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_endpoint"
    r = client.post("/v1/messages", json={"model": "fusion", "fusion": {"models": ["a", "b"]}, "max_tokens": 5, "messages": []},
                    headers={"x-api-key": keys["normal"]})
    assert r.status_code == 400 and r.json()["type"] == "error"
    r = client.post("/v1/chat/completions", json=_req(["empresa/llama-70b"]), headers=_auth(keys["normal"]))
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_fusion"
    assert fake.calls == []
    # A member that can't be routed now (a typo, an engine that is off) is a failed draft, not a failed request.
    r = client.post("/v1/chat/completions", json=_req(["empresa/llama-70b", "no-existe"]), headers=_auth(keys["normal"]))
    assert r.status_code == 200 and r.headers["x-omnillm-fusion-fallidos"] == "no-existe"


# ── Context Kernel: the context reaches every panel model ────────────────
@dataclass
class Staged:
    body: dict[str, Any]
    note_ids: list[str] = field(default_factory=list)
    status: str = "ok"
    notes: int = 1
    mode: str = "ligero"
    detail: str = ""


class FakeStage:
    def __init__(self) -> None:
        self.targets: list[Any] = []

    async def apply(self, body, inbound, client, target, requested="", mode="", confidential=False):  # noqa: ANN001
        self.targets.append(target)
        msgs = [{"role": "system", "content": "CONTEXTO"}, *body.get("messages", [])]
        return Staged(body={**body, "messages": msgs})


def test_context_is_checked_against_the_least_private_model(tmp_path: Path) -> None:
    store = _store(tmp_path)
    for b in (PRIVATE, PUBLIC):
        store.upsert_backend(b)
    store.upsert_backend(PRIVATE.model_copy(update={"id": "pequeno", "context_window": 8192}))
    _, key = store.create_client("opencode")
    stage, fake = FakeStage(), Fake()
    app = create_gateway_app(store, lambda: ENGINE, transport=httpx.MockTransport(fake), context_stage=stage)
    client = TestClient(app, base_url="http://127.0.0.1:7870")
    headers = _auth(key, **{"X-OmniLLm-Project": "demo"})
    client.post("/v1/chat/completions", json=_req(["empresa/llama-70b", "openrouter/gpt-x"]), headers=headers)
    assert stage.targets[-1].privacy == "publico"  # the hub refuses an NDA project here
    client.post("/v1/chat/completions", json=_req(["empresa/llama-70b", "pequeno/mistral"]), headers=headers)
    assert stage.targets[-1].privacy == "privado" and stage.targets[-1].context_window == 8192
    panel = [b for _, b in fake.calls if b.get("stream") is False and "[OmniLLm fusion]" not in json.dumps(b)]
    assert panel and all(b["messages"][0]["content"] == "CONTEXTO" for b in panel)


def test_sintesis_skips_the_panel_on_tool_turns(gw) -> None:
    client, fake, keys = gw
    msgs = [{"role": "user", "content": "lee"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "leer", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "datos"}]
    r = client.post("/v1/chat/completions", json=_req(["empresa/llama-70b", "empresa/mistral"], messages=msgs, tools=TOOLS),
                    headers=_auth(keys["normal"]))
    assert r.status_code == 200 and r.headers["x-omnillm-fusion-paso"] == "directo"
    assert len(fake.calls) == 1 and fake.calls[0][1]["messages"] == msgs  # untouched: no panel, no note
    assert client.app.state.recent[-1]["api"] == "openai·fusion:directo"
    fake.calls.clear()
    spec = {"models": ["empresa/llama-70b", "empresa/mistral"], "every_turn": True}
    r = client.post("/v1/chat/completions", json=_req([], fusion=spec, messages=msgs, tools=TOOLS), headers=_auth(keys["normal"]))
    assert r.headers["x-omnillm-fusion-paso"] == "panel" and len(fake.calls) == 3


# ── revision: solve → review → fix ───────────────────────────────────────
def _rev(models: list[str], **extra: Any) -> dict[str, Any]:
    spec = {"models": models, "mode": "revision", **extra.pop("spec", {})}
    return {"model": "fusion", "fusion": spec, "messages": [{"role": "user", "content": "¿2+2?"}], **extra}


def test_revision_approved_costs_two_calls(gw) -> None:
    client, fake, keys = gw
    r = client.post("/v1/chat/completions", json=_rev(["empresa/llama-70b", "empresa/mistral"], tools=TOOLS),
                    headers=_auth(keys["normal"]))
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"].endswith("borrador de llama-70b")
    assert r.json()["model"] == "fusion"
    assert r.headers["x-omnillm-fusion-paso"] == "aprobado"
    assert r.headers["x-omnillm-fusion"] == "empresa/llama-70b,empresa/mistral"
    (_, solver), (_, review) = fake.calls
    assert solver["model"] == "llama-70b" and solver["stream"] is False and solver["tools"] == TOOLS and "tool_choice" not in solver
    assert review["model"] == "mistral" and review["tool_choice"] == "none" and review["max_tokens"] == fusion.REVIEW_MAX_TOKENS
    assert len(review["messages"]) == 1  # the proposal goes at the end of the user's message: the prefix stays cacheable
    note = review["messages"][0]["content"]
    assert note.startswith("¿2+2?\n\n[OmniLLm revisión]") and "borrador de llama-70b" in note and "pienso" not in note
    assert [e["api"] for e in client.app.state.recent] == ["openai·fusion:resolutor", "openai·fusion:revisor"]


def test_revision_approved_answer_is_streamed_if_asked(gw) -> None:
    client, fake, keys = gw
    r = client.post("/v1/chat/completions", json=_rev(["empresa/llama-70b", "empresa/mistral"], stream=True,
                                                     stream_options={"include_usage": True}), headers=_auth(keys["normal"]))
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: {")]
    assert events[0]["choices"][0]["delta"]["content"].endswith("borrador de llama-70b")
    assert events[1]["choices"][0]["finish_reason"] == "stop" and events[2]["usage"]["completion_tokens"] == 5
    assert r.text.endswith("data: [DONE]\n\n") and all(b["stream"] is False for _, b in fake.calls)


def test_revision_objection_is_fixed_by_the_solver(gw) -> None:
    client, fake, keys = gw
    fake.reviews["mistral"] = "Falta explicar el resultado."
    r = client.post("/v1/chat/completions", json=_rev(["empresa/llama-70b", "empresa/mistral"], stream=True, tools=TOOLS,
                                                     tool_choice="auto"), headers=_auth(keys["normal"]))
    assert r.status_code == 200 and "corregida por llama-70b" in r.text
    assert r.headers["x-omnillm-fusion-paso"] == "corregido"
    _, fix = fake.calls[2]
    assert fix["model"] == "llama-70b" and fix["stream"] is True and fix["tools"] == TOOLS and fix["tool_choice"] == "auto"
    # Its own answer as its previous turn (in its cache), then the review.
    assert fix["messages"][0] == {"role": "user", "content": "¿2+2?"}
    assert fix["messages"][1] == {"role": "assistant", "content": "borrador de llama-70b"}
    assert "Falta explicar el resultado." in fix["messages"][2]["content"]
    assert [e["api"] for e in client.app.state.recent] == [
        "openai·fusion:resolutor", "openai·fusion:revisor", "openai·fusion:correccion"]


def test_revision_named_reviser(gw) -> None:
    client, fake, keys = gw
    fake.reviews["mistral"] = "Error de cálculo."
    r = client.post("/v1/chat/completions", json=_rev(["empresa/llama-70b", "empresa/mistral"], spec={"synthesizer": "local/qwen4"}),
                    headers=_auth(keys["normal"]))
    assert r.json()["choices"][0]["message"]["content"] == "corregida por qwen4" and r.headers["x-omnillm-backend"] == "local"


def test_revision_tool_steps_are_not_reviewed(gw) -> None:
    client, fake, keys = gw
    fake.solver_tool_call = True
    for stream in (False, True):
        fake.calls.clear()
        r = client.post("/v1/chat/completions", json=_rev(["empresa/llama-70b", "empresa/mistral"], tools=TOOLS, stream=stream),
                        headers=_auth(keys["normal"]))
        assert r.status_code == 200 and r.headers["x-omnillm-fusion-paso"] == "herramientas" and len(fake.calls) == 1
        if stream:
            delta = json.loads(r.text.splitlines()[0][6:])["choices"][0]["delta"]
            assert delta["tool_calls"][0]["index"] == 0 and delta["tool_calls"][0]["function"]["name"] == "leer"
        else:
            assert r.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "leer"


def test_revision_survives_a_failing_solver_or_reviewer(gw) -> None:
    client, fake, keys = gw
    fake.broken.add("llama-70b")
    r = client.post("/v1/chat/completions", json=_rev(["empresa/llama-70b", "empresa/mistral"]), headers=_auth(keys["normal"]))
    # The next model solves; nobody is left to review.
    assert r.status_code == 200 and r.headers["x-omnillm-fusion-paso"] == "sin-revision"
    assert r.headers["x-omnillm-fusion-fallidos"] == "empresa/llama-70b"
    fake.broken = {"mistral"}
    r = client.post("/v1/chat/completions", json=_rev(["empresa/llama-70b", "empresa/mistral"]), headers=_auth(keys["normal"]))
    assert r.status_code == 200 and r.headers["x-omnillm-fusion-paso"] == "sin-revision"
    fake.broken = {"llama-70b", "mistral"}
    r = client.post("/v1/chat/completions", json=_rev(["empresa/llama-70b", "empresa/mistral"]), headers=_auth(keys["normal"]))
    assert r.status_code == 502 and r.json()["error"]["code"] == "fusion_panel_failed"


def test_mode_options_are_validated(gw) -> None:
    client, fake, keys = gw
    for spec in ({"mode": "revision", "every_turn": True}, {"mode": "votacion"}):
        r = client.post("/v1/chat/completions", json=_rev(["empresa/llama-70b", "empresa/mistral"], spec=spec), headers=_auth(keys["normal"]))
        assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_fusion"
    r = client.post("/v1/chat/completions", json={"model": "fallback", "fallback": {"models": ["a", "b"], "mode": "revision"}},
                    headers=_auth(keys["normal"]))
    assert r.status_code == 400
    assert fake.calls == []
