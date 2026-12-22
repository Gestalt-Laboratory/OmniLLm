"""The fusion benchmark script: answer extraction, grading, configurations and a run through the real router."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from backend.gateway import GatewayBackend, GatewayStore, create_gateway_app
from micro_harness.secrets import SecretStore

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("bench_fusion", ROOT / "scripts" / "bench_fusion.py")
bench = importlib.util.module_from_spec(_spec)
sys.modules["bench_fusion"] = bench  # dataclasses look their module up there
_spec.loader.exec_module(bench)  # type: ignore[union-attr]

TASKS = bench.load_tasks(bench.DEFAULT_TASKS)


@pytest.mark.parametrize("path", [bench.DEFAULT_TASKS, bench.HARD_TASKS])
def test_every_task_grades_its_own_answer(path: Path) -> None:
    tasks = bench.load_tasks(path)
    assert len(tasks) >= 30 and len({t["id"] for t in tasks}) == len(tasks)
    for t in tasks:
        assert bench.grade(t, str(t["respuesta"])), t["id"]
        assert not bench.grade(t, "999999"), t["id"]


@pytest.mark.parametrize("text,answer", [
    ("bla\nRESPUESTA: 47", "47"),
    ("<think>RESPUESTA: 1</think>\n**RESPUESTA: 47 días.**", "47 días"),
    ("Respuesta: sábado", "sábado"),
    ("sin formato", ""),
])
def test_extract_answer(text: str, answer: str) -> None:
    assert bench.extract_answer(text) == answer


@pytest.mark.parametrize("tipo,expected,answer,ok", [
    ("numero", "273600", "273.600 segundos", True),
    ("numero", "-12", "x = −12", True),
    ("numero", "5.63", "5,63 km", True),
    ("numero", "47", "48", False),
    ("texto", "sábado", "Sabado.", True),
    ("texto", "3/28", "3 / 28", True),
    ("texto", "12:15", "12:15 h", False),
    ("opcion", "B", "B) Todos los rectángulos…", True),
    ("opcion", "B", "Bueno, la A", False),
])
def test_grade(tipo: str, expected: str, answer: str, ok: bool) -> None:
    assert bench.grade({"tipo": tipo, "respuesta": expected}, answer) is ok


def test_configs() -> None:
    two = [c.name for c in bench.build_configs(["a", "b"])]
    assert two == ["solo:a", "solo:b", "revision:a→b", "revision:b→a", "sintesis:a+b"]
    one = bench.build_configs(["a"])
    assert [c.name for c in one] == ["solo:a", "revision:a→a", "sintesis:a+a"]
    assert one[1].fusion == {"models": ["a", "a"], "mode": "revision"}
    assert [c.name for c in bench.build_configs(["a", "b"], ["revision"])] == ["revision:a→b", "revision:b→a"]


# ── a run through the router, with a good and a bad fake model ───────────
ANSWERS = {t["pregunta"]: str(t["respuesta"]) for t in TASKS}


def fake_model(request: httpx.Request) -> httpx.Response:
    """`bueno` always gets it right; `malo` always says 0 unless the conversation hands it the right answer."""
    body = json.loads(request.content)
    model = body["model"]
    blob = json.dumps(body["messages"], ensure_ascii=False)
    expected = next(a for q, a in ANSWERS.items() if json.dumps(q, ensure_ascii=False)[1:-1] in blob)
    right = f"Pienso.\nRESPUESTA: {expected}"
    if "respuesta_propuesta" in blob:
        if f"RESPUESTA: {expected}" in blob:
            text = "APROBADO"
        else:  # a good reviewer says what is wrong; a bad one only that something is
            text = f"Incorrecto: lo correcto es RESPUESTA: {expected}" if model == "bueno" else "El resultado es incorrecto."
    elif "Una revisión independiente" in blob or "[OmniLLm fusion]" in blob:
        text = right if model == "bueno" or "RESPUESTA: " + expected in blob else "RESPUESTA: 0"
    else:
        text = right if model == "bueno" else "RESPUESTA: 0"
    return httpx.Response(200, json={"object": "chat.completion", "model": model,
                                     "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                                     "usage": {"prompt_tokens": 10, "completion_tokens": 4}})


def test_a_run_through_the_router(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = GatewayStore(tmp_path, SecretStore("omnillm-test", tmp_path / ".secrets.json", use_os_keyring=False))
    store.upsert_backend(GatewayBackend(id="empresa", base_url="http://10.0.0.5:8000", privacy="privado", models=["bueno", "malo"]))
    store.upsert_backend(GatewayBackend(id="nube", base_url="https://api.example.com/v1", privacy="publico", models=["caro"]))
    _, key = store.create_client("bench")
    app = create_gateway_app(store, lambda: None, transport=httpx.MockTransport(fake_model))
    monkeypatch.setenv("OMNILLM_KEY", key)
    args = bench.parse_args(["--url", "http://127.0.0.1:7870/v1", "--modelo", "empresa/malo", "--modelo", "empresa/bueno",
                             "--limite", "4", "--silencio"])
    results, summaries = asyncio.run(bench.run(args, transport=httpx.ASGITransport(app=app)))
    by = {s.config: s for s in summaries}
    assert by["solo:empresa/bueno"].correct == 4 and by["solo:empresa/malo"].correct == 0
    fix = by["revision:empresa/malo→empresa/bueno"]
    assert (fix.correct, fix.fixed, fix.broken, fix.steps, fix.calls) == (4, 4, 0, {"corregido": 4}, 3)
    keep = by["revision:empresa/bueno→empresa/malo"]
    # A bad reviewer objects to a right answer; the solver keeps it after checking.
    assert keep.correct == 4 and keep.broken == 0
    assert by["sintesis:empresa/malo+empresa/bueno"].calls == 3
    assert key not in bench.table(summaries) and key not in json.dumps([r.__dict__ for r in results])
    # Confidential by default: a public model is refused by the router, never called.
    args = bench.parse_args(["--url", "http://127.0.0.1:7870/v1", "--modelo", "nube/caro", "--limite", "1", "--silencio",
                             "--config", "solo"])
    results, _ = asyncio.run(bench.run(args, transport=httpx.ASGITransport(app=app)))
    assert results[0].status == 403 and not results[0].correct


def test_an_old_router_without_fusion_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def old_router(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/omnillm/client"):
            return httpx.Response(200, json={"id": "bench"})
        body = json.loads(request.content)
        if body["model"] == "fusion":
            return httpx.Response(404, json={"error": {"message": "El modelo 'fusion' no está en ningún backend."}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "RESPUESTA: 12:15"}}]})

    monkeypatch.setenv("OMNILLM_KEY", "omk_prueba")
    args = bench.parse_args(["--modelo", "omnillm", "--limite", "1", "--silencio"])
    with pytest.raises(SystemExit, match="reinicia OmniLLm"):
        asyncio.run(bench.run(args, transport=httpx.MockTransport(old_router)))


def test_the_hard_tasks_are_what_their_generator_computes(tmp_path: Path) -> None:
    out = tmp_path / "dificiles.jsonl"
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "gen_bench_fusion_dificiles.py"), str(out)],
                   check=True, capture_output=True)
    assert out.read_text(encoding="utf-8") == bench.HARD_TASKS.read_text(encoding="utf-8")
