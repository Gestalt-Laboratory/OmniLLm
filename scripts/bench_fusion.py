#!/usr/bin/env python3
"""Banco de pruebas de la fusion del router: ¿dos modelos juntos aciertan más que cada uno por separado?

Envía las mismas tareas, de respuesta comprobable, al router de OmniLLm con varias configuraciones y compara
aciertos, tiempo, llamadas y (si se da la API de gestión) tokens:

* ``solo:<m>``: cada modelo por su cuenta (la referencia).
* ``revision:<a>→<b>``: ``a`` resuelve, ``b`` revisa, ``a`` corrige si hace falta.
* ``sintesis:<a>+<b>``: los dos responden, ``a`` sintetiza.

Con un solo modelo mide la autorrevisión (``revision:a→a``) y la síntesis de dos muestras (``sintesis:a+a``).

Por defecto cada petición lleva ``X-OmniLLm-Confidencial: 1``: el router solo la deja llegar a backends privados,
así que el banco nunca gasta una API de pago por error (``--permitir-publicos`` lo quita).

La clave del router se lee de ``OMNILLM_KEY`` o se pide sin eco, y nunca se imprime. Ejemplo::

    OMNILLM_KEY=… python scripts/bench_fusion.py --modelo local/qwen4 --modelo empresa/llama-70b --limite 10

Solo las tareas y los resultados (respuestas extraídas, no el razonamiento) van a ``--salida``.
"""
from __future__ import annotations

import argparse
import asyncio
import getpass
import itertools
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import httpx

HERE = Path(__file__).resolve().parent
DEFAULT_TASKS = HERE / "bench_fusion_tareas.jsonl"
#: Harder tasks, where a single model should fail often enough for a fusion to show what it adds.
HARD_TASKS = HERE / "bench_fusion_tareas_dificiles.jsonl"
INSTRUCTION = "\n\nRazona lo necesario y termina con una última línea exactamente así:\nRESPUESTA: <tu respuesta>"
#: Llamadas que cuesta cada paso de la fusion (cabecera X-OmniLLm-Fusion-Paso), con N modelos.
CALLS_BY_STEP = {"aprobado": 2, "corregido": 3, "herramientas": 1, "sin-revision": 1, "directo": 1}

_ANSWER_RE = re.compile(r"RESPUESTA\s*[:：]\s*(.+)", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


@dataclass
class Config:
    name: str
    model: str
    fusion: Optional[dict[str, Any]] = None
    solver: str = ""  # revision: whose solo run it is compared with
    models: int = 1


@dataclass
class Result:
    config: str
    task: str
    rep: int
    expected: str
    answer: str = ""
    correct: bool = False
    status: int = 0
    ms: float = 0.0
    step: str = ""
    calls: int = 0
    tokens: Optional[int] = None
    error: str = ""


@dataclass
class Summary:
    config: str
    total: int = 0
    correct: int = 0
    errors: int = 0
    ms: float = 0.0
    calls: float = 0.0
    tokens: Optional[float] = None
    steps: dict[str, int] = field(default_factory=dict)
    fixed: Optional[int] = None   # wrong alone → right here
    broken: Optional[int] = None  # right alone → wrong here


# ── tareas y corrección ──────────────────────────────────────────────────
def load_tasks(path: Path) -> list[dict[str, Any]]:
    tasks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            task = json.loads(line)
            for key in ("id", "pregunta", "respuesta", "tipo"):
                if key not in task:
                    raise ValueError(f"Tarea sin «{key}»: {line[:80]}")
            tasks.append(task)
    return tasks


def extract_answer(text: str) -> str:
    """The value after the last ``RESPUESTA:`` (thinking removed, markdown and a final period stripped)."""
    text = _THINK_RE.sub("", text or "")
    found = _ANSWER_RE.findall(text)
    if not found:
        return ""
    value = found[-1].strip().strip("*_`").strip()
    return value.rstrip(".").strip()


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^\w:/.,-]+", " ", text).strip(" .,")
    return re.sub(r"\s+", " ", text)


def _numbers(text: str) -> set[float]:
    """The first number in ``text``, read both ways when its separators are ambiguous (273.600 = 273600 or 273.6)."""
    match = re.search(r"-?\d[\d.,\s]*", text.replace("−", "-"))
    if not match:
        return set()
    raw = match.group(0).replace(" ", "").rstrip(".,")
    readings = {raw.replace(".", "").replace(",", "."), raw.replace(",", "")}  # Spanish / English separators
    out = set()
    for r in readings:
        try:
            out.add(float(r))
        except ValueError:
            pass
    return out


def grade(task: dict[str, Any], answer: str) -> bool:
    if not answer:
        return False
    kind, expected = task["tipo"], str(task["respuesta"])
    if kind == "numero":
        want, tol = float(expected), float(task.get("tolerancia", 1e-9))
        return any(abs(got - want) <= tol for got in _numbers(answer))
    if kind == "opcion":
        letter = re.match(r"\(?([A-Za-z])\)?(?:\W|$)", answer.strip())
        return bool(letter) and letter.group(1).upper() == expected.upper()
    return _plain(answer).replace(" ", "") == _plain(expected).replace(" ", "")


# ── configuraciones ──────────────────────────────────────────────────────
def build_configs(models: list[str], only: Optional[list[str]] = None) -> list[Config]:
    configs = [Config(f"solo:{m}", m, solver=m) for m in dict.fromkeys(models)]
    unique = list(dict.fromkeys(models))
    pairs = list(itertools.permutations(unique, 2)) if len(unique) > 1 else [(unique[0], unique[0])]
    for a, b in pairs:
        configs.append(Config(f"revision:{a}→{b}", "fusion", {"models": [a, b], "mode": "revision"}, solver=a, models=2))
    synth_sets = [unique] if len(unique) > 1 else [[unique[0], unique[0]]]
    for group in synth_sets:
        configs.append(Config(f"sintesis:{'+'.join(group)}", "fusion", {"models": group, "mode": "sintesis"},
                              solver=group[0], models=len(group)))
    if only:
        configs = [c for c in configs if any(c.name.startswith(o) for o in only)]
    return configs


# ── ejecución ────────────────────────────────────────────────────────────
async def ledger_tokens(http: httpx.AsyncClient, gestion: str, client_id: str, since: float) -> Optional[int]:
    """Prompt + output tokens of this client's rows since ``since`` (every call of a fusion), from the management API."""
    try:
        r = await http.get(f"{gestion.rstrip('/')}/api/gateway/recent", timeout=10)
        rows = r.json() if r.status_code == 200 else []
    except (httpx.HTTPError, ValueError):
        return None
    return sum(int(e.get("prompt_tokens") or 0) + int(e.get("output_tokens") or 0)
               for e in rows if e.get("client") == client_id and float(e.get("ts") or 0) >= since)


async def run_one(http: httpx.AsyncClient, args: argparse.Namespace, headers: dict[str, str], config: Config,
                  task: dict[str, Any], rep: int, client_id: str) -> Result:
    body: dict[str, Any] = {
        "model": config.model,
        "messages": [{"role": "user", "content": task["pregunta"] + INSTRUCTION}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperatura,
    }
    if config.fusion:
        body["fusion"] = config.fusion
    result = Result(config.name, task["id"], rep, str(task["respuesta"]))
    since = time.time() - 0.5
    t0 = time.perf_counter()
    try:
        r = await http.post(f"{args.url.rstrip('/')}/chat/completions", json=body, headers=headers, timeout=args.timeout)
    except httpx.HTTPError as exc:
        result.error = type(exc).__name__
        result.ms = (time.perf_counter() - t0) * 1000
        return result
    result.ms = (time.perf_counter() - t0) * 1000
    result.status = r.status_code
    result.step = r.headers.get("x-omnillm-fusion-paso", "")
    if config.fusion is None:
        result.calls = 1
    elif result.step == "panel":
        result.calls = config.models + 1
    else:
        result.calls = CALLS_BY_STEP.get(result.step, 0)
    try:
        data = r.json()
    except ValueError:
        data = {}
    if r.status_code >= 400:
        err = data.get("error") if isinstance(data, dict) else None
        result.error = (err.get("message") if isinstance(err, dict) else str(err or r.text))[:300]
        return result
    message = ((data.get("choices") or [{}])[0] or {}).get("message") or {}
    result.answer = extract_answer(message.get("content") or "")
    result.correct = grade(task, result.answer)
    if args.gestion:
        result.tokens = await ledger_tokens(http, args.gestion, client_id, since)
    elif isinstance(data.get("usage"), dict) and config.fusion is None:
        result.tokens = int(data["usage"].get("prompt_tokens") or 0) + int(data["usage"].get("completion_tokens") or 0)
    return result


def summarize(results: list[Result], configs: list[Config]) -> list[Summary]:
    by_config: dict[str, list[Result]] = {}
    for r in results:
        by_config.setdefault(r.config, []).append(r)
    # A run that errored (router down, timeout) says nothing about quality: out of the fixed / broken count.
    solo = {(r.config, r.task, r.rep): r.correct for r in results if r.config.startswith("solo:") and not r.error}
    out = []
    for c in configs:
        rows = by_config.get(c.name, [])
        if not rows:
            continue
        s = Summary(c.name, total=len(rows), correct=sum(r.correct for r in rows), errors=sum(bool(r.error) for r in rows))
        s.ms = sum(r.ms for r in rows) / len(rows)
        s.calls = sum(r.calls for r in rows) / len(rows)
        toks = [r.tokens for r in rows if r.tokens is not None]
        s.tokens = sum(toks) / len(toks) if toks else None
        s.steps = dict(Counter(r.step for r in rows if r.step))
        if c.fusion is not None:
            base = [(solo.get((f"solo:{c.solver}", r.task, r.rep)), r.correct) for r in rows if not r.error]
            base = [(b, now) for b, now in base if b is not None]
            if base:
                s.fixed = sum(1 for b, now in base if not b and now)
                s.broken = sum(1 for b, now in base if b and not now)
        out.append(s)
    return out


def table(summaries: list[Summary]) -> str:
    lines = [
        "| Configuración | Aciertos | % | Tiempo medio | Llamadas | Tokens | Arregla / rompe frente a solo | Pasos |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        pct = 100.0 * s.correct / s.total if s.total else 0.0
        tokens = f"{s.tokens:,.0f}".replace(",", ".") if s.tokens is not None else "—"
        delta = f"+{s.fixed} / −{s.broken}" if s.fixed is not None else "—"
        steps = ", ".join(f"{k} {v}" for k, v in sorted(s.steps.items())) or "—"
        errors = f" ({s.errors} errores)" if s.errors else ""
        lines.append(f"| `{s.config}` | {s.correct}/{s.total}{errors} | {pct:.0f} % | {s.ms / 1000:.1f} s | "
                     f"{s.calls:.2f} | {tokens} | {delta} | {steps} |")
    return "\n".join(lines)


async def run(args: argparse.Namespace, transport: Optional[httpx.AsyncBaseTransport] = None) -> tuple[list[Result], list[Summary]]:
    key = os.environ.get("OMNILLM_KEY", "").strip()
    if not key and sys.stdin.isatty():
        # Asked without echo: a key typed on the command line would stay in the shell history.
        key = getpass.getpass("Clave del router (omk_…, no se muestra): ").strip()
    if not key:
        raise SystemExit("Falta la clave del router: escríbela cuando se pida o ponla en la variable OMNILLM_KEY.")
    tasks = load_tasks(HARD_TASKS if args.dificiles and args.tareas == str(DEFAULT_TASKS) else Path(args.tareas))
    if args.categoria:
        tasks = [t for t in tasks if t.get("categoria") in args.categoria]
    if args.limite:
        tasks = tasks[: args.limite]
    configs = build_configs(args.modelo, args.config)
    if not tasks or not configs:
        raise SystemExit("No hay tareas o configuraciones que ejecutar.")
    headers = {"Authorization": f"Bearer {key}"}
    if not args.permitir_publicos:
        headers["X-OmniLLm-Confidencial"] = "1"
    results: list[Result] = []
    async with httpx.AsyncClient(transport=transport) as http:
        who = await http.get(f"{args.url.rstrip('/')}/omnillm/client", headers=headers, timeout=10)
        if who.status_code != 200:
            raise SystemExit(f"El router no acepta la clave ({who.status_code}).")
        client_id = who.json().get("id", "")
        total = len(configs) * len(tasks) * args.repeticiones
        n = 0
        # Por tarea, todas las configuraciones seguidas: un fallo a mitad deja resultados comparables.
        for rep in range(args.repeticiones):
            for task in tasks:
                for config in configs:
                    n += 1
                    res = await run_one(http, args, headers, config, task, rep, client_id)
                    if config.fusion is not None and res.status == 404 and "'fusion'" in res.error:
                        raise SystemExit("Este router no conoce aún el modo fusion (código anterior): reinicia OmniLLm "
                                         "y vuelve a lanzar el banco.")
                    results.append(res)
                    mark = "✓" if res.correct else ("!" if res.error else "✗")
                    if not args.silencio:
                        print(f"[{n}/{total}] {mark} {config.name} · {task['id']} · {res.answer or res.error or '—'}"
                              f" · {res.ms / 1000:.1f} s{' · ' + res.step if res.step else ''}", file=sys.stderr)
    return results, summarize(results, configs)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--url", default="http://127.0.0.1:7870/v1", help="Router OpenAI-compatible (con /v1).")
    p.add_argument("--modelo", action="append", required=True, help="Modelo a comparar (repetible): local/qwen4, empresa/x…")
    p.add_argument("--tareas", default=str(DEFAULT_TASKS))
    p.add_argument("--dificiles", action="store_true", help="Las tareas difíciles (bench_fusion_tareas_dificiles.jsonl).")
    p.add_argument("--categoria", action="append", help="Solo estas categorías (repetible).")
    p.add_argument("--config", action="append", help="Solo las configuraciones que empiecen así: solo, revision, sintesis…")
    p.add_argument("--limite", type=int, default=0, help="Solo las N primeras tareas.")
    p.add_argument("--repeticiones", type=int, default=1)
    p.add_argument("--temperatura", type=float, default=0.3)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--gestion", default="", help="API de gestión de OmniLLm (http://127.0.0.1:7860) para contar tokens de cada llamada.")
    p.add_argument("--salida", default="", help="Fichero JSON con cada resultado y el resumen.")
    p.add_argument("--permitir-publicos", action="store_true", help="No marcar las peticiones como confidenciales.")
    p.add_argument("--silencio", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    results, summaries = asyncio.run(run(args))
    print(table(summaries))
    if args.salida:
        Path(args.salida).write_text(json.dumps({
            "modelos": args.modelo, "tareas": args.tareas, "temperatura": args.temperatura,
            "resumen": [asdict(s) for s in summaries], "resultados": [asdict(r) for r in results],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nResultados en {args.salida}", file=sys.stderr)


if __name__ == "__main__":
    main()
