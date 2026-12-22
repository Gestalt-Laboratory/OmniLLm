#!/usr/bin/env python3
"""Genera scripts/bench_fusion_tareas_dificiles.jsonl: cada respuesta la calcula Python, y los acertijos
comprueban que su solución es única. Uso: python scripts/gen_bench_fusion_dificiles.py scripts/bench_fusion_tareas_dificiles.jsonl"""
import itertools, json, math, datetime as dt, sys, io, contextlib
from fractions import Fraction

T = []
def add(id, cat, tipo, resp, preg, **kw):
    T.append({"id": id, "categoria": cat, "tipo": tipo, "respuesta": str(resp), "pregunta": preg, **kw})

def run_py(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, {})
    return buf.getvalue().strip()

add("cadena-ops", "aritmetica", "numero", 487*63 - 2916//18 + 17**2,
    "Calcula (487 × 63) − (2916 ÷ 18) + 17².")
add("potencia-mod", "aritmetica", "numero", pow(7, 77, 13), "¿Cuál es el resto de dividir 7^77 entre 13?")
add("digitos-2-50", "aritmetica", "numero", sum(map(int, str(2**50))), "¿Cuánto suman las cifras de 2^50?")
add("coprimos-30", "conteo", "numero", sum(1 for n in range(1, 1001) if n % 2 and n % 3 and n % 5),
    "¿Cuántos números enteros entre 1 y 1000 (ambos incluidos) no son divisibles ni por 2, ni por 3, ni por 5?")
frase = "el elefante elegante entendió que el ente era excelente"
add("letras-e", "conteo", "numero", frase.count("e"), f"¿Cuántas veces aparece la letra «e» (sin contar «é») en la frase «{frase}»?")
frase2 = "Paralelepípedo de la casa abandonada"
add("letras-a", "conteo", "numero", frase2.lower().count("a"), f"¿Cuántas veces aparece la letra «a» (mayúscula o minúscula, sin contar «á») en «{frase2}»?")
dias = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
add("dia-2032", "fechas", "texto", dias[dt.date(2032, 2, 29).weekday()],
    "¿Qué día de la semana será el 29 de febrero de 2032? Responde solo con el nombre del día en español.")
add("dias-entre", "fechas", "numero", (dt.date(2025, 10, 17) - dt.date(2023, 3, 3)).days,
    "¿Cuántos días pasan desde el 3 de marzo de 2023 hasta el 17 de octubre de 2025?")
salida = dt.datetime(2026, 1, 10, 22, 50) - dt.timedelta(hours=1)  # UTC
llegada = salida + dt.timedelta(hours=11, minutes=25) - dt.timedelta(hours=5)
add("vuelo", "fechas", "texto", llegada.strftime("%H:%M"),
    "Un vuelo sale de Madrid (UTC+1) a las 22:50 hora local y dura 11 h 25 min hasta Nueva York (UTC−5). "
    "¿A qué hora local llega? Responde en formato HH:MM.")
add("viernes-13", "fechas", "numero", sum(1 for m in range(1, 13) if dt.date(2026, m, 13).weekday() == 4),
    "¿Cuántos viernes 13 tiene el año 2026?")
add("banana", "combinatoria", "numero", math.factorial(6) // (math.factorial(3) * math.factorial(2)),
    "¿De cuántas formas distintas se pueden ordenar las letras de la palabra BANANA?")
add("subconjuntos-15", "combinatoria", "numero",
    sum(1 for r in range(1, 11) for c in itertools.combinations(range(1, 11), r) if sum(c) == 15),
    "¿Cuántos subconjuntos del conjunto {1, 2, …, 10} suman exactamente 15?")
add("caminos", "combinatoria", "numero", math.comb(10, 5),
    "En una cuadrícula de 5 × 5 casillas, ¿cuántos caminos hay desde la esquina inferior izquierda hasta la superior "
    "derecha si solo puedes moverte hacia la derecha o hacia arriba por los bordes de las casillas?")
p = Fraction(sum(1 for d in itertools.product(range(1, 7), repeat=3) if sum(d) == 10), 216)
add("dados-10", "probabilidad", "texto", f"{p.numerator}/{p.denominator}",
    "Lanzas tres dados de seis caras. ¿Cuál es la probabilidad de que la suma sea 10? Responde con una fracción irreducible.")
add("al-menos-un-seis", "probabilidad", "numero", round(100 * (1 - (5 / 6) ** 4), 2),
    "¿Cuál es la probabilidad, en porcentaje con dos decimales, de sacar al menos un seis en cuatro tiradas de un dado?",
    tolerancia=0.006)

# Caballeros (siempre dicen la verdad) y escuderos (siempre mienten), solución única.
sols = []
for a, b, c in itertools.product([True, False], repeat=3):
    s_a = not b                      # A: «B es escudero»
    s_b = (a == c)                   # B: «A y C son del mismo tipo»
    s_c = (b != c)                   # C: «B y yo somos de tipos distintos»
    if s_a == a and s_b == b and s_c == c:
        sols.append((a, b, c))
assert len(sols) == 1, sols
add("caballeros", "logica", "numero", sum(sols[0]),
    "En una isla, los caballeros siempre dicen la verdad y los escuderos siempre mienten. A dice: «B es escudero». "
    "B dice: «A y C son del mismo tipo». C dice: «B y yo somos de tipos distintos». ¿Cuántos de los tres son caballeros?")

# Orden de llegada con restricciones, solución única.
names = ["Ana", "Bea", "Carlos", "David", "Elena"]
sols = []
for perm in itertools.permutations(names):
    pos = {n: i for i, n in enumerate(perm)}
    if (pos["Ana"] < pos["Carlos"] and abs(pos["Bea"] - pos["David"]) == 1 and pos["Elena"] == 2
            and pos["David"] > pos["Carlos"] and pos["Bea"] != 4):
        sols.append(perm)
assert len(sols) == 1, sols
add("carrera-orden", "logica", "texto", sols[0][4],
    "Cinco amigos terminan una carrera sin empates: Ana, Bea, Carlos, David y Elena. Ana llega antes que Carlos. "
    "Bea y David llegan uno justo detrás del otro (en cualquier orden). Elena llega la tercera. David llega después "
    "de Carlos. Bea no es la última. ¿Quién llega el último? Responde solo con el nombre.")

codes = {
    "py-fib": "def f(n):\n    return n if n < 2 else f(n - 1) + f(n - 2)\nprint(sum(f(i) for i in range(12)))",
    "py-bucle": "x = 0\nfor i in range(1, 20):\n    if i % 3 == 0:\n        continue\n    if i % 7 == 0:\n        break\n    x += i * (-1) ** i\nprint(x)",
    "py-orden": "a = [3, 1, 4, 1, 5, 9, 2, 6]\na.sort(key=lambda v: (v % 3, -v))\nprint(a[:4])",
    "py-dict": "d = {}\nfor w in 'la casa de la abuela de la sierra'.split():\n    d[w] = d.get(w, 0) + len(w)\nprint(max(d, key=d.get))",
    "py-mutable": "def g(x, acc=[]):\n    acc.append(x)\n    return len(acc)\ng(1)\ng(2)\nprint(g(3) * 10 + g(4))",
}
for cid, code in codes.items():
    out = run_py(code)
    tipo = "numero" if out.lstrip("-").isdigit() else "texto"
    add(cid, "codigo", tipo, out, f"¿Qué imprime exactamente este código Python?\n{code}")

add("deposito", "problema", "numero", math.ceil(1200 * 0.65 / (18 - 7)),
    "Un depósito de 1200 litros está lleno al 35 %. Entra agua a 18 L/min y a la vez sale a 7 L/min. "
    "¿Cuántos minutos tarda en llenarse? Redondea hacia arriba al minuto entero.")
add("interes", "problema", "numero", round(5000 * (1 + 0.035 / 12) ** 48),
    "Inviertes 5000 € al 3,5 % anual con capitalización mensual durante 4 años. ¿Cuál es el saldo final, redondeado al euro?",
    tolerancia=1)
add("media-ponderada", "problema", "numero", round(6.5 * 0.30 + 8.2 * 0.45 + 4.9 * 0.25, 2),
    "Notas: 6,5 con un peso del 30 %, 8,2 con un peso del 45 % y 4,9 con un peso del 25 %. ¿Cuál es la media ponderada con dos decimales?",
    tolerancia=0.006)
add("mcm", "aritmetica", "numero", math.lcm(84, 126, 210), "¿Cuál es el mínimo común múltiplo de 84, 126 y 210?")
add("divisores", "aritmetica", "numero", sum(1 for d in range(1, 7561) if 7560 % d == 0), "¿Cuántos divisores positivos tiene 7560?")
primes = [n for n in range(2, 1000) if all(n % q for q in range(2, int(n ** 0.5) + 1))]
add("primo-100", "aritmetica", "numero", primes[99], "¿Cuál es el número primo que ocupa el lugar 100 (el 2 es el primero)?")
def roman(n):
    vals = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s; n -= v
    return out
add("romanos", "aritmetica", "texto", roman(1994 + 444),
    "Suma MCMXCIV y CDXLIV y da el resultado en números romanos.")
def base7(n):
    out = ""
    while n:
        out = str(n % 7) + out; n //= 7
    return out
add("base-7", "aritmetica", "numero", base7(1000), "Escribe el número 1000 (decimal) en base 7.")
h, m = 7, 38
ang = abs(0.5 * (h * 60 + m) - 6 * m); ang = min(ang, 360 - ang)
add("reloj", "geometria", "numero", ang, "¿Cuántos grados mide el ángulo menor entre las agujas de un reloj a las 7:38?", tolerancia=0.01)
add("trabajo", "problema", "numero", float((1 - 4 * (Fraction(1, 12) + Fraction(1, 18))) * 18),
    "A hace un trabajo en 12 días y B en 18. Trabajan juntos 4 días y después A se va. ¿Cuántos días más tarda B en terminar?",
    tolerancia=0.01)
add("mezcla", "problema", "numero", (3 * 0.40 + 5 * 0.16) / 8 * 100,
    "Mezclas 3 L de zumo con un 40 % de azúcar y 5 L con un 16 %. ¿Qué porcentaje de azúcar tiene la mezcla?", tolerancia=0.01)
add("velocidad-media", "trampa", "numero", 2 * 60 * 90 / (60 + 90),
    "Un coche va de A a B a 60 km/h y vuelve de B a A por el mismo camino a 90 km/h. ¿Cuál es su velocidad media en todo el viaje, en km/h?",
    tolerancia=0.01)
add("anio-lunes", "fechas", "texto", dias[364 % 7],
    "Si el 1 de enero de un año no bisiesto es lunes, ¿qué día de la semana es el 31 de diciembre de ese año? Responde solo con el nombre del día.")

out = "\n".join(json.dumps(t, ensure_ascii=False) for t in T) + "\n"
open(sys.argv[1], "w", encoding="utf-8").write(out)
for t in T:
    print(t["id"], "=>", t["respuesta"])
print(len(T), "tareas")
