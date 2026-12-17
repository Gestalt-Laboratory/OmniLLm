"""Regenerate the router's provider catalog from an OmniRoute checkout.

OmniRoute (https://github.com/cheaper-inference/OmniRoute, MIT) keeps one
``open-sse/config/providers/registry/<id>/index.ts`` per provider. This script
reads those files as TEXT, never executing them, and writes
``backend/gateway/omniroute/providers.json`` with the providers the router
can use: API-key (or keyless) access, OpenAI Chat Completions or Anthropic
Messages format, a literal endpoint URL. Providers reached through consumer
OAuth logins or browser cookies (web UIs) are left out on purpose: using them
from a third-party router breaks their terms.

Usage::

    git clone --depth 1 --filter=blob:none --sparse https://github.com/cheaper-inference/OmniRoute
    git -C OmniRoute sparse-checkout set open-sse/config/providers
    python scripts/sync_omniroute_catalog.py OmniRoute
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "backend" / "gateway" / "omniroute" / "providers.json"
STD_AUTH = {"bearer": "bearer", "authorization": "bearer", "x-api-key": "x-api-key", "none": "none"}
NAMES = {
    "openai": "OpenAI", "anthropic": "Anthropic", "deepseek": "DeepSeek", "openrouter": "OpenRouter",
    "groq": "Groq", "mistral": "Mistral AI", "xai": "xAI (Grok)", "together": "Together AI",
    "fireworks": "Fireworks AI", "cerebras": "Cerebras", "nvidia": "NVIDIA NIM", "perplexity": "Perplexity",
    "moonshot": "Moonshot (Kimi)", "zai": "Z.ai (GLM)", "qwen": "Qwen", "minimax": "MiniMax",
}
# Our own app identifies itself to providers that ask for an app name.
BRAND_HEADERS = {"X-Title": "OmniLLm", "HTTP-Referer": "https://github.com/cobraneeo/OmniLLm"}


ROOT = Path('.')


def strip_comments(src: str) -> str:
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if c in "\"'`":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            out.append(src[i:j + 1]); i = j + 1
        elif src.startswith("//", i):
            j = src.find("\n", i); i = n if j < 0 else j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2); i = n if j < 0 else j + 2
        else:
            out.append(c); i += 1
    return "".join(out)

def match_close(s: str, i: int) -> int:
    """Index of the bracket closing s[i] ({ or [), skipping strings."""
    pairs = {"{": "}", "[": "]", "(": ")"}
    stack, j = [], i
    while j < len(s):
        c = s[j]
        if c in "\"'`":
            k = j + 1
            while k < len(s) and s[k] != c:
                k += 2 if s[k] == "\\" else 1
            j = k + 1; continue
        if c in pairs: stack.append(pairs[c])
        elif stack and c == stack[-1]:
            stack.pop()
            if not stack: return j
        j += 1
    return -1

def top_level_fields(obj: str) -> dict:
    """key -> raw value text, for the depth-1 entries of an object literal `{...}`."""
    body = obj[1:-1]; fields = {}; i = 0; n = len(body)
    while i < n:
        m = re.compile(r'\s*(?:"([^"]+)"|([A-Za-z_$][\w$]*))\s*:\s*').match(body, i)
        if not m:
            nxt = body.find(",", i)
            if nxt < 0: break
            # skip spreads / shorthand, respecting nesting
            j = i
            while j < n and body[j] not in ",{[(":
                j += 1
            if j < n and body[j] in "{[(":
                j = match_close(body, j) + 1
                nxt = body.find(",", j)
                if nxt < 0: break
            i = nxt + 1; continue
        key = m.group(1) or m.group(2); j = m.end()
        start = j
        while j < n:
            c = body[j]
            if c in "{[(":
                j = match_close(body, j) + 1; continue
            if c in "\"'`":
                k = j + 1
                while k < n and body[k] != c:
                    k += 2 if body[k] == "\\" else 1
                j = k + 1; continue
            if c == ",": break
            j += 1
        fields[key] = body[start:j].strip(); i = j + 1
    return fields

def lit(v):
    if v is None: return None
    v = v.strip()
    if re.fullmatch(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'', v): return v[1:-1]
    if re.fullmatch(r'`[^`$]*`', v): return v[1:-1]
    if re.fullmatch(r'-?[\d_]+(?:\.\d+)?', v): return float(v.replace("_", "")) if "." in v else int(v.replace("_", ""))
    if v in ("true", "false"): return v == "true"
    return None

def objects_in_array(arr: str) -> list:
    out, i = [], 1
    while i < len(arr) - 1:
        if arr[i] == "{":
            j = match_close(arr, i); out.append(arr[i:j + 1]); i = j + 1
        else: i += 1
    return out

def str_map(v):
    if not v or not v.startswith("{"): return None
    f = top_level_fields(v); out = {}
    for k, val in f.items():
        s = lit(val)
        if not isinstance(s, str): return None  # computed: unknown
        out[k] = s
    return out


def collect() -> tuple[dict, dict]:
    entries, skipped = {}, {}
    for idx in sorted(ROOT.glob("*/index.ts")):
        src = strip_comments(idx.read_text(encoding="utf-8"))
        m = re.search(r"export const \w+\s*:\s*RegistryEntry\s*=\s*\{", src)
        builder = re.search(r"export const \w+\s*(?::\s*RegistryEntry)?\s*=\s*buildOpenAiCompatibleRegistryEntry\(\s*\{", src)
        if not m and not builder:
            skipped[idx.parent.name] = "no literal RegistryEntry"; continue
        mm = m or builder
        start = mm.end() - 1; obj = src[start:match_close(src, start) + 1]
        f = top_level_fields(obj)
        if builder and not m:
            # buildOpenAiCompatibleRegistryEntry's defaults (shared.ts)
            for k, v in (("format", '"openai"'), ("executor", '"default"'), ("authType", '"apikey"'), ("authHeader", '"bearer"')):
                f.setdefault(k, v)
        passthrough = lit(f.get("passthroughModels"))
        e = {k: lit(f.get(k)) for k in ("id", "alias", "format", "executor", "baseUrl", "authType", "authHeader", "authPrefix", "urlSuffix", "defaultContextLength", "requiresReasoningContentEcho", "chatPath")}
        e["headers"] = str_map(f.get("headers")); e["extraHeaders"] = str_map(f.get("extraHeaders"))
        e["has_oauth"] = "oauth" in f
        e["passthroughModels"] = bool(passthrough)
        e["modelsUrl"] = lit(f.get("modelsUrl"))
        e["computed"] = sorted(k for k in ("baseUrl", "headers", "models") if k in f and (lit(f[k]) is None and not (f[k].startswith("{") or f[k].startswith("["))))
        models = []
        if f.get("models", "").startswith("["):
            for mo in objects_in_array(f["models"]):
                mf = top_level_fields(mo); mid = lit(mf.get("id"))
                if isinstance(mid, str):
                    models.append({k: v for k, v in {"id": mid, "name": lit(mf.get("name")), "contextLength": lit(mf.get("contextLength")), "maxOutputTokens": lit(mf.get("maxOutputTokens")), "toolCalling": lit(mf.get("toolCalling")), "supportsVision": lit(mf.get("supportsVision")), "supportsReasoning": lit(mf.get("supportsReasoning"))}.items() if v is not None})
        e["models"] = models
        alts = []
        if f.get("alternateFormats", "").startswith("["):
            for ao in objects_in_array(f["alternateFormats"]):
                af = top_level_fields(ao)
                alts.append({"format": lit(af.get("format")), "baseUrl": lit(af.get("baseUrl")), "authHeader": lit(af.get("authHeader")), "label": lit(af.get("label")), "headers": str_map(af.get("headers"))})
        e["alternateFormats"] = alts
        entries[idx.parent.name] = e

    return entries, skipped


def display_name(pid: str) -> str:
    return NAMES.get(pid) or " ".join(w.upper() if len(w) <= 3 else w.capitalize() for w in re.split(r"[-_]", pid))


def to_catalog_entry(e: dict) -> dict | None:
    fmt = {"openai": "openai", "claude": "anthropic"}.get(e.get("format") or "")
    auth = STD_AUTH.get((e.get("authHeader") or "").lower())
    url = e.get("baseUrl")
    if not fmt or auth is None or e.get("has_oauth") or e.get("authType") not in ("apikey", "none", "optional"):
        return None
    if not isinstance(url, str) or "{" in url or not url.startswith(("http://", "https://")):
        return None
    if fmt == "openai":
        if not url.endswith("/chat/completions"):
            return None
        base = url[: -len("/chat/completions")]
    else:
        if not url.endswith("/messages"):
            return None
        base = url[: -len("/messages")]
        base = base[: -len("/v1")] if base.endswith("/v1") else base
    headers = {**(e.get("headers") or {}), **(e.get("extraHeaders") or {})}
    if e.get("headers") is None and e.get("extraHeaders") is None:
        headers = {}
    headers = {k: v for k, v in headers.items() if k.lower() not in ("authorization", "x-api-key", "cookie")}
    for k in list(headers):
        if k.lower() == "x-title":
            headers[k] = BRAND_HEADERS["X-Title"]
        elif k.lower() == "http-referer":
            headers[k] = BRAND_HEADERS["HTTP-Referer"]
    local = "127.0.0.1" in base or "localhost" in base
    return {
        "provider": e["id"],
        "name": display_name(e["id"]),
        "api_format": fmt,
        "base_url": base,
        "auth": auth,
        "requires_api_key": e.get("authType") == "apikey",
        "privacy": "privado" if local else "publico",
        "category": "local" if local else "remote",
        "extra_headers": headers,
        "default_context_length": e.get("defaultContextLength"),
        "passthrough_models": bool(e.get("passthroughModels")),
        "requires_reasoning_content_echo": bool(e.get("requiresReasoningContentEcho")),
        "models": e.get("models") or [],
    }


def main(checkout: str) -> None:
    global ROOT
    ROOT = Path(checkout) / "open-sse/config/providers/registry"
    entries, skipped = collect()
    catalog = [c for c in (to_catalog_entry(e) for e in entries.values()) if c]
    catalog.sort(key=lambda c: (c["category"] != "local", c["provider"]))
    try:
        commit = subprocess.run(["git", "-C", checkout, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "desconocido"
    payload = {
        "source": "https://github.com/cheaper-inference/OmniRoute",
        "license": "MIT, Copyright (c) 2026 Cheaper Inference - Diego Souza",
        "commit": commit,
        "note": "Generado por scripts/sync_omniroute_catalog.py; no editar a mano.",
        "providers": catalog,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(catalog)} proveedores de {len(entries)} ({len(skipped)} sin entrada literal) -> {OUT}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("uso: python scripts/sync_omniroute_catalog.py <checkout de OmniRoute>")
    main(sys.argv[1])
