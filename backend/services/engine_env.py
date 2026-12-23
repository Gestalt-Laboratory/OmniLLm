"""The environment an inference engine starts with: OmniLLm's own, minus what is none of the engine's business.

An engine is a third-party program that serves a model; it needs ``PATH``, CUDA/ROCm, ``HF_TOKEN`` (gated models) and
its own key (``STRATA_API_KEY``…, which the adapter sets). It never needs the internal tokens with which the Plataforma
and its services talk to each other (``OMNILLM_INTERNAL_TOKEN``, ``OMNILLM_ROUTER_TOKEN``, ``CK_HUB_TOKEN``…) nor the
cloud providers' keys the user exported in their shell. A black list (not a white one): an engine may need any other
variable of the user's (a proxy, a cache folder, ``LD_LIBRARY_PATH``), and only these are known to be harmful.

Applied to the final environment of every engine (``ProcessManager.start_engine``) and to each adapter's
``dict(os.environ)``.
"""
from __future__ import annotations

import os
import subprocess
from typing import Any, Mapping, Sequence

#: Variables of the Plataforma, its services and Context Kernel: internal tokens, hosts, projects, data folders.
CLEAN_PREFIXES = ("OMNILLM_", "MICROHARNESS_", "CK_", "ASESOR_", "PLATAFORMA_")
CLEAN_SUFFIXES = ("_INTERNAL_TOKEN",)
#: The cloud providers' variables the Plataforma knows (its ``servicios.CLAVES_NUBE``, kept in step by hand: OmniLLm
#: runs without the Plataforma too).
PROVIDER_VARIABLES = (
    "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
    "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "DEEPSEEK_API_KEY", "CK_LLM_API_KEY", "CK_EMBEDDING_API_KEY",
    "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_API_KEY", "MISTRAL_API_KEY", "GROQ_API_KEY",
    "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "XAI_API_KEY", "MOONSHOT_API_KEY", "COHERE_API_KEY", "TOGETHER_API_KEY",
    "FIREWORKS_API_KEY", "PERPLEXITY_API_KEY", "DASHSCOPE_API_KEY", "GITHUB_TOKEN", "GH_TOKEN",
)
#: Of those, what an engine may use: Hugging Face's token (gated downloads) and two addresses, not secrets.
KEPT_PROVIDER_VARIABLES = frozenset({"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "OPENAI_BASE_URL", "AZURE_OPENAI_ENDPOINT"})
#: Never removed, whatever the lists above say: the engine's own key and what it needs to run.
ENGINE_KEY_VARIABLES = frozenset({"STRATA_API_KEY", "LLAMA_API_KEY", "VLLM_API_KEY", "BASALT_API_KEY"})
_ALWAYS_KEPT = ENGINE_KEY_VARIABLES | {"PATH", "WSLENV", "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR"}
_ALWAYS_KEPT_PREFIXES = ("CUDA_", "ROCM_", "ROCR_", "HIP_", "HSA_", "NVIDIA_")
_REMOVED_PROVIDER_VARIABLES = frozenset(PROVIDER_VARIABLES) - KEPT_PROVIDER_VARIABLES


def is_removed(name: str) -> bool:
    """Whether the variable *name* is kept out of an engine's environment (case-insensitive, as on Windows)."""
    upper = (name or "").upper()
    if upper in _ALWAYS_KEPT or upper.startswith(_ALWAYS_KEPT_PREFIXES):
        return False
    return (
        upper.startswith(CLEAN_PREFIXES)
        or upper.endswith(CLEAN_SUFFIXES)
        or upper in _REMOVED_PROVIDER_VARIABLES
    )


def clean_engine_env(env: Mapping[str, str]) -> dict[str, str]:
    """A copy of *env* without the Plataforma's internal variables and the cloud providers' keys."""
    return {k: v for k, v in env.items() if not is_removed(k)}


def run_engine(argv: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
    """``subprocess.run`` for an engine's program or its installer: with the environment an engine may see, and no
    console window on Windows. Everything that runs one goes through here (``tests/test_engine_env.py`` checks it)."""
    return subprocess.run(
        argv, env=clean_engine_env(os.environ), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), **kwargs
    )
