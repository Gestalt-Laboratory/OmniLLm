"""Engine adapter registry."""
from __future__ import annotations

from backend.engines.basalt import BasaltAdapter
from backend.engines.base import BaseEngineAdapter
from backend.engines.llamacpp import LlamaCppAdapter
from backend.engines.ollama import OllamaAdapter
from backend.engines.strata import StrataAdapter
from backend.engines.vllm import VllmAdapter
from backend.models import EngineId

ADAPTERS: dict[EngineId, BaseEngineAdapter] = {
    "basalt": BasaltAdapter(),
    "strata": StrataAdapter(),
    "llamacpp": LlamaCppAdapter(),
    "vllm": VllmAdapter(),
    "ollama": OllamaAdapter(),
}


def get_adapter(engine_id: EngineId) -> BaseEngineAdapter:
    return ADAPTERS[engine_id]
