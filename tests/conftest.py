"""Ensure external/MicroHarness is bootstrapped before test collection."""
from __future__ import annotations

import os

import pytest

from backend.harness_loader import bootstrap_micro_harness

# Engines that tests launch run as before, without a systemd scope of their own (backend.services.engine_scope);
# tests/test_engine_scope.py turns it on where it checks it.
os.environ.setdefault("OMNILLM_ENGINE_SCOPE", "0")

bootstrap_micro_harness()


@pytest.fixture(autouse=True)
def _no_real_listening_sockets(monkeypatch):
    """Adoption in service mode also reads this machine's sockets on the engine's port (`listen_addresses`). Never
    the real ones in tests: a real engine may listen on that port, and taking it for a network one would stop it
    (`strata launch --stop`). The tests that check it give their own."""
    from backend.services import process_manager

    monkeypatch.setattr(process_manager, "listen_addresses", lambda port: None)
    monkeypatch.setattr(process_manager, "listening_pids", lambda port, host="": None)
