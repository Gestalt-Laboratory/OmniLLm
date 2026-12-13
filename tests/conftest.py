"""Ensure external/MicroHarness is bootstrapped before test collection."""
from __future__ import annotations

from backend.harness_loader import bootstrap_micro_harness

bootstrap_micro_harness()
