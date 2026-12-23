"""How many requests one account may have in the router at a time: a loop or a stolen key must not take it all."""
from __future__ import annotations

import asyncio
from collections import Counter
from typing import Callable, Optional

#: Seconds suggested to a refused client before trying again.
RETRY_AFTER_S = 10
#: Requests that may wait per place: past them a 429 at once (each one waiting keeps a connection open).
WAITING_PER_SLOT = 4


class AccountSlots:
    """A semaphore per account. The requests past the limit wait their turn: an agent that asks for several things at
    once must not see a 429 (most give the turn up on it), only one that keeps piling them up."""

    def __init__(self) -> None:
        self._slots: dict[str, tuple[int, asyncio.Semaphore]] = {}
        self._waiting: Counter[str] = Counter()

    async def take(self, account: str, limit: int, wait_s: float) -> Optional[Callable[[], None]]:
        """A function that gives the place back (safe to call twice); None if none was free in ``wait_s`` (0 = it
        doesn't wait)."""
        if limit <= 0:
            return lambda: None
        known = self._slots.get(account)
        if known is None or known[0] != limit:  # first request, or the limit was changed
            known = self._slots[account] = (limit, asyncio.Semaphore(limit))
        slots = known[1]
        if not slots.locked():
            await slots.acquire()  # free: at once (``wait_for`` with 0 seconds would refuse it too)
        elif wait_s <= 0 or self._waiting[account] >= WAITING_PER_SLOT * limit:
            return None
        else:
            self._waiting[account] += 1
            try:
                await asyncio.wait_for(slots.acquire(), wait_s)
            except asyncio.TimeoutError:
                return None
            finally:
                self._waiting[account] -= 1
        given_back = False

        def release() -> None:
            nonlocal given_back
            if not given_back:
                given_back = True
                slots.release()

        return release
