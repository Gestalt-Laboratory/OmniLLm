"""Runs the gateway app on its own port inside OmniLLm's event loop."""
from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Iterator, Optional

import uvicorn
from fastapi import FastAPI

from backend.gateway.models import GatewayConfig

logger = logging.getLogger("omnillm.gateway")


class _EmbeddedServer(uvicorn.Server):
    """A uvicorn server that leaves signal handling to OmniLLm's main server."""

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:  # type: ignore[override]
        yield


class GatewayServer:
    def __init__(self, app: FastAPI) -> None:
        self.app = app
        self._server: Optional[_EmbeddedServer] = None
        self._task: Optional[asyncio.Task[None]] = None
        self.listening: Optional[GatewayConfig] = None
        self.error = ""

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self, config: GatewayConfig) -> None:
        await self.stop()
        self.error = ""
        uv_config = uvicorn.Config(
            self.app,
            host=config.host,
            port=config.port,
            log_level="warning",
            access_log=False,
            lifespan="off",
            ws="none",
        )
        server = _EmbeddedServer(uv_config)
        self._server = server
        self._task = asyncio.create_task(self._serve(server))
        # Wait until it listens or fails (port taken...), so callers get a real answer.
        for _ in range(100):
            if server.started or self._task.done():
                break
            await asyncio.sleep(0.05)
        if self._task.done() or not server.started:
            self.error = f"No se pudo abrir {config.host}:{config.port} (¿puerto ocupado?)."
            logger.warning("gateway: %s", self.error)
            await self.stop()
            return
        self.listening = config.model_copy()
        logger.info("gateway listening on http://%s:%d", config.host, config.port)

    @staticmethod
    async def _serve(server: _EmbeddedServer) -> None:
        """uvicorn calls sys.exit() when it can't open the port: inside a task that ends the whole process, engines
        included. Here it only ends the task; `start` turns it into `error`."""
        try:
            await server.serve()
        except SystemExit:
            pass

    async def stop(self) -> None:
        server, task = self._server, self._task
        self._server, self._task, self.listening = None, None, None
        if server is not None:
            server.should_exit = True
        if task is not None:
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(task, timeout=5.0)
