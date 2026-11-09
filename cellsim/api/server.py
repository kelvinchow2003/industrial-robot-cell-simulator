"""
Localhost JSON-RPC over WebSocket, hosted by the desktop app.

* Binds to 127.0.0.1 only.
* Every connection must present the random token written to the discovery
  file (``%APPDATA%/CellSim/api.json``), which only local processes running as
  this user can read.
* Requests are executed by a caller-supplied ``executor`` — the app uses it to
  hop onto the Qt main thread, so the API never touches widgets or MuJoCo
  from a background thread.

Wire format: request ``{"id", "method", "params"}`` -> ``{"id", "result"}``
or ``{"id", "error"}``.
"""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import socket
import threading
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

from websockets.asyncio.server import serve

Executor = Callable[[str, dict], Any]
DEFAULT_PORT = 8765


def discovery_path() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home() / ".config")
    return Path(base) / "CellSim" / "api.json"


def _free_port(preferred: int) -> int:
    for port in (preferred, 0):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise OSError("no free port")


class ApiServer:
    def __init__(self, executor: Executor, port: int = DEFAULT_PORT):
        self.executor = executor
        self.port = _free_port(port)
        self.token = secrets.token_urlsafe(24)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop: asyncio.Event | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="cellsim-api", daemon=True)
        self._thread.start()
        path = discovery_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"url": f"ws://127.0.0.1:{self.port}", "token": self.token,
                                    "pid": os.getpid()}), encoding="utf-8")

    def stop(self) -> None:
        if self._loop and self._stop:
            self._loop.call_soon_threadsafe(self._stop.set)
        try:
            d = json.loads(discovery_path().read_text(encoding="utf-8"))
            if d.get("pid") == os.getpid():
                discovery_path().unlink()
        except (OSError, ValueError):
            pass

    def _run(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._loop.run_until_complete(self._main())

    async def _main(self) -> None:
        self._stop = asyncio.Event()
        async with serve(self._handler, "127.0.0.1", self.port, max_size=32 * 2**20):
            await self._stop.wait()

    async def _handler(self, ws) -> None:
        q = parse_qs(urlparse(ws.request.path).query)
        if not secrets.compare_digest(q.get("token", [""])[0], self.token):
            await ws.close(code=4401, reason="bad token")
            return
        async for raw in ws:
            try:
                msg = json.loads(raw)
                rid = msg.get("id")
            except ValueError:
                await ws.send(json.dumps({"id": None, "error": "invalid JSON"}))
                continue
            try:
                result = await asyncio.to_thread(self.executor, msg.get("method", ""), msg.get("params") or {})
                await ws.send(json.dumps({"id": rid, "result": result}))
            except Exception as e:  # noqa: BLE001 - reported to the caller
                await ws.send(json.dumps({"id": rid, "error": str(e)}))
