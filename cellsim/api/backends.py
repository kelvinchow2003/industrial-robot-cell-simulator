"""
Backends the MCP server talks to.

* :class:`AppBackend` — forwards JSON-RPC to the running desktop app (changes
  appear live, are undoable, user keeps working alongside).
* :class:`HeadlessBackend` — runs the same core in-process with an off-screen
  renderer, so Claude can build/simulate/export with no app open.

:func:`connect` prefers the app and falls back to headless.
"""
from __future__ import annotations

import io
import itertools
import json
from typing import Any

from .dispatch import ApiError, Dispatcher
from .server import discovery_path


class AppBackend:
    name = "desktop app"

    def __init__(self, url: str, token: str):
        self.url, self.token = url, token
        self._ids = itertools.count(1)

    @classmethod
    def discover(cls) -> "AppBackend | None":
        try:
            d = json.loads(discovery_path().read_text(encoding="utf-8"))
            b = cls(d["url"], d["token"])
            b.call("ping", {})
            return b
        except Exception:  # noqa: BLE001 - app not running / stale file
            return None

    def call(self, method: str, params: dict) -> Any:
        from websockets.sync.client import connect as ws_connect
        rid = next(self._ids)
        with ws_connect(f"{self.url}/?token={self.token}", open_timeout=2, max_size=32 * 2**20) as ws:
            ws.send(json.dumps({"id": rid, "method": method, "params": params}))
            msg = json.loads(ws.recv(timeout=60))
        if "error" in msg:
            raise ApiError(msg["error"])
        return msg["result"]


class HeadlessBackend:
    name = "headless"

    def __init__(self):
        from ..session import Session
        from ..sim.cell import Cell
        self.session = Session(Cell(name="Untitled cell"))
        self._renderer = None
        self._renderer_key = None
        self.dispatcher = Dispatcher(self.session, self._render, "headless")
        import atexit
        atexit.register(self.close)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _render(self, width: int, height: int, camera: dict) -> bytes:
        import mujoco
        from PIL import Image
        eng = self.session.engine
        key = (id(eng.model), width, height)
        if self._renderer_key != key:
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(eng.model, height, width)
            self._renderer_key = key
        cam = mujoco.MjvCamera()
        cam.azimuth = float(camera.get("azimuth") or 135)
        cam.elevation = float(camera.get("elevation") or -22)
        cam.distance = float(camera.get("distance") or 4.2)
        cam.lookat[:] = camera.get("lookat") or [0.4, 0.0, 0.55]
        self._renderer.update_scene(eng.data, cam)
        buf = io.BytesIO()
        Image.fromarray(self._renderer.render()).save(buf, "PNG")
        return buf.getvalue()

    def call(self, method: str, params: dict) -> Any:
        return self.dispatcher.handle(method, params)


def connect() -> AppBackend | HeadlessBackend:
    return AppBackend.discover() or HeadlessBackend()
