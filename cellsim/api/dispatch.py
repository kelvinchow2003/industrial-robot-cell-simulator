"""
One method table for every remote caller.

The desktop app's local API and the MCP server's headless backend both route
requests through :class:`Dispatcher`, so Claude sees exactly the same
behaviour whether or not the app is open.

Methods (all params/results are JSON):
    ping, list_commands, list_library, execute{command, args}, undo, redo, get_cell,
    get_state, sim{action: play|pause|reset|step, seconds}, render_view{width,
    height, azimuth, elevation, distance, lookat}, save_cell{path},
    load_cell{path}, export_mjcf{path}
"""
from __future__ import annotations

import base64
from typing import Any, Callable

from ..session import Session
from ..sim.commands import CommandError, command_catalog

#: (width, height, camera dict) -> PNG bytes
RenderFn = Callable[[int, int, dict], bytes]


class ApiError(Exception):
    pass


class Dispatcher:
    def __init__(self, session: Session, render_fn: RenderFn, frontend: str):
        self.session = session
        self.render_fn = render_fn
        self.frontend = frontend

    def handle(self, method: str, params: dict | None) -> Any:
        fn = getattr(self, f"m_{method}", None)
        if fn is None:
            raise ApiError(f"Unknown method '{method}'")
        try:
            return fn(**(params or {}))
        except (CommandError, KeyError, ValueError, TypeError) as e:
            raise ApiError(str(e)) from e

    # ---- methods ------------------------------------------------------------
    def m_ping(self) -> dict:
        return {"ok": True, "frontend": self.frontend}

    def m_list_commands(self) -> list:
        return command_catalog()

    def m_execute(self, command: str, args: dict | None = None) -> Any:
        return self.session.stack.run(command, args or {})

    def m_list_library(self) -> dict:
        from ..sim.library import ITEMS, ROBOTS
        return {"items": [{"item": i.key, "title": i.title, "category": i.category, "kind": i.kind,
                           "about": i.subtitle} for i in ITEMS],
                "robots": [{"model": m, "payload_kg": e.payload_kg, "reach_mm": round(e.reach_m * 1000)}
                           for m, e in ROBOTS.items()]}

    def m_undo(self) -> dict:
        return {"undone": self.session.stack.undo()}

    def m_redo(self) -> dict:
        return {"redone": self.session.stack.redo()}

    def m_get_cell(self) -> dict:
        return self.session.cell.to_dict()

    def m_get_state(self) -> dict:
        st = self.session.engine.state_summary()
        st["playing"] = self.session.playing
        return st

    def m_sim(self, action: str, seconds: float = 1.0) -> dict:
        s = self.session
        if action == "play":
            s.playing = True
        elif action == "pause":
            s.playing = False
        elif action == "reset":
            s.reset()
        elif action == "step":
            if not 0 < seconds <= 120:
                raise ApiError("seconds must be in (0, 120]")
            s.engine.step(seconds)
        else:
            raise ApiError("action must be play, pause, reset or step")
        return {"sim_time_s": round(s.engine.time, 3), "playing": s.playing}

    def m_render_view(self, width: int = 960, height: int = 600, **camera) -> dict:
        width, height = max(64, min(int(width), 2560)), max(64, min(int(height), 1600))
        png = self.render_fn(width, height, camera)
        return {"png_base64": base64.b64encode(png).decode("ascii"), "width": width, "height": height}

    def m_save_cell(self, path: str) -> dict:
        self.session.cell.save(path)
        return {"saved": path}

    def m_load_cell(self, path: str) -> dict:
        self.session.load(path)
        return {"loaded": path, "objects": len(self.session.cell.objects)}

    def m_export_mjcf(self, path: str) -> dict:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.session.engine.to_xml())
        return {"written": path}
