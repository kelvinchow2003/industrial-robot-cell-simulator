"""
A Session ties one Cell, its CommandStack and its Engine together.

Both the desktop app and the headless MCP backend use this class, so the
"command -> rebuild or pose-sync" rule lives in exactly one place.
"""
from __future__ import annotations

from typing import Callable

from .sim.cell import Cell
from .sim.commands import Command, CommandStack
from .sim.engine import Engine


class Session:
    def __init__(self, cell: Cell | None = None):
        self.stack = CommandStack(cell or Cell())
        self.engine = Engine(self.stack.cell)
        self.playing = False
        self.speed = 1.0          # playback speed multiplier (Run mode)
        self._model_listeners: list[Callable[[], None]] = []
        self._change_listeners: list[Callable[[], None]] = []
        self.stack.subscribe(self._on_command)

    @property
    def cell(self) -> Cell:
        return self.stack.cell

    def on_model_changed(self, fn: Callable[[], None]) -> None:
        """fn() after the MuJoCo model is rebuilt (viewports must recreate GL resources)."""
        self._model_listeners.append(fn)

    def on_changed(self, fn: Callable[[], None]) -> None:
        """fn() after any change (UI refresh)."""
        self._change_listeners.append(fn)

    def _on_command(self, cmd: Command | None, structural: bool) -> None:
        if structural or cmd is None:
            self.rebuild()
        else:
            self.engine.sync_poses()   # riders may move too
        for fn in list(self._change_listeners):
            fn()

    def rebuild(self) -> None:
        self.engine.rebuild()
        for fn in list(self._model_listeners):
            fn()

    def load(self, path: str) -> None:
        self.cell.replace_with(Cell.load(path))
        self.stack._undo.clear()
        self.stack._redo.clear()
        self.rebuild()
        for fn in list(self._change_listeners):
            fn()

    def tick(self, wall_dt: float) -> None:
        """Advance physics by wall-clock time, independent of the frame rate
        (capped so a stall never triggers a huge catch-up burst)."""
        if self.playing:
            self.engine.step(min(wall_dt, 0.1) * self.speed)

    def reset(self) -> None:
        self.engine.reset()
