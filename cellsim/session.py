"""
A Session ties one Cell, its CommandStack and its Engine together.

Both the desktop app and the headless MCP backend use this class, so the
"command -> rebuild or pose-sync" rule lives in exactly one place — and so do
running the programs (play / pause / seek / step) and the run report.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .sim import grippers, parts, planner
from .sim import program as P
from .sim.cell import Cell
from .sim.commands import Command, CommandStack
from .sim.engine import Engine
from .sim.runner import ProgramRunner

#: physics keeps running this long after the last robot finishes, so parts settle
SETTLE_S = 0.8
#: a part nobody picked that moved further than this was knocked (m)
KNOCK_M = 0.02


class Session:
    def __init__(self, cell: Cell | None = None):
        self.stack = CommandStack(cell or Cell())
        self.engine = Engine(self.stack.cell)
        self.playing = False
        self.speed = 1.0          # playback speed multiplier (Run mode)
        self.loop = False         # restart the program when it ends
        self.runner: ProgramRunner | None = None
        self.revision = 0         # bumped on every change (plan cache key)
        self._plans: dict[str, planner.Plan] = {}
        self._plans_rev = -1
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
        self.revision += 1
        self.runner = None                 # any edit ends a run: back to the start pose
        self.playing = False
        if structural or cmd is None:
            self.rebuild()
        else:
            if getattr(cmd, "robot_pose", False):
                self.engine.reset_robots()
            self.engine.sync_poses()       # riders may move too
        self._notify()

    def _notify(self) -> None:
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
        self.revision += 1
        self.runner, self.playing = None, False
        self.rebuild()
        self._notify()

    # ---- programs -------------------------------------------------------------
    def plans(self) -> dict[str, planner.Plan]:
        """Planned trajectory of every robot (cached until the cell changes)."""
        if self._plans_rev != self.revision:
            self._plans = {r.id: planner.plan_program(self.cell, r.id) for r in self.cell.robots()}
            self._plans_rev = self.revision
        return self._plans

    def plan(self, rid: str) -> planner.Plan | None:
        return self.plans().get(rid)

    @property
    def cycle_time(self) -> float:
        return max((p.duration for p in self.plans().values()), default=0.0)

    @property
    def run_time(self) -> float:
        return self.runner.t if self.runner else 0.0

    # ---- running ----------------------------------------------------------------
    def start_run(self) -> None:
        """Back to t = 0 and start every robot's program (physics on)."""
        self.engine.reset()
        self.runner = ProgramRunner(self.engine, self.plans())
        self.playing = True

    def play(self) -> None:
        if self.runner is None or self.finished:
            self.start_run()
        self.playing = True

    def pause(self) -> None:
        self.playing = False

    @property
    def finished(self) -> bool:
        return self.runner is not None and self.runner.t >= self.runner.duration + SETTLE_S

    def tick(self, wall_dt: float) -> None:
        """Advance physics by wall-clock time, independent of the frame rate
        (capped so a stall never triggers a huge catch-up burst)."""
        if not self.playing:
            return
        if self.runner is None:
            self.runner = ProgramRunner(self.engine, self.plans())
        self.engine.step(min(wall_dt, 0.1) * self.speed, control=self.runner)
        if self.finished:
            if self.loop:
                self.start_run()
            else:
                self.playing = False

    def seek(self, t: float) -> None:
        """Jump to time t of the run (re-simulates from the start; physics is deterministic)."""
        playing = self.playing
        self.engine.reset()
        self.runner = ProgramRunner(self.engine, self.plans())
        if t > 0:
            self.engine.step(min(t, self.runner.duration + SETTLE_S), control=self.runner)
        self.playing = playing

    def step_to_next(self) -> str | None:
        """Run to the end of the current program step (of the longest program) and pause."""
        if self.runner is None or self.finished:
            self.engine.reset()
            self.runner = ProgramRunner(self.engine, self.plans())
        t = self.runner.t
        ends = sorted({sp.t1 for p in self.plans().values() for sp in p.steps if sp.t1 > t + 1e-3})
        if not ends:
            self.playing = False
            return None
        self.engine.step(ends[0] - t, control=self.runner)
        self.playing = False
        return next((sp.id for p in self.plans().values() for sp in p.steps if abs(sp.t1 - ends[0]) < 1e-6), None)

    def reset(self) -> None:
        self.engine.reset()
        self.runner = None

    def run_headless(self, extra: float = SETTLE_S) -> dict:
        """Run every program from the start to the end (plus settling) and report."""
        self.start_run()
        self.engine.step(self.runner.duration + extra, control=self.runner)
        self.playing = False
        return self.report()

    def report(self) -> dict:
        """What happened: cycle time, every step's status, grips, where the parts are."""
        cell, eng = self.cell, self.engine
        out: dict = {"cycle_time_s": round(self.cycle_time, 2), "robots": []}
        for rid, plan in self.plans().items():
            steps = (P.program_of(cell, rid) or {}).get("steps", [])
            rows = [{"step": sp.id, "title": P.step_title(cell, s), "status": sp.level,
                     **({"problem": sp.reason} if sp.reason else {}),
                     "t_s": [round(sp.t0, 2), round(sp.t1, 2)]} for s, sp in zip(steps, plan.steps)]
            n_place = sum(1 for s in steps if s["type"] == "place")
            entry = {"robot": rid, "steps": rows, "cycle_time_s": round(plan.duration, 2),
                     "status": plan.level, "gripper": grippers.describe(cell.get(rid).params)}
            if self.runner is not None:
                loads = [e for e in self.runner.log if e.robot == rid and e.load_pct is not None]
                if loads:
                    worst = max(loads, key=lambda e: e.load_pct)
                    entry["peak_grip_load_pct"] = worst.load_pct
                    entry["peak_grip_load_limit"] = worst.load_what
            if n_place and plan.duration > 0:
                entry["places_per_hour"] = round(3600 * n_place / plan.duration)
            out["robots"].append(entry)
        if self.runner is not None:
            out["sim_time_s"] = round(self.runner.t, 2)
            out["events"] = [e.to_dict() for e in self.runner.log]
            out["missed_picks"] = sum(1 for e in self.runner.log if e.kind == "missed")
            out["dropped_parts"] = [e.part for e in self.runner.log if e.kind == "dropped"]
        rows, knocked = [], []
        handled = {e.part for e in (self.runner.log if self.runner else []) if e.part}
        for o in cell.objects.values():
            if parts.is_part(o) and o.id in eng.info.body_of:
                p, _ = eng.object_world_pose(o.id)
                moved = float(np.linalg.norm(p - np.array(o.pose.pos)))
                rows.append({"id": o.id, "name": o.name, "pos_mm": [round(float(v) * 1000, 1) for v in p],
                              "moved_mm": round(moved * 1000, 1)})
                if moved > KNOCK_M and o.id not in handled:
                    knocked.append(o.id)
        out["parts"] = rows
        if self.runner is not None:
            # parts nobody picked that still moved: something bumped them (arm, tool or a carried part)
            out["knocked_parts"] = knocked
        return out

    def knocked(self) -> list[str]:
        return self.report().get("knocked_parts", [])
