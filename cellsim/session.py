"""
A Session ties one Cell, its CommandStack and its Engine together.

Both the desktop app and the headless MCP backend use this class, so the
"command -> rebuild or pose-sync" rule lives in exactly one place — and so do
running the programs (play / pause / seek / step) and the run report.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .sim import conveyor, grippers, parts, planner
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
        self.live = None          # a Depalletize card running closed loop (sim/depal.Live)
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
        self.live = None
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
        self.runner, self.playing, self.live = None, False, None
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
        if self.live is not None:
            return self.live.t
        return self.runner.t if self.runner else 0.0

    @property
    def run_length(self) -> float:
        """How long this run lasts: the cycle, plus any time robots wait for conveyors."""
        if self.live is not None:
            return self.live.t
        return max(self.cycle_time, self.runner.duration if self.runner else 0.0)

    # ---- running ----------------------------------------------------------------
    def _check_pools(self) -> None:
        """Programs changed how many parts a conveyor must bring: rebuild with the right pool."""
        for cid, ps in self.engine.info.feeds.items():
            conv = self.cell.objects.get(cid)
            if conv is not None and len(ps) != conveyor.pool_size(self.cell, conv):
                self.rebuild()
                return

    def depal_card(self) -> tuple[str, dict] | None:
        """(robot, step) of the first Depalletize card in any program, if there is one."""
        for rid, prog in self.cell.programs.items():
            for st in prog.get("steps", []):
                if st.get("type") == "depalletize":
                    return rid, st
        return None

    def track_card(self) -> tuple[str, dict] | None:
        """(robot, step) of the first moving-parts card (sim/tracking.py), if there is one."""
        for rid, prog in self.cell.programs.items():
            for st in prog.get("steps", []):
                if st.get("type") == "track_pick":
                    return rid, st
        return None

    def live_card(self) -> tuple[str, dict] | None:
        """A card that runs closed loop (decides as it goes): Depalletize or moving parts."""
        return self.depal_card() or self.track_card()

    def start_run(self) -> None:
        """Back to t = 0 and start every robot's program (physics on)."""
        self._check_pools()
        self.engine.reset()
        self.runner = ProgramRunner(self.engine, self.plans())
        self.live = None
        card = self.depal_card()
        if card is not None:                    # closed loop: looks before every pick (sim/depal.py)
            from .sim import depal
            if depal.check(self.cell, *card) is None:
                self.live = depal.Live(self, *card)
        elif self.track_card() is not None:     # moving parts: every pick decided from the camera
            from .sim import tracking
            card = self.track_card()
            if tracking.check(self.cell, *card) is None:
                self.live = tracking.Live(self, *card)
        self.playing = True

    def knock(self, speed: float | None = None, angle: float | None = None, from_layer: int | None = None) -> dict:
        """Shove the stack while a Depalletize card runs (or now, between runs)."""
        if self.live is not None and not self.live.done:
            self.live.knock(speed, angle, from_layer)
            return {"knocked": True, "while": "running"}
        card = self.depal_card()
        if card is None:
            raise ValueError("Knocking is for a Depalletize card's stack — add one first")
        from .sim import depal
        task = depal.task_from_cell(self.cell, *card)
        pushed = depal.knock(self.engine, task, speed, angle, from_layer)
        return {"knocked": bool(pushed), "boxes": pushed}

    def play(self) -> None:
        if (self.runner is None and self.live is None) or self.finished:
            self.start_run()
        self.playing = True

    def pause(self) -> None:
        self.playing = False

    @property
    def finished(self) -> bool:
        if self.live is not None:
            return self.live.done
        return self.runner is not None and self.runner.t >= self.runner.duration + SETTLE_S

    def tick(self, wall_dt: float) -> None:
        """Advance physics by wall-clock time, independent of the frame rate
        (capped so a stall never triggers a huge catch-up burst)."""
        if not self.playing:
            return
        if self.live is not None:
            self.live.tick(min(wall_dt, 0.1) * self.speed)
        else:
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
        if self.live_card() is not None:           # closed loop: re-run it from the start up to t
            self.start_run()
            if self.live is not None:
                while self.live.t < t - 1e-9 and not self.live.done:
                    self.live.tick(min(t - self.live.t, 0.25))
            self.playing = playing
            return
        self._check_pools()
        self.engine.reset()
        self.runner = ProgramRunner(self.engine, self.plans())
        while t > self.runner.t + 1e-9 and not self.finished:
            self.engine.step(min(t - self.runner.t, 1.0), control=self.runner)
        self.playing = playing

    def step_to_next(self) -> str | None:
        """Run to the end of the current program step (of the longest program) and pause.
        A running Depalletize card: to the end of the current pick."""
        if self.live_card() is not None:
            if self.live is None or self.live.done:
                self.start_run()
            if self.live is not None:
                def progress():
                    r = self.live.ep.result
                    return len(r.looks) if hasattr(r, "looks") else sum(p.outcome not in ("not seen", "not attempted")
                                                                        for p in r.parts)
                n = progress()
                t_end = self.live.t + 120.0
                while not self.live.done and progress() == n and self.live.t < t_end:
                    self.live.tick(0.25)
            self.playing = False
            return None
        if self.runner is None or self.finished:
            self._check_pools()
            self.engine.reset()
            self.runner = ProgramRunner(self.engine, self.plans())
        plans = self.plans()
        if not plans:
            return None
        rid = max(plans, key=lambda r: plans[r].duration)      # the longest program sets the pace
        c = self.runner.clock(rid)
        ends = sorted({sp.t1 for sp in plans[rid].steps if sp.t1 > c + 1e-3})
        if not ends:
            self.playing = False
            return None
        guard = self.runner.t + ends[0] - c + 60.0
        while self.runner.clock(rid) < ends[0] - 1e-6 and self.runner.t < guard:
            self.engine.step(min(max(ends[0] - self.runner.clock(rid), 0.002), 0.5), control=self.runner)
        self.playing = False
        return next((sp.id for sp in plans[rid].steps if abs(sp.t1 - ends[0]) < 1e-6), None)

    def reset(self) -> None:
        self.engine.reset()
        self.runner = None
        self.live = None

    def run_headless(self, extra: float = SETTLE_S) -> dict:
        """Run every program from the start to the end (plus settling) and report."""
        self.start_run()
        if self.live is not None:
            self.live.run_all()
            self.playing = False
            return self.report()
        guard = self.cycle_time * 3 + 120.0
        while not self.runner.done and self.runner.t < guard:
            self.engine.step(max(min(self.runner.duration - self.runner.t, 2.0), 0.05), control=self.runner)
        self.engine.step(extra, control=self.runner)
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
            n_place = plan.places
            entry = {"robot": rid, "steps": rows, "cycle_time_s": round(plan.duration, 2),
                     "status": plan.level, "gripper": grippers.describe(cell.get(rid).params)}
            if self.runner is not None and self.runner.waited(rid) > 0.05:
                entry["waited_for_parts_s"] = round(self.runner.waited(rid), 1)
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
            out["run_time_s"] = round(self.runner.duration, 2)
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
        fed = eng.fed()
        if fed:
            out["parts_fed"] = {cid: sum(1 for p in fed if conveyor.owner(p) == cid) for cid in eng.info.feeds}
        pallets = self._pallet_report()
        if pallets:
            out["pallets"] = pallets
        if self.live is not None:
            out["depalletize" if self.depal_card() is not None else "moving_parts"] = self.live.status()
        elif self.runner is not None:
            # parts nobody picked that still moved: something bumped them (arm, tool or a carried part)
            out["knocked_parts"] = knocked
        return out

    def _pallet_report(self) -> list[dict]:
        """Per Palletize card: how many boxes went on, boxes per hour, and every box that
        didn't end up where it should — with what to change."""
        from .sim import pallet_pattern as pp
        out = []
        placed = {(sid, box): (part, t) for sid, box, part, t in (self.runner.placed if self.runner else [])}
        for rid, plan in self.plans().items():
            steps = {s["id"]: s for s in (P.program_of(self.cell, rid) or {}).get("steps", [])}
            for sp in plan.steps:
                if sp.type != "palletize" or not sp.boxes:
                    continue
                st = steps[sp.id]
                spec = {**pp.DEFAULT_SPEC, **(st.get("pattern") or {})}
                pal = self.cell.objects.get(st.get("pallet"))
                entry = {"step": sp.id, "robot": rid, "pallet": st.get("pallet"),
                         "pattern": spec.get("pattern"), "layers": int(spec.get("layers", 1)),
                         "boxes_planned": len(sp.boxes), "boxes_skipped": sum(b.level == planner.BAD for b in sp.boxes)}
                if self.runner is not None:
                    problems = []
                    done = [(b, placed[(sp.id, b.index)]) for b in sp.boxes if (sp.id, b.index) in placed]
                    entry["boxes_placed"] = len(done)
                    if done:
                        t_last = max(t for _, (_, t) in done)
                        if t_last > 0:
                            entry["boxes_per_hour"] = round(3600 * len(done) / max(t_last, 1e-3))
                    for b, (part, _) in done:
                        why = self._box_problem(b, part, st, spec, pal)
                        if why:
                            problems.append({"box": b.index + 1, "layer": b.layer + 1, "part": part, **why})
                    entry["stable"] = not any(p["problem"] in ("fell", "tipped") for p in problems)
                    entry["problems"] = problems[:20]
                    if len(problems) > 20:
                        entry["more_problems"] = len(problems) - 20
                out.append(entry)
        return out

    def _box_problem(self, b, part: str, step: dict, spec: dict, pal) -> dict | None:
        """Where box ``b`` ended up vs where it should be; None = within 15 mm and 3°."""
        eng = self.engine
        p, quat = eng.object_world_pose(part)
        R = np.zeros(9)
        import mujoco
        mujoco.mju_quat2Mat(R, quat)
        R = R.reshape(3, 3)
        T = b.T_part
        off = p - T[:3, 3]
        tilt = float(np.degrees(np.arccos(np.clip(R[:, 2] @ np.array([0, 0, 1.0]), -1, 1))))
        horiz = float(np.linalg.norm(off[:2]))
        obj = eng.part_obj(part)
        h = float(obj.params["size"][2]) if obj else 0.2
        if off[2] < -h / 2 or tilt > 45:
            kind = "fell"
        elif tilt > 6:
            kind = "tipped"
        elif horiz > 0.015 or abs(off[2]) > 0.015:
            kind = "shifted"
        else:
            return None
        gap = float(spec.get("gap", 0.004))
        dropped = kind == "fell" and tilt < 10           # level, just lower: nothing was under it
        if dropped:
            fix = "nothing held it up there — every box needs one under it on the layer below"
        elif kind in ("fell", "tipped") and b.layer > 0:
            fix = "it isn't well supported by the layer below — use interlock or column, less overhang"
        elif kind in ("fell", "tipped"):
            fix = "check it isn't hanging over the pallet edge; slow the program down"
        elif gap < 0.004:
            fix = f"boxes are only {gap * 1000:.0f} mm apart and push each other — use a 5 mm gap"
        else:
            fix = "a neighbour pushed it — slow down, or add a few mm to the gap"
        desc = {"fell": (f"dropped {abs(off[2]) * 1000:.0f} mm" if dropped else
                         f"fell off (ended {abs(off[2]) * 1000:.0f} mm lower)"),
                "tipped": f"tipped {tilt:.0f}°", "shifted": f"is {max(horiz, abs(off[2])) * 1000:.0f} mm off"}[kind]
        return {"problem": kind, "what": f"Box {b.index + 1} (layer {b.layer + 1}) {desc}", "fix": fix,
                "offset_mm": [round(float(v) * 1000) for v in off], "tilt_deg": round(tilt, 1)}

    def knocked(self) -> list[str]:
        return self.report().get("knocked_parts", [])
