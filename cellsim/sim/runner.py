"""
Runs the robots' programs inside the physics.

Each physics step the runner puts every robot on its planned trajectory and
fires grip / release events on time. A grip only takes hold if a part is
really where the gripper closes *in the simulation* (and fits it) — if physics
knocked it away, the pick fails and the report says so. In physical grasp mode
a part can also slip out on the way: the release then reports it as dropped.
What happens to parts after release (settling, stacking, tipping) is pure physics.

Every robot has its own **clock** along its plan. It runs with the simulation,
except at a "need" event: picking from a conveyor, the robot waits above the
end stop until the photo-eye sees a part — so a slow belt shows up as waiting
time, as it would on the real cell.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import grippers as G
from .engine import Engine
from .planner import Plan

#: give up waiting for a conveyor after this long (s) and carry on (the pick then misses)
FEED_TIMEOUT = 20.0


@dataclass
class RunEvent:
    t: float
    robot: str
    kind: str              # grip | release | missed | dropped
    step: str
    part: str | None = None
    why: str = ""
    load_pct: int | None = None      # release: peak grip load while carrying (% of what it can hold)
    load_what: str = ""
    box: int | None = None           # palletize: which box (0-based)

    def to_dict(self) -> dict:
        return {"t_s": round(self.t, 3), "robot": self.robot, "event": self.kind, "step": self.step,
                **({"box": self.box + 1} if self.box is not None else {}),
                **({"part": self.part} if self.part else {}), **({"why": self.why} if self.why else {}),
                **({"grip_load_pct": self.load_pct, "grip_load_limit": self.load_what}
                   if self.load_pct is not None else {})}


@dataclass
class ProgramRunner:
    engine: Engine
    plans: dict[str, Plan]
    t0: float = 0.0                         # sim time the run started at
    log: list[RunEvent] = field(default_factory=list)
    #: (step id, box index, part id, run time) of every palletized box released
    placed: list[tuple] = field(default_factory=list)
    _next: dict[str, int] = field(default_factory=dict)
    _clock: dict[str, float] = field(default_factory=dict)        # each robot's time along its plan
    _waited: dict[str, float] = field(default_factory=dict)
    _wait_from: dict[str, float] = field(default_factory=dict)
    _holding: dict[str, str] = field(default_factory=dict)
    _sid: dict[str, str] = field(default_factory=dict)        # last grip step per robot
    _box: dict[str, int | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.t0 = self.engine.time
        self._next = {rid: 0 for rid in self.plans}
        self._clock = {rid: 0.0 for rid in self.plans}
        self._waited = {rid: 0.0 for rid in self.plans}

    @property
    def t(self) -> float:
        return self.engine.time - self.t0

    @property
    def duration(self) -> float:
        """When the last robot will finish (run time): its plan plus the time it waited."""
        return max((p.duration + self._waited[r] for r, p in self.plans.items()), default=0.0)

    @property
    def done(self) -> bool:
        return all(self._clock[r] >= p.duration for r, p in self.plans.items())

    def clock(self, rid: str) -> float:
        return self._clock.get(rid, 0.0)

    def waiting(self, rid: str) -> bool:
        return rid in self._wait_from

    def waited(self, rid: str) -> float:
        return self._waited.get(rid, 0.0)

    def __call__(self, engine: Engine) -> None:
        """Per-physics-step control callback (see ``Engine.step``)."""
        t = engine.time - self.t0
        dt = engine.model.opt.timestep
        while engine.drops:                               # physical / contact grips that let go last step
            _, rid, part, why, *kind = engine.drops.pop(0)
            if self._holding.get(rid) == part:
                del self._holding[rid]
            kind = kind[0] if kind else "dropped"
            if kind == "missed":                          # contact mode: the grip never took hold
                self.log = [e for e in self.log if not (e.kind == "grip" and e.robot == rid and e.part == part
                                                        and e.step == self._sid.get(rid))]
                why = f"Closed on {self._name(part)} but {why}"
            else:
                why = f"{self._name(part)} {why}"
            self.log.append(RunEvent(t, rid, kind, self._sid.get(rid, ""), part, why, box=self._box.get(rid)))
        for rid, plan in self.plans.items():
            if rid not in engine._qadr:
                continue
            c = self._clock[rid]
            hold = False
            i = self._next[rid]
            while i < len(plan.events) and plan.events[i][0] <= c:
                te, kind, sid, extra = plan.events[i]
                if kind == "need":
                    if engine.feed_ready(extra) is None:
                        start = self._wait_from.setdefault(rid, t)
                        if t - start < FEED_TIMEOUT:
                            hold, c = True, te
                            break
                        conv = engine.cell.objects.get(extra)
                        self.log.append(RunEvent(t, rid, "missed", sid,
                                                 why=f"No part reached the end of "
                                                     f"{conv.name if conv else extra} in {FEED_TIMEOUT:g} s"))
                    self._wait_from.pop(rid, None)
                else:
                    self._fire(rid, kind, sid, extra, t)
                i += 1
            self._next[rid] = i
            q, qd = plan.at(c)
            engine.set_robot_joints(rid, q, np.zeros_like(q) if hold else qd)
            if hold:
                self._clock[rid] = c
                self._waited[rid] += dt
            else:
                self._clock[rid] = c + dt

    def _fire(self, rid: str, kind: str, sid: str, box, t: float) -> None:
        eng = self.engine
        if kind == "release":
            held = eng.gripped(rid)
            self._holding.pop(rid, None)
            load, what = eng.grip_load(rid)
            eng.release(rid)
            ev = RunEvent(t, rid, "release", sid, held[0] if held else None, box=box)
            if held:
                ev.load_pct, ev.load_what = round(load * 100), what
                if box is not None:
                    self.placed.append((sid, box, held[0], t))
            self.log.append(ev)
            return
        self._sid[rid], self._box[rid] = sid, box
        part, width, why = self._part_at_gripper(rid)
        eng.grip(rid, part, width)
        if part is None:
            self.log.append(RunEvent(t, rid, "missed", sid, why=why, box=box))
            return
        self._holding[rid] = part
        self.log.append(RunEvent(t, rid, "grip", sid, part, box=box))

    def _name(self, oid: str) -> str:
        o = self.engine.part_obj(oid)
        return o.name if o else oid

    def _part_at_gripper(self, rid: str) -> tuple[str | None, float | None, str]:
        """The movable part the gripper closes on in the live sim, the finger opening
        for it, and (if none) why not."""
        eng = self.engine
        g = eng.gripper(rid)
        p, Rt = eng.tcp_pose(rid)
        best, best_d, why = None, np.inf, ""
        for (r, part), _eq in eng._weld.items():
            if r != rid:
                continue
            obj = eng.part_obj(part)
            if obj is None:
                continue
            pos, quat = eng.object_world_pose(part)
            if np.linalg.norm(pos - p) > 2.0:
                continue                      # far away (or parked under the floor)
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, quat)
            R = R.reshape(3, 3)
            local = R.T @ (p - pos)
            if not G.grasp_ok(g, obj, local):
                continue
            tool_y = R.T @ Rt[:, 1]
            reason = G.cant_grip(g, obj, tool_y[:2])
            if reason:
                why = reason
                continue
            d = float(np.linalg.norm(local - np.array(G.grasp_point(g, obj))))
            if d < best_d:
                best, best_d = part, d
        if best is None:
            return None, None, why or "Nothing under the gripper"
        width = None
        if g.type != "vacuum":
            pos, quat = eng.object_world_pose(best)
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, quat)
            tool_y = R.reshape(3, 3).T @ Rt[:, 1]
            width = G.close_width(g, eng.part_obj(best), tool_y[:2])
        return best, width, ""
