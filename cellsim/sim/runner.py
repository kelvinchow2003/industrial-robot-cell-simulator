"""
Runs the robots' programs inside the physics.

Each physics step the runner puts every robot on its planned trajectory and
fires grip / release events on time. A grip only takes hold if a part is
really where the gripper closes *in the simulation* (and fits it) — if physics
knocked it away, the pick fails and the report says so. In physical grasp mode
a part can also slip out on the way: the release then reports it as dropped.
What happens to parts after release (settling, stacking, tipping) is pure physics.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import grippers as G
from . import parts
from .engine import Engine
from .planner import Plan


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

    def to_dict(self) -> dict:
        return {"t_s": round(self.t, 3), "robot": self.robot, "event": self.kind, "step": self.step,
                **({"part": self.part} if self.part else {}), **({"why": self.why} if self.why else {}),
                **({"grip_load_pct": self.load_pct, "grip_load_limit": self.load_what}
                   if self.load_pct is not None else {})}


@dataclass
class ProgramRunner:
    engine: Engine
    plans: dict[str, Plan]
    t0: float = 0.0                         # sim time the run started at
    log: list[RunEvent] = field(default_factory=list)
    _next: dict[str, int] = field(default_factory=dict)
    _holding: dict[str, str] = field(default_factory=dict)
    _sid: dict[str, str] = field(default_factory=dict)        # last grip step per robot

    def __post_init__(self) -> None:
        self.t0 = self.engine.time
        self._next = {rid: 0 for rid in self.plans}

    @property
    def t(self) -> float:
        return self.engine.time - self.t0

    @property
    def duration(self) -> float:
        return max((p.duration for p in self.plans.values()), default=0.0)

    @property
    def done(self) -> bool:
        return self.t >= self.duration

    def __call__(self, engine: Engine) -> None:
        """Per-physics-step control callback (see ``Engine.step``)."""
        t = engine.time - self.t0
        while engine.drops:                               # physical grips that let go last step
            _, rid, part, why = engine.drops.pop(0)
            if self._holding.get(rid) == part:
                del self._holding[rid]
            self.log.append(RunEvent(t, rid, "dropped", self._sid.get(rid, ""), part,
                                     f"{self._name(part)} {why}"))
        for rid, plan in self.plans.items():
            if rid not in engine._qadr:
                continue
            q, qd = plan.at(t)
            engine.set_robot_joints(rid, q, qd)
            i = self._next[rid]
            while i < len(plan.events) and plan.events[i][0] <= t:
                _, kind, sid = plan.events[i]
                self._fire(rid, kind, sid, t)
                i += 1
            self._next[rid] = i

    def _fire(self, rid: str, kind: str, sid: str, t: float) -> None:
        eng = self.engine
        if kind == "release":
            held = eng.gripped(rid)
            self._holding.pop(rid, None)
            load, what = eng.grip_load(rid)
            eng.release(rid)
            ev = RunEvent(t, rid, "release", sid, held[0] if held else None)
            if held:
                ev.load_pct, ev.load_what = round(load * 100), what
            self.log.append(ev)
            return
        self._sid[rid] = sid
        part, width, why = self._part_at_gripper(rid)
        eng.grip(rid, part, width)
        if part is None:
            self.log.append(RunEvent(t, rid, "missed", sid, why=why))
            return
        self._holding[rid] = part
        self.log.append(RunEvent(t, rid, "grip", sid, part))

    def _name(self, oid: str) -> str:
        o = self.engine.cell.objects.get(oid)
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
            obj = eng.cell.objects.get(part)
            if obj is None:
                continue
            pos, quat = eng.object_world_pose(part)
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
            width = G.close_width(g, eng.cell.objects[best], tool_y[:2])
        return best, width, ""
