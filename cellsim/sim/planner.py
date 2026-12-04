"""
Turn a robot's program into a timed joint trajectory — and explain, in plain
English, every step that can't be done.

* :func:`reach_check` answers "can the tool go here?" with green / amber / red
  and a one-line reason. The UI calls it on every mouse move while you drag
  the tool (warm-started IK, ~1 ms), so it must stay cheap.
* :func:`plan_program` walks the steps: free moves are joint-space (quintic,
  limited by the arm's joint speeds), straight moves are Cartesian with IK at
  every sample, pick / place add a grip / release event and a short dwell.
  The result is sampled every ``DT`` seconds — the runner just interpolates.
* :func:`to_urscript` writes the same program for a real controller.

Uses the UR kinematics ported from UR GUI Simulator (``cellsim.core``), which
match the MuJoCo models to 0.1 mm. Qt- and MuJoCo-free.
"""
from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass, field

import numpy as np

from ..core import singularity
from ..core.kinematics import Kinematics, matrix_to_pose, matrix_to_rotvec, rotvec_to_matrix
from ..core.ur_models import get_model
from . import program as P
from .cell import Cell
from . import grippers as G
from .library import ROBOTS

DT = 0.02                    # trajectory sample period (s)
GRIP_DWELL = 0.3             # vacuum build-up / release time (s)
JOINT_ACCEL = 4.0            # rad/s² at 100 % speed
LINEAR_SPEED = 1.0           # m/s at 100 % speed
LINEAR_ACCEL = 2.0           # m/s²
APPROACH_SPEED = 0.25        # m/s cap for the last few cm of a pick / place
SLOW_ZONE = 0.08             # ...which is this long; above it a pick / place moves at full speed
ROT_SPEED = 2.0              # rad/s for tool re-orientation in straight moves
GRASP_TOL = 0.02             # how far the tool may be from a part's top and still grip it (m)
CLEARANCE = 0.05             # a carried part passes at least this far above its neighbours (m)
TOUCH = 0.005                # overlaps smaller than this are resting contact, not a hit (m)

OK, WARN, BAD = "ok", "warn", "bad"
_RANK = {OK: 0, WARN: 1, BAD: 2}

#: Amber when closer than these to a singularity; red within the stock limits.
_WARN_LIMITS = singularity.SingularityLimits(wrist_deg=12.0, elbow_deg=8.0, shoulder_mm=150.0, sigma_min=0.05)
_BAD_LIMITS = singularity.SingularityLimits(wrist_deg=3.0, elbow_deg=1.5, shoulder_mm=40.0, sigma_min=0.01)


# --------------------------------------------------------------------------- kinematics per robot
_KIN: dict[str, Kinematics] = {}


def kinematics(cell: Cell, rid: str) -> Kinematics:
    """Kinematics for robot ``rid`` with its world base pose and the tool's TCP set.
    (Instances are cached per model and re-based on every call.)"""
    obj = cell.get(rid)
    entry = ROBOTS[obj.params["model"]]
    kin = _KIN.get(entry.model)
    if kin is None:
        kin = _KIN[entry.model] = Kinematics(get_model(entry.core_model))
    kin.set_base_pose(P.object_frame(obj))
    kin.set_tcp(G.tcp_offset(obj.params))
    return kin


def tool_length(params: dict) -> float:
    """Flange-to-TCP distance of the robot's gripper (m)."""
    return G.of_robot(params).length


def start_q(cell: Cell, rid: str) -> np.ndarray:
    obj = cell.get(rid)
    q = obj.params.get("q")
    return np.array(q if q is not None else ROBOTS[obj.params["model"]].home, float)


def tcp_world(cell: Cell, rid: str, q=None) -> np.ndarray:
    kin = kinematics(cell, rid)
    return kin.forward(start_q(cell, rid) if q is None else np.asarray(q, float))


def _unwrap(q: np.ndarray, ref: np.ndarray, kin: Kinematics) -> np.ndarray:
    """Pick the 2π-equivalent of each joint closest to ``ref`` that is still in limits
    (IK wraps to (-π, π]; a path must not jump a full turn between samples)."""
    out = q.copy()
    for j in range(len(q)):
        cand = ref[j] + math.remainder(q[j] - ref[j], 2 * math.pi)
        if kin.q_min[j] <= cand <= kin.q_max[j]:
            out[j] = cand
    return out


def _pose_vec(T: np.ndarray) -> np.ndarray:
    return matrix_to_pose(T)


# --------------------------------------------------------------------------- reach
@dataclass
class Reach:
    level: str                       # ok | warn | bad
    reason: str = ""
    q: np.ndarray | None = None

    @property
    def ok(self) -> bool:
        return self.level != BAD


def _shoulder(kin: Kinematics) -> np.ndarray:
    return kin.fk_frames(np.zeros(kin.dof))[2][:3, 3]


def _assess(kin: Kinematics, q: np.ndarray, T: np.ndarray, reach_m: float) -> Reach:
    hit = singularity.check(kin, q, _BAD_LIMITS)
    if hit is not None:
        return Reach(BAD, f"Singular pose — {_plain_sing(hit)}", q)
    hit = singularity.check(kin, q, _WARN_LIMITS)
    if hit is not None:
        return Reach(WARN, f"Close to a singularity — {_plain_sing(hit)}", q)
    if _back_reach(kin, q) > 0:
        return Reach(WARN, "The arm has to reach back over itself here — bring the target closer to the robot", q)
    flange = T[:3, 3] - T[:3, 2] * kin._tcp[2, 3]
    stretch = np.linalg.norm(flange - _shoulder(kin)) / reach_m
    if stretch > 0.93:
        return Reach(WARN, "Near the edge of the robot's reach", q)
    return Reach(OK, "Reachable", q)


def _plain_sing(hit: singularity.SingularityHit) -> str:
    return {singularity.WRIST: "the wrist is lined up; turn the tool a little",
            singularity.ELBOW: "the arm is almost straight; bring the target closer",
            singularity.SHOULDER: "the tool is right above the base; move it further out",
            }.get(hit.kind, "the arm has little freedom here; move the target")


def _seeds(kin: Kinematics, T: np.ndarray, prefer: np.ndarray, home: np.ndarray) -> list[np.ndarray]:
    """Starting guesses for IK: the current pose first (continuity), then home and
    home turned to face the target (most far moves need joint 1 swung round)."""
    base = kin.base_pose()
    local = np.linalg.inv(base) @ T
    h_tcp = np.linalg.inv(base) @ kin.forward(home)
    turn = math.atan2(local[1, 3], local[0, 3]) - math.atan2(h_tcp[1, 3], h_tcp[0, 3])
    faced = home.copy()
    faced[0] = home[0] + math.remainder(turn, 2 * math.pi)
    faced_p = faced.copy()
    faced_p[0] = prefer[0] + math.remainder(faced[0] - prefer[0], 2 * math.pi)
    if not getattr(kin, "is_ur", True):
        # joint 1 of an FR3 stops at ±157°: turning "the other way round" is out of range there
        for s_ in (faced, faced_p):
            s_[0] = float(np.clip(s_[0], kin.q_min[0], kin.q_max[0]))
    return [prefer, faced_p, faced, home]


#: shoulder-lift band (rad) of a normal "reach forward" posture: from straight up and back a bit
#: (-155°) to a little below horizontal forward (+20°); outside it the arm reaches back over itself
_SHOULDER_BAND = (math.radians(-155), math.radians(20))
#: the same on a Franka FR3, whose joint 2 is 0 with the upper arm straight up and positive leaning
#: forward: leaning back more than ~50° is reaching back over itself
_SHOULDER_BAND_FR3 = (math.radians(-50), math.radians(105))

#: IK cost weights per joint (continuity): big joints cost more to swing
_WEIGHTS = {6: [1.5, 1.2, 1.0, 0.6, 0.6, 0.3], 7: [1.5, 1.2, 1.0, 1.0, 0.6, 0.6, 0.3]}


def _band(kin) -> tuple[float, float]:
    return _SHOULDER_BAND if getattr(kin, "is_ur", True) else _SHOULDER_BAND_FR3


def _back_reach(kin, q) -> float:
    """How far (rad) the shoulder is outside the normal reach-forward band (0 = inside)."""
    lo, hi = _band(kin)
    a = math.remainder(float(q[1]) - (lo + hi) / 2, 2 * math.pi)
    return max(0.0, abs(a) - (hi - lo) / 2)


#: a posture within this much (rad) of the band's edge costs extra: a short move from there (the
#: descent to a pick) tips it over into reaching back, where the upper arm sweeps the table
_EDGE = math.radians(18)


def _band_margin(kin, q) -> float:
    """How far (rad) the shoulder is inside the reach-forward band (0 = on or past its edge)."""
    lo, hi = _band(kin)
    a = math.remainder(float(q[1]) - (lo + hi) / 2, 2 * math.pi)
    return max(0.0, (hi - lo) / 2 - abs(a))


def _wrist_healthy(kin, q) -> bool:
    """Well away from a wrist singularity (UR: joint 5 > 15° from 0; others: a dexterous Jacobian)."""
    if getattr(kin, "is_ur", True):
        return singularity.wrist_margin(q) > 15
    return singularity.sigma_min(kin, q) > 0.08


def solve(kin: Kinematics, T: np.ndarray, prefer: np.ndarray, home: np.ndarray,
          max_iter: int = 120, quick: bool = False) -> np.ndarray | None:
    """Joint solution for world tool pose ``T`` near ``prefer``, or None."""
    target = _pose_vec(T)
    best, best_cost = None, math.inf
    for k, seed in enumerate(_seeds(kin, T, prefer, home)):
        res = kin.inverse(target, q_init=seed, max_iter=max_iter)
        if not res.success:
            continue
        q = _unwrap(res.q, prefer, kin)
        if not kin.in_limits(q):
            continue
        # continuity first; a little bonus for dexterity
        cost = float(np.sum(np.abs(q - prefer) * _WEIGHTS.get(len(q), 1.0)))
        cost -= 2.0 * min(singularity.sigma_min(kin, q), 0.2)
        # avoid reaching back over the shoulder (upper arm past horizontal): it sweeps the
        # whole cell and is never how a UR is taught
        back = _back_reach(kin, q)
        cost += 4.0 + 10.0 * back if back > 0 else 8.0 * max(0.0, _EDGE - _band_margin(kin, q))
        if cost < best_cost:
            best, best_cost = q, cost
        if k == 0 and (quick or (np.max(np.abs(q - prefer)) < 0.8 and _wrist_healthy(kin, q)
                                 and _band_margin(kin, q) >= _EDGE)):
            break                     # the warm start landed nearby on a healthy branch: take it
    return best


def _precheck(cell: Cell, rid: str, kin: Kinematics, T: np.ndarray) -> Reach | None:
    """Cheap reasons a pose is impossible, before any IK."""
    obj = cell.get(rid)
    entry = ROBOTS[obj.params["model"]]
    if T[2, 3] < 0.005:
        return Reach(BAD, "Below the floor")
    flange = T[:3, 3] - T[:3, 2] * tool_length(obj.params)
    d = float(np.linalg.norm(flange - _shoulder(kin)))
    if d > entry.reach_m + 0.02:
        return Reach(BAD, f"Out of reach — {(d - entry.reach_m) * 1000:.0f} mm too far for the {entry.model}")
    base_xy = np.linalg.norm(T[:2, 3] - kin.base_pose()[:2, 3])
    if base_xy < 0.12 and T[2, 3] < kin.base_pose()[2, 3] + 0.25:
        return Reach(BAD, "Inside the robot's own base")
    return None


def reach_check(cell: Cell, rid: str, T: np.ndarray, prefer=None, quick: bool = False) -> Reach:
    """Can robot ``rid`` put its tool at world pose ``T``? Green / amber / red + why."""
    obj = cell.get(rid)
    entry = ROBOTS[obj.params["model"]]
    kin = kinematics(cell, rid)
    home = np.array(entry.home, float)
    prefer = start_q(cell, rid) if prefer is None else np.asarray(prefer, float)
    early = _precheck(cell, rid, kin, T)
    if early is not None:
        return early
    q = solve(kin, T, prefer, home, max_iter=60 if quick else 120, quick=quick)
    if q is None:
        return Reach(BAD, "Can't reach this spot with the tool pointing this way")
    return _assess(kin, q, T, entry.reach_m)


# --------------------------------------------------------------------------- trajectory
@dataclass
class BoxPlan:
    """One box of a Palletize card."""
    index: int
    layer: int
    level: str = OK
    reason: str = ""
    T_part: np.ndarray | None = None     # world pose the box should end up in (its frame: bottom centre)
    t0: float = 0.0
    t1: float = 0.0
    #: (step kind, motion, world tool pose, joints) of every waypoint — for URScript
    moves: list = field(default_factory=list)

    @property
    def title(self) -> str:
        return f"Box {self.index + 1} (layer {self.layer + 1})"


@dataclass
class StepPlan:
    id: str
    type: str
    level: str = OK
    reason: str = ""
    T: np.ndarray | None = None          # world tool pose of the waypoint
    q: np.ndarray | None = None
    t0: float = 0.0
    t1: float = 0.0
    boxes: list[BoxPlan] = field(default_factory=list)      # palletize only


@dataclass
class Plan:
    robot: str
    steps: list[StepPlan] = field(default_factory=list)
    times: np.ndarray = field(default_factory=lambda: np.zeros(1))
    q: np.ndarray = field(default_factory=lambda: np.zeros((1, 6)))     # (samples, joints)
    #: (time, kind, step id, extra): kind "grip" / "release" (extra = box index or None),
    #: "need" (extra = conveyor id: wait here until its photo-eye sees a part)
    events: list[tuple[float, str, str, object]] = field(default_factory=list)
    picks: int = 0

    @property
    def duration(self) -> float:
        return float(self.times[-1])

    @property
    def level(self) -> str:
        return max((s.level for s in self.steps), key=_RANK.get, default=OK)

    @property
    def places(self) -> int:
        """Parts put down per cycle (place steps + palletized boxes)."""
        return sum(len(s.boxes) if s.type == "palletize" else s.type == "place" for s in self.steps)

    def step(self, sid: str) -> StepPlan | None:
        return next((s for s in self.steps if s.id == sid), None)

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Joint position and velocity at time t (clamped to the ends)."""
        times, q = self.times, self.q
        if len(times) < 2 or t <= times[0]:
            return q[0].copy(), np.zeros(q.shape[1])
        if t >= times[-1]:
            return q[-1].copy(), np.zeros(q.shape[1])
        i = int(np.searchsorted(times, t, side="right")) - 1
        h = times[i + 1] - times[i]
        a = (t - times[i]) / h
        return q[i] + a * (q[i + 1] - q[i]), (q[i + 1] - q[i]) / h

    def active_step(self, t: float) -> str | None:
        for s in self.steps:
            if s.t0 <= t < s.t1:
                return s.id
        return None

    def tcp_path(self, kin: Kinematics, every: int = 2) -> np.ndarray:
        return np.array([kin.forward(q)[:3, 3] for q in self.q[::every]])


def _trap_time(d: float, v: float, a: float) -> float:
    """Duration of a rest-to-rest trapezoidal move (triangular when short)."""
    if d <= 0:
        return 0.0
    if d <= v * v / a:
        return 2.0 * math.sqrt(d / a)
    return d / v + v / a


def _profile(d: float, v: float, a: float) -> tuple[float, float]:
    """(duration, fraction of it spent accelerating) for distance d at speed v / accel a."""
    T = _trap_time(d, v, a)
    if T <= 0:
        return 0.0, 0.5
    return T, min(v / a, T / 2) / T


def _trap_s(n: int, acc_frac: float) -> np.ndarray:
    """Path parameter s at n equal time samples over (0, 1]: trapezoidal velocity,
    accelerating for ``acc_frac`` of the time at each end (like a UR movej/movel)."""
    t = np.linspace(0.0, 1.0, n + 1)[1:]
    ta = float(np.clip(acc_frac, 1e-6, 0.5))
    vmax = 1.0 / (1.0 - ta)                                  # area under the velocity = 1
    s = np.where(t < ta, 0.5 * vmax / ta * t ** 2,
                 np.where(t <= 1 - ta, vmax * (t - ta / 2), 1.0 - 0.5 * vmax / ta * (1 - t) ** 2))
    return np.clip(s, 0.0, 1.0)


def _joint_segment(kin: Kinematics, q0, q1, speed: float) -> np.ndarray:
    """Synchronised joint move: all joints start and stop together; the slowest sets the time."""
    dq = np.abs(np.asarray(q1) - np.asarray(q0))
    v = np.asarray(kin.model.qd_max, float) * speed
    a = JOINT_ACCEL * speed
    T, acc = max((_profile(float(d), float(vj), a) for d, vj in zip(dq, v)), key=lambda x: x[0])
    n = max(2, math.ceil(max(T, 0.1) / DT))
    s = _trap_s(n, acc)
    return np.asarray(q0)[None, :] + s[:, None] * (np.asarray(q1) - np.asarray(q0))[None, :]


def _linear_segment(kin: Kinematics, q0, T0, T1, v: float, home) -> tuple[np.ndarray | None, str]:
    """Straight tool path T0 -> T1; IK chained along it. (None, why) if it can't."""
    p0, p1 = T0[:3, 3], T1[:3, 3]
    dR = matrix_to_rotvec(T1[:3, :3] @ T0[:3, :3].T)
    d, th = float(np.linalg.norm(p1 - p0)), float(np.linalg.norm(dR))
    T, acc = max(_profile(d, v, LINEAR_ACCEL), _profile(th, ROT_SPEED, 2 * ROT_SPEED), key=lambda x: x[0])
    n = max(2, math.ceil(max(T, 0.1) / DT))
    key = (kin.model.name, *np.round(q0, 5), *np.round(T0[:3].ravel(), 5), *np.round(T1[:3].ravel(), 5),
           round(v, 5), *np.round(kin.base_pose()[:3].ravel(), 5), *np.round(kin._tcp[:3, 3], 5))
    hit = _SEG_CACHE.get(key)
    if hit is not None:
        return hit[0].copy() if hit[0] is not None else None, hit[1]
    s_all = _trap_s(n, acc)
    out = np.zeros((n, len(q0)))
    # IK every IK_EVERY samples (and the last one); joints interpolated between — a
    # few cm apart at most, so the tool stays within a fraction of a mm of the line
    solve_at = sorted(set(range(IK_EVERY - 1, n, IK_EVERY)) | {n - 1})
    q, prev_i, prev_q = np.asarray(q0, float), -1, np.asarray(q0, float)
    for i in solve_at:
        s = s_all[i]
        T = np.eye(4)
        T[:3, :3] = rotvec_to_matrix(dR * s) @ T0[:3, :3]
        T[:3, 3] = p0 + s * (p1 - p0)
        res = kin.inverse(_pose_vec(T), q_init=q, max_iter=60)
        if not res.success:
            return _seg_done(key, None, "The straight line leaves the robot's reach — make it a free move or "
                                        "move the target")
        qn = _unwrap(res.q, q, kin)
        if np.max(np.abs(qn - q)) > 0.5 * (i - prev_i):
            return _seg_done(key, None, "The straight line needs the arm to flip — make it a free move")
        for j in range(prev_i + 1, i + 1):
            a = (j - prev_i) / (i - prev_i)
            out[j] = prev_q + a * (qn - prev_q)
        q = prev_q = qn
        prev_i = i
    return _seg_done(key, out, "")


#: solve IK on every IK_EVERY-th sample of a straight move
IK_EVERY = 3
_SEG_CACHE: dict = {}


def _seg_done(key, seg, why: str):
    if len(_SEG_CACHE) > 4000:
        _SEG_CACHE.clear()
    _SEG_CACHE[key] = (None if seg is None else seg.copy(), why)
    return seg, why


def _virtual_parts(cell: Cell) -> list:
    """Stand-ins for the part waiting at the end of every conveyor that has a feed."""
    from . import conveyor
    return [p for o in cell.objects.values() if conveyor.is_conveyor(o) for p in [conveyor.next_part(o)] if p]


def _part_at(cell: Cell, T: np.ndarray, g: G.GripperSpec):
    """The part gripper ``g`` at tool pose T would hold (at its grasp point / top face), if any —
    including the part a conveyor brings to its end stop."""
    from . import parts
    p = np.append(T[:3, 3], 1.0)
    best, best_d = None, math.inf
    for o in [*cell.objects.values(), *_virtual_parts(cell)]:
        if not parts.is_part(o):
            continue
        local = np.linalg.inv(P.object_frame(o)) @ p
        if G.grasp_ok(g, o, local[:3]):
            d = float(np.linalg.norm(local[:3] - np.array(G.grasp_point(g, o))))
            if d < best_d:
                best, best_d = o, d
    return best


def tool_y_in_part(part, T: np.ndarray) -> np.ndarray:
    """The finger axis (tool Y) of tool pose T, in the part's frame (x, y)."""
    return (np.linalg.inv(P.object_frame(part))[:3, :3] @ T[:3, 1])[:2]


def _carried_hit(cell: Cell, kin: Kinematics, carry, seg: np.ndarray, every: int = 2, extra=()):
    """The first thing a carried part would pass through along ``seg`` (or None).
    ``extra`` = more solids (as ``_solids`` rows), e.g. boxes already on a pallet."""
    from . import snapping
    part, rel = carry
    hx, hy = snapping.half_extents(part.kind, part.params)
    h = snapping.height(part.kind, part.params)
    solids = [*_solids(cell, {part.id}), *extra]
    if not solids:
        return None
    # cheap filters first (height band, bounding circles), the exact rectangle test only for the rest
    zlo = np.array([s[4] for s in solids])
    zhi = np.array([s[5] for s in solids])
    cen = np.array([s[1] for s in solids], float)
    rad = np.array([math.hypot(*s[2]) for s in solids]) + math.hypot(hx, hy)
    for q in seg[::every]:
        F = kin.forward(q) @ rel
        c, z0 = F[:2, 3], float(F[2, 3])
        near = (np.minimum(z0 + h, zhi) - np.maximum(z0, zlo) > TOUCH) &                (np.hypot(*(cen - c).T) < rad - TOUCH)
        if not near.any():
            continue
        yaw = math.atan2(F[1, 0], F[0, 0])
        for k in np.flatnonzero(near):
            o, oc, oh, oyaw, _, _ = solids[k]
            if _rect_overlap(c, (hx, hy), yaw, oc, oh, oyaw, TOUCH):
                return o
    return None


class _Named:
    def __init__(self, name: str):
        self.name = name


def plan_program(cell: Cell, rid: str) -> Plan:
    """Plan robot ``rid``'s whole program (see module docstring)."""
    return _Planner(cell, rid).run()


class _Planner:
    """Walks a program, appending trajectory samples; one instance per plan."""

    def __init__(self, cell: Cell, rid: str):
        self.cell, self.rid = cell, rid
        obj = cell.get(rid)
        self.entry = ROBOTS[obj.params["model"]]
        self.grip = G.of_robot(obj.params)
        self.kin = kinematics(cell, rid)
        self.home = np.array(self.entry.home, float)
        self.prog = P.program_of(cell, rid) or P.empty_program()
        self.speed = float(np.clip(P.settings(self.prog)["speed"], 0.05, 1.0))
        self.q = start_q(cell, rid)
        self.times, self.qs = [0.0], [self.q.copy()]
        self.plan = Plan(rid)
        self.holding = None                       # part id the plan expects to carry
        self.carry = None                         # (part, part pose in the tool frame)
        self._lin_cache: dict = {}

    # ---- samples ------------------------------------------------------------------
    def append(self, samples: np.ndarray) -> None:
        for row in samples:
            self.times.append(self.times[-1] + DT)
            self.qs.append(row.copy())

    def dwell(self, seconds: float) -> None:
        self.append(np.repeat(self.qs[-1][None, :], max(1, math.ceil(seconds / DT)), axis=0))

    @property
    def now(self) -> float:
        return self.times[-1]

    # ---- one motion -----------------------------------------------------------------
    def motion(self, T: np.ndarray, motion: str, kind: str, sspeed: float,
               seed=None) -> tuple[np.ndarray | None, str, str]:
        """Plan (don't append) a move to tool pose T: (samples, level, reason).
        ``kind`` pick / place slows the last few cm. ``seed`` = joints of a similar pose
        (a free move then keeps that posture, and its IK converges at once)."""
        kin, q = self.kin, self.q
        if motion == "linear":
            key = ("lin", self.rid, kind, round(sspeed, 4), *np.round(q, 5), *np.round(T[:3].ravel(), 5))
            if key in self._lin_cache:                 # palletizing repeats the same pick / lift
                seg, lv, rs = self._lin_cache[key]
                return (None if seg is None else seg.copy()), lv, rs
            out = self._linear(T, kind, sspeed)
            self._lin_cache[key] = out
            return out
        r = reach_check(self.cell, self.rid, T, prefer=q if seed is None else seed)
        if not r.ok:
            return None, BAD, r.reason
        return _joint_segment(kin, q, r.q, sspeed), r.level, r.reason if r.level != OK else ""

    def _linear(self, T: np.ndarray, kind: str, sspeed: float) -> tuple[np.ndarray | None, str, str]:
        kin, q = self.kin, self.q
        if True:
            r = _precheck(self.cell, self.rid, kin, T)
            if r is not None:
                return None, BAD, r.reason
            v = LINEAR_SPEED * sspeed
            T0 = kin.forward(q)
            if kind in ("pick", "place") and np.linalg.norm(T[:3, 3] - T0[:3, 3]) > SLOW_ZONE + 0.02:
                T_pre = T.copy()
                T_pre[:3, 3] -= T[:3, 2] * SLOW_ZONE          # back off along the tool axis
                seg, why = _linear_segment(kin, q, T0, T_pre, v, self.home)
                if seg is not None:
                    seg2, why = _linear_segment(kin, seg[-1], T_pre, T, min(v, APPROACH_SPEED), self.home)
                    seg = None if seg2 is None else np.vstack([seg, seg2])
            else:
                if kind in ("pick", "place"):
                    v = min(v, APPROACH_SPEED)
                seg, why = _linear_segment(kin, q, T0, T, v, self.home)
            if seg is None:
                return None, BAD, why
            r = _assess(kin, seg[-1], T, self.entry.reach_m)
            level, reason = r.level, r.reason if r.level != OK else ""
            _, hit = singularity.first_singularity(kin, seg, _WARN_LIMITS, stride=4)
            if hit is not None and level == OK:
                level, reason = WARN, f"Passes close to a singularity — {_plain_sing(hit)}"
            return seg, level, reason

    def go(self, seg: np.ndarray) -> None:
        self.append(seg)
        self.q = seg[-1].copy()

    def carried_hit(self, seg: np.ndarray, extra=()):
        if self.carry is None:
            return None
        return _carried_hit(self.cell, self.kin, self.carry, seg, extra=extra)

    # ---- the program -------------------------------------------------------------------
    def run(self) -> Plan:
        plan = self.plan
        for step in self.prog.get("steps", []):
            sp = StepPlan(step["id"], step["type"], t0=self.now)
            plan.steps.append(sp)
            if step["type"] == "wait":
                self.dwell(max(0.0, float(step.get("seconds", 1.0))))
            elif step["type"] == "palletize":
                self.palletize(step, sp)
            elif step["type"] == "ai_pick":
                self.ai_pick(step, sp)
            elif step["type"] == "depalletize":
                self.depalletize(step, sp)
            elif step["type"] == "track_pick":
                self.track_pick(step, sp)
            else:
                self.waypoint(step, sp)
            sp.t1 = self.now
        plan.times, plan.q = np.array(self.times), np.array(self.qs)
        return plan

    def waypoint(self, step: dict, sp: StepPlan) -> None:
        """A move / pick / place step: the motion to its waypoint, then grip or release."""
        from . import conveyor
        cell, plan = self.cell, self.plan
        try:
            T = P.step_world(cell, step)
        except KeyError as e:
            sp.level, sp.reason = BAD, str(e.args[0])
            return
        sp.T = T
        sspeed = self.speed * float(np.clip(step.get("speed", 1.0), 0.05, 1.0))
        if step["type"] == "pick" and conveyor.is_conveyor(cell.objects.get(step.get("ref") or "")):
            plan.events.append((self.now, "need", step["id"], step["ref"]))     # wait for the photo-eye
        seg, sp.level, sp.reason = self.motion(T, step.get("motion", "joint"), step["type"], sspeed)
        if seg is None:
            return
        self.go(seg)
        sp.q = self.q.copy()
        if sp.level == OK:
            hit = self.carried_hit(seg)
            if hit is not None:
                sp.level, sp.reason = WARN, (f"{self.carry[0].name} would hit {hit.name} on the way — raise "
                                             f"the approach, or move {hit.name}")
        if step["type"] == "pick":
            self.pick_checks(T, sp)
            plan.events.append((self.now, "grip", step["id"], None))
            self.dwell(GRIP_DWELL)
            plan.picks += 1
        elif step["type"] == "place":
            if self.holding is None and sp.level == OK:
                sp.level, sp.reason = WARN, "Nothing in the gripper — add a Pick before this"
            self.holding = self.carry = None
            plan.events.append((self.now, "release", step["id"], None))
            self.dwell(GRIP_DWELL)

    def depalletize(self, step: dict, sp: StepPlan) -> None:
        """A Depalletize card can't be planned ahead (it looks before every pick); here it is only
        checked: pallet, boxes, outfeed, a vacuum gripper, and a camera for a model."""
        from . import depal
        why = depal.check(self.cell, self.rid, step)
        if why:
            sp.level, sp.reason = BAD, why
            return
        if len(self.prog.get("steps", [])) > 1:
            sp.level, sp.reason = WARN, "A Depalletize card runs on its own: the robot's other steps are skipped"

    def track_pick(self, step: dict, sp: StepPlan) -> None:
        """Picking moving parts can't be planned ahead either (every pick is decided from the
        camera as the part moves); here it is only checked."""
        from . import tracking
        why = tracking.check(self.cell, self.rid, step)
        if why:
            sp.level, sp.reason = BAD, why
            return
        if len(self.prog.get("steps", [])) > 1:
            sp.level, sp.reason = WARN, "Picking moving parts runs on its own: the robot's other steps are skipped"

    def ai_pick(self, step: dict, sp: StepPlan) -> None:
        """An AI pick card: the AI's decision (which part, where to) as a full pick & place —
        the same six moves as a 3-click pick & place, planned and checked the same way."""
        d = step.get("decision")
        if not d:
            sp.level, sp.reason = BAD, "No decision yet — press Ask so the AI looks and decides"
            return
        try:
            subs = pick_place_steps(self.cell, self.rid, d["part"], d.get("target"), d.get("place_xy"))
        except KeyError as e:
            sp.level, sp.reason = BAD, (f"{e.args[0] if e.args else e} is gone — the cell changed since the AI "
                                        "decided; press Ask again")
            return
        except ValueError as e:
            sp.level, sp.reason = BAD, str(e.args[0] if e.args else e)
            return
        for sub in subs:
            sub["id"], sub["speed"] = step["id"], step.get("speed", 1.0)
            ssp = StepPlan(step["id"], sub["type"])
            self.waypoint(sub, ssp)
            if _RANK[ssp.level] > _RANK[sp.level]:
                sp.level, sp.reason = ssp.level, f"{sub['title']}: {ssp.reason}"
            if ssp.q is not None:
                sp.q, sp.T = ssp.q, ssp.T
            if ssp.level == BAD:
                return

    def pick_checks(self, T: np.ndarray, sp: StepPlan) -> None:
        grip, entry = self.grip, self.entry
        part = _part_at(self.cell, T, grip)
        total = grip.mass + float(part.params.get("mass", 0)) if part is not None else 0.0
        why = G.cant_grip(grip, part, tool_y_in_part(part, T)) if part is not None else None
        if part is None:
            sp.level, sp.reason = WARN, ("Nothing to grip here — put the tool on top of a part"
                                         if grip.type != "jaw" else
                                         "Nothing to grip here — put the fingers around a part")
        elif not part.params.get("dynamic", True):
            sp.level, sp.reason = WARN, f"{part.name} has physics off, so it can't be picked"
        elif why:
            sp.level, sp.reason = WARN, why
            part = None
        elif total > entry.payload_kg:
            sp.level, sp.reason = WARN, (f"{part.name} ({part.params['mass']:g} kg) + the {grip.title} "
                                         f"({grip.mass:g} kg) = {total:g} kg — more than the "
                                         f"{entry.model}'s {entry.payload_kg:g} kg payload")
        elif G.overweight(grip, part):
            sp.level, sp.reason = WARN, G.overweight(grip, part)
        self.holding = part.id if part is not None else None
        self.carry = (part, np.linalg.inv(self.kin.forward(self.q)) @ P.object_frame(part)) if part is not None \
            else None

    # ---- palletize ----------------------------------------------------------------------
    def palletize(self, step: dict, sp: StepPlan) -> None:
        """One card, the whole pallet: for every box — move above the conveyor's end, wait
        for the photo-eye, pick, lift, move above the box's spot (to its open side), slide
        it in, release, retract. A box the robot can't do is skipped with the reason."""
        from . import conveyor
        cell, grip, kin = self.cell, self.grip, self.kin
        try:
            src, pal = cell.get(step["source"]), cell.get(step["pallet"])
        except KeyError as e:
            sp.level, sp.reason = BAD, str(e.args[0])
            return
        part = conveyor.next_part(src)
        if part is None:
            sp.level, sp.reason = BAD, f"{src.name} has nothing to bring — drop a part on it"
            return
        why = G.cant_grip(grip, part)
        if why:
            sp.level, sp.reason = BAD, why
            return
        T_pal = P.object_frame(pal)
        rob = np.linalg.inv(T_pal) @ np.append(cell.get(self.rid).pose.pos, 1.0)
        try:
            st = conveyor.boxes_of(cell, step, (float(rob[0]), float(rob[1])))
        except ValueError as e:
            sp.level, sp.reason = BAD, str(e.args[0])
            return
        if not st.boxes:
            sp.level, sp.reason = BAD, "No box fits on the pallet with this pattern"
            return
        mass = float(part.params.get("mass", 0))
        level, reason = OK, ""
        if grip.mass + mass > self.entry.payload_kg:
            level, reason = WARN, (f"Each {part.name.split(' from ')[0]} ({mass:g} kg) + the {grip.title} "
                                   f"({grip.mass:g} kg) = {grip.mass + mass:g} kg — more than the "
                                   f"{self.entry.model}'s {self.entry.payload_kg:g} kg payload")
        elif G.overweight(grip, part):
            level, reason = WARN, G.overweight(grip, part)
        sspeed = self.speed * float(np.clip(step.get("speed", 1.0), 0.05, 1.0))
        Gf = G.grasp_frame(grip, part)                       # part frame -> tool
        T_pick_part = conveyor.pick_world(src)
        T_pick = T_pick_part @ Gf
        h, gz = float(part.params["size"][2]), float(Gf[2, 3])
        from . import snapping
        half = snapping.half_extents(part.kind, part.params)
        yaw_pick = math.atan2(T_pick_part[1, 0], T_pick_part[0, 0])
        lift = obstacle_top(cell, T_pick_part[:3, 3], half, yaw_pick) + CLEARANCE + gz   # clear the queue
        pal_top = float(T_pal[2, 3]) + float(pal.params["size"][2])
        app = max(float(P.settings(self.prog)["approach"]), 0.03)
        tuck = 0.03
        rel = np.linalg.inv(T_pick) @ T_pick_part             # carried part in the tool frame
        placed = []                                           # solids for the carried-part check
        seeds: dict[int, np.ndarray] = {}                     # move index -> joints last box (same posture)
        for bx in st.boxes:
            bp = BoxPlan(bx.index, bx.layer, t0=self.now)
            sp.boxes.append(bp)
            # the box's frame on the pallet; of the two ways round, the one needing less wrist turn
            cands = []
            for extra in (0.0, math.pi):
                L = P.pose_matrix([bx.x, bx.y, float(pal.params["size"][2]) + bx.z], [0, 0, bx.yaw + extra])
                Tp = T_pal @ L
                turn = abs(math.remainder(math.atan2((Tp @ Gf)[1, 0], (Tp @ Gf)[0, 0])
                                          - math.atan2(T_pick[1, 0], T_pick[0, 0]), 2 * math.pi))
                cands.append((turn, Tp))
            T_part = min(cands, key=lambda c: c[0])[1]
            bp.T_part = T_part
            T_place = T_part @ Gf
            T_place[2, 3] += 0.002
            d = T_pal[:3, :3] @ np.array([bx.tuck[0], bx.tuck[1], 0.0])
            T_pre = T_place.copy()
            T_pre[:3, 3] += d * tuck + np.array([0, 0, tuck if np.any(d) else 0.0])
            travel = max(T_pick[2, 3] + app, lift, pal_top + (bx.layer + 1) * h + CLEARANCE + gz,
                         T_pre[2, 3] + app)
            above_pick, above_place = T_pick.copy(), T_pre.copy()
            above_pick[2, 3] = above_place[2, 3] = travel
            plan_moves = [("move", "joint", above_pick), ("pick", "linear", T_pick), ("move", "linear", above_pick),
                          ("move", "joint", above_place)]
            if np.any(d):
                plan_moves.append(("move", "linear", T_pre))
            plan_moves += [("place", "linear", T_place), ("move", "linear", above_place)]
            # dry run: every waypoint reachable? (the arm must not stop holding a box)
            q_save, n_save = self.q.copy(), len(self.times)
            segs = []
            for k, (kind, mot, T) in enumerate(plan_moves):
                seed = seeds.get(k if k < 4 else k - len(plan_moves)) if mot == "joint" else None
                seg, lv, rs = self.motion(T, mot, kind, sspeed, seed)
                if seg is None:
                    bp.level, bp.reason = BAD, rs
                    break
                if _RANK[lv] > _RANK[bp.level]:
                    bp.level, bp.reason = lv, rs
                segs.append(seg)
                self.q = seg[-1].copy()
            self.q = q_save
            del self.times[n_save:], self.qs[n_save:]
            if bp.level == BAD:
                bp.t1 = self.now
                continue
            for k, ((kind, mot, T), seg) in enumerate(zip(plan_moves, segs)):
                if mot == "joint":
                    seeds[k if k < 4 else k - len(plan_moves)] = seg[-1].copy()
                if kind == "pick":
                    self.plan.events.append((self.now, "need", step["id"], src.id))
                self.go(seg)
                bp.moves.append((kind, mot, T, self.q.copy()))
                if self.carry is not None and bp.level == OK:
                    hit = self.carried_hit(seg, placed)
                    if hit is not None:
                        bp.level, bp.reason = WARN, f"The box would hit {hit.name} on the way — raise the approach"
                if kind == "pick":
                    self.plan.events.append((self.now, "grip", step["id"], bx.index))
                    self.carry = (part, rel)
                    self.dwell(GRIP_DWELL)
                    self.plan.picks += 1
                elif kind == "place":
                    self.plan.events.append((self.now, "release", step["id"], bx.index))
                    self.carry = None
                    self.dwell(GRIP_DWELL)
            hx, hy = (float(v) / 2 for v in part.params["size"][:2])
            yaw = math.atan2(T_part[1, 0], T_part[0, 0])
            z0 = float(T_part[2, 3])
            placed.append((_Named(f"box {bx.index + 1}"), T_part[:2, 3].copy(), (hx, hy), yaw, z0, z0 + h))
            bp.t1 = self.now
        bad = [b for b in sp.boxes if b.level == BAD]
        warn = [b for b in sp.boxes if b.level == WARN]
        if bad:
            sp.level, sp.reason = (BAD if len(bad) == len(sp.boxes) else WARN), \
                (f"{len(bad)} of {len(sp.boxes)} boxes can't be placed — {bad[0].title}: {bad[0].reason}")
        elif warn:
            sp.level, sp.reason = WARN, f"{warn[0].title}: {warn[0].reason}"
        if _RANK[level] > _RANK[sp.level]:
            sp.level, sp.reason = level, reason


# --------------------------------------------------------------------------- obstacles
def _solids(cell: Cell, exclude=frozenset()) -> list[tuple]:
    """Everything a carried part could bump into, as upright boxes:
    (object, centre xy, half extents, yaw, z bottom, z top)."""
    from . import snapping
    out = []
    for o in cell.objects.values():
        if o.kind in ("robot", "camera") or o.id in exclude:       # cameras are looks only
            continue
        hx, hy = snapping.half_extents(o.kind, o.params)
        z0 = float(o.pose.pos[2])
        out.append((o, np.array(o.pose.pos[:2], float), (hx, hy), float(o.pose.rpy[2]), z0,
                    z0 + snapping.height(o.kind, o.params)))
        if o.kind == "conveyor" and o.params.get("feed") and o.id not in exclude:
            out.append(_queue_solid(o))
    return out


def _queue_solid(conv) -> tuple:
    """The parts waiting on a conveyor behind the one at its end stop, as one block."""
    from . import conveyor
    fd = conveyor.feed(conv)
    along, across, h = conveyor.dims_on_belt(fd)
    L, W, H = (float(v) for v in conv.params["size"])
    x1 = conveyor.pick_local(conv)[0][0] - along / 2 - conveyor.ACCUM + 0.01      # back of the waiting part
    x0 = -L / 2
    T = P.object_frame(conv)
    c = T @ np.array([(x0 + x1) / 2, 0.0, 0.0, 1.0])
    yaw = math.atan2(T[1, 0], T[0, 0])
    return (_Named(f"the parts waiting on {conv.name}"), c[:2], ((x1 - x0) / 2, W / 2), yaw, 0.0, H + h)


def _rect_overlap(c1, h1, yaw1, c2, h2, yaw2, shrink: float) -> bool:
    """Do two yawed rectangles overlap by more than ``shrink`` (separating-axis test)?"""
    axes = []
    for yaw in (yaw1, yaw2):
        c, s_ = math.cos(yaw), math.sin(yaw)
        axes += [np.array([c, s_]), np.array([-s_, c])]
    d = np.asarray(c2) - np.asarray(c1)

    def radius(h, yaw, ax):
        c, s_ = math.cos(yaw), math.sin(yaw)
        return abs(h[0] * (c * ax[0] + s_ * ax[1])) + abs(h[1] * (-s_ * ax[0] + c * ax[1]))
    return all(abs(d @ ax) < radius(h1, yaw1, ax) + radius(h2, yaw2, ax) - shrink for ax in axes)


def obstacle_top(cell: Cell, xy, half, yaw: float, exclude=frozenset(), margin: float = 0.15) -> float:
    """Highest top among things within ``margin`` of a footprint (half extents ``half``)
    centred at ``xy`` — what a part arriving there must clear."""
    top = 0.0
    grown = (half[0] + margin, half[1] + margin)
    for o, c, h, oyaw, _z0, z1 in _solids(cell, exclude):
        if _rect_overlap(np.asarray(xy[:2], float), grown, yaw, c, h, oyaw, 0.0):
            top = max(top, z1)
    return top


# --------------------------------------------------------------------------- generation helpers
def pick_place_steps(cell: Cell, rid: str, part_id: str, target: str | None, xy=None, approach: float | None = None,
                     place_yaw: float | None = None, half: str | None = None) -> list[dict]:
    """The six cards of a pick & place (PLAN §2.4): move above part · pick · lift ·
    move above target · place · retract. Waypoints are tied to the part and the
    target, so moving either keeps the program right. ``xy`` = world point on the
    target (default: its centre); ``place_yaw`` = part yaw on the target (rad,
    relative to it; default: whichever of 0/180° needs the least wrist turn).
    ``half`` = "pick" / "place" returns only the first / last three cards."""
    from . import conveyor, parts, snapping
    part = cell.get(part_id)
    conv = None
    if conveyor.is_conveyor(part):            # "the next part this conveyor brings", waiting at its end stop
        conv, part = part, conveyor.next_part(part)
        if part is None:
            raise ValueError(f"{conv.name} has nothing to bring — drop a part on it first")
    if not parts.is_part(part):
        raise ValueError(f"{part.name} isn't a part — pick a carton, bottle, tray, sack or CAD part")
    grip = G.of_robot(cell.get(rid).params)
    why = G.cant_grip(grip, part)
    if why:
        raise ValueError(why)
    gx, gy, gz = G.grasp_point(grip, part)                 # where the TCP goes to hold it
    gyaw = G.grasp_yaw(grip, part)                         # jaws may turn 90° to fit
    half_xy = snapping.half_extents(part.kind, part.params)
    prog = P.program_of(cell, rid)
    app = float(approach if approach is not None else P.settings(prog)["approach"])
    app = max(app, 0.03)
    # Travel height (TCP, in the cell): high enough that the part's bottom clears
    # everything around both the pick and the place spot. Approach, lift, the
    # move to the target and the retract all happen at this one height, so the
    # free move between them never drags the part across a neighbour.
    pz0 = float(part.pose.pos[2])
    # what the lift must clear around the part (on a conveyor: the parts queued behind it)
    others = {*snapping.riders(cell, part_id)} | (set() if conv is not None else {part_id})
    near = obstacle_top(cell, part.pose.pos, half_xy, float(part.pose.rpy[2]), others)
    travel = max(pz0 + gz + app, near + CLEARANCE + gz)
    pick_rpy = [math.pi, 0.0, gyaw]                        # down, aligned with the part
    pname = part.name
    mk = P.make_step

    def picking(z_world: float) -> list[dict]:
        lz = z_world - pz0
        out = [mk("move", "", title=f"Move above {pname}", ref=part_id, pos=[gx, gy, lz], rpy=pick_rpy,
                  motion="joint"),
               mk("pick", "", title=f"Pick {pname}", ref=part_id, pos=[gx, gy, gz], rpy=pick_rpy),
               mk("move", "", title="Lift", ref=part_id, pos=[gx, gy, lz], rpy=pick_rpy, motion="linear")]
        if conv is not None:                  # tie them to the conveyor (the part comes and goes)
            Tp = np.linalg.inv(P.object_frame(conv)) @ P.object_frame(part)
            for st in out:
                L = Tp @ P.pose_matrix(st["pos"], st["rpy"])
                st["pos"], st["rpy"] = [float(v) for v in L[:3, 3]], P.matrix_rpy(L[:3, :3])
            out[1]["title"] = f"Pick {pname}"
        return out
    if half == "pick":
        return picking(travel)

    if target is not None:
        tgt = cell.get(target)
        if tgt.kind not in snapping.SUPPORT_KINDS:
            raise ValueError(f"Can't place onto a {tgt.kind}; choose a pallet, table, pedestal or part")
        if target == part_id:
            raise ValueError("A part can't be placed on itself")
        if xy is None:
            local_xy = [0.0, 0.0]
        else:
            if not snapping.contains(tgt, xy, margin=0.001):
                raise ValueError(f"That point is not on {tgt.name}")
            local_xy = [float(v) for v in snapping.to_local(tgt, xy)]
        top = snapping.height(tgt.kind, tgt.params)
        tyaw = float(tgt.pose.rpy[2])
    else:
        if xy is None:
            raise ValueError("Give a target object or a floor point")
        local_xy, top, tyaw = [float(xy[0]), float(xy[1])], 0.0, 0.0
    pyaw = float(part.pose.rpy[2])
    if place_yaw is None:          # least wrist turn among the two aligned options
        place_yaw = min((0.0, math.pi), key=lambda a: abs(math.remainder(tyaw + a - pyaw, 2 * math.pi)))
    place_rpy = [math.pi, 0.0, float(place_yaw) + gyaw]
    tname = cell.get(target).name if target else "the floor"
    z = top + gz
    # the cup holds the part at its grasp point: offset the tool from the spot by it
    c, s_ = math.cos(place_yaw), math.sin(place_yaw)
    local_xy = [local_xy[0] + c * gx - s_ * gy, local_xy[1] + s_ * gx + c * gy]
    # come in high enough that the carried part clears whatever stands around the spot
    spot_xy = [local_xy[0] - (c * gx - s_ * gy), local_xy[1] - (s_ * gx + c * gy)]
    T_spot = P.object_frame(cell.get(target) if target else None) @ P.pose_matrix([*spot_xy, 0.0], [0, 0, 0])
    base_z = float(T_spot[2, 3])                                 # target frame's z in the cell
    excl = {part_id, *([target] if target else [])}
    near = obstacle_top(cell, T_spot[:2, 3], half_xy, tyaw + float(place_yaw), excl)
    travel = max(travel, base_z + z + app, near + CLEARANCE + gz)
    lz = travel - base_z
    placing = [
        mk("move", "", title=f"Move above {tname}", ref=target, pos=[*local_xy, lz], rpy=place_rpy,
           motion="joint"),
        mk("place", "", title=f"Place on {tname}", ref=target, pos=[*local_xy, z + 0.002], rpy=place_rpy),
        mk("move", "", title="Retract", ref=target, pos=[*local_xy, lz], rpy=place_rpy, motion="linear"),
    ]
    return placing if half == "place" else picking(travel) + placing


def refit_program(cell: Cell, rid: str, new: G.GripperSpec) -> tuple[int, list[str]]:
    """After a gripper swap, move each pick (and its approach / lift) to where the new
    gripper holds the part, and each place (and its approach / retract) so the part
    still lands exactly where it did. Works from where each pick *is* (it may have
    been taught by hand, or left by a gripper that couldn't do it). Returns how many steps moved and, per pick the
    new gripper can't do, why."""
    from . import parts
    prog = P.program_of(cell, rid)
    if not prog:
        return 0, []
    steps = prog.get("steps", [])
    warnings: list[str] = []

    def shift(i: int, D: np.ndarray) -> None:
        st = steps[i]
        T = P.pose_matrix(st["pos"], st.get("rpy", P.DOWN)) @ D
        st["pos"] = [float(v) for v in T[:3, 3]]
        st["rpy"] = P.matrix_rpy(T[:3, :3])

    def group(i: int, D: np.ndarray, moved: set) -> None:
        ref = steps[i].get("ref")
        for j in (i - 1, i, i + 1):
            if 0 <= j < len(steps) and j not in moved and "pos" in steps[j] and steps[j].get("ref") == ref \
                    and (j == i or steps[j]["type"] == "move"):
                shift(j, D)
                moved.add(j)

    moved: set[int] = set()
    D = None
    for i, st in enumerate(steps):
        if st["type"] == "pick":
            part = cell.objects.get(st.get("ref") or "")
            D = None
            if part is None or not parts.is_part(part):
                continue
            why = G.cant_grip(new, part)
            if why:
                warnings.append(f"{P.step_title(cell, st)}: {why}")
                continue
            T_pick = P.pose_matrix(st["pos"], st.get("rpy", P.DOWN))       # where the pick is now (part frame)
            target = G.grasp_frame(new, part)
            if new.type != "jaw" and part.params.get("grasp") is None and part.kind in ("box", "tray", "bag"):
                target[:3, :3] = T_pick[:3, :3]               # face grip: keep the taught spot and turn,
                target[:2, 3] = T_pick[:2, 3]                 # just sit on the top face
            D = np.linalg.inv(T_pick) @ target
            if np.allclose(D, np.eye(4), atol=1e-6):
                D = None
                continue
            group(i, D, moved)
        elif st["type"] == "place" and D is not None:
            group(i, D, moved)
            D = None
    return len(moved), warnings


def nearest_robot(cell: Cell, points) -> str | None:
    """The robot that can best reach all ``points`` (closest base wins ties)."""
    robots = cell.robots()
    if not robots:
        return None

    def worst(r):
        reach = ROBOTS[r.params["model"]].reach_m
        return max(np.linalg.norm(np.asarray(p[:2]) - np.asarray(r.pose.pos[:2])) - reach for p in points)
    return min(robots, key=worst).id


# --------------------------------------------------------------------------- URScript
# UR's controller "base" frame is ROS base_link turned 180° about Z.
_BASE_LINK_TO_BASE = np.diag([-1.0, -1.0, 1.0, 1.0])


def to_urscript(cell: Cell, rid: str, plan: Plan | None = None) -> str:
    """The program as a runnable URScript ``.script`` (poses in the robot's base
    frame, joints in radians). The gripper is on standard digital out 0."""
    obj = cell.get(rid)
    entry = ROBOTS[obj.params["model"]]
    if not entry.is_ur:
        raise ValueError(f"URScript runs on Universal Robots arms only — {obj.name} is a {entry.maker} "
                         f"{entry.model}")
    plan = plan or plan_program(cell, rid)
    prog = P.program_of(cell, rid) or P.empty_program()
    speed = P.settings(prog)["speed"]
    kin = kinematics(cell, rid)
    to_base = np.linalg.inv(kin.base_pose() @ _BASE_LINK_TO_BASE)
    grip = G.of_robot(obj.params)
    on_txt, off_txt = ("vacuum on", "vacuum off") if grip.type == "vacuum" else ("close", "open")

    def f(v) -> str:
        return "[" + ", ".join(f"{x:.5f}" for x in v) + "]"
    L = ["# ==========================================================",
         "# CellSim — generated URScript",
         f"# Cell    : {cell.name}",
         f"# Robot   : {obj.name} ({entry.model})",
         f"# Steps   : {len(plan.steps)}   ·   simulated cycle {plan.duration:.2f} s",
         f"# Created : {_dt.datetime.now():%Y-%m-%d %H:%M}",
         "# NOTE: dry-run on the real robot at reduced speed with the E-stop in reach —",
         "#       this is a simulation aid, not a safety certificate.",
         "# ==========================================================",
         f"# Gripper : {grip.title} ({grip.mass:g} kg) — {on_txt} / {off_txt} on standard digital out 0",
         "def cellsim_program():",
         f"  set_tcp(p{f(list(grip.tcp) + [0, 0, 0])})",
         f"  set_payload({grip.mass:g})"]
    vj, aj = max(kin.model.qd_max) * speed, JOINT_ACCEL * speed
    for s, sp in zip(prog.get("steps", []), plan.steps):
        title = P.step_title(cell, s)
        if s["type"] == "wait":
            L += [f"  # {title}", f"  sleep({float(s.get('seconds', 1.0)):g})"]
            continue
        if s["type"] == "palletize":
            L += _urscript_palletize(cell, rid, s, sp, title, grip, on_txt, off_txt, to_base, speed, f)
            continue
        if sp.level == BAD or sp.q is None:
            L.append(f"  # SKIPPED (can't be done: {sp.reason}) — {title}")
            continue
        L.append(f"  # {title}")
        k = float(np.clip(s.get("speed", 1.0), 0.05, 1.0))
        if s.get("motion") == "linear":
            T_prev = kin.forward(plan.at(sp.t0)[0])
            L += _movel(T_prev, sp.T, s["type"], LINEAR_SPEED * speed * k, to_base, f)
        else:
            L.append(f"  movej({f(sp.q)}, a={aj:.3f}, v={vj * k:.3f})")
        if s["type"] == "pick":
            part = _part_at(cell, sp.T, grip)
            L += [f"  set_standard_digital_out(0, True)   # {grip.title}: {on_txt}", f"  sleep({GRIP_DWELL:g})"]
            if part is not None:
                L.append(f"  set_payload({grip.mass + float(part.params.get('mass', 0)):g})   # + {part.name}")
        elif s["type"] == "place":
            L += [f"  set_standard_digital_out(0, False)  # {grip.title}: {off_txt}", f"  sleep({GRIP_DWELL:g})",
                  f"  set_payload({grip.mass:g})"]
    L += ["end", "", "cellsim_program()", ""]
    return "\n".join(L)


def _urscript_palletize(cell, rid, s, sp, title, grip, on_txt, off_txt, to_base, speed, f) -> list[str]:
    """A Palletize card, written out box by box (the real controller has no 'palletize')."""
    from . import conveyor
    src = cell.objects.get(s.get("source") or "")
    fd = conveyor.feed(src) if src else None
    mass = float(fd["params"].get("mass", 0)) if fd else 0.0
    kin = kinematics(cell, rid)
    vj, aj = max(kin.model.qd_max) * speed, JOINT_ACCEL * speed
    out = [f"  # {title} — {P.step_subtitle(cell, s)}",
           f"  # The photo-eye at the end of {src.name if src else 'the conveyor'} is on standard digital in 0."]
    if sp.level == BAD and not sp.boxes:
        return [f"  # SKIPPED (can't be done: {sp.reason}) — {title}"]
    k = float(np.clip(s.get("speed", 1.0), 0.05, 1.0))
    for b in sp.boxes:
        if b.level == BAD:
            out.append(f"  # SKIPPED {b.title} (can't be done: {b.reason})")
            continue
        out.append(f"  # {b.title}")
        T_prev = None
        for kind, mot, T, q in b.moves:
            if kind == "pick":
                out += ["  while not get_standard_digital_in(0):   # wait for the next part", "    sync()", "  end"]
            if mot == "linear":
                out += _movel(T_prev if T_prev is not None else T, T, kind, LINEAR_SPEED * speed * k, to_base, f)
            else:
                out.append(f"  movej({f(q)}, a={aj:.3f}, v={vj * k:.3f})")
            if kind == "pick":
                out += [f"  set_standard_digital_out(0, True)   # {grip.title}: {on_txt}", f"  sleep({GRIP_DWELL:g})",
                        f"  set_payload({grip.mass + mass:g})"]
            elif kind == "place":
                out += [f"  set_standard_digital_out(0, False)  # {grip.title}: {off_txt}",
                        f"  sleep({GRIP_DWELL:g})", f"  set_payload({grip.mass:g})"]
            T_prev = T
    return out


def _movel(T_prev, T, kind: str, v: float, to_base, f) -> list[str]:
    """movel(s) to T — a pick / place slows down for its last SLOW_ZONE, as in the simulation."""
    if kind in ("pick", "place") and np.linalg.norm(T[:3, 3] - T_prev[:3, 3]) > SLOW_ZONE + 0.02:
        T_pre = T.copy()
        T_pre[:3, 3] -= T[:3, 2] * SLOW_ZONE
        return [f"  movel(p{f(matrix_to_pose(to_base @ T_pre))}, a={LINEAR_ACCEL:g}, v={v:.3f})",
                f"  movel(p{f(matrix_to_pose(to_base @ T))}, a={LINEAR_ACCEL:g}, v={min(v, APPROACH_SPEED):.3f})"]
    if kind in ("pick", "place"):
        v = min(v, APPROACH_SPEED)
    return [f"  movel(p{f(matrix_to_pose(to_base @ T))}, a={LINEAR_ACCEL:g}, v={v:.3f})"]
