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
    for j in range(6):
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
    return kin.fk_frames(np.zeros(6))[2][:3, 3]


def _assess(kin: Kinematics, q: np.ndarray, T: np.ndarray, reach_m: float) -> Reach:
    hit = singularity.check(kin, q, _BAD_LIMITS)
    if hit is not None:
        return Reach(BAD, f"Singular pose — {_plain_sing(hit)}", q)
    hit = singularity.check(kin, q, _WARN_LIMITS)
    if hit is not None:
        return Reach(WARN, f"Close to a singularity — {_plain_sing(hit)}", q)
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
    return [prefer, faced_p, faced, home]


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
        cost = float(np.sum(np.abs(q - prefer) * [1.5, 1.2, 1.0, 0.6, 0.6, 0.3]))
        cost -= 2.0 * min(singularity.sigma_min(kin, q), 0.2)
        if cost < best_cost:
            best, best_cost = q, cost
        if k == 0 and (quick or (np.max(np.abs(q - prefer)) < 2.0 and singularity.wrist_margin(q) > 15)):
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
class StepPlan:
    id: str
    type: str
    level: str = OK
    reason: str = ""
    T: np.ndarray | None = None          # world tool pose of the waypoint
    q: np.ndarray | None = None
    t0: float = 0.0
    t1: float = 0.0


@dataclass
class Plan:
    robot: str
    steps: list[StepPlan] = field(default_factory=list)
    times: np.ndarray = field(default_factory=lambda: np.zeros(1))
    q: np.ndarray = field(default_factory=lambda: np.zeros((1, 6)))
    #: (time, "grip" | "release", step id)
    events: list[tuple[float, str, str]] = field(default_factory=list)
    picks: int = 0

    @property
    def duration(self) -> float:
        return float(self.times[-1])

    @property
    def level(self) -> str:
        return max((s.level for s in self.steps), key=_RANK.get, default=OK)

    def step(self, sid: str) -> StepPlan | None:
        return next((s for s in self.steps if s.id == sid), None)

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Joint position and velocity at time t (clamped to the ends)."""
        times, q = self.times, self.q
        if len(times) < 2 or t <= times[0]:
            return q[0].copy(), np.zeros(6)
        if t >= times[-1]:
            return q[-1].copy(), np.zeros(6)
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
    out = np.zeros((n, 6))
    q = np.asarray(q0, float)
    for i, s in enumerate(_trap_s(n, acc)):
        T = np.eye(4)
        T[:3, :3] = rotvec_to_matrix(dR * s) @ T0[:3, :3]
        T[:3, 3] = p0 + s * (p1 - p0)
        res = kin.inverse(_pose_vec(T), q_init=q, max_iter=60)
        if not res.success:
            return None, "The straight line leaves the robot's reach — make it a free move or move the target"
        qn = _unwrap(res.q, q, kin)
        if np.max(np.abs(qn - q)) > 0.5:
            return None, "The straight line needs the arm to flip — make it a free move"
        q = out[i] = qn
    return out, ""


def _part_at(cell: Cell, T: np.ndarray, g: G.GripperSpec):
    """The part gripper ``g`` at tool pose T would hold (at its grasp point / top face), if any."""
    from . import parts
    p = np.append(T[:3, 3], 1.0)
    best, best_d = None, math.inf
    for o in cell.objects.values():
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


def _carried_hit(cell: Cell, kin: Kinematics, carry, seg: np.ndarray, every: int = 2):
    """The first thing a carried part would pass through along ``seg`` (or None)."""
    from . import snapping
    part, rel = carry
    hx, hy = snapping.half_extents(part.kind, part.params)
    h = snapping.height(part.kind, part.params)
    solids = _solids(cell, {part.id})
    for q in seg[::every]:
        F = kin.forward(q) @ rel
        c, yaw, z0 = F[:2, 3], math.atan2(F[1, 0], F[0, 0]), float(F[2, 3])
        for o, oc, oh, oyaw, oz0, oz1 in solids:
            if min(z0 + h, oz1) - max(z0, oz0) > TOUCH and _rect_overlap(c, (hx, hy), yaw, oc, oh, oyaw, TOUCH):
                return o
    return None


def plan_program(cell: Cell, rid: str) -> Plan:
    """Plan robot ``rid``'s whole program (see module docstring)."""
    obj = cell.get(rid)
    entry = ROBOTS[obj.params["model"]]
    grip = G.of_robot(obj.params)
    kin = kinematics(cell, rid)
    home = np.array(entry.home, float)
    prog = P.program_of(cell, rid) or P.empty_program()
    speed = float(np.clip(P.settings(prog)["speed"], 0.05, 1.0))
    q = start_q(cell, rid)
    times, qs = [0.0], [q.copy()]
    plan = Plan(rid)
    holding = None                                  # part id the plan expects to carry
    carry = None                                    # (part, part pose in the tool frame)

    def append(samples: np.ndarray) -> None:
        for row in samples:
            times.append(times[-1] + DT)
            qs.append(row.copy())

    def dwell(seconds: float) -> None:
        append(np.repeat(qs[-1][None, :], max(1, math.ceil(seconds / DT)), axis=0))

    for step in prog.get("steps", []):
        sp = StepPlan(step["id"], step["type"], t0=times[-1])
        plan.steps.append(sp)
        if step["type"] == "wait":
            dwell(max(0.0, float(step.get("seconds", 1.0))))
            sp.t1 = times[-1]
            continue
        try:
            T = P.step_world(cell, step)
        except KeyError as e:
            sp.level, sp.reason, sp.t1 = BAD, str(e.args[0]), times[-1]
            continue
        sp.T = T
        sspeed = speed * float(np.clip(step.get("speed", 1.0), 0.05, 1.0))
        if step.get("motion") == "linear":
            r = _precheck(cell, rid, kin, T)
            if r is not None:
                sp.level, sp.reason, sp.t1 = BAD, r.reason, times[-1]
                continue
            v = LINEAR_SPEED * sspeed
            T0 = kin.forward(q)
            if step["type"] in ("pick", "place") and np.linalg.norm(T[:3, 3] - T0[:3, 3]) > SLOW_ZONE + 0.02:
                T_pre = T.copy()
                T_pre[:3, 3] -= T[:3, 2] * SLOW_ZONE          # back off along the tool axis
                seg, why = _linear_segment(kin, q, T0, T_pre, v, home)
                if seg is not None:
                    seg2, why = _linear_segment(kin, seg[-1], T_pre, T, min(v, APPROACH_SPEED), home)
                    seg = None if seg2 is None else np.vstack([seg, seg2])
            else:
                if step["type"] in ("pick", "place"):
                    v = min(v, APPROACH_SPEED)
                seg, why = _linear_segment(kin, q, T0, T, v, home)
            if seg is None:
                sp.level, sp.reason, sp.t1 = BAD, why, times[-1]
                continue
            r = _assess(kin, seg[-1], T, entry.reach_m)
            sp.level, sp.reason = r.level, r.reason if r.level != OK else ""
            _, hit = singularity.first_singularity(kin, seg, _WARN_LIMITS, stride=4)
            if hit is not None and sp.level == OK:
                sp.level, sp.reason = WARN, f"Passes close to a singularity — {_plain_sing(hit)}"
        else:
            r = reach_check(cell, rid, T, prefer=q)
            if not r.ok:
                sp.level, sp.reason, sp.t1 = BAD, r.reason, times[-1]
                continue
            seg = _joint_segment(kin, q, r.q, sspeed)
            sp.level, sp.reason = r.level, r.reason if r.level != OK else ""
        append(seg)
        q = seg[-1].copy()
        sp.q = q.copy()
        if carry is not None and sp.level == OK:
            hit = _carried_hit(cell, kin, carry, seg)
            if hit is not None:
                sp.level, sp.reason = WARN, (f"{carry[0].name} would hit {hit.name} on the way — raise the "
                                             f"approach, or move {hit.name}")

        if step["type"] == "pick":
            part = _part_at(cell, T, grip)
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
            holding = part.id if part is not None else None
            carry = (part, np.linalg.inv(kin.forward(q)) @ P.object_frame(part)) if part is not None else None
            plan.events.append((times[-1], "grip", step["id"]))
            dwell(GRIP_DWELL)
            plan.picks += 1
        elif step["type"] == "place":
            if holding is None and sp.level == OK:
                sp.level, sp.reason = WARN, "Nothing in the gripper — add a Pick before this"
            holding = carry = None
            plan.events.append((times[-1], "release", step["id"]))
            dwell(GRIP_DWELL)
        sp.t1 = times[-1]

    plan.times, plan.q = np.array(times), np.array(qs)
    return plan


# --------------------------------------------------------------------------- obstacles
def _solids(cell: Cell, exclude=frozenset()) -> list[tuple]:
    """Everything a carried part could bump into, as upright boxes:
    (object, centre xy, half extents, yaw, z bottom, z top)."""
    from . import snapping
    out = []
    for o in cell.objects.values():
        if o.kind == "robot" or o.id in exclude:
            continue
        hx, hy = snapping.half_extents(o.kind, o.params)
        z0 = float(o.pose.pos[2])
        out.append((o, np.array(o.pose.pos[:2], float), (hx, hy), float(o.pose.rpy[2]), z0,
                    z0 + snapping.height(o.kind, o.params)))
    return out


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
    from . import parts, snapping
    part = cell.get(part_id)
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
    others = {part_id, *snapping.riders(cell, part_id)}
    near = obstacle_top(cell, part.pose.pos, half_xy, float(part.pose.rpy[2]), others)
    travel = max(pz0 + gz + app, near + CLEARANCE + gz)
    pick_rpy = [math.pi, 0.0, gyaw]                        # down, aligned with the part
    pname = part.name
    mk = P.make_step

    def picking(z_world: float) -> list[dict]:
        lz = z_world - pz0
        return [mk("move", "", title=f"Move above {pname}", ref=part_id, pos=[gx, gy, lz], rpy=pick_rpy,
                   motion="joint"),
                mk("pick", "", title=f"Pick {pname}", ref=part_id, pos=[gx, gy, gz], rpy=pick_rpy),
                mk("move", "", title="Lift", ref=part_id, pos=[gx, gy, lz], rpy=pick_rpy, motion="linear")]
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
        if sp.level == BAD or sp.q is None:
            L.append(f"  # SKIPPED (can't be done: {sp.reason}) — {title}")
            continue
        L.append(f"  # {title}")
        k = float(np.clip(s.get("speed", 1.0), 0.05, 1.0))
        if s.get("motion") == "linear":
            v = LINEAR_SPEED * speed * k
            if s["type"] in ("pick", "place"):
                v = min(v, APPROACH_SPEED)
            L.append(f"  movel(p{f(matrix_to_pose(to_base @ sp.T))}, a={LINEAR_ACCEL:g}, v={v:.3f})")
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
