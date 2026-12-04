"""
Depalletizing with recovery (PLAN §4.9, Phase 6e): take a stack of boxes apart — and keep
going when it gets knocked over.

The robot works **closed loop**: before every pick it looks at the cell as it is *now*,
chooses one box and a spot on whichever face points up, plans that one pick from the live
state, does it (contact grasping decides if the cup holds), and looks again. A stack that
falls over is just a messier scene at the next look, so recovery needs nothing special.

* :func:`build` — a random but reproducible scene (``scenes.build("depalletize", seed)``):
  a UR20 on a low pedestal with a vacuum cup, a EUR pallet stacked 2–3 layers high with one
  box size (varied per seed), an **outfeed conveyor** that takes boxes away, an overhead
  camera, random lighting — and a **knock**: none, a bump that shifts the top layer, or a
  shove that topples the upper layers onto the pallet and the floor, before the first pick
  or part-way through.
* Two **modes** (a cell setting): ``continue`` sends every box — standing or fallen — to the
  conveyor; ``restack`` first puts fallen boxes back into free places on the stack (those
  lying on a side go to the conveyor: one cup can't stand them up), then depalletizes.
* :func:`teacher` — the expert: the highest box whose up face is free and the arm can reach.
  It sees the true state (positions of every box); a trained model only sees the camera.
* :class:`Episode` / :func:`run` — the loop, with a ``chooser`` (the teacher, or a model
  wrapped by :func:`model_chooser`), recording frames and a **look** for every pick: where
  in the image the cup went, the face normal, and what physics made of it.
* :func:`knock` — shove the stack (also an undoable-free live action for demos and MCP).

Plain data + MuJoCo; no Qt.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

import mujoco
import numpy as np

from . import pallet_pattern as PP
from . import program as P

MODES = ("continue", "restack")
INSTRUCTIONS = {"continue": "depalletize the boxes onto the conveyor",
                "restack": "restack the fallen boxes, then depalletize"}
KNOCKS = ("none", "bump", "topple")
MAX_TILT = math.radians(40)          # steepest face the cup is taken to
APPROACH = 0.12                      # the cup comes in along the face normal from this far (m)
CLEAR = 0.08                         # a carried box passes this far above everything (m)
PRESS = 0.004                        # the cup is pushed this far into the face
DWELL = 0.35                         # vacuum build-up / release (s)
CARRY_SPEED = 0.55                   # joint moves with a box on the cup (one cup: heavy boxes peel off fast moves)
SETTLE_V = 0.03                      # boxes slower than this (m/s) count as settled
CHUNK = 0.05                         # physics runs (and the app can show it) in chunks this long (s)
BOX_COLOURS = [(0.72, 0.55, 0.36), (0.80, 0.64, 0.44), (0.62, 0.46, 0.30), (0.88, 0.80, 0.66),
               (0.93, 0.93, 0.90), (0.68, 0.58, 0.48)]


# --------------------------------------------------------------------------- the scene
def build(seed: int = 0, mode: str | None = None, knock: str | None = None):
    """A random depalletizing scene for ``seed``. ``mode`` / ``knock`` override the seed's choice."""
    from .cell import Cell
    from .commands import CommandStack
    from .scenes import Scene
    from . import snapping
    rng = np.random.default_rng([int(seed), 7919])
    u = rng.uniform
    cell = Cell(name=f"Depalletize · seed {seed}")
    run = CommandStack(cell).run

    ped = run("add_object", {"item": "pedestal_low"})["id"]
    rob = run("add_object", {"item": "ur20", "on": ped})["id"]
    run("mount_gripper", {"robot": rob, "gripper": "vacuum_cup", "mode": "contact"})
    pal_yaw = math.pi / 2 + u(-0.06, 0.06)
    pal = run("add_object", {"item": "eur_pallet", "pos": [0.95 + u(-0.05, 0.05), u(-0.08, 0.08), 0],
                             "rpy": [0, 0, pal_yaw]})["id"]
    conv = run("add_object", {"item": "conveyor_out", "object_name": "Outfeed",
                              "pos": [0.05 + u(-0.05, 0.05), -1.6, 0], "rpy": [0, 0, -math.pi / 2],
                              "params": {"speed": 0.45}})["id"]

    # one box size per scene
    l, w, h = u(0.32, 0.45), u(0.24, 0.32), u(0.16, 0.26)
    mass, mu = u(3.0, 10.0), u(0.5, 0.8)
    rgb = np.clip(np.array(BOX_COLOURS[int(rng.integers(len(BOX_COLOURS)))]) + u(-0.04, 0.04, 3), 0, 1)
    layers = int(rng.integers(2, 4))
    spec = {"pattern": str(rng.choice(["column", "interlock"])), "layers": layers, "gap": 0.006, "overhang": 0.0}
    pallet = cell.get(pal)
    a, b = PP.layouts(pallet.params["size"][:2], [l, w, h], spec)
    Tp = P.object_frame(pallet)
    top = snapping.height("pallet", pallet.params)
    boxes, slots = [], []
    for L in range(layers):
        for k, (x, y, yaw) in enumerate(a if L % 2 == 0 else b):
            p = Tp @ np.array([x, y, 0.0, 1.0])
            z = top + L * (h + 0.001)
            slots.append({"layer": L, "index": k, "xy_local": [x, y], "yaw_local": yaw,
                          "pos": [float(p[0]), float(p[1]), float(z)], "yaw": float(pal_yaw + yaw)})
            boxes.append(run("add_object", {"item": "carton", "object_name": f"Box {len(boxes) + 1}",
                                            "pos": slots[-1]["pos"], "rpy": [0, 0, slots[-1]["yaw"]],
                                            "params": {"size": [l, w, h], "mass": mass, "friction": mu,
                                                       "color": [*map(float, rgb), 1.0]}})["id"])

    # an overhead camera above the pallet: it sees the stack and the floor around it
    cx, cy = pallet.pose.pos[0] + u(-0.08, 0.08), pallet.pose.pos[1] + u(-0.08, 0.08)
    cam = run("add_object", {"item": "overhead_camera", "object_name": "Pallet camera",
                             "pos": [float(cx), float(cy), 0],
                             "params": {"mount_height": 2.55 + u(-0.15, 0.15), "fov": 64.0 + u(-4, 4)}})["id"]
    cell.lighting = {"key": round(u(0.6, 1.35), 3), "fill": round(u(0.5, 1.5), 3), "ambient": round(u(0.75, 1.25), 3),
                     "azimuth": round(u(-1.2, 1.2), 3),
                     "tint": [round(1 + u(-0.08, 0.08), 3), 1.0, round(1 + u(-0.08, 0.08), 3)]}

    # the knock: sideways, a little towards the robot (shoved away from the arm a box is out of reach
    # for good; straight at it, boxes pile against the pedestal, inside the arm's reach)
    kind = knock or str(rng.choice(KNOCKS, p=[0.25, 0.35, 0.40]))
    if kind not in KNOCKS:
        raise ValueError(f"knock must be one of {', '.join(KNOCKS)}")
    to_robot = math.atan2(-pallet.pose.pos[1], -pallet.pose.pos[0])
    kn = {"kind": kind, "before_pick": 0, "speed": 0.0, "angle": 0.0, "from_layer": layers - 1}
    if kind != "none":
        kn.update(before_pick=0 if u() < 0.5 else int(rng.integers(1, max(2, len(a) + 1))),
                  speed=round(u(0.45, 0.8) if kind == "bump" else u(1.0, 1.6), 3),
                  angle=round(to_robot + (1 if u() < 0.5 else -1) * u(0.9, 1.6), 3),
                  from_layer=layers - 1 if kind == "bump" else int(rng.integers(1, layers)))
    mode = mode or str(rng.choice(MODES))
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    run("depalletize", {"robot": rob, "pallet": pal, "outfeed": conv, "mode": mode})
    cell.name = f"Depalletize ({mode}) · seed {seed}"
    task = {"template": "depalletize", "seed": int(seed), "family": "box", "gripper": "vacuum_cup",
            "instruction": INSTRUCTIONS[mode], "mode": mode, "robot": rob, "pallet": pal, "conveyor": conv,
            "camera": cam, "boxes": boxes, "parts": boxes, "slots": slots, "box_size": [l, w, h],
            "knock": kn, "grasp_offset_mm": [0.0, 0.0]}
    return Scene(cell, task)


# --------------------------------------------------------------------------- what the boxes are doing
@dataclass
class BoxState:
    id: str
    origin: np.ndarray                   # body origin (bottom-centre in the box frame), world
    R: np.ndarray                        # box frame -> world
    size: np.ndarray                     # l, w, h
    gone: bool = False                   # taken away by the outfeed

    @property
    def centre(self) -> np.ndarray:
        return self.origin + self.R @ np.array([0.0, 0.0, self.size[2] / 2])

    def corners(self) -> np.ndarray:
        l, w, h = self.size
        loc = np.array([[sx * l / 2, sy * w / 2, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, h)])
        return self.origin + loc @ self.R.T

    def up_face(self) -> tuple[np.ndarray, np.ndarray, int]:
        """(face centre, outward normal, box axis) of the face that points most upwards."""
        k = int(np.argmax(np.abs(self.R[2, :])))
        s = 1.0 if self.R[2, k] > 0 else -1.0
        n = s * self.R[:, k]
        return self.centre + n * self.size[k] / 2, n, k

    def upright(self, tol: float = 0.97) -> bool:
        return abs(self.R[2, 2]) > tol


def boxes(eng, task) -> dict[str, BoxState]:
    gone = set(eng.taken_away())
    out = {}
    for bid in task["boxes"]:
        pos, quat = eng.object_world_pose(bid)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, quat)
        out[bid] = BoxState(bid, pos, R.reshape(3, 3), np.asarray(task["box_size"], float), bid in gone)
    return out


def settle(eng, max_s: float = 3.0, step: float = 0.1) -> float:
    """Step until every free part is still (or ``max_s``); returns the time spent."""
    t = 0.0
    while t < max_s:
        eng.step(step)
        t += step
        if _all_still(eng):
            break
    return t


def _all_still(eng) -> bool:
    """No free part (on the floor, the pallet or the stack) is moving."""
    if not len(eng._rider_bids):
        return True
    dofs = np.array([r[2] for r in eng._riders])
    v = np.abs(eng.data.qvel[dofs[:, None] + np.arange(3)]).max(axis=1)
    return not any(vi > SETTLE_V and i not in eng._sunk and not _on_belt(eng, eng._riders[i][0])
                   for i, vi in enumerate(v))


def _on_belt(eng, pid: str) -> bool:
    """Is this part resting on a conveyor (upright or on a side)?"""
    i = next((k for k, r in enumerate(eng._riders) if r[0] == pid), None)
    if i is None:
        return False
    pos = eng._rider_points()[i][None]
    return any(eng._on_belt(b, pos)[0][0] for b in eng._belts_cache)


def knock(eng, task, speed: float | None = None, angle: float | None = None, from_layer: int | None = None) -> list[str]:
    """Shove the stack: every box at or above ``from_layer`` gets a push of ``speed`` m/s
    towards ``angle`` (rad, world). Returns the boxes pushed."""
    kn = task.get("knock", {})
    speed = float(kn.get("speed", 1.2) if speed is None else speed) or 1.2
    angle = float(kn.get("angle", 0.0) if angle is None else angle)
    layer = int(kn.get("from_layer", 1) if from_layer is None else from_layer)
    h = float(task["box_size"][2])
    z0 = min(s["pos"][2] for s in task["slots"]) + layer * h - 0.02
    rng = np.random.default_rng(int(task["seed"]) + 17)
    pushed = []
    for b in boxes(eng, task).values():
        if b.gone or b.origin[2] < z0:
            continue
        bid = mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, b.id)
        dof = eng.model.jnt_dofadr[eng.model.body_jntadr[bid]]
        jitter = rng.uniform(0.85, 1.15)
        a = angle + rng.uniform(-0.15, 0.15)
        eng.data.qvel[dof:dof + 3] = [speed * jitter * math.cos(a), speed * jitter * math.sin(a), 0.15 * speed]
        eng.data.qvel[dof + 3:dof + 6] = rng.uniform(-0.5, 0.5, 3) * speed
        eng._wake(b.id)
        pushed.append(b.id)
    return pushed


# --------------------------------------------------------------------------- slots (restack)
def slot_of(b: BoxState, task, tol_xy: float = 0.04) -> int | None:
    """The stack place this box sits in properly (upright, square, at its height), if any."""
    if b.gone or not b.upright():
        return None
    yaw = math.atan2(b.R[1, 0], b.R[0, 0])
    bottom = float(b.corners()[:, 2].min())
    for i, s in enumerate(task["slots"]):
        if np.hypot(*(b.origin[:2] - s["pos"][:2])) > tol_xy or abs(bottom - s["pos"][2]) > 0.03:
            continue
        if abs(math.remainder(yaw - s["yaw"], math.pi)) < 0.15:
            return i
    return None


def free_slot(bs: dict[str, BoxState], task, exclude: str | None = None) -> int | None:
    """The lowest empty place on the stack whose layer below is there to stand on."""
    l, w, _ = task["box_size"]
    taken = {slot_of(b, task) for b in bs.values() if b.id != exclude} - {None}
    for i, s in sorted(enumerate(task["slots"]), key=lambda x: (x[1]["layer"], x[0])):
        if i in taken:
            continue
        if s["layer"] > 0:
            below = [(*t["xy_local"], t["yaw_local"]) for j, t in enumerate(task["slots"])
                     if t["layer"] == s["layer"] - 1 and j in taken]
            if PP.support(below, *s["xy_local"], s["yaw_local"], l, w) < 0.7:
                continue
        # nothing (fallen) lying in the way
        if any(b.id != exclude and not b.gone and slot_of(b, task) is None
               and np.hypot(*(b.centre[:2] - s["pos"][:2])) < 0.5 * max(l, w)
               and abs(b.centre[2] - (s["pos"][2] + task["box_size"][2] / 2)) < task["box_size"][2]
               for b in bs.values()):
            continue
        return i
    return None


# --------------------------------------------------------------------------- choosing a pick
@dataclass
class Grasp:
    box: str | None                      # which box (bookkeeping; a model doesn't need to know)
    point: np.ndarray                    # where the cup goes, on the face (world)
    normal: np.ndarray                   # out of the face (world)
    to: str = "conveyor"                 # conveyor | slot
    slot: int | None = None
    why: str = ""


def _blocked(b: BoxState, point: np.ndarray, bs: dict[str, BoxState]) -> bool:
    """Is another box lying on this spot?"""
    for o in bs.values():
        if o.id == b.id or o.gone:
            continue
        c = o.corners()
        if c[:, 2].max() < point[2] + 0.01:
            continue
        lo, hi = c[:, :2].min(0) - 0.04, c[:, :2].max(0) + 0.04
        if np.all(point[:2] >= lo) and np.all(point[:2] <= hi) and o.centre[2] > point[2] - 0.02:
            return True
    return False


def candidates(eng, task, mode: str | None = None) -> list[Grasp]:
    """Every pick the teacher would consider, best first (the highest free face, then nearest)."""
    mode = mode or task["mode"]
    bs = boxes(eng, task)
    rob = np.array(eng.cell.get(task["robot"]).pose.pos[:2])
    out = []
    fallen = {b.id for b in bs.values() if not b.gone and slot_of(b, task) is None and not _on_belt(eng, b.id)}
    for b in bs.values():
        if b.gone or _on_belt(eng, b.id):
            continue
        face, n, k = b.up_face()
        if math.acos(float(np.clip(n[2], -1, 1))) > MAX_TILT:
            continue
        dims = [b.size[i] for i in range(3) if i != k]
        axes = [b.R[:, i] for i in range(3) if i != k]
        for f in (0.0, 0.22):                         # the centre, else off-centre spots on the face
            spots = [face] if f == 0 else [face + s * f * d * a for d, a in zip(dims, axes) for s in (-1, 1)]
            spots = [p for p in spots if not _blocked(b, p, bs)]
            if spots:
                break
        if not spots:
            continue
        to, slot = "conveyor", None
        if mode == "restack" and b.id in fallen and k == 2:     # lying flat: it can stand in the stack again
            slot = free_slot(bs, task, exclude=b.id)
            to = "slot" if slot is not None else "conveyor"
        for p in spots:
            out.append(Grasp(b.id, p, n, to, slot))
    # restack: fallen boxes first; then the highest, nearest the robot
    def key(g: Grasp):
        first = 0 if (mode == "restack" and g.box in fallen) else 1
        return (first, -round(float(g.point[2]) / 0.05), float(np.hypot(*(g.point[:2] - rob))))
    out.sort(key=key)
    return out


def teacher(eng, task, mode: str | None = None, frame=None, kin_check=None) -> Grasp | None:
    """The expert's next pick: the first candidate the arm can reach."""
    for g in candidates(eng, task, mode):
        if kin_check is None or kin_check(g):
            return g
    return None


# --------------------------------------------------------------------------- planning one cycle
def tool_pose(point: np.ndarray, normal: np.ndarray, x_hint: np.ndarray, press: float = 0.0) -> np.ndarray:
    """Tool pose with the cup on ``point``, looking into the face (tool z = -normal)."""
    z = -normal / np.linalg.norm(normal)
    x = x_hint - (x_hint @ z) * z
    if np.linalg.norm(x) < 1e-3:
        x = np.cross([0, 1.0, 0], z)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.c_[x, np.cross(z, x), z]
    T[:3, 3] = point - normal * press
    return T


def down_pose(xyz, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1.0]])
    T[:3, 3] = xyz
    return T


def plan_moves(cell, rid: str, q0, moves: list[tuple[np.ndarray, str, float]]):
    """Plan straight / joint moves through world tool poses from joints ``q0``.
    Returns (plan, problem); problem is "" when every move can be done."""
    from . import planner as PL
    cell.get(rid).params["q"] = [float(v) for v in q0]
    prog = P.program_of(cell, rid, create=True)
    prog["steps"] = [P.make_step("move", f"dp{i}", ref=None, pos=[float(v) for v in T[:3, 3]],
                                 rpy=P.matrix_rpy(T[:3, :3]), motion=m, speed=sp)
                     for i, (T, m, sp) in enumerate(moves)]
    plan = PL.plan_program(cell, rid)
    bad = next((sp for sp in plan.steps if sp.level == "bad"), None)
    return plan, (bad.reason if bad else "")


# --------------------------------------------------------------------------- the episode
@dataclass
class Look:
    frame: int
    box: str | None
    uv: list[float] | None               # where the cup went in the camera image (fractions)
    normal: list[float]
    to: str
    outcome: str = ""                    # success | missed | dropped | misplaced | unreachable
    why: str = ""

    def to_dict(self) -> dict:
        return {"frame": self.frame, "box": self.box, "uv": self.uv, "normal": self.normal, "to": self.to,
                "outcome": self.outcome, **({"why": self.why} if self.why else {})}


@dataclass
class Result:
    seed: int
    mode: str
    outcome: str = "success"             # success | incomplete
    why: str = ""
    boxes: int = 0
    cleared: int = 0                     # taken away by the outfeed (or on it)
    restacked: int = 0
    out_of_reach: int = 0
    looks: list[Look] = field(default_factory=list)
    seconds: float = 0.0                 # simulated
    wall: float = 0.0
    knocked_at: int | None = None

    @property
    def success(self) -> bool:
        return self.outcome == "success"

    def picks(self) -> dict:
        c: dict[str, int] = {}
        for lk in self.looks:
            c[lk.outcome] = c.get(lk.outcome, 0) + 1
        return c

    def to_dict(self) -> dict:
        return {"seed": self.seed, "mode": self.mode, "outcome": self.outcome, **({"why": self.why} if self.why else {}),
                "boxes": self.boxes, "cleared": self.cleared, "restacked": self.restacked,
                "out_of_reach": self.out_of_reach, "picks": self.picks(), "sim_s": round(self.seconds, 1),
                "wall_s": round(self.wall, 1), **({"knocked_at_pick": self.knocked_at} if self.knocked_at is not None else {})}


class Episode:
    """One depalletizing run in a scene, with a chooser deciding every pick."""

    def __init__(self, sc=None, mode: str | None = None, fps: int = 5, size: tuple[int, int] = (320, 240),
                 cameras: tuple[str, ...] = ("top",), on_frame: Callable | None = None, knock_enabled: bool = True,
                 session=None, task: dict | None = None):
        from ..session import Session
        from .cell import Cell
        from . import planner as PL
        self.sc = sc
        self.task = task if task is not None else sc.task
        self.mode = mode or self.task["mode"]
        self.rid = self.task["robot"]
        self.s = session if session is not None else Session(sc.cell)
        self.eng = self.s.engine
        self.cell = self.s.cell
        # planning edits a robot's program and start pose: do that on a private copy of the cell
        self.plan_cell = Cell.from_dict(self.cell.to_dict())
        self.kin = PL.kinematics(self.plan_cell, self.rid)
        self.fps, self.size = fps, (int(size[0]) // 2 * 2, int(size[1]) // 2 * 2)
        self.cams = {"top": f"{self.task['camera']}/cam" if self.task.get("camera") else None,
                     "wrist": f"{self.rid}/wrist_cam"}
        self.cams = {k: v for k, v in self.cams.items() if k in cameras and v}
        self.on_frame = on_frame
        self.knock_enabled = knock_enabled
        self.frame = 0
        self._next_frame_t = 0.0
        self.grip_cmd = 0.0
        conv = self.cell.get(self.task["conveyor"])
        L = float(conv.params["size"][0])
        Tc = P.object_frame(conv)
        self.belt_h = float(conv.params["size"][2])
        self.drop_xy = (Tc @ np.array([-L / 2 + 0.4, 0, 0, 1.0]))[:2]
        self.belt_yaw = float(conv.pose.rpy[2])
        self.result = Result(int(self.task["seed"]), self.mode, boxes=len(self.task["boxes"]))
        self.restacked: set[str] = set()
        self.skip: dict[str, np.ndarray] = {}    # box -> where it was when the teacher gave up on it
        self._tries: dict[str, int] = {}
        self.knock_request: dict | None = None
        self.knocks: list[list[str]] = []
        self.status = "starting"                  # what it's doing now, in words (for the app)

    # ---- time: every step goes through here (frames are recorded at a steady rate). The loop is a
    # generator that yields after every chunk of physics, so the app can play it at wall-clock speed
    # (``steps()``), while :meth:`run` just drains it.
    def advance(self, seconds: float, control=None):
        eng = self.eng
        end = eng.time + seconds
        while eng.time < end - 1e-9:
            if self.knock_request is not None:          # a knock asked for from outside (the app, MCP)
                kw, self.knock_request = self.knock_request, None
                self.knocks.append(knock(eng, self.task, **kw))
            if self.on_frame is not None and eng.time >= self._next_frame_t - 1e-9:
                mujoco.mj_forward(eng.model, eng.data)
                self.on_frame(self)
                self.frame += 1
                self._next_frame_t += 1.0 / self.fps
            nxt = min(end, eng.time + CHUNK)
            if self.on_frame is not None:
                nxt = min(nxt, self._next_frame_t)
            dt = max(nxt - eng.time, eng.model.opt.timestep)
            eng.step(dt, control=control)
            yield dt

    def hold_still(self, seconds: float):
        q = self.eng.robot_joints(self.rid)
        yield from self.advance(seconds, control=lambda e: e.set_robot_joints(self.rid, q, np.zeros_like(q)))

    def _settle(self, max_s: float):
        """Hold the arm still until every box is still (or ``max_s``)."""
        t = 0.0
        while t < max_s:
            yield from self.hold_still(0.1)
            t += 0.1
            if _all_still(self.eng):
                break

    def request_knock(self, speed: float | None = None, angle: float | None = None,
                      from_layer: int | None = None) -> None:
        """Knock the stack at the next physics step (the loop sees it at its next look)."""
        self.knock_request = {"speed": speed, "angle": angle, "from_layer": from_layer}

    def _drops(self) -> list[tuple]:
        out = list(self.eng.drops)
        self.eng.drops.clear()
        return out

    # ---- doing one pick
    def _teacher_ok(self, g: Grasp) -> bool:
        if g.box in self.skip:                      # it failed before: try again only once it has moved
            if np.linalg.norm(boxes(self.eng, self.task)[g.box].origin - self.skip[g.box]) < 0.02:
                return False
            del self.skip[g.box]
            self._tries.pop(g.box, None)
        return self.reachable(g)

    def reachable(self, g: Grasp) -> bool:
        """Can the arm take this pick — and then put the box down where it should go?"""
        from . import planner as PL
        Tg = tool_pose(g.point, g.normal, self._x_hint(), PRESS)
        Ta = tool_pose(g.point + g.normal * APPROACH, g.normal, self._x_hint())
        if not (PL.reach_check(self.plan_cell, self.rid, Tg).ok and PL.reach_check(self.plan_cell, self.rid, Ta).ok):
            return False
        if self._lift_pose(Ta, 0.05, None, min_rise=0.0) is None:
            return False
        if g.box is None:
            return True
        rel = np.linalg.inv(Tg) @ self._box_T(g.box)
        if self._lift_pose(Tg, self._hang(rel), g.box) is None:
            return False
        opt = self._place_option(rel, g, self._hang(rel), g.box)
        if opt is None:
            return False
        if opt[2] != g.to:                          # its place on the stack can't be reached: the conveyor then
            g.to, g.slot = opt[2], opt[3]
        return True

    def _x_hint(self) -> np.ndarray:
        q = self.eng.robot_joints(self.rid)
        return self.kin.forward(q)[:3, 0]

    def _lift_pose(self, Tt: np.ndarray, hang: float, carrying: str | None, min_rise: float = 0.12) -> np.ndarray | None:
        """Straight up from ``Tt``: over everything if the arm reaches that high there, else just
        over the boxes around it (also where the arm comes down from onto a pick)."""
        from . import planner as PL
        bs = boxes(self.eng, self.task)
        near = [b.corners()[:, 2].max() for b in bs.values() if not b.gone and b.id != carrying
                and np.hypot(*(b.centre[:2] - Tt[:2, 3])) < 0.7]
        for z in (self._travel_z(hang, carrying), max(near, default=0.0) + CLEAR + hang, Tt[2, 3] + min_rise):
            T = Tt.copy()
            T[2, 3] = max(z, Tt[2, 3] + min_rise)
            if PL.reach_check(self.plan_cell, self.rid, T).ok:
                return T
        return None

    def _travel_z(self, hang: float, carrying: str | None = None) -> float:
        """Tool height that carries a box hanging ``hang`` below the tool clear over everything else."""
        bs = boxes(self.eng, self.task)
        tops = [b.corners()[:, 2].max() for b in bs.values() if not b.gone and b.id != carrying]
        return max([self.belt_h, *tops]) + CLEAR + hang

    def execute(self, g: Grasp):
        """Pick with the cup at ``g`` and put the box where ``g.to`` says (a generator; its value
        is (outcome, why))."""
        eng, rid = self.eng, self.rid
        self._drops()
        bs = boxes(eng, self.task)
        b = bs.get(g.box) if g.box else None
        x = self._x_hint()
        Tg = tool_pose(g.point, g.normal, x, PRESS)
        Ta = tool_pose(g.point + g.normal * APPROACH, g.normal, x)
        Tz = self._lift_pose(Ta, 0.05, None, min_rise=0.0)
        if Tz is None:
            return "unreachable", "Can't come down onto it from above"
        q0 = eng.robot_joints(rid)
        self.status = f"Picking {self._name(g.box)}" if g.box else "Picking"
        plan, bad = plan_moves(self.plan_cell, rid, q0, [(Tz, "joint", 1.0), (Ta, "linear", 1.0), (Tg, "linear", 0.25)])
        if bad:
            return "unreachable", bad
        yield from self._follow(plan)
        # suck, then lift straight up
        eng.grip(rid, g.box)
        self.grip_cmd = 1.0
        yield from self.hold_still(DWELL)
        held = eng.gripped(rid)
        if not held:
            yield from self._release(0.1)
            yield from self._retreat()
            return "missed", "The cup didn't seal" + (f" on {self._name(g.box)}" if g.box else "")
        part = held[0]
        Tt = self.kin.forward(eng.robot_joints(rid))
        Tbox = self._box_T(part)
        rel = np.linalg.inv(Tt) @ Tbox
        hang = self._hang(rel)
        T_lift = self._lift_pose(Tt, hang, part)
        plan, bad = (plan_moves(self.plan_cell, rid, eng.robot_joints(rid), [(T_lift, "linear", 0.6)])
                     if T_lift is not None else (None, "too high to reach"))
        if bad:
            yield from self._release(0.3)
            return "unreachable", f"Can't lift it straight up: {bad}"
        ok = yield from self._follow(plan, watch=part)
        if not ok:
            return "dropped", self._drop_why(part)
        # where it goes (with the hold as it really is)
        opt = self._place_option(rel, g, hang, part)
        plan, bad = None, "no way to put it down"
        if opt is not None:
            Tp, Tabove, g.to, g.slot = opt
            self.status = (f"Putting {self._name(part)} back on the stack" if g.to == "slot"
                           else f"{self._name(part)} to the outfeed")
            if g.to == "conveyor":
                yield from self._wait_belt_clear()
            plan, bad = plan_moves(self.plan_cell, rid, eng.robot_joints(rid),
                                   [(Tabove, "joint", CARRY_SPEED), (Tp, "linear", 0.3)])
        if bad:                                    # put it back down where it came from
            plan2, bad2 = plan_moves(self.plan_cell, rid, eng.robot_joints(rid), [(Tt, "linear", 0.3)])
            if not bad2:
                yield from self._follow(plan2, watch=part)
            yield from self._release(0.3)
            yield from self._retreat()
            return "unreachable", f"Can't put it down: {bad}"
        ok = yield from self._follow(plan, watch=part)
        if not ok:
            return "dropped", self._drop_why(part)
        yield from self._release(DWELL)
        yield from self._retreat()
        yield from self._settle(1.5)
        b2 = boxes(eng, self.task)[part]
        if g.to == "slot":
            if slot_of(b2, self.task) is not None:
                self.restacked.add(part)
                return "success", ""
            return "misplaced", "It didn't end up square in its place on the stack"
        if b2.gone or _on_belt(eng, part):
            return "success", ""
        return "misplaced", "It didn't land on the conveyor"

    def _name(self, pid: str) -> str:
        o = self.eng.part_obj(pid)
        return o.name if o else pid

    def _drop_why(self, part: str) -> str:
        d = [x for x in self._drops() if x[2] == part]
        return f"{self._name(part)} {d[0][3]}" if d else f"{self._name(part)} fell off the cup"

    def _box_T(self, pid: str) -> np.ndarray:
        b = boxes(self.eng, self.task)[pid]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = b.R, b.origin
        return T

    def _hang(self, rel: np.ndarray) -> float:
        """How far the held box reaches below the tool point (tool pointing down)."""
        l, w, h = self.task["box_size"]
        loc = np.array([[sx * l / 2, sy * w / 2, z, 1.0] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, h)])
        return float(max(0.0, (rel @ loc.T)[2].max()))       # tool z points down

    def _place_option(self, rel: np.ndarray, g: Grasp, hang: float, carrying: str | None = None):
        """(place pose, pose above it, "slot" | "conveyor", slot) the arm can reach — the place
        ``g`` asks for if possible, else the conveyor; None if neither."""
        from . import planner as PL
        targets = []
        if g.to == "slot" and g.slot is not None:
            s = self.task["slots"][g.slot]
            targets.append(("slot", g.slot, np.array(s["pos"][:2]), float(s["pos"][2]), float(s["yaw"])))
        targets.append(("conveyor", None, self.drop_xy, self.belt_h, self.belt_yaw))
        for to, slot, xy, z, yaw in targets:
            for Tp in self._place_poses(rel, xy, z + 0.006, yaw, to == "slot"):
                Tab = Tp.copy()
                Tab[2, 3] = max(Tp[2, 3] + 0.1, self._travel_z(hang, carrying))
                if PL.reach_check(self.plan_cell, self.rid, Tp).ok and PL.reach_check(self.plan_cell, self.rid, Tab).ok:
                    return Tp, Tab, to, slot
        return None

    def _place_poses(self, rel: np.ndarray, xy, z_bottom: float, want_yaw: float, square: bool) -> list[np.ndarray]:
        """Tool poses (pointing down) that put the held box's centre over ``xy`` with its bottom
        at ``z_bottom``: turned to ``want_yaw`` (its long side along it) first, least wrist turn first.
        On the stack (``square``) only the aligned turns, and only if the box stays upright."""
        q_now = self.eng.robot_joints(self.rid)
        yaw_now = math.atan2(self.kin.forward(q_now)[1, 0], self.kin.forward(q_now)[0, 0])
        ranked = []
        for yaw in np.linspace(-math.pi, math.pi, 72, endpoint=False):
            Rb = (down_pose([0, 0, 0], yaw) @ rel)[:3, :3]
            hx = Rb[:, 0][:2]           # where the box's long side points
            err = abs(math.remainder(math.atan2(hx[1], hx[0]) - want_yaw, math.pi))
            if square and (abs(Rb[2, 2]) < 0.97 or err > math.radians(4)):
                continue
            ranked.append((err * 3 + 0.2 * abs(math.remainder(yaw - yaw_now, 2 * math.pi)), yaw))
        ranked.sort()
        return [self._place_at(rel, xy, z_bottom, yaw) for _, yaw in ranked[:12]]

    def _place_at(self, rel: np.ndarray, xy, z_bottom: float, yaw: float) -> np.ndarray:
        l, w, h = self.task["box_size"]
        T = down_pose([0, 0, 0], yaw)
        Tb = T @ rel
        loc = np.array([[sx * l / 2, sy * w / 2, z, 1.0] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, h)])
        corners = (Tb @ loc.T)[:3].T
        centre = (Tb @ np.array([0, 0, h / 2, 1.0]))[:3]
        T[:3, 3] = [xy[0] - centre[0], xy[1] - centre[1], z_bottom - corners[:, 2].min()]
        return T

    def _wait_belt_clear(self, max_s: float = 8.0):
        t = 0.0
        while t < max_s:
            busy = False
            for bid in self.task["boxes"]:
                p = self.eng.object_world_pose(bid)[0]
                if np.hypot(*(p[:2] - self.drop_xy)) < 0.45 and abs(p[2] - self.belt_h) < 0.1:
                    busy = True
            if not busy:
                return True
            yield from self.hold_still(0.2)
            t += 0.2
        return False

    def _follow(self, plan, watch: str | None = None):
        """Drive the arm along ``plan``; its value is False if the watched part was dropped on the way."""
        rid, eng = self.rid, self.eng
        t0 = eng.time
        dur = plan.duration

        def ctl(e):
            q, qd = plan.at(min(e.time - t0, dur))
            e.set_robot_joints(rid, q, qd if e.time - t0 < dur else np.zeros_like(q))
        step = 0.1
        while eng.time - t0 < dur - 1e-9:
            yield from self.advance(min(step, dur - (eng.time - t0)), control=ctl)
            if watch is not None and watch not in eng.gripped(rid):
                return False
        return True

    def _release(self, dwell: float):
        self.eng.release(self.rid)
        self.grip_cmd = 0.0
        yield from self.hold_still(dwell)

    def _retreat(self):
        T = self.kin.forward(self.eng.robot_joints(self.rid))
        T2 = T.copy()
        T2[:3, 3] -= T[:3, 2] * 0.1                        # back off along the tool
        T2[2, 3] = max(T2[2, 3], T[2, 3] + 0.05)
        plan, bad = plan_moves(self.plan_cell, self.rid, self.eng.robot_joints(self.rid), [(T2, "linear", 0.6)])
        if not bad:
            yield from self._follow(plan)

    # ---- the loop
    def look_uv(self, g: Grasp) -> list[float] | None:
        from . import vision
        if "top" not in self.cams:
            return None
        mujoco.mj_forward(self.eng.model, self.eng.data)
        w, h = self.size
        px, ok = vision.project(self.eng, self.cams["top"], [g.point], w, h)
        return [round(float(px[0, 0]) / w, 4), round(float(px[0, 1]) / h, 4)] if ok[0] else None

    def run(self, chooser: Callable | None = None, max_picks: int | None = None, max_fails: int = 5) -> Result:
        """Pick until the teacher (or ``chooser(episode) -> Grasp | None``) has nothing left."""
        gen = self.steps(chooser, max_picks, max_fails)
        while True:
            try:
                next(gen)
            except StopIteration as e:
                return e.value

    def steps(self, chooser: Callable | None = None, max_picks: int | None = None, max_fails: int = 5):
        """The loop as a generator: it yields the simulated seconds of every physics chunk; its
        value is the :class:`Result`."""
        t_wall = time.perf_counter()
        res, task = self.result, self.task
        kn = task["knock"]
        max_picks = max_picks or 2 * len(task["boxes"]) + 6
        self.status = "Looking"
        yield from self._settle(1.0)
        fails = 0
        for k in range(max_picks):
            if self.knock_enabled and kn["kind"] != "none" and k == kn["before_pick"] and res.knocked_at is None:
                knock(self.eng, task)
                res.knocked_at = k
                self.status = "Knocked over: waiting for the boxes to settle"
                yield from self._settle(4.0)
            if self.knocks and not _all_still(self.eng):       # knocked from outside: let it settle first
                self.status = "Knocked over: waiting for the boxes to settle"
                yield from self._settle(4.0)
            if self.on_frame is not None:              # look exactly on a recorded frame (the arm still)
                yield from self.hold_still(max(0.0, self._next_frame_t - self.eng.time))
            self.status = "Looking"
            g = (chooser or (lambda ep: teacher(ep.eng, ep.task, ep.mode, kin_check=ep._teacher_ok)))(self)
            if g is None:
                break
            lk = Look(self.frame, g.box, self.look_uv(g), [round(float(v), 4) for v in g.normal], g.to)
            lk.outcome, lk.why = yield from self.execute(g)
            if lk.outcome != "success" and g.box:  # the teacher leaves a box alone after two failed tries
                self._tries[g.box] = self._tries.get(g.box, 0) + 1
                if lk.outcome == "unreachable" or self._tries[g.box] >= 2:
                    self.skip[g.box] = boxes(self.eng, task)[g.box].origin.copy()
            res.looks.append(lk)
            fails = 0 if lk.outcome == "success" else fails + 1
            if fails >= max_fails:
                res.why = f"Gave up after {fails} failed picks in a row ({lk.why})"
                break
        self.status = "Done"
        yield from self._wait_belt_clear(6.0)
        yield from self.hold_still(1.0)
        bs = boxes(self.eng, task)
        res.cleared = sum(1 for b in bs.values() if b.gone or _on_belt(self.eng, b.id))
        res.restacked = len(self.restacked)
        left = [b for b in bs.values() if not (b.gone or _on_belt(self.eng, b.id))]
        reach = [g for g in candidates(self.eng, task, "continue") if self.reachable(g)]
        reach_boxes = {g.box for g in reach}
        res.out_of_reach = sum(1 for b in left if b.id not in reach_boxes)
        if left and reach_boxes:
            res.outcome = "incomplete"
            res.why = res.why or f"{len(reach_boxes)} box(es) it could reach are still there"
        elif left:
            res.why = f"{len(left)} box(es) ended up where the arm can't pick them"
        res.seconds = self.eng.time
        res.wall = time.perf_counter() - t_wall
        return res


# --------------------------------------------------------------------------- a Depalletize card in any cell
def _card_robot(cell, step: dict) -> str | None:
    for rid, prog in cell.programs.items():
        if any(st.get("id") == step.get("id") for st in prog.get("steps", [])):
            return rid
    return next((r.id for r in cell.robots()), None)


def task_from_cell(cell, rid: str | None, step: dict) -> dict:
    """What a Depalletize card works on in this cell: the boxes (all one size), where each box on
    the pallet stands now (the places a restack puts boxes back), the outfeed, the camera."""
    from . import conveyor, parts, snapping
    from . import grippers as G
    pal = cell.objects.get(step.get("pallet") or "")
    if pal is None or pal.kind != "pallet":
        raise ValueError("Choose the pallet to clear")
    out = cell.objects.get(step.get("outfeed") or "")
    if not conveyor.is_conveyor(out):
        raise ValueError("Choose the outfeed conveyor")
    rid = rid or _card_robot(cell, step)
    if rid is None:
        raise ValueError("Add a robot")
    bxs = [o for o in cell.objects.values() if parts.is_part(o) and o.kind == "box"]
    if not bxs:
        raise ValueError("No boxes in the cell")
    size = np.array([float(v) for v in bxs[0].params["size"][:3]])
    if any(np.abs(np.array([float(v) for v in b.params["size"][:3]]) - size).max() > 0.003 for b in bxs):
        raise ValueError("Depalletizing needs boxes of one size")
    top = snapping.top_z(pal)
    Tp_inv = np.linalg.inv(P.object_frame(pal))
    slots = []
    for b in bxs:
        if abs(b.pose.rpy[0]) > 0.05 or abs(b.pose.rpy[1]) > 0.05 or not snapping.contains(pal, b.pose.pos[:2]):
            continue
        layer = int(round((float(b.pose.pos[2]) - top) / size[2]))
        loc = Tp_inv @ np.array([*b.pose.pos[:2], 0.0, 1.0])
        slots.append({"layer": max(0, layer), "index": len(slots), "xy_local": [float(loc[0]), float(loc[1])],
                      "yaw_local": float(b.pose.rpy[2] - pal.pose.rpy[2]), "pos": [float(v) for v in b.pose.pos],
                      "yaw": float(b.pose.rpy[2])})
    layers = max((sl["layer"] for sl in slots), default=0) + 1
    cam = next((o.id for o in cell.objects.values() if o.kind == "camera"), None)
    g = G.of_robot(cell.get(rid).params)
    mode = step.get("mode") or "continue"
    return {"template": "depalletize", "seed": 0, "family": "box", "gripper": g.key,
            "instruction": INSTRUCTIONS.get(mode, INSTRUCTIONS["continue"]), "mode": mode, "robot": rid,
            "pallet": pal.id, "conveyor": out.id, "camera": cam, "boxes": [b.id for b in bxs],
            "parts": [b.id for b in bxs], "slots": slots, "box_size": [float(v) for v in size],
            "knock": {"kind": "none", "before_pick": 0, "speed": 1.3, "angle": 0.0,
                      "from_layer": max(1, layers - 1) if layers > 1 else 0},
            "grasp_offset_mm": [0.0, 0.0]}


def check(cell, rid: str | None, step: dict) -> str | None:
    """Why this Depalletize card can't run (None = it can)."""
    from . import grippers as G
    try:
        task = task_from_cell(cell, rid, step)
    except ValueError as e:
        return str(e.args[0])
    g = G.of_robot(cell.get(task["robot"]).params)
    if g.type != "vacuum":
        return f"Depalletizing picks with suction — mount a vacuum gripper (the {g.title} is a {g.type} gripper)"
    pl = step.get("planner") or "teacher"
    if pl.startswith("model:"):
        from . import models
        if task["camera"] is None:
            return "A model needs a camera over the pallet — add an overhead camera"
        try:
            info = models.model_info(pl[6:])
        except ValueError as e:
            return str(e.args[0])
        if info.get("kind") != "pickpoint":
            return f"'{pl[6:]}' is a {info.get('kind')} model; depalletizing uses a pick-point model"
    elif pl != "teacher":
        return "planner must be teacher or model:<name>"
    if (step.get("mode") or "continue") not in MODES:
        return f"mode must be one of {', '.join(MODES)}"
    return None


class Live:
    """A Depalletize card running in a session: the closed loop advanced by however much
    simulated time the app (or a headless run) gives it."""

    def __init__(self, session, rid: str, step: dict):
        task = task_from_cell(session.cell, rid, step)
        pl = step.get("planner") or "teacher"
        chooser = None
        if pl.startswith("model:"):
            from . import models
            chooser = model_chooser(models.predictor(pl[6:]).point)
        self.step_id = step.get("id")
        self.ep = Episode(session=session, task=task, mode=task["mode"], knock_enabled=False)
        self._gen = self.ep.steps(chooser)
        self.budget = 0.0
        self.done = False
        self.result: Result | None = None
        self.error: str | None = None
        self.t = 0.0

    def tick(self, sim_seconds: float) -> None:
        """Run the loop for about ``sim_seconds`` of simulated time."""
        self.budget = min(self.budget + sim_seconds, 0.25)        # never catch up in a burst
        if self.budget <= 0 and sim_seconds > 0:                  # a chunk overshot last time: still move on
            self.budget = 1e-9
        while self.budget > 0 and not self.done:
            try:
                dt = next(self._gen)
            except StopIteration as e:
                self.done, self.result = True, e.value
                break
            except Exception as e:                                  # a broken loop stops; the app says why
                self.done, self.error = True, f"{type(e).__name__}: {e}"
                break
            self.budget -= dt
            self.t += dt

    def run_all(self, limit_s: float = 1800.0) -> None:
        while not self.done and self.t < limit_s:
            self.tick(1.0)

    def knock(self, speed: float | None = None, angle: float | None = None, from_layer: int | None = None) -> None:
        if angle is None:                            # sideways to the robot, alternating sides
            pal = self.ep.cell.get(self.ep.task["pallet"])
            rob = self.ep.cell.get(self.ep.rid)
            to_robot = math.atan2(rob.pose.pos[1] - pal.pose.pos[1], rob.pose.pos[0] - pal.pose.pos[0])
            angle = to_robot + (1.2 if len(self.ep.knocks) % 2 == 0 else -1.2)
        self.ep.request_knock(speed, angle, from_layer)

    def status(self) -> dict:
        ep = self.ep
        res = self.result or ep.result
        bs = boxes(ep.eng, ep.task)
        cleared = sum(1 for b in bs.values() if b.gone or _on_belt(ep.eng, b.id))
        out = {"running": not self.done, "doing": ep.status if not self.done else "Done", "boxes": len(bs),
               "cleared": cleared, "restacked": len(ep.restacked), "picks": res.picks(), "knocks": len(ep.knocks),
               "sim_s": round(self.t, 1)}
        if self.done and self.result is not None:
            out["result"] = self.result.to_dict()
        if self.error:
            out["error"] = self.error
        return out


# --------------------------------------------------------------------------- using a model
def plane_normal(frame, u: float, v: float, r: int = 4) -> np.ndarray | None:
    """The surface normal at pixel (u, v) from the depth image (a plane through its neighbours),
    pointing towards the camera."""
    h, w = frame.depth.shape
    pts = []
    for dv in range(-r, r + 1, 2):
        for du in range(-r, r + 1, 2):
            x, y = int(round(u)) + du, int(round(v)) + dv
            if 0 <= x < w and 0 <= y < h:
                pts.append(frame.deproject(x, y))
    if len(pts) < 6:
        return None
    pts = np.array(pts)
    c = pts.mean(0)
    d = np.linalg.norm(pts - frame.deproject(u, v), axis=1)
    pts = pts[d < 0.05]                                   # stay on this face (depth edges jump)
    if len(pts) < 5:
        return None
    _, _, vt = np.linalg.svd(pts - pts.mean(0))
    n = vt[2]
    cam = frame.T[:3, 3]
    if n @ (cam - c) < 0:
        n = -n
    return n / np.linalg.norm(n)


def face_centre(frame, u: float, v: float, n: np.ndarray, tol: float = 0.012) -> tuple[float, float] | None:
    """The middle (pixels) of the face seen at (u, v): the pixels of the same object whose 3-D points
    lie on the plane through (u, v) with normal ``n``. Stands in for a segmentation step: the network
    says *which* box, its mask says *where* its face is, so the cup lands well inside the edges."""
    h, w = frame.depth.shape
    idx = int(frame.objects[int(round(v)), int(round(u))])
    if idx < 0:
        return None
    vs, us = np.nonzero(frame.objects == idx)
    if len(us) < 10:
        return None
    z = frame.depth[vs, us]
    x = (us - frame.K[0, 2]) / frame.K[0, 0] * z
    y = -(vs - frame.K[1, 2]) / frame.K[1, 1] * z
    P = (frame.T[:3, :3] @ np.vstack([x, y, -z])).T + frame.T[:3, 3]
    on = np.abs((P - frame.deproject(u, v)) @ n) < tol
    if on.sum() < 10:
        return None
    cu, cv = float(us[on].mean()), float(vs[on].mean())
    if int(frame.objects[int(round(cv)), int(round(cu))]) != idx:     # an L-shaped visible face: keep the network's spot
        return None
    return cu, cv


def model_chooser(point_fn: Callable[[np.ndarray, str], tuple[float, float]], refine: bool = True) -> Callable:
    """A chooser from a trained pick-point model: it points at the next box in the camera image;
    depth gives the 3-D spot and the face's normal. With ``refine`` the cup goes to the middle of
    that face as the segmentation image shows it (:func:`face_centre`); without, exactly where the
    network pointed. (Where a restacked box goes still comes from the cell's state — the model only
    decides the pick.)"""
    from . import vision

    def choose(ep: Episode) -> Grasp | None:
        if not any(not b.gone and not _on_belt(ep.eng, b.id) for b in boxes(ep.eng, ep.task).values()):
            return None
        w, h = ep.size
        fr = vision.capture(ep.eng, ep.task["camera"], w, h)
        u, v = point_fn(fr.rgb, INSTRUCTIONS[ep.mode])
        px, py = float(np.clip(u, 0, 1) * (w - 1)), float(np.clip(v, 0, 1) * (h - 1))
        n = plane_normal(fr, px, py)
        if n is None or math.acos(float(np.clip(n[2], -1, 1))) > math.radians(50):
            return Grasp(None, fr.deproject(px, py), np.array([0, 0, 1.0]), why="no flat face there")
        if refine:
            c = face_centre(fr, px, py, n)
            if c is not None:
                px, py = c
                n = plane_normal(fr, px, py)
                if n is None:
                    return Grasp(None, fr.deproject(px, py), np.array([0, 0, 1.0]), why="no flat face there")
        p = fr.deproject(px, py)
        idx = int(fr.objects[int(round(py)), int(round(px))])
        box = fr.ids[idx] if idx >= 0 and fr.ids[idx] in ep.task["boxes"] else None
        g = Grasp(box, p, n)
        if ep.mode == "restack" and box is not None:
            bs = boxes(ep.eng, ep.task)
            b = bs[box]
            if slot_of(b, ep.task) is None and b.up_face()[2] == 2:
                g.slot = free_slot(bs, ep.task, exclude=box)
                g.to = "slot" if g.slot is not None else "conveyor"
        return g
    return choose


__all__ = ["MODES", "KNOCKS", "INSTRUCTIONS", "build", "boxes", "knock", "candidates", "teacher", "Grasp",
           "Episode", "Result", "Look", "Live", "task_from_cell", "check", "model_chooser", "plane_normal", "face_centre",
           "slot_of", "free_slot", "settle", "record"]


# --------------------------------------------------------------------------- recording (datasets)
#: a recorded episode stops after this many picks: the model learns from the looks, and the first
#: picks (around the knock) are the varied ones; clearing the rest of a big stack adds little
RECORD_PICKS = 10


def record(seed: int = 0, fps: int = 5, size: tuple[int, int] = (320, 240), cameras: tuple[str, ...] = ("top",),
           out_dir: str | None = None, mode: str | None = None, max_picks: int | None = RECORD_PICKS):
    """One depalletizing episode with the teacher, recorded like every other episode (``datasets.Episode``):
    the cameras, the joints + vacuum, the next action — plus a **look** per pick in ``labels["top"]["looks"]``
    (the frame, where the cup went in the image, the face normal, what physics made of it)."""
    import os
    import tempfile

    from .datasets import Episode as DataEpisode
    from .datasets import _VideoOut, gripper_closed
    t_wall = time.perf_counter()
    sc = build(seed, mode)
    w, h = int(size[0]) // 2 * 2, int(size[1]) // 2 * 2
    cams = [c for c in cameras if c in ("top", "wrist")]
    out_dir = out_dir or tempfile.mkdtemp(prefix="cellsim_ep_")
    paths = {c: os.path.join(out_dir, f"depalletize_{seed}_{c}.mp4") for c in cams}
    vids = {c: _VideoOut(paths[c], w, h, fps) for c in cams}
    states, cmds = [], []
    holder: dict = {}

    def on_frame(ep: Episode) -> None:
        r = holder.get("r")
        if r is None:
            r = holder["r"] = mujoco.Renderer(ep.eng.model, h, w)
        for c in cams:
            r.update_scene(ep.eng.data, camera=ep.cams[c])
            vids[c].write(r.render())
        states.append([*ep.eng.robot_joints(ep.rid), gripper_closed(ep.eng, ep.rid)])
        cmds.append(ep.grip_cmd)
    if "wrist" in cams:
        rid = sc.task["robot"]
        sc.cell.get(rid).params["wrist_camera"] = True
    try:
        ep = Episode(sc, fps=fps, size=(w, h), cameras=tuple(cams), on_frame=on_frame)
        res = ep.run(max_picks=max_picks)
        if (max_picks and len(res.looks) >= max_picks and res.outcome == "incomplete"
                and all(lk.outcome == "success" for lk in res.looks)):
            res.outcome, res.why = "success", f"Stopped after {max_picks} picks (recording), all of them good"
        for _ in ep.hold_still(1.0 / fps):         # one last frame
            pass
    finally:
        if holder.get("r") is not None:
            holder["r"].close()
        stats = {c: v.close() for c, v in vids.items()}
    state = np.asarray(states, np.float32).reshape(-1, 7)
    action = np.concatenate([state[1:, :6], np.asarray(cmds[1:], np.float32)[:, None]], axis=1) if len(state) > 1 \
        else state.copy()
    action = np.concatenate([action, action[-1:]], axis=0) if len(state) > 1 else action
    labels = {"top": {"looks": [lk.to_dict() for lk in res.looks], "result": res.to_dict()}}
    return DataEpisode(sc.task, res.outcome, res.why, fps, state, action, paths, stats, None,
                       time.perf_counter() - t_wall, labels)
