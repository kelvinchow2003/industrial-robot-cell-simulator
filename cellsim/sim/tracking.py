"""
Picking parts that move (PLAN §19, Phase 6f): off a running belt, out of the air as they
fall, thrown across the cell, or a ball rolling across a table.

Everything is decided from a **static depth camera**, the way a real cell would have to:

* **Perception** (:class:`Perception`): every camera frame is a depth image with sensor noise.
  The empty cell is recorded once as the background; the robot is masked out using its own
  known pose (self-filtering, as real cells do). What sticks out from the background is split
  into blobs, each blob deprojected into 3-D points. The **top face** of each blob gives the
  part's centre, its **yaw** (a minimum-area rectangle; circles have none) and which product
  of the cell's catalogue it is (by footprint and shape) — that gives its height.
  The simulator's ground truth is never used for deciding; only to score the estimates.
* **Tracking** (:class:`Track`): a Kalman filter per part with position and velocity, and a
  second one for yaw and spin. In the air the motion model is **ballistic** (gravity is
  known); resting on the belt it is constant velocity. Frames reach the robot after a
  processing **latency**, and every estimate is predicted forward to "now".
* **Interception** (:class:`Episode`): the robot chooses a part, finds the earliest time it
  can be there (its joints' real speed and acceleration limits), and goes:
  - *belt* — comes down from above **moving with the part** (conveyor tracking), the jaw turned
    to the part's predicted yaw, closes, lifts off while still moving, places it squared;
  - *roll* — a ball rolls across a table and slows down (rolling resistance). The camera finds its
    centre by fitting a sphere to the depth points; a constant-acceleration Kalman filter estimates
    position, velocity and the deceleration, and predicts where it is at any time — including where it
    comes to rest. The jaw's closing axis is turned along the ball's heading (that is the direction
    the prediction is least sure of, and the jaw's opening has the slack), the arm comes down moving
    with the ball, closes on its equator, lifts, and sets it down on the table;
  - *fall* / *throw* — waits below the predicted flight path with the **catch gripper** facing
    up, the jaw turned to the part's predicted yaw at the catch, **moves down with the part**
    to soften the catch, closes, then places it squared on the table.
* **Colour instead of depth** (``sensing="color"``, sim/color_track.py): the same tracking and interception,
  but each part is located in the camera's colour image alone — the calibrated camera's rays meet the known
  surface the part rests on, and the product's known size fixes the rest. Parts on a surface only (belt,
  roll): a part in the air can't be located from one colour image.
* The arm is driven by a **servo**: inverse kinematics of the moving target every 8 ms and a
  joint-space controller limited to the UR's joint speeds and an acceleration limit. Contact
  physics (MuJoCo) decides whether the part is held, slips, or bounces out.

Plain data + MuJoCo; no Qt.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

import mujoco
import numpy as np

from . import program as P

MOTIONS = ("belt", "fall", "throw", "roll")
#: how the tracking camera locates the parts: its depth image, or its colour image alone (sim/color_track.py)
SENSING = ("depth", "color")
COLOR_SOURCES = ("sharp", "d435")
#: motions the colour image can track: parts on a known surface (belt, roll), and falling parts — located by
#: fitting their known shape to their outline, the range pinned down over the frames by gravity
COLOR_MOTIONS = ("belt", "roll", "fall")
INSTRUCTIONS = {"roll": "pick up the rolling balls and set them down on the table",
                "belt": "pick the parts off the moving belt and place them squared on the table",
                "fall": "catch the falling parts and place them squared on the table",
                "throw": "catch the thrown parts and place them squared on the table"}
G = 9.81
CTRL_DT = 0.008                  # servo: IK of the moving target this often (s)
CHUNK = 0.05                     # the loop yields to the app this often (simulated s)
#: joint acceleration limits (rad/s²): the base and shoulder carry the most
JOINT_ACC = np.array([15.0, 15.0, 20.0, 30.0, 30.0, 30.0])
FINGER_SPEED = 1.4               # each finger moves this fast (m/s) — a fast pneumatic jaw: ~35 ms to close
FG_THRESH = 0.010                # a pixel is "something there" when it is this much nearer than the background (m)
MIN_BLOB = 18                    # pixels
#: catch profiles, softest first: (share of the part's speed the arm matches, ride-along before the catch (s),
#: braking after it (s)) — the arm uses the softest it has time for
CATCH_PROFILES = ((0.45, 0.22, 0.22), (0.3, 0.12, 0.18), (0.0, 0.05, 0.12))
READY_RISE = 0.22               # in the air: the arm waits this far above the catch height (m)
PICK_WINDOW = (-0.55, 0.5)       # belt: where along it (world y, m) the robot picks
#: roll: the ball's rolling-resistance coefficient (m) is a property of ball and table the robot does NOT
#: know — it estimates the deceleration from the camera
ROLL_MU = (0.0008, 0.0016)
#: roll: white-noise jerk of the constant-acceleration Kalman filter (m/s³) along the ball's heading and
#: across it: rolling resistance acts along the heading (and stops it suddenly); sideways a ball rolls straight
ROLL_JERK = (0.2, 0.05)
#: roll: commit to a ball only once its predicted position when the jaw closes is this sure (1σ, m) along and
#: across its heading — unless waiting ROLL_COMMIT_WAIT (s) more would let it roll off the table. Commits made
#: ~0.5 s after launch (σ ≈ 20 mm) knocked the ball and cost a chase; good picks were at σ ≈ 3–12 mm.
ROLL_COMMIT_SIGMA = (0.015, 0.010)
ROLL_COMMIT_WAIT = 0.8
#: roll, harder motion (build(tilt=, rail=)): steepest tilt of the rolling table (deg) — steeper, the slope
#: outpulls the weakest rolling resistance (ROLL_MU, the big ball) and a ball never stops; the rail's height (m).
#: Below it a ball still creeps on down the slope at ~1 cm/s (0.6°) once it has "stopped": MuJoCo's rolling
#: friction is a soft constraint (stiffer solimp only halves it) — slow enough for the robot to pick it
ROLL_TILT_MAX = 0.9
ROLL_RAIL_HEIGHT = 0.06
#: camera on the robot base: (mast offset from the pedestal centre x-y (m), lens height (m), aim point, vertical
#: fov (deg)) per motion
BASE_CAMERA = {"roll": ((-0.15, 0.0), 1.75, (0.9, -0.35, 0.75), 70.0),
               "default": ((-0.15, 0.0), 1.75, (0.8, 0.0, 0.8), 70.0)}
#: a bottle's body (full diameter) is this share of its length from the base (parts.py); its mass is there
BOTTLE_BODY = 0.68
LATENCY = 0.020                  # camera exposure + processing: a frame reaches the robot this late (s)
#: colour detections: an established track skips a measurement this unlikely (squared Mahalanobis distance of
#: the innovation; 3 degrees of freedom: 16 ≈ 99.9 %) — a bottle half behind the arm, its ends mistaken — up to
#: GATE_SKIPS in a row (then it is believed: the part really is somewhere else)
GATE_CHI2 = 16.0
GATE_SKIPS = 3


# --------------------------------------------------------------------------- products
@dataclass(frozen=True)
class Product:
    """A product the line handles. Real cells know their SKUs; the camera tells which one it sees."""
    key: str
    shape: str                   # box | cylinder | sphere | bottle (a bottle rolled on its side: Ø, Ø, length)
    size: tuple[float, float, float]     # box: L ≥ W, H ; cylinder: Ø, Ø, H
    mass: float
    colour: tuple[float, float, float]

    @property
    def grip_width(self) -> float:
        """Width across the jaw: a box's short side, a cylinder's diameter."""
        return float(self.size[1])

    @property
    def rest_half(self) -> float:
        """Its centre's height above what it rests on (a ball, or a bottle lying on its side: the radius)."""
        return float(self.size[0] / 2 if self.shape in ("sphere", "bottle") else self.size[2] / 2)

    @property
    def rolls(self) -> bool:
        return self.shape in ("sphere", "bottle")

    @property
    def period(self) -> float:
        """Yaw symmetry: a rectangle repeats every 180°, a square every 90°, a cylinder always."""
        if self.shape == "bottle":
            return math.pi                       # lying on its side: its axis' direction, either way round
        if self.shape in ("cylinder", "sphere"):
            return 0.0
        return math.pi / 2 if abs(self.size[0] - self.size[1]) < 0.008 else math.pi


def _catalogue(rng: np.random.Generator, motion: str, rolling: str = "ball") -> list[Product]:
    u = rng.uniform
    if motion == "roll" and rolling == "bottle":
        # two PET bottles (full), rolled on their side: the camera tells them apart by length and radius
        return [Product("water", "bottle", (u(0.062, 0.068),) * 2 + (u(0.20, 0.215),), u(0.50, 0.56),
                        (0.55, 0.78, 0.92)),
                Product("juice", "bottle", (u(0.078, 0.084),) * 2 + (u(0.25, 0.27),), u(0.95, 1.10),
                        (0.95, 0.62, 0.15))]
    if motion == "roll":                         # two ball sizes: the camera tells them apart by radius
        d1, d2 = u(0.074, 0.080), u(0.090, 0.096)
        return [Product("ball", "sphere", (d1, d1, d1), u(0.06, 0.15), (0.90, 0.75, 0.10)),
                Product("softball", "sphere", (d2, d2, d2), u(0.12, 0.20), (0.20, 0.62, 0.35))]
    tall = motion != "belt"                      # parts caught in the air sit in tall pads
    hmin, hmax = (0.07, 0.11) if tall else (0.05, 0.10)
    out = []
    w = u(0.045, 0.07)
    out.append(Product("box", "box", (u(0.10, 0.15), w, u(hmin, hmax)), u(0.2, 0.7),
                       (0.78 + u(-0.05, 0.05), 0.60 + u(-0.05, 0.05), 0.40)))
    d = u(0.055, 0.075)
    out.append(Product("can", "cylinder", (d, d, u(max(hmin, 0.09), 0.125)), u(0.25, 0.45),
                       (0.85, 0.20 + u(0, 0.1), 0.18)))
    s = u(0.06, 0.08)
    out.append(Product("block", "box", (s, s, u(hmin, hmax)), u(0.15, 0.5), (0.20, 0.45, 0.85)))
    return out


# --------------------------------------------------------------------------- the scene
def build(seed: int = 0, motion: str | None = None, count: int | None = None, camera: str = "overhead",
          rolling: str = "ball", sensing: str = "depth", color_source: str = "sharp", tilt: float = 0.0,
          rail: bool = False, roll_speed: float | None = None, roll_decel: float | None = None,
          roll_distance: float | None = None):
    """A random but reproducible moving-part scene. ``motion`` (belt / fall / throw / roll) overrides the
    seed's choice. ``camera``: "overhead" (on a gantry above the work, looking straight down) or "base"
    (on a mast fixed to the robot's pedestal, looking out over the work at an angle — no gantry; it stays
    put because the base does). The camera choice doesn't change the scene's random draws. ``rolling`` (roll
    only): what is rolled along the table, "ball" or "bottle" (on its side). ``sensing``: how the camera
    locates the parts, from its "depth" image or its "color" image alone (belt and roll only); ``color_source``
    (colour only): "sharp" frames, or the full emulated "d435" colour stream. Neither changes the random draws.
    Roll only, to test the tracker on motion its model doesn't describe: ``tilt`` (deg, at most ROLL_TILT_MAX) —
    the rolling table slopes across, down towards its far edge (negative: towards the robot), so the balls curve;
    the robot isn't told. ``rail``: a rail along the far edge, and the balls are rolled at it so they bounce off.
    Without them the scene (and its random draws) is as before.
    Roll only, set by hand instead of drawn (None: random, as before; the random draws don't change):
    ``roll_speed`` — every part's launch speed (m/s); ``roll_decel`` — every part's deceleration on a level table
    (m/s², from rolling resistance: each part's resistance is set to give it; the robot still isn't told);
    ``roll_distance`` — how far each part rolls before it stops (m). Speed and distance together fix the
    deceleration, so give at most two of the three."""
    from .cell import Cell
    from .commands import CommandStack
    from .scenes import Scene
    rng = np.random.default_rng([int(seed), 4243])
    u = rng.uniform
    motion = motion or str(rng.choice(("belt", "fall", "throw")))     # (mixed: the seeds made before "roll")
    if motion not in MOTIONS:
        raise ValueError(f"motion must be one of {', '.join(MOTIONS)}")
    if (tilt or rail) and motion != "roll":
        raise ValueError("tilt and rail are for the roll motion")
    if (tilt or rail) and rolling != "ball":
        raise ValueError("tilt and rail are for rolling balls")
    if abs(tilt) > ROLL_TILT_MAX:
        raise ValueError(f"tilt must be within ±{ROLL_TILT_MAX}° (steeper, a ball wouldn't stop on the table)")
    if rolling not in ("ball", "bottle"):
        raise ValueError("rolling must be 'ball' or 'bottle'")
    roll_problem = _roll_problem(motion, roll_speed, roll_decel, roll_distance, tilt, rolling)
    if roll_problem:
        raise ValueError(roll_problem)
    why = sensing_problem(motion, sensing, color_source)
    if why:
        raise ValueError(why)
    cell = Cell(name=f"Moving parts ({motion}) · seed {seed}")
    run = CommandStack(cell).run
    ped = run("add_object", {"item": "pedestal_low"})["id"]
    rob = run("add_object", {"item": "ur10e", "on": ped})["id"]
    run("mount_gripper", {"robot": rob, "gripper": "jaw" if motion in ("belt", "roll") else "catch_jaw",
                          "mode": "contact"})
    # the table the parts go on: beside the belt, or close to the catch zone (a short swing)
    if motion == "roll" and rolling == "bottle":
        # bottles are laid down side by side: a bigger place table, nearer the robot (clear of its pedestal and
        # of the rolling table, which starts at x = 0.55)
        table = run("add_object", {"item": "table", "object_name": "Place table", "pos": [-0.3, -0.8, 0],
                                   "params": {"size": [1.6, 1.0, 0.75]}})["id"]
    elif motion == "roll":                   # beside the long table the balls roll along
        table = run("add_object", {"item": "table", "object_name": "Place table", "pos": [-0.12, -0.95, 0]})["id"]
    else:
        table = run("add_object", {"item": "table", "object_name": "Place table",
                                   "pos": [0.12 if motion == "belt" else 0.25, -0.95, 0],
                                   "rpy": [0, 0, math.pi / 2]})["id"]
    # parts wait on a buffer table well away from the robot (the feeder takes them from there)
    buf = run("add_object", {"item": "table", "object_name": "Part buffer", "pos": [-1.6, 1.6, 0]})["id"]
    products = _catalogue(rng, motion, rolling)
    n = int(count or (8 if motion == "belt" else 6))
    if motion == "roll":
        # each ball's own rolling resistance (the robot doesn't know it)
        mus = {pr.key: [round(float(u(*ROLL_MU)), 5) for _ in range(n)] for pr in products}
        a_set = roll_decel
        if a_set is None and roll_speed is not None and roll_distance is not None:
            a_set = roll_speed ** 2 / (2 * roll_distance)          # v² = 2·a·d
        if a_set is not None:                    # the same for every part: the resistance that gives it
            mus = {pr.key: [round(roll_mu_for(a_set, pr.size[0] / 2, pr.shape), 6)] * n for pr in products}

    task = {"template": "moving", "seed": int(seed), "motion": motion, "robot": rob, "table": table,
            "instruction": (INSTRUCTIONS[motion] if not (motion == "roll" and rolling == "bottle") else
                            "pick up the rolling bottles and lay them down on the table"),
            "sensing": sensing, "color_source": color_source,
            "rolling": rolling if motion == "roll" else None, "products": [p.__dict__ | {"size": list(p.size), "colour": list(p.colour)}
                                                              for p in products]}
    if motion == "belt":
        speed = round(u(0.15, 0.32), 3)
        conv = run("add_object", {"item": "conveyor_empty", "object_name": "Belt",
                                  "pos": [0.82, 0.0, 0], "rpy": [0, 0, math.pi / 2],
                                  "params": {"size": [3.2, 0.5, 0.75], "speed": speed, "free": True}})["id"]
        task.update(conveyor=conv, belt_speed=speed)
        cam_xy, cam_h, fov = (0.82 + u(-0.05, 0.05), u(-0.1, 0.1)), 2.3 + u(-0.1, 0.1), 60.0 + u(-3, 3)
        task["zone"] = {"centre": [0.82, 0.0, 0.75]}
    elif motion == "roll":
        # a long table the balls are rolled along (from the far end, towards and past the robot)
        tparams = {"size": [2.8, 0.7, 0.75]}
        if tilt:
            tparams["tilt"] = float(tilt)                # the table's local -y side is the far edge (world +x)
        if rail:
            tparams["rail"] = {"height": ROLL_RAIL_HEIGHT, "side": -1}
        surf = run("add_object", {"item": "table", "object_name": "Rolling table", "pos": [0.9, 0.0, 0],
                                  "rpy": [0, 0, math.pi / 2], "params": tparams})["id"]
        task.update(surface=surf, surface_top=0.75)
        for key, val in (("roll_speed", roll_speed), ("roll_decel", roll_decel), ("roll_distance", roll_distance)):
            if val is not None:
                task[key] = float(val)
        if tilt:
            task["tilt"] = float(tilt)
        if rail:
            from .scene_builder import RAIL_WIDTH
            task["rail"] = {"x": 0.9 + 0.35 - RAIL_WIDTH, "height": ROLL_RAIL_HEIGHT}
        cam_xy, cam_h, fov = (0.9 + u(-0.05, 0.05), u(-0.1, 0.1)), 2.6 + u(-0.1, 0.1), 62.0 + u(-2, 2)
        task["zone"] = {"centre": [0.9, 0.0, 0.75]}
    else:
        centre = np.array([0.72 + u(-0.04, 0.04), u(-0.08, 0.08), 0.95])
        task["zone"] = {"centre": [float(v) for v in centre]}
        if motion == "fall":
            cam_xy, cam_h, fov = (float(centre[0]) + u(-0.1, 0.1), float(centre[1]) + u(-0.1, 0.1)), 3.3, 62.0 + u(-3, 3)
        else:
            cam_xy, cam_h, fov = (1.35 + u(-0.05, 0.05), u(-0.1, 0.1)), 3.3, 66.0 + u(-2, 2)
    if camera == "base":
        # a mast on the pedestal's back corner, above the shoulder, aimed down the work area
        base = np.array(cell.get(ped).pose.pos, float)
        mast_xy, mast_h, aim, fov = BASE_CAMERA[motion if motion in BASE_CAMERA else "default"]
        cam = run("add_object", {"item": "side_camera", "object_name": "Tracking camera (on the robot base)",
                                 "pos": [float(base[0] + mast_xy[0]), float(base[1] + mast_xy[1]), 0],
                                 "params": {"mount_height": float(mast_h), "fov": float(fov),
                                            "aim": [float(v) for v in aim]}})["id"]
    elif camera == "overhead":
        cam = run("add_object", {"item": "overhead_camera", "object_name": "Tracking camera",
                                 "pos": [float(cam_xy[0]), float(cam_xy[1]), 0],
                                 "params": {"mount_height": float(cam_h), "fov": float(fov)}})["id"]
    else:
        raise ValueError("camera must be 'overhead' or 'base'")
    task["camera"] = cam
    task["camera_mount"] = camera
    cell.lighting = {"key": round(u(0.7, 1.3), 3), "fill": round(u(0.6, 1.4), 3), "ambient": round(u(0.8, 1.2), 3),
                     "azimuth": round(u(-1.2, 1.2), 3), "tint": [1.0, 1.0, 1.0]}

    # the parts, parked in a grid on the buffer table
    bt = cell.get(buf)
    parts, launches = [], []
    t = 1.2
    for k in range(n):
        pr = products[int(rng.integers(len(products)))]
        gx, gy = k % 5, k // 5
        pos = [bt.pose.pos[0] - 0.45 + gx * 0.2, bt.pose.pos[1] - 0.25 + gy * 0.2, 0.75]
        params = {"size": list(pr.size), "mass": round(pr.mass, 3), "color": [*pr.colour, 1.0],
                  "friction": round(u(0.6, 0.9), 2)}
        if pr.shape == "sphere":
            item = "ball"
            params.update(diameter=pr.size[0], shape="ball", material="rubber", rolling=mus[pr.key][k])
        elif pr.shape == "bottle":
            item = "bottle"
            params.update(diameter=pr.size[0], shape="bottle", material="PET", rolling=mus[pr.key][k])
        elif pr.shape == "cylinder":
            item = "can"
            params.update(diameter=pr.size[0], shape="can", material="aluminium")
        else:
            item = "small_box"
            params["material"] = "plastic"
        pid = run("add_object", {"item": item, "object_name": f"{pr.key.title()} {k + 1}", "pos": pos,
                                 "params": params})["id"]
        parts.append(pid)
        mu = params.get("rolling")
        launches.append(_launch(rng, motion, task, pr, t, mu) | {"part": pid, "product": pr.key})
        # the feeder is paced to about the robot's cycle (catch / pick, place squared, back)
        t += u(4.2, 5.6) if motion in ("belt", "roll") else u(6.8, 8.0)
    task.update(parts=parts, launches=launches)
    prog = P.program_of(cell, rob, create=True)
    prog["steps"] = [P.make_step("track_pick", "track1", motion=motion, table=table, camera=cam,
                                 conveyor=task.get("conveyor"), surface=task.get("surface"),
                                 zone=task["zone"], products=task["products"],
                                 launches=launches, seed=int(seed), sensing=sensing, color_source=color_source,
                                 **({"roll": roll_settings(roll_speed, roll_decel, roll_distance)}
                                    if motion == "roll" else {}))]
    return Scene(cell, task)


ROLL_KEYS = ("roll_speed", "roll_decel", "roll_distance")


def roll_settings(speed=None, decel=None, distance=None) -> dict:
    """A rolling card's hand-set launch: the values given by hand (None = random)."""
    return {k: (None if v is None else float(v)) for k, v in zip(ROLL_KEYS, (speed, decel, distance))}


def roll_resolved(settings: dict) -> dict:
    """All three of speed, deceleration and distance where two are set (v² = 2·a·d); else just those set."""
    v, a, d = (settings.get(k) for k in ROLL_KEYS)
    if v is not None and a is not None and d is None:
        d = v * v / (2 * a)
    elif v is not None and d is not None and a is None:
        a = v * v / (2 * d)
    elif a is not None and d is not None and v is None:
        v = math.sqrt(2 * a * d)
    return dict(zip(ROLL_KEYS, (v, a, d)))


def roll_relaunch(cell, step: dict, speed=None, decel=None, distance=None) -> tuple[list, dict]:
    """New launches for a rolling card's parts with this speed / deceleration / distance (None: random, as its
    seed draws it), and each part's rolling resistance — (launches, {part id: μ_r}). The card's scene is drawn
    again from its seed, so everything else (which part when, where from, which way) stays as it was. Raises
    ValueError with a plain reason."""
    if step.get("type") != "track_pick" or step.get("motion") != "roll":
        raise ValueError("Speed and slowing are for a card picking rolling parts")
    old = step.get("launches") or []
    if not old:
        raise ValueError("The card has no parts to roll")
    surf = cell.objects.get(step.get("surface") or "")
    sp = surf.params if surf is not None else {}
    shapes = {p.get("shape") for p in step.get("products") or []}
    sc = build(int(step.get("seed", 0)), "roll", count=len(old), rolling="bottle" if "bottle" in shapes else "ball",
               tilt=float(sp.get("tilt", 0.0) or 0.0), rail=bool(sp.get("rail")), roll_speed=speed,
               roll_decel=decel, roll_distance=distance)
    new = sc.task["launches"]
    same = ([l["product"] for l in new] == [l.get("product") for l in old] and
            [p["size"] for p in sc.task["products"]] == [list(p["size"]) for p in step.get("products") or []])
    if not same:
        raise ValueError("This card's parts were changed since its scene was made, so they can't be relaunched "
                         "— load a fresh rolling scene")
    launches = [n | {"part": o["part"]} for n, o in zip(new, old)]
    mus = {o["part"]: float(sc.cell.get(n["part"]).params["rolling"]) for n, o in zip(new, old)}
    return launches, mus


def sensing_problem(motion: str, sensing: str, color_source: str = "sharp") -> str | None:
    """Why this way of sensing can't work for these parts (None: it can)."""
    if sensing not in SENSING:
        return f"sensing must be one of {', '.join(SENSING)}"
    if color_source not in COLOR_SOURCES:
        return f"color_source must be one of {', '.join(COLOR_SOURCES)}"
    if sensing == "color" and motion not in COLOR_MOTIONS:
        return ("Thrown parts can't be tracked from the colour image yet (their flight is too short for the range "
                "to settle from how big they look): catching them needs the depth camera")
    return None


def _yaw_quat(yaw: float, tilt: tuple[float, float] = (0.0, 0.0)) -> list[float]:
    R = P.rpy_matrix([tilt[0], tilt[1], yaw])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    return [float(v) for v in q]


def roll_decel(mu: float, r: float, shape: str = "sphere") -> float:
    """Deceleration (m/s²) of a solid body rolling without slipping against rolling resistance μ_r (m):
    m·a = -F,  I·α = F·r - μ_r·m·g,  a = r·α   →   a = μ_r·g / (r·(1 + I/(m r²))):
    a ball (I = 2/5·m·r²) 5/7 · μ_r·g / r, a full bottle on its side (a solid cylinder, I = 1/2·m·r²) 2/3 · μ_r·g / r."""
    return (2.0 / 3.0 if shape == "bottle" else 5.0 / 7.0) * mu * G / r


def roll_mu_for(decel: float, r: float, shape: str = "sphere") -> float:
    """The rolling resistance μ_r (m) that gives a deceleration ``decel`` (m/s²): roll_decel the other way round."""
    return float(decel) * r / ((2.0 / 3.0 if shape == "bottle" else 5.0 / 7.0) * G)


#: roll: limits of the hand-set launch (build(roll_speed=, roll_decel=, roll_distance=))
ROLL_SPEED_RANGE = (0.05, 3.0)          # m/s
ROLL_DECEL_RANGE = (0.02, 2.0)          # m/s²
ROLL_DISTANCE_RANGE = (0.2, 3.0)        # m (the rolling table is 2.8 m long)


def _roll_problem(motion: str, speed, decel, distance, tilt: float, rolling: str) -> str | None:
    """Why these hand-set roll values can't be used (None: they can)."""
    given = [k for k, v in (("roll_speed", speed), ("roll_decel", decel), ("roll_distance", distance))
             if v is not None]
    if not given:
        return None
    if motion != "roll":
        return f"{', '.join(given)}: for the roll motion only"
    if len(given) == 3:
        return "give at most two of roll_speed, roll_decel and roll_distance (any two fix the third: v² = 2·a·d)"
    for name, v, (lo, hi), unit in (("roll_speed", speed, ROLL_SPEED_RANGE, "m/s"),
                                    ("roll_decel", decel, ROLL_DECEL_RANGE, "m/s²"),
                                    ("roll_distance", distance, ROLL_DISTANCE_RANGE, "m")):
        if v is not None and not (lo <= float(v) <= hi):
            return f"{name} must be within {lo}–{hi} {unit}"
    a = decel if decel is not None else (speed ** 2 / (2 * distance) if speed is not None and distance is not None
                                        else None)
    if a is not None and not (ROLL_DECEL_RANGE[0] <= a <= ROLL_DECEL_RANGE[1]):
        return (f"that speed and distance mean a deceleration of {a:.3g} m/s², outside "
                f"{ROLL_DECEL_RANGE[0]}–{ROLL_DECEL_RANGE[1]} m/s²")
    if a is not None and tilt:
        slope = roll_slope_acc(abs(float(tilt)), "bottle" if rolling == "bottle" else "sphere")
        if a <= slope * 1.2:
            return (f"a deceleration of {a:.3g} m/s² can't hold a ball on a {abs(tilt):g}° slope "
                    f"(it pulls {slope:.3g} m/s²): it would never stop")
    return None


def roll_slope_acc(tilt_deg: float, shape: str = "sphere") -> float:
    """Acceleration (m/s²) down a slope of ``tilt_deg`` of a body rolling without slipping: g·sinθ·(5/7 ball,
    2/3 solid cylinder) — the same inertia factor as rolling resistance."""
    return (2.0 / 3.0 if shape == "bottle" else 5.0 / 7.0) * G * math.sin(math.radians(tilt_deg))


def roll_path(x0: float, ang: float, v: float, a_rr: float, a_slope: float, dt: float = 0.004,
              t_max: float = 15.0) -> np.ndarray:
    """A ball's x-y path on a table sloping down towards +x: rolling resistance a_rr against the velocity,
    a_slope along +x. Starts at (x0, 0), heading ``ang`` off +y. Ends where it comes to rest. (N, 2)"""
    p, vel = np.array([x0, 0.0]), v * np.array([math.sin(ang), math.cos(ang)])
    out = [p.copy()]
    for _ in range(int(t_max / dt)):
        s = float(np.linalg.norm(vel))
        if s < 0.004 and a_slope < a_rr:
            break
        acc = np.array([a_slope, 0.0]) - (a_rr * vel / s if s > 1e-9 else 0.0)
        vel = vel + acc * dt
        p = p + vel * dt
        out.append(p.copy())
    return np.array(out)


def _aim_on_slope(x0: float, x_end: float, v: float, a_rr: float, a_slope: float) -> float:
    """The heading (rad off +y) that brings the ball to rest at x = x_end on the sloping table (bisection)."""
    lo, hi = -1.0, 0.6
    for _ in range(30):
        mid = (lo + hi) / 2
        if roll_path(x0, mid, v, a_rr, a_slope)[-1, 0] > x_end:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def _launch(rng, motion: str, task: dict, pr: Product, t: float, mu: float | None = None) -> dict:
    """Where and how a part enters the cell (bottom-centre position, orientation, velocity, spin)."""
    u = rng.uniform
    if motion == "roll":
        # rolled from the far end of the table, towards (and maybe past) the robot, at an angle;
        # it comes to rest after d = v²/(2a) — somewhere in, or beyond, the robot's reach
        r = pr.size[0] / 2
        a = roll_decel(float(mu), r, pr.shape)
        d = u(1.15, 1.9)
        speed_set = task.get("roll_speed")
        if task.get("roll_distance") is not None:
            d = float(task["roll_distance"])
        elif speed_set is not None:
            d = float(speed_set) ** 2 / (2 * a)              # where it then stops
        v = float(speed_set) if speed_set is not None else math.sqrt(2 * a * d)
        bottle = pr.shape == "bottle"
        # (a bottle lies across the table, as long as it is: keep it further in from the edges)
        x0 = 0.9 + u(-0.15, 0.15) * (0.4 if bottle else 1.0)
        x_end = 0.9 + u(-0.2, 0.2) * (0.4 if bottle else 1.0)     # stays on the 0.7 m wide table
        y0 = -1.25
        ang = math.atan2(x_end - x0, d)                  # heading off +y (rad)
        tilt, rail = float(task.get("tilt", 0.0) or 0.0), task.get("rail")
        if rail and not bottle:
            # rolled at the rail on the far edge (world +x), hitting it part way along; it bounces back in
            x_hit = float(rail["x"]) - r
            y_hit = y0 + u(0.65, 1.05)
            ang = math.atan2(x_hit - x0, y_hit - y0)
            v = math.sqrt(2 * a * max(d, 1.1 * math.hypot(x_hit - x0, y_hit - y0) + 0.25))
            if speed_set is not None:
                v = float(speed_set)                         # by hand: it may not reach the rail
        elif tilt and not bottle:
            # the table slopes across (downhill towards +x): the ball curves, so it is aimed up the slope —
            # like a putt's break — at the heading that brings it to rest at x_end
            ang = _aim_on_slope(x0, x_end, v, a, roll_slope_acc(tilt, pr.shape))
        vel = np.array([math.sin(ang), math.cos(ang), 0.0]) * v
        spin = np.cross([0.0, 0.0, 1.0], vel) / r        # rolling without slipping: ω = ẑ × v / r
        # the free joint's velocity is that of the body origin — the ball's bottom, the contact point, which
        # is at rest when rolling: v_o = v - ω × (r ẑ) = 0 ("vel" stays the centre's, for reading)
        v_o = vel - np.cross(spin, [0.0, 0.0, r])
        if bottle:
            # lying on its side, its axis across the way it rolls (either end first); the body's origin is the
            # middle of its base, ON the axis — which moves at the centre's speed: v_o = v
            ax = np.cross([0.0, 0.0, 1.0], vel / v) * (1.0 if u() < 0.5 else -1.0)
            R = np.column_stack([np.cross(vel / v, ax), vel / v, ax])      # body z = the bottle's axis
            R[:, 0] = np.cross(R[:, 1], R[:, 2])
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, R.flatten())
            pos = np.array([x0, y0, float(task["surface_top"]) + r + 0.0005]) - ax * pr.size[2] / 2
            return {"t": round(t, 3), "pos": [float(x) for x in pos], "quat": [float(x) for x in q],
                    "vel": [float(x) for x in vel], "spin": [float(x) for x in spin],
                    "origin_vel": [float(x) for x in vel], "mu_roll": float(mu)}
        # (on a tilted table the top is higher on the robot's side: 0.9 is the table's centre line)
        z0 = float(task["surface_top"]) + (0.9 - x0) * math.tan(math.radians(tilt)) + 0.0005
        return {"t": round(t, 3), "pos": [float(x0), y0, z0],
                "quat": [1.0, 0.0, 0.0, 0.0], "vel": [float(x) for x in vel], "spin": [float(x) for x in spin],
                "origin_vel": [float(x) for x in v_o], "mu_roll": float(mu)}
    yaw = float(u(-math.pi, math.pi))
    if motion == "belt":
        half = (0.5 - max(pr.size[:2])) / 2 - 0.03
        return {"t": round(t, 3), "pos": [0.82 + float(u(-half, half)), -1.45, 0.751], "quat": _yaw_quat(yaw),
                "vel": [0.0, float(task["belt_speed"]), 0.0], "spin": [0.0, 0.0, 0.0]}
    c = np.array(task["zone"]["centre"])
    tilt = (float(u(-0.08, 0.08)), float(u(-0.08, 0.08)))
    spin = [float(u(-0.4, 0.4)), float(u(-0.4, 0.4)), float(u(-4.0, 4.0))]
    if motion == "fall":
        # out of a chute high above the cell: a drop, sometimes tossed up a little first
        p0 = c + [u(-0.12, 0.12), u(-0.12, 0.12), 0.0]
        p0[2] = u(2.3, 2.5)
        v0 = [u(-0.2, 0.2), u(-0.2, 0.2), u(-0.3, 0.6)]
    else:
        # thrown from a launcher across the cell, landing near the zone after a flight of T s
        p0 = np.array([2.35 + u(-0.1, 0.1), u(-0.35, 0.35), u(0.9, 1.2)])
        tgt = c + [u(-0.15, 0.15), u(-0.18, 0.18), u(-0.05, 0.1)]
        T = u(0.75, 0.95)
        v0 = (tgt - p0 - 0.5 * np.array([0, 0, -G]) * T * T) / T
    pos = np.array(p0, float) - [0, 0, pr.size[2] / 2]          # bottom centre
    return {"t": round(t, 3), "pos": [float(v) for v in pos], "quat": _yaw_quat(yaw, tilt),
            "vel": [float(v) for v in v0], "spin": spin}


# --------------------------------------------------------------------------- perception
@dataclass
class Detection:
    t: float                      # when the frame was taken (sim time)
    centre: np.ndarray            # 3-D centre of the part (m)
    yaw: float | None             # yaw of the long side (rad), None for a cylinder
    product: str
    top_z: float
    px: int                       # how many pixels it covered
    tilt: float                   # top face tilt (rad)
    face: np.ndarray | None = None        # middle of the top face
    normal: np.ndarray | None = None      # top face normal
    cov: np.ndarray | None = None         # the centre's own measurement covariance (3×3, m²) — the colour
                                          # camera's: stretched along the line of sight; None: the track's R_MEAS


class Perception:
    """A static depth camera and what it makes of each frame."""

    def __init__(self, eng, camera: str, products: list[Product], size=(400, 300), noise_mm: float = 1.5,
                 rng: np.random.Generator | None = None):
        from . import cameras
        self.eng = eng
        self.cam = cameras.resolve(eng.cell, camera)
        self.products = products
        self.w, self.h = int(size[0]), int(size[1])
        self.noise = noise_mm / 1000.0
        self.rng = rng if rng is not None else np.random.default_rng(0)
        m = eng.model
        self.cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, self.cam)
        self.w, self.h = min(self.w, m.vis.global_.offwidth), min(self.h, m.vis.global_.offheight)
        # geoms that belong to a robot (arm + gripper): masked out of every frame
        robots = {r.id for r in eng.cell.robots()}
        self.robot_geom = np.zeros(m.ngeom + 1, bool)
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            while b > 0 and m.body_parentid[b] > 0:
                b = int(m.body_parentid[b])
            # the robot's bodies are "<robot id>/<link>" (its root is "<robot id>/base", not "<robot id>")
            if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").split("/")[0] in robots:
                self.robot_geom[g] = True
        f = (self.h / 2) / math.tan(math.radians(float(m.cam_fovy[self.cid])) / 2)
        self.K = np.array([[f, 0, self.w / 2], [0, f, self.h / 2], [0, 0, 1.0]])
        vv, uu = np.mgrid[0:self.h, 0:self.w]
        self._rx = (uu + 0.5 - self.w / 2) / f                 # ray through each pixel's centre (camera frame)
        self._ry = -(vv + 0.5 - self.h / 2) / f
        self.background: np.ndarray | None = None
        self.supports: list[tuple] = []          # (top z, object) surfaces parts may rest on (set by the episode)
        self.last_depth: np.ndarray | None = None
        self.last_fg: np.ndarray | None = None
        self.last_robot: np.ndarray | None = None

    def _render(self):
        from . import vision
        m, d = self.eng.model, self.eng.data
        r = vision._renderer(m, self.w, self.h)
        mujoco.mj_forward(m, d)
        r.enable_depth_rendering()
        r.update_scene(d, camera=self.cam)
        depth = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(d, camera=self.cam)
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        gid = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
        robot = self.robot_geom[np.clip(gid, 0, m.ngeom)] & (gid >= 0)
        return depth, robot

    def record_background(self, hide: list[str]) -> None:
        """The empty cell, seen from the camera (``hide``: bodies to take out of view meanwhile)."""
        m = self.eng.model
        saved = []
        for pid in hide:
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pid)
            gs = np.flatnonzero(m.geom_bodyid == b)
            saved.append((gs, m.geom_rgba[gs, 3].copy()))
            m.geom_rgba[gs, 3] = 0.0
        depth, robot = self._render()
        for gs, a in saved:
            m.geom_rgba[gs, 3] = a
        bg = depth.copy()
        bg[robot] = np.inf                # unknown behind the robot: filled in as the arm moves away
        self.background = bg

    def frame(self) -> list[Detection]:
        """One frame: detections of every part in view."""
        from scipy import ndimage
        t = self.eng.time
        depth, robot = self._render()
        depth = depth + self.rng.normal(0.0, self.noise, depth.shape).astype(depth.dtype)
        bg = self.background
        # learn the background behind where the robot stood (it is never closer than the cell)
        unknown = ~np.isfinite(bg) & ~robot
        if unknown.any():
            bg[unknown] = depth[unknown]
        rob = ndimage.binary_dilation(robot, iterations=2)
        fg = (bg - depth > FG_THRESH) & ~rob
        # where a part may be cut off: next to the robot (it hides what is behind it) or the image's edge
        cut = ndimage.binary_dilation(rob, iterations=3)
        cut[:2, :] = cut[-2:, :] = True
        cut[:, :2] = cut[:, -2:] = True
        fg = ndimage.binary_opening(fg, iterations=1)
        self.last_depth, self.last_fg, self.last_robot = depth, fg, rob
        lab, n = ndimage.label(fg)
        out = []
        if n == 0:
            return out
        Tc = np.eye(4)
        Tc[:3, :3] = self.eng.data.cam_xmat[self.cid].reshape(3, 3)
        Tc[:3, 3] = self.eng.data.cam_xpos[self.cid]
        sizes = np.bincount(lab.ravel())
        for k in range(1, n + 1):
            if sizes[k] < MIN_BLOB:
                continue
            v, u = np.nonzero(lab == k)
            z = depth[v, u].astype(float)
            pc = np.column_stack([self._rx[v, u] * z, self._ry[v, u] * z, -z])
            pw = pc @ Tc[:3, :3].T + Tc[:3, 3]
            det = self._measure(t, pw, cut[v, u])
            if det is not None:
                out.append(det)
        return out

    def _measure(self, t: float, pw: np.ndarray, cut: np.ndarray | None = None) -> Detection | None:
        """Top face of a blob → centre, yaw, product (a ball: a sphere fitted to the blob → centre)."""
        bottles = [p for p in self.products if p.shape == "bottle"]
        if bottles:
            hit = _lying_bottle(pw, bottles, self.supports, cut)
            if hit is None:
                return None
            c, pr, axis = hit
            yaw = _wrap(math.atan2(axis[1], axis[0]), math.pi)     # the axis' direction: tracked like a box's yaw
            return Detection(t, c, yaw, pr.key, float(c[2] + pr.size[0] / 2), len(pw), 0.0)
        balls = [p for p in self.products if p.shape == "sphere"]
        if balls:
            hit = _ball(pw, balls)
            if hit is not None:
                c, pr = hit
                return Detection(t, c, None, pr.key, float(c[2] + pr.size[0] / 2), len(pw), 0.0)
            if len(balls) == len(self.products):
                return None
        fit = _top_face(pw, self.rng)
        if fit is None:
            return None
        top, nrm, c0 = fit
        # a small face's tilt is mostly noise (a can's top is ~12 × 12 depth pixels): trust the fit only
        # as far as the face is big enough to measure it, otherwise lean on "upright"
        trust = float(np.clip((len(top) - 40) / 250.0, 0.0, 1.0))
        if math.degrees(math.acos(min(1.0, abs(nrm[2])))) > 35:
            trust = 0.0
        nrm = trust * nrm + (1 - trust) * np.array([0.0, 0.0, 1.0])
        nrm /= np.linalg.norm(nrm)
        tilt = float(math.acos(min(1.0, abs(nrm[2]))))
        # coordinates in the face's own plane (a tilted face seen in x-y would look shorter)
        e1 = np.array([1.0, 0.0, 0.0]) - nrm * nrm[0]
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(nrm, e1)
        uv = (top - c0) @ np.column_stack([e1, e2])
        ang, (ext_a, ext_b), ctr, corners = _min_rect(uv)
        # which product: footprint, and shape — a circle leaves the corners of its square empty
        best, cost = None, math.inf
        square_ish = corners > 0.025
        # resting on a known surface (the belt): its height is measurable too — a can and a square block
        # can have the same footprint
        h_seen = None
        for z, obj in self.supports:
            if obj is not None and 0.03 < c0[2] - z < 0.2 and abs(nrm[2]) > 0.97:
                from . import snapping
                if snapping.contains(obj, c0[:2]):
                    h_seen = float(c0[2] - z)
        for p in self.products:
            if p.shape == "cylinder":
                cst = abs(ext_a - p.size[0]) + abs(ext_b - p.size[0]) + (0.04 if square_ish else 0.0)
            else:
                cst = abs(ext_a - p.size[0]) + abs(ext_b - p.size[1]) + (0.0 if square_ish else 0.04)
            if h_seen is not None:
                cst += 2.0 * abs(h_seen - p.size[2])
            if cst < cost:
                best, cost = p, cst
        if best is None or cost > 0.06:
            return None
        if best.shape == "cylinder":
            ctr = uv.mean(0)
        face = c0 + e1 * ctr[0] + e2 * ctr[1]
        centre = face - nrm * best.size[2] / 2
        yaw = None
        if best.shape != "cylinder":
            d = e1 * math.cos(ang) + e2 * math.sin(ang)
            yaw = _wrap(math.atan2(d[1], d[0]), math.pi)
        return Detection(t, centre, yaw, best.key, float(face[2]), len(pw), tilt, face, nrm)


def fit_sphere(pw: np.ndarray) -> tuple[np.ndarray, float]:
    """Algebraic least-squares sphere (Kåsa): |p|² = 2 p·c + k with k = R² - |c|² is LINEAR in (c, k).
    Returns (centre, radius)."""
    A = np.column_stack([2 * pw, np.ones(len(pw))])
    b = (pw ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:3]
    return c, float(math.sqrt(max(sol[3] + c @ c, 1e-12)))


def fit_sphere_r(pw: np.ndarray, c0: np.ndarray, r: float, iters: int = 6) -> tuple[np.ndarray, float]:
    """Geometric fit with the radius KNOWN: Gauss-Newton on Σ (|p_i - c| - r)². Jacobian of each
    residual w.r.t. c is -(p_i - c)/|p_i - c|. Returns (centre, RMS residual)."""
    c = np.asarray(c0, float).copy()
    for _ in range(iters):
        d = pw - c
        n = np.linalg.norm(d, axis=1)
        n = np.maximum(n, 1e-9)
        res = n - r
        J = -d / n[:, None]
        dc, *_ = np.linalg.lstsq(J, -res, rcond=None)
        c = c + dc
        if np.linalg.norm(dc) < 1e-5:
            break
    res = np.linalg.norm(pw - c, axis=1) - r
    return c, float(np.sqrt(np.mean(res ** 2)))


def _ball(pw: np.ndarray, balls: list[Product]):
    """Is this blob one of the balls? (centre, product) or None. The blob is the visible cap of the
    ball: fit a free sphere first (its radius says which ball), then refit with that ball's known radius
    — robust even when the arm hides part of it."""
    if len(pw) < 15:
        return None
    c0, R = fit_sphere(pw)
    best = None
    for pr in balls:
        r = pr.size[0] / 2
        c, rms = fit_sphere_r(pw, c0 if abs(R - r) < 0.03 else pw.mean(0) - [0, 0, r * 0.5], r)
        score = rms + 0.5 * abs(R - r)
        if best is None or score < best[0]:
            best = (score, c, pr, rms, R)
    _, c, pr, rms, R = best
    if rms > 0.004 or abs(R - pr.size[0] / 2) > 0.012:
        return None
    return c, pr


def fit_circle_r(q: np.ndarray, c0: np.ndarray, r: float, iters: int = 8) -> tuple[np.ndarray, float]:
    """2-D circle with the radius KNOWN through points q (N×2): Gauss-Newton on Σ (|q_i - c| - r)².
    Returns (centre, RMS residual)."""
    c = np.asarray(c0, float).copy()
    for _ in range(iters):
        d = q - c
        n = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        J = -d / n[:, None]
        dc, *_ = np.linalg.lstsq(J, -(n - r), rcond=None)
        c = c + dc
        if np.linalg.norm(dc) < 1e-5:
            break
    return c, float(np.sqrt(np.mean((np.linalg.norm(q - c, axis=1) - r) ** 2)))


def _lying_bottle(pw: np.ndarray, bottles: list[Product], supports: list[tuple], cut: np.ndarray | None = None):
    """Is this blob a bottle lying on its side? (centre, product, axis) or None.

    * Its **axis** is the blob's long direction in x-y (principal component): a lying bottle is a long
      Ø × L strip seen from any angle.
    * The **axis line** comes from the body's cross-section: the points along the top of the body, seen
      along the axis, lie on a circle of the bottle's radius — a known-radius circle fit (with one pass of
      outlier rejection) gives the axis position across and its height. Only the top of the body is used:
      the shoulder, neck and cap sit lower.
    * Along the axis: that strip ends sharply at the **base** (a flat end) and well short of the cap (the
      shoulder). So the base is the strip's end nearer the blob's end — sharper than the blob's extent, whose
      cap end is a few noisy pixels. The point returned is the middle of the body (the centre of mass).
      An end that is **cut off** (``cut``: its pixels border the robot, which hides what is behind it, or the
      image's edge) isn't trusted: then the other end gives the centre, and with both cut off, nothing does.
    * Which bottle: radius and length, against the catalogue."""
    if len(pw) < 30:
        return None
    xy = pw[:, :2]
    m = xy.mean(0)
    w, V = np.linalg.eigh(np.cov((xy - m).T))
    a2 = V[:, 1]                                          # the long direction
    n2 = np.array([-a2[1], a2[0]])
    s = (xy - m) @ a2                                     # along the axis
    lo, hi = np.percentile(s, 0.5), np.percentile(s, 99.5)
    length = float(hi - lo) + 0.006                       # the extreme pixels sample just inside the ends
    zt = float(np.percentile(pw[:, 2], 97))
    best = None
    for pr in bottles:
        r = pr.size[0] / 2
        body = pw[:, 2] > zt - 0.35 * r                   # the body's top strip: above the shoulder (0.66 r)
        if body.sum() < 12:
            continue
        q = np.column_stack([(xy[body] - m) @ n2, pw[body, 2]])
        c2, rms = fit_circle_r(q, np.array([float(np.median(q[:, 0])), zt - r]), r)
        res = np.abs(np.linalg.norm(q - c2, axis=1) - r)
        keep = res < max(3 * rms, 0.003)
        if keep.sum() >= 12 and keep.sum() < len(q):
            c2, rms = fit_circle_r(q[keep], c2, r)
        # it rests on a support: its axis is r above it
        z_sup = min(abs(c2[1] - r - z) for z, _ in supports) if supports else 0.0
        score = rms + 0.25 * abs(length - pr.size[2]) + 0.5 * z_sup
        if best is None or score < best[0]:
            best = (score, pr, c2, rms, z_sup, body)
    if best is None:
        return None
    _, pr, c2, rms, z_sup, body = best
    if rms > 0.0035 or z_sup > 0.012:
        return None
    if cut is not None and not (cut[s < lo + 0.012].any() or cut[s > hi - 0.012].any())             and abs(length - pr.size[2]) > 0.05:
        return None
    sb = s[body]
    b_lo, b_hi = np.percentile(sb, 0.5), np.percentile(sb, 99.5)
    half = pr.size[2] / 2
    if cut is None:
        cut_lo = cut_hi = False
    else:
        cut_lo = bool(cut[s < lo + 0.012].any())
        cut_hi = bool(cut[s > hi - 0.012].any())
    base_lo = (b_lo - lo) <= (hi - b_hi)                  # the strip reaches the low end: the base is there
    if cut_lo and cut_hi:
        return None                                       # both ends hidden: the tracker coasts on
    # the point tracked (and gripped) is the middle of the BODY — the bottle's centre of mass (its mass is in
    # the body, not the neck): held there, it doesn't swing round in the jaw
    com = BOTTLE_BODY / 2 * pr.size[2]                    # from the base
    if base_lo:
        mid = (b_lo - 0.003 + com) if not cut_lo else (hi + 0.003 - pr.size[2] + com)
    else:
        mid = (b_hi + 0.003 - com) if not cut_hi else (lo - 0.003 + pr.size[2] - com)
    c = np.r_[m + a2 * mid + n2 * c2[0], c2[1]]
    return c, pr, np.r_[a2, 0.0]


def _top_face(pw: np.ndarray, rng, tol: float = 0.004):
    """RANSAC: the plane facing up (within 40°) that most of the upper points lie on — the part's top
    face, without the strips of side face a camera off to one side also sees. (points on it, normal, a point)"""
    hi = pw[pw[:, 2] >= np.percentile(pw[:, 2], 40)]
    if len(hi) < 12:
        return None
    best = None
    for _ in range(48):
        a, b, c = hi[rng.choice(len(hi), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = float(np.linalg.norm(n))
        if nn < 1e-9:
            continue
        n /= nn
        if n[2] < 0:
            n = -n
        if n[2] < 0.75:
            continue
        cnt = int((np.abs((pw - a) @ n) < tol).sum())
        if best is None or cnt > best[0]:
            best = (cnt, n, a)
    if best is None or best[0] < 12:
        return None
    n, a = best[1], best[2]
    for _ in range(2):                              # refine on the inliers
        on = pw[np.abs((pw - a) @ n) < tol]
        a = on.mean(0)
        _, _, vt = np.linalg.svd(on - a, full_matrices=False)
        n = vt[2] if vt[2][2] >= 0 else -vt[2]
    on = pw[np.abs((pw - a) @ n) < tol]
    if len(on) < 12:
        return None
    return on, n, on.mean(0)


def _min_rect(xy: np.ndarray):
    """Minimum-area rectangle of 2-D points: (angle of its long side, (long, short) extent, centre,
    how much of it the points fill)."""
    c = xy.mean(0)
    p = xy - c
    best = None
    for coarse in (np.radians(np.arange(0, 90, 3.0)),):
        for a in coarse:
            ca, sa = math.cos(a), math.sin(a)
            r = p @ np.array([[ca, -sa], [sa, ca]])
            area = np.ptp(r[:, 0]) * np.ptp(r[:, 1])
            if best is None or area < best[0]:
                best = (area, a)
    a0 = best[1]
    for a in a0 + np.radians(np.arange(-3, 3.01, 0.25)):
        ca, sa = math.cos(a), math.sin(a)
        r = p @ np.array([[ca, -sa], [sa, ca]])
        area = np.ptp(r[:, 0]) * np.ptp(r[:, 1])
        if area < best[0]:
            best = (area, a)
    a = best[1]
    ca, sa = math.cos(a), math.sin(a)
    r = p @ np.array([[ca, -sa], [sa, ca]])
    lo, hi = r.min(0), r.max(0)
    # the pixels sample the face's inside: widen by about one pixel's footprint
    pad = 2.0 * float(np.median(np.abs(np.diff(np.sort(r[:, 0]))))) + 0.002
    ext = hi - lo + pad
    mid = (lo + hi) / 2
    ctr = c + mid @ np.array([[ca, -sa], [sa, ca]]).T
    long_first = ext[0] >= ext[1]
    ang = a if long_first else a + math.pi / 2
    ext = (float(max(ext)), float(min(ext)))
    # share of points in the rectangle's corners (outside the inscribed ellipse's reach): a circle has none
    nx_ = (r[:, 0] - mid[0]) / max((hi[0] - lo[0]) / 2, 1e-6)
    ny_ = (r[:, 1] - mid[1]) / max((hi[1] - lo[1]) / 2, 1e-6)
    corners = float(np.mean((np.abs(nx_) > 0.8) & (np.abs(ny_) > 0.8)))
    return _wrap(ang, math.pi), ext, ctr, corners


def _wrap(a: float, period: float) -> float:
    """a into [-period/2, period/2)."""
    if period <= 0:
        return a
    return (a + period / 2) % period - period / 2


# --------------------------------------------------------------------------- tracking
class Track:
    """One part followed through the frames: Kalman filters for position/velocity and yaw/spin."""
    _next = 1
    #: measurement noise of a detected centre (m, σ per axis): a top-face fit
    R_MEAS = (0.003, 0.003, 0.004)

    def __init__(self, det: Detection, product: Product, supports: list[tuple]):
        self.id = Track._next
        Track._next += 1
        self.product = product
        self.votes: dict[str, int] = {product.key: 1}
        self.supports = supports
        self.x = np.r_[det.centre, 0.0, 0.0, 0.0]
        self.P = np.diag([0.004 ** 2] * 3 + [1.5 ** 2] * 3)
        if det.cov is not None:
            self.P[:3, :3] = det.cov
        self.t = det.t
        self.yaw = np.array([det.yaw if det.yaw is not None else 0.0, 0.0])
        self.Py = np.diag([0.05 ** 2, 6.0 ** 2])
        self.n = 1
        self.n_yaw = 1 if det.yaw is not None else 0
        self.last_seen = det.t
        self.flying = True
        self.first = det.t
        self.truth: str | None = None         # for scoring only
        self.skipped = 0                      # measurements in a row left out as outliers (colour only)

    def supported(self, x=None) -> bool:
        x = self.x if x is None else x
        bottom = x[2] - self.product.rest_half
        from . import snapping
        return abs(x[5]) < 0.3 and any(abs(bottom - z) < 0.02 and (obj is None or snapping.contains(obj, x[:2]))
                                       for z, obj in self.supports)

    def _F(self, dt: float):
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        return F

    def state_at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Predicted (position, velocity) of the centre at time t (no filter update)."""
        dt = t - self.t
        p, v = self.x[:3].copy(), self.x[3:].copy()
        if self.flying:
            p = p + v * dt + 0.5 * np.array([0, 0, -G]) * dt * dt
            v = v + np.array([0, 0, -G]) * dt
            return p, v
        v[2] = 0.0
        return p + v * dt, v

    def _propagate(self, t: float) -> np.ndarray:
        p, v = self.state_at(t)
        return np.r_[p, v]

    def _Q(self, dt: float) -> np.ndarray:
        sa = 0.6 if self.flying else 0.4                     # unmodelled acceleration (m/s²)
        G_ = np.r_[np.full(3, dt * dt / 2), np.full(3, dt)]
        return np.diag(G_ ** 2) * sa ** 2

    def yaw_at(self, t: float) -> tuple[float, float]:
        dt = t - self.t
        return float(self.yaw[0] + self.yaw[1] * dt), float(self.yaw[1])

    def predict(self, t: float) -> None:
        dt = t - self.t
        if dt <= 0:
            return
        self.flying = not self.supported()
        F = self._F(dt)
        self.x = self._propagate(t)
        self.P = F @ self.P @ F.T + self._Q(dt)
        Fy = np.array([[1, dt], [0, 1.0]])
        self.yaw = Fy @ self.yaw
        Qy = np.diag([dt * dt / 2, dt]) ** 2 * 3.0 ** 2      # spin changes (rad/s²)
        self.Py = Fy @ self.Py @ Fy.T + Qy
        self.t = t

    def update(self, det: Detection, products: dict | None = None) -> None:
        if products is not None:                     # which product: what most frames said
            self.votes[det.product] = self.votes.get(det.product, 0) + 1
            self.product = products[max(self.votes, key=self.votes.get)]
            if det.face is not None:
                det.centre = det.face - det.normal * self.product.size[2] / 2
            if self.product.period == 0:
                det.yaw = None
        self.predict(det.t)
        nx = len(self.x)
        H = np.hstack([np.eye(3), np.zeros((3, nx - 3))])
        R = det.cov if det.cov is not None else np.diag(self.R_MEAS) ** 2
        y = det.centre - H @ self.x
        S = H @ self.P @ H.T + R
        if det.cov is not None and self.n >= 10:
            # outlier gate: is this measurement plausible, given how sure the track and the camera both are?
            if float(y @ np.linalg.solve(S, y)) > GATE_CHI2 and self.skipped < GATE_SKIPS:
                self.skipped += 1
                self.last_seen = det.t                # still in view: it is the measurement that is off
                return
            self.skipped = 0
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(nx) - K @ H) @ self.P
        per = self.product.period
        if det.yaw is not None and per > 0:
            if self.n_yaw == 0:
                self.yaw[0] = det.yaw
            else:
                r = _wrap(det.yaw - self.yaw[0], per)
                Hy = np.array([[1.0, 0.0]])
                Sy = (Hy @ self.Py @ Hy.T).item() + math.radians(2.0) ** 2
                Ky = (self.Py @ Hy.T / Sy).ravel()
                self.yaw = self.yaw + Ky * r
                self.Py = (np.eye(2) - np.outer(Ky, Hy)) @ self.Py
            self.n_yaw += 1
        self.n += 1
        self.last_seen = det.t
        self.flying = not self.supported()

    @property
    def converged(self) -> bool:
        sp = math.sqrt(max(self.P[0, 0], self.P[1, 1], self.P[2, 2]))
        sv = math.sqrt(max(self.P[3, 3], self.P[4, 4], self.P[5, 5]))
        yaw_ok = self.product.period == 0 or self.n_yaw >= 4
        return self.n >= 5 and sp < 0.006 and sv < 0.08 and yaw_ok


class RollTrack(Track):
    """A ball rolling on a surface: a constant-ACCELERATION Kalman filter, state x = [p, v, a] (9).
    Rolling resistance gives a nearly constant deceleration along the heading, so the model is exact
    until the ball stops; the filter learns the deceleration from the frames (the robot doesn't know the
    ball's rolling resistance). Prediction knows a ball doesn't roll backwards: it stops when v·v̂ = 0."""

    #: a sphere fitted to ~150 depth points: its centre is good to well under a millimetre
    R_MEAS = (0.001, 0.001, 0.0015)

    def __init__(self, det: Detection, product: Product, supports: list[tuple]):
        super().__init__(det, product, supports)
        if product.shape == "bottle":
            # a lying bottle's centre: the circle fit gives the axis line to ~1 mm, but along the axis it comes
            # from where the base ends — a few mm (a pixel is ~5 mm)
            self.R_MEAS = (0.003, 0.003, 0.0015)
        self.x = np.r_[det.centre, np.zeros(6)]
        self.P = np.diag([0.004 ** 2] * 3 + [1.5 ** 2] * 3 + [0.6 ** 2] * 3)
        if det.cov is not None:
            self.P[:3, :3] = det.cov

    @property
    def radius(self) -> float:
        return self.product.size[0] / 2

    def _F(self, dt: float):
        F = np.eye(9)
        F[:3, 3:6] = np.eye(3) * dt
        F[:3, 6:] = np.eye(3) * dt * dt / 2
        F[3:6, 6:] = np.eye(3) * dt
        return F

    def _Q(self, dt: float) -> np.ndarray:
        g = np.array([dt ** 3 / 6, dt * dt / 2, dt])
        if self.flying:                                     # off the table: falling — jerk is large
            S = np.eye(3) * 30.0 ** 2
        else:
            # anisotropic: the jerk is along the heading u (rolling resistance, coming to rest), hardly across
            # it (n) and not at all vertically — so the filter's uncertainty grows ALONG the path
            v = self.x[3:5]
            sp = float(np.linalg.norm(v))
            u = np.r_[v / sp, 0.0] if sp > 0.05 else None
            j_par, j_perp = ROLL_JERK
            if u is None:
                S = np.diag([j_par ** 2, j_par ** 2, 0.05 ** 2])
            else:
                n = np.array([-u[1], u[0], 0.0])
                S = j_par ** 2 * np.outer(u, u) + j_perp ** 2 * np.outer(n, n) + np.diag([0, 0, 0.05 ** 2])
        return np.kron(np.outer(g, g), S)

    def stop_time(self) -> float:
        """Time from the filter's time until the ball comes to rest (inf if it isn't slowing)."""
        v, a = self.x[3:5], self.x[6:8]
        s = float(np.linalg.norm(v))
        if s < 1e-3:
            return 0.0
        a_par = float(a @ v) / s                            # deceleration along the heading (< 0)
        return s / -a_par if a_par < -1e-4 else math.inf

    def state_at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        dt = t - self.t
        p, v, a = self.x[:3].copy(), self.x[3:6].copy(), self.x[6:].copy()
        if self.flying:
            p = p + v * dt + 0.5 * np.array([0, 0, -G]) * dt * dt
            return p, v + np.array([0, 0, -G]) * dt
        v[2] = a[2] = 0.0
        if dt <= 0:
            return p + v * dt + 0.5 * a * dt * dt, v + a * dt
        ts = self.stop_time()
        if dt >= ts:                                        # at rest from t + ts on
            return p + v * ts + 0.5 * a * ts * ts, np.zeros(3)
        return p + v * dt + 0.5 * a * dt * dt, v + a * dt

    def _propagate(self, t: float) -> np.ndarray:
        x = self._F(t - self.t) @ self.x
        if not self.flying:
            x[5] = x[8] = 0.0
        return x

    def update(self, det: Detection, products: dict | None = None) -> None:
        if self.n == 1 and det.t - self.t > 1e-4:
            # two-point initialisation: the velocity from the first two centres (finite difference), so the
            # filter doesn't start from "at rest" — that start shows up as a large false deceleration
            dt = det.t - self.t
            v = (det.centre - self.x[:3]) / dt
            v[2] = 0.0
            sr = np.sqrt(np.diag(det.cov)) if det.cov is not None else np.array(self.R_MEAS)
            self.x = np.r_[det.centre, v, np.zeros(3)]
            self.P = np.diag(np.r_[sr ** 2, 2 * sr ** 2 / dt ** 2, [0.6 ** 2] * 3])
            self.t = det.t
            self.n += 1
            self.last_seen = det.t
            self.flying = not self.supported()
            return
        super().update(det, products)

    def cov_at(self, t: float) -> np.ndarray:
        """Predicted 2×2 covariance of the ball's x-y position at time t (no new frames): the estimate's own
        uncertainty carried forward, F P Fᵀ. (The filter's jerk noise Q is there to let it follow the one
        sudden change — coming to rest — which the stop-aware prediction already models.)"""
        # only as far as it keeps rolling: once the prediction has it at rest (state_at holds it there), its
        # uncertainty stops growing too. Carried on with a constant-acceleration F, a stopped ball's σ_a grows
        # into tens of mm over a second or two — and the commit rule then waited on it forever.
        dt = min(max(t - self.t, 0.0), self.stop_time())
        F = self._F(dt)
        return (F @ self.P @ F.T)[:2, :2]

    @property
    def converged(self) -> bool:
        sp = math.sqrt(max(self.P[0, 0], self.P[1, 1]))
        sv = math.sqrt(max(self.P[3, 3], self.P[4, 4]))
        sa = math.sqrt(max(self.P[6, 6], self.P[7, 7]))
        return self.n >= 20 and sp < 0.003 and sv < 0.012 and sa < 0.03


class Tracker:
    def __init__(self, products: list[Product], supports: list[tuple]):
        self.products = {p.key: p for p in products}
        self.supports = supports
        self.tracks: list[Track] = []

    def update(self, dets: list[Detection], t: float) -> None:
        used = set()
        for tr in sorted(self.tracks, key=lambda tr: -tr.n):
            p, v = tr.state_at(dets[0].t if dets else t)
            best, bd = None, math.inf
            for i, d in enumerate(dets):
                if i in used:
                    continue
                dist = float(np.linalg.norm(d.centre - p)) + (0.0 if d.product == tr.product.key else 0.02)
                gate = 0.06 + 0.02 * float(np.linalg.norm(v)) + 3 * math.sqrt(tr.P[0, 0])
                if dist < gate and dist < bd:
                    best, bd = i, dist
            if best is not None:
                used.add(best)
                tr.update(dets[best], self.products)
        for i, d in enumerate(dets):
            if i not in used:
                pr = self.products[d.product]
                cls = RollTrack if pr.rolls else Track
                self.tracks.append(cls(d, pr, self.supports))
        self.tracks = [tr for tr in self.tracks if t - tr.last_seen < 0.25]


# --------------------------------------------------------------------------- the arm
class Servo:
    """Joint-space tracking controller with the arm's speed and acceleration limits."""

    def __init__(self, q0, vmax):
        self.q = np.array(q0, float)
        self.qd = np.zeros_like(self.q)
        self.vmax = np.asarray(vmax, float)
        self.amax = JOINT_ACC

    def update(self, q_tgt, qd_ff, dt: float) -> None:
        err = q_tgt - self.q
        # as fast as the target asks, but able to stop in time at the acceleration limit
        brake = np.sqrt(2 * self.amax * 0.85 * np.abs(err))
        v = np.clip(qd_ff + np.sign(err) * np.minimum(np.abs(err) * 30.0, brake), -self.vmax, self.vmax)
        dv = np.clip(v - self.qd, -self.amax * dt, self.amax * dt)
        self.qd = self.qd + dv
        self.q = self.q + self.qd * dt


def _min_jerk(s: float) -> tuple[float, float]:
    s = min(max(s, 0.0), 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5, 30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4


def _trap(x: float, f: float) -> tuple[float, float]:
    """Trapezoidal profile on [0, 1]: position and speed at normalised time x, accelerating for a
    fraction f of the time at each end."""
    x = min(max(x, 0.0), 1.0)
    vp = 1.0 / (1.0 - f)
    if x < f:
        return 0.5 * vp / f * x * x, vp * x / f
    if x <= 1 - f:
        return vp * (x - f / 2), vp
    r = 1 - x
    return 1.0 - 0.5 * vp / f * r * r, vp * r / f


def _move_time(q0, q1, vmax, amax=JOINT_ACC) -> float:
    d = np.abs(np.asarray(q1) - np.asarray(q0))
    t = np.where(d < vmax ** 2 / amax, 2 * np.sqrt(d / amax), d / vmax + vmax / amax)
    return float(t.max())


def glove_frame(pos, toward, yaw: float, max_tilt: float = math.radians(45)) -> np.ndarray:
    """Catch pose: the open jaw faces ``toward`` (back along the part's incoming velocity, like a
    glove — at most ``max_tilt`` off vertical), turned about that axis so the fingers close as near
    to direction ``yaw`` as the tilt allows. Straight up for a part dropping straight down."""
    z = np.asarray(toward, float)
    z = z / max(np.linalg.norm(z), 1e-9)
    if z[2] < math.cos(max_tilt):                        # too far over: tip it back towards vertical
        h = z[:2] / max(np.linalg.norm(z[:2]), 1e-9)
        z = np.array([h[0] * math.sin(max_tilt), h[1] * math.sin(max_tilt), math.cos(max_tilt)])
    y = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    y = y - (y @ z) * z
    if np.linalg.norm(y) < 1e-6:
        y = np.cross(z, [1.0, 0.0, 0.0])
    y /= np.linalg.norm(y)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([np.cross(y, z), y, z])
    T[:3, 3] = pos
    return T


def tool_frame(pos, yaw: float, up: bool) -> np.ndarray:
    """Tool pose at ``pos`` pointing down (pick from above) or up (catch from below); the
    fingers close along tool y, which points along ``yaw``."""
    y = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, 1.0 if up else -1.0])
    T = np.eye(4)
    T[:3, :3] = np.column_stack([np.cross(y, z), y, z])
    T[:3, 3] = pos
    return T


# --------------------------------------------------------------------------- results
@dataclass
class PartResult:
    part: str
    product: str
    outcome: str = "not seen"       # placed | dropped | missed | out of reach | not seen | not attempted
    why: str = ""
    # estimate errors when the robot committed and at the grasp
    err: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"part": self.part, "product": self.product, "outcome": self.outcome,
                **({"why": self.why} if self.why else {}), **({"estimate_error": self.err} if self.err else {})}


@dataclass
class Result:
    seed: int
    motion: str
    parts: list[PartResult] = field(default_factory=list)
    seconds: float = 0.0
    wall: float = 0.0
    #: tracking error statistics over every frame (vs the simulator's truth)
    tracking: dict = field(default_factory=dict)

    def counts(self) -> dict:
        c: dict[str, int] = {}
        for p in self.parts:
            c[p.outcome] = c.get(p.outcome, 0) + 1
        return c

    @property
    def placed(self) -> int:
        return sum(p.outcome == "placed" for p in self.parts)

    def to_dict(self) -> dict:
        return {"seed": self.seed, "motion": self.motion, "placed": self.placed, "parts": len(self.parts),
                "outcomes": self.counts(), "tracking": self.tracking, "sim_s": round(self.seconds, 1),
                "wall_s": round(self.wall, 1), "per_part": [p.to_dict() for p in self.parts]}


# --------------------------------------------------------------------------- the episode
class Episode:
    """One moving-part run: parts enter on schedule; the robot sees, tracks, intercepts, places."""

    def __init__(self, sc=None, session=None, task: dict | None = None, fps: int | None = None,
                 size=None, noise_mm: float = 1.5, latency: float = LATENCY, on_frame: Callable | None = None,
                 seed: int | None = None):
        from ..session import Session
        from .cell import Cell
        from . import planner as PL
        from . import snapping
        self.task = task if task is not None else sc.task
        self.s = session if session is not None else Session(sc.cell)
        self.eng, self.cell = self.s.engine, self.s.cell
        self.motion = self.task["motion"]
        self.rid = self.task["robot"]
        self.plan_cell = Cell.from_dict(self.cell.to_dict())
        self.kin = PL.kinematics(self.plan_cell, self.rid)
        self.vmax = np.asarray(self.kin.model.qd_max, float)
        self.products = [Product(p["key"], p["shape"], tuple(p["size"]), p["mass"], tuple(p["colour"]))
                         for p in self.task["products"]]
        self.prod = {p.key: p for p in self.products}
        self.fps = fps or (30 if self.motion == "belt" else 60)
        self.latency = latency
        self.on_frame = on_frame
        self.color = None                   # sim/d435.D435Color: the camera's colour stream (only rendered when set)
        rng = np.random.default_rng([int(self.task["seed"] if seed is None else seed), 99])
        self.sensing = self.task.get("sensing") or "depth"
        self.color_source = self.task.get("color_source") or "sharp"
        why = sensing_problem(self.motion, self.sensing, self.color_source)
        if why:
            raise ValueError(why)
        self._color_frame = -1              # "d435": the last stream frame looked at
        if self.sensing == "color":
            from . import color_track, d435
            self.percep = color_track.ColorPerception(self.eng, self.task["camera"], self.products,
                                                      self.color_source, rng)
            self.percep.in_air = self.motion in ("fall", "throw")
            self.fps = fps or self.percep.spec.fps
            if self.color_source == "d435":
                self.color = d435.D435Color(self.eng, self.task["camera"])
        else:
            if size is None:
                size = {"belt": (320, 240), "roll": (480, 360)}.get(self.motion, (400, 300))
            self.percep = Perception(self.eng, self.task["camera"], self.products, size, noise_mm, rng)
        self.gr = self.eng.gripper(self.rid)
        self.up = self.motion not in ("belt", "roll")
        tb = self.cell.get(self.task["table"])
        self.table_top = snapping.top_z(tb)
        # surfaces a part can come to rest on: the floor, the table, the belt (each only over its footprint)
        supports = [(0.0, None), (self.table_top, tb)]
        if self.task.get("conveyor"):
            conv = self.cell.get(self.task["conveyor"])
            self.belt_top = float(conv.params["size"][2])
            supports.append((self.belt_top, conv))
        self.surface = None
        if self.task.get("surface"):
            self.surface = self.cell.get(self.task["surface"])
            supports.append((snapping.top_z(self.surface), self.surface))
        self.tracker = Tracker(self.products, supports)
        self.percep.supports = supports
        self.launches = sorted(self.task["launches"], key=lambda l: l["t"])
        # parts that get thrown in must never sleep: writing the state of a sleeping body is lost, and on
        # waking MuJoCo restores a stale velocity (a can launched with a gentle spin came out tumbling)
        m = self.eng.model
        for l in self.launches:
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, l["part"])
            m.tree_sleep_policy[m.body_treeid[b]] = int(mujoco.mjtSleepPolicy.mjSLEEP_NEVER)
        self.eng.wake_all()
        self._li = 0
        self.result = Result(int(self.task["seed"]), self.motion,
                             [PartResult(l["part"], l["product"]) for l in self.launches])
        self._pr = {p.part: p for p in self.result.parts}
        self._pending: list[tuple[float, list[Detection]]] = []      # frames on their way (latency)
        self._next_frame = 0.0
        self._next_ctrl = 0.0
        self.status = "starting"
        self.frames = 0
        self._err = {"pos_mm": [], "vel_mm_s": [], "yaw_deg": [], "spin_deg_s": [], "along_mm": [], "across_mm": []}
        self.done_tracks: set[int] = set()
        self.slots = self._slots(tb)
        self._slot_i = 0
        # the arm
        self.q_ready = self._ready_q()
        R0 = self.kin.forward(self.q_ready)
        self._ready_yaw = math.atan2(R0[1, 1], R0[0, 1])
        self.servo = Servo(self.q_ready, self.vmax)
        self.eng.set_robot_joints(self.rid, self.q_ready, np.zeros_like(self.q_ready))
        self.q_ik = self.q_ready.copy()
        self._qd_ff = np.zeros_like(self.q_ready)
        self._target = None                 # callable t -> (q or T, kind, twist)
        self._fingers = self.eng._grip[self.rid]["fingers"]
        self._finger_tgt = self.gr.stroke / 2
        self._finger_cmd = self.gr.stroke / 2
        self.eng.open_gripper(self.rid, snap=True)
        self._behaviour = self._behave()
        self._wait_until: Callable[[], bool] | None = None
        self._beam: tuple[float, Callable] | None = None    # catch: (armed from, what to do when it breaks)
        mujoco.mj_forward(self.eng.model, self.eng.data)
        self.percep.record_background(hide=[])
        self.commit_log: list[dict] = []

    # ---- set-up helpers
    def _slots(self, tb) -> list[np.ndarray]:
        """Places on the table, a grid near the robot's side."""
        T = P.object_frame(tb)
        out = []
        bottles = [p for p in self.products if p.shape == "bottle"]
        if bottles:
            # bottles laid on their side ACROSS the table, side by side like a row on a shelf (the band of the
            # table the hand reaches pointing down is long and narrow): a fine grid of spots to choose from
            tx, ty = (float(v) for v in tb.params.get("size", [1.2, 0.8])[:2])
            L = max(p.size[2] for p in bottles)
            for y in np.arange(-ty / 2 + L / 2 + 0.03, ty / 2 - L / 2 - 0.029, 0.025):
                for x in np.arange(-tx / 2 + 0.07, tx / 2 - 0.069, 0.025):
                    out.append((T @ np.array([x, y, 0.0, 1.0]))[:3])
        else:
            # 200 mm apart: room for the jaw (it only opens 25 mm past a part to let go) between parts standing there
            for j in range(4):
                for i in range(6):
                    p = T @ np.array([-0.5 + i * 0.2, -0.3 + j * 0.2, 0.0, 1.0])
                    out.append(p[:3])
        # only spots the arm can really put a part on (hand down, from above and on the table) ...
        from . import planner as PL
        ok = []
        for p in out:
            good = True
            for dz in (0.08, 0.35):
                Tt = tool_frame([p[0], p[1], self.table_top + dz], float(tb.pose.rpy[2]) + (0.0 if bottles else
                                                                                             math.pi / 2), up=False)
                if PL.reach_check(self.plan_cell, self.rid, Tt).level == "bad":
                    good = False
                    break
            if good:
                ok.append(p)
        # ... filled farthest first (like palletizing): parts already standing are then beyond the hand, never
        # under the arm reaching for the next spot — nearest first, the upper arm swept them over
        ok.sort(key=lambda p: -float(np.linalg.norm(p[:2])))
        if bottles and ok:
            # as many as fit, farthest first, none in another's way: along the table (the jaw opens that way) a
            # diameter plus room for the open jaw's fingers; across it a length and a bit (held off-centre, at
            # the body)
            dx = max(p.size[0] for p in bottles) + 0.065
            dy = max(p.size[2] for p in bottles) + 0.12
            Ti = np.linalg.inv(T)
            loc = [(Ti @ np.r_[p, 1.0])[:2] for p in ok]
            chosen: list[int] = []
            for i, q in enumerate(loc):
                if all(abs(q[0] - loc[j][0]) >= dx or abs(q[1] - loc[j][1]) >= dy for j in chosen):
                    chosen.append(i)
            ok = [ok[i] for i in chosen]
        return ok or out

    def _ready_pose(self) -> np.ndarray:
        c = np.array(self.task["zone"]["centre"], float)
        if self.motion == "belt":
            return tool_frame([c[0], -0.25, self.belt_top + 0.25], math.pi / 2, up=False)
        if self.motion == "roll":                     # above the table, jaw closing along the roll direction
            return tool_frame([c[0] - 0.1, -0.3, c[2] + 0.3], math.pi / 2, up=False)
        # where a catch starts: above the catch height, since the arm moves down with the part
        # the jaw ready across the usual line of flight (throws come in along x: close along y), so a
        # catch rarely needs a big turn of the wrist
        return tool_frame(c + [0.0, 0.0, READY_RISE], math.pi / 2 if self.motion == "throw" else 0.0, up=True)

    def _ready_q(self) -> np.ndarray:
        from . import planner as PL
        from .library import ROBOTS
        entry = ROBOTS[self.cell.get(self.rid).params["model"]]
        home = np.array(entry.home, float)
        q = PL.solve(self.kin, self._ready_pose(), home, home)
        if q is None:
            raise ValueError("The robot can't reach its ready pose over the work zone")
        return q

    # ---- IK of a moving target
    def _ik(self, T: np.ndarray) -> np.ndarray | None:
        from . import planner as PL
        res = self.kin.inverse(PL._pose_vec(T), q_init=self.q_ik, max_iter=40)
        if not res.success:
            return None
        q = PL._unwrap(res.q, self.q_ik, self.kin)
        if not self.kin.in_limits(q):
            return None
        return q

    def _solve(self, T: np.ndarray, prefer=None, fast: bool = False) -> np.ndarray | None:
        """Joints for pose T on the arm's current branch: a warm-started IK from where the arm is
        (fast — the intercept search calls this many times), the full multi-seed solver if that fails."""
        from . import planner as PL
        prefer = self.servo.q if prefer is None else np.asarray(prefer, float)
        res = self.kin.inverse(PL._pose_vec(T), q_init=prefer, max_iter=25)
        if res.success:
            q = PL._unwrap(res.q, prefer, self.kin)
            if self.kin.in_limits(q) and PL._back_reach(self.kin, q) <= 0:
                return q
        if fast:
            return None
        return PL.solve(self.kin, T, prefer, self.q_ready, max_iter=60)

    # ---- time
    def advance(self, seconds: float):
        eng = self.eng
        end = eng.time + seconds
        while eng.time < end - 1e-9:
            nxt = min(end, eng.time + CHUNK)
            dt = max(nxt - eng.time, eng.model.opt.timestep)
            eng.step(dt, control=self._control)
            self._recheck()
            yield dt

    def _control(self, eng) -> None:
        """Before every physics step: feed parts, take camera frames, run the behaviour, drive the arm."""
        t = eng.time
        while self._li < len(self.launches) and self.launches[self._li]["t"] <= t:
            self._launch(self.launches[self._li])
            self._li += 1
        if self.color is not None:                  # the D435 colour stream, while someone watches it
            self.color.on_step(t)
        if self.sensing == "color" and self.color_source == "d435":
            fr = self.color.latest                  # a frame off the stream: its last row has been read out
            if fr is not None and fr.index != self._color_frame:
                self._color_frame = fr.index
                dets = self.percep.detect_frame(fr)
                self._pending.append((t + self.latency, dets, fr.timestamp))
                self.frames += 1
                if self.on_frame is not None:
                    self.on_frame(self)
        elif t >= self._next_frame - 1e-9:
            self._next_frame += 1.0 / self.fps
            dets = self.percep.frame()
            self._pending.append((t + self.latency, dets, t))
            self.frames += 1
            if self.on_frame is not None:
                self.on_frame(self)
        while self._pending and self._pending[0][0] <= t + 1e-9:
            _, dets, tf = self._pending.pop(0)
            self.tracker.update(dets, tf)
            self._score(tf)
        if t >= self._next_ctrl - 1e-9:
            self._next_ctrl += CTRL_DT
            self._tick(t)
        dt = eng.model.opt.timestep
        self.servo.update(self.q_ik, self._qd_ff, dt)
        eng.set_robot_joints(self.rid, self.servo.q, self.servo.qd)
        if self._beam is not None and t >= self._beam[0] and self._beam_broken():
            self._beam[1]()
        # fingers: a fast pneumatic jaw, not instantaneous
        step = FINGER_SPEED * dt
        self._finger_cmd += float(np.clip(self._finger_tgt - self._finger_cmd, -step, step))
        if len(self._fingers):
            eng.data.ctrl[self._fingers] = self._finger_cmd

    def _launch(self, l: dict) -> None:
        eng = self.eng
        m, d = eng.model, eng.data
        eng.wake_all()
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, l["part"])
        j = m.body_jntadr[b]
        qa, da = m.jnt_qposadr[j], m.jnt_dofadr[j]
        d.qpos[qa:qa + 3] = l["pos"]
        d.qpos[qa + 3:qa + 7] = l["quat"]
        d.qvel[da:da + 3] = l.get("origin_vel", l["vel"])
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.array(l["quat"]))
        d.qvel[da + 3:da + 6] = R.reshape(3, 3).T @ np.array(l["spin"])   # free joint: body-frame angular velocity
        eng.wake_all()
        self._pr[l["part"]].outcome = "not attempted"

    # ---- truth (scoring only)
    def truth(self, pid: str) -> tuple[np.ndarray, np.ndarray, float, float]:
        """True (centre, velocity, yaw, spin about z) of a part."""
        eng = self.eng
        m, d = eng.model, eng.data
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pid)
        R = d.xmat[b].reshape(3, 3)
        h = float(eng.part_obj(pid).params["size"][2])
        c = d.xpos[b] + R @ [0, 0, h / 2]
        j = m.body_jntadr[b]
        da = m.jnt_dofadr[j]
        w = R @ d.qvel[da + 3:da + 6]
        v = d.qvel[da:da + 3] + np.cross(w, R @ [0, 0, h / 2])
        if self.motion == "roll" and eng.part_obj(pid).params.get("shape") == "bottle":
            # rolled on its side: what is tracked is the middle of its body (its centre of mass), its axis (z)
            c = d.xpos[b] + R @ [0, 0, BOTTLE_BODY / 2 * h]
            v = d.qvel[da:da + 3] + np.cross(w, R @ [0, 0, BOTTLE_BODY / 2 * h])
            return c, v.copy(), math.atan2(R[1, 2], R[0, 2]), float(w[2])
        return c, v.copy(), math.atan2(R[1, 0], R[0, 0]), float(w[2])

    def _set(self, pid: str | None, outcome: str, why: str = "") -> None:
        """Record a part's outcome. Final outcomes (placed / dropped / missed / out of reach) stick."""
        if not pid:
            return
        r = self._pr[pid]
        if (r.outcome in ("placed", "dropped", "missed", "out of reach") and outcome != r.outcome
                and outcome != "placed"):           # a later pick that puts it on the table still counts
            return
        r.outcome, r.why = outcome, why

    def _resting_ok(self, pid: str, pr: Product | None = None) -> bool:
        """Is the part resting the way it should on the table: upright — or, a ball, any way up; a bottle
        rolled in, lying on its side (its axis level, its centre one radius up)."""
        b = mujoco.mj_name2id(self.eng.model, mujoco.mjtObj.mjOBJ_BODY, pid)
        zz = abs(self.eng.data.xmat[b].reshape(3, 3)[2, 2])
        prm = self.eng.part_obj(pid).params
        if prm.get("shape") == "ball":
            return True
        if self.motion == "roll" and prm.get("shape") == "bottle":
            return zz < 0.1
        return zz > 0.95

    def _rest_half(self, pid: str) -> float:
        prm = self.eng.part_obj(pid).params
        if prm.get("shape") == "ball" or (self.motion == "roll" and prm.get("shape") == "bottle"):
            return float(prm["size"][0]) / 2
        return float(prm["size"][2]) / 2

    def _recheck(self) -> None:
        """A placed part that no longer stands upright on the table isn't placed (checked as the run goes, so
        the live count stays true, and once more at the end)."""
        from . import snapping
        tb = self.cell.get(self.task["table"])
        m, d = self.eng.model, self.eng.data
        for p in self.result.parts:
            if p.outcome != "placed" or p.part in self.eng.gripped(self.rid):
                continue
            c, _, _, _ = self.truth(p.part)
            upright = self._resting_ok(p.part)
            if not (upright and snapping.contains(tb, c[:2]) and abs(c[2] - (self.table_top + self._rest_half(p.part)))
                    < 0.02):
                p.outcome, p.why = "dropped", "knocked over after it was placed"

    def _launched(self) -> list[str]:
        return [l["part"] for l in self.launches[:self._li]]

    def _match(self, tr: Track) -> str | None:
        p, _ = tr.state_at(self.eng.time)
        best, bd = None, 0.08
        for pid in self._launched():
            c = self.truth(pid)[0]
            dd = float(np.linalg.norm(c - p))
            if dd < bd:
                best, bd = pid, dd
        return best

    def _errors(self, tr: Track, pid: str) -> dict:
        t = self.eng.time
        c, v, yaw, w = self.truth(pid)
        p, ve = tr.state_at(t)
        out = {"pos_mm": round(float(np.linalg.norm(p - c)) * 1000, 1),
               "vel_mm_s": round(float(np.linalg.norm(ve - v)) * 1000, 1)}
        if isinstance(tr, RollTrack) and float(np.linalg.norm(v[:2])) > 0.02:
            u = v[:2] / np.linalg.norm(v[:2])                 # split along / across the TRUE heading
            e = (p - c)[:2]
            out["along_mm"] = round(float(e @ u) * 1000, 1)
            out["across_mm"] = round(float(e @ np.array([-u[1], u[0]])) * 1000, 1)
        per = tr.product.period
        if per > 0:
            ye, we = tr.yaw_at(t)
            out["yaw_deg"] = round(abs(math.degrees(_wrap(ye - yaw, per))), 2)
            out["spin_deg_s"] = round(abs(math.degrees(we - w)), 1)
        return out

    def _score(self, tf: float) -> None:
        """Estimate errors (vs the simulator's truth) for parts in play: in flight for a catch, riding
        the belt for a belt pick. Parts lying where they fell, or already in the jaw, don't count."""
        for tr in self.tracker.tracks:
            if tr.n < 5 or tr.id in self.done_tracks:
                continue
            if (self.motion in ("belt", "roll")) == tr.flying:
                continue
            if self.motion != "belt" and tr.state_at(tf)[0][2] < self.task["zone"]["centre"][2] - 0.15:
                continue                       # below the catch zone: it hit something, or is about to
            pid = self._match(tr)
            if pid is None or pid in self.eng.gripped(self.rid):
                continue
            tr.truth = pid
            e = self._errors(tr, pid)
            for k, v in e.items():
                self._err[k].append(v)

    # ---- the behaviour: a generator of targets, advanced every control tick
    def _tick(self, t: float) -> None:
        if self._wait_until is not None and not self._wait_until():
            self._apply_target(t)
            return
        self._wait_until = None
        try:
            nxt = next(self._behaviour)
        except StopIteration:
            nxt = None
        if nxt is not None:
            self._target, self._wait_until = nxt
        self._apply_target(t)

    _qd_ff = np.zeros(6)
    _ik_misses = 0

    def _apply_target(self, t: float) -> None:
        if self._target is None:
            return
        kind, val, vel = self._target(t)
        if kind == "q":
            self.q_ik = np.asarray(val, float)
            self._qd_ff = np.asarray(vel, float) if vel is not None else np.zeros_like(self.q_ik)
            return
        q = self._ik(val)
        if q is None:
            # keep the last good target; through a brief miss keep moving (a hand riding along a belt must not
            # stop for one tick), but after a few in a row HOLD — a stale velocity feedforward kept the arm
            # drifting on, down into the part it had just put on the table
            self._ik_misses += 1
            if self._ik_misses >= 3:
                self._qd_ff = np.zeros_like(self.q_ik)
            return
        self._ik_misses = 0
        self.q_ik = q
        if vel is not None:
            J = self.kin.jacobian(q)
            self._qd_ff = np.clip(np.linalg.lstsq(J, vel, rcond=1e-3)[0], -self.vmax, self.vmax)
        else:
            self._qd_ff = np.zeros_like(q)

    # primitives -------------------------------------------------------------
    def _joint_move(self, q1, speed: float = 0.8):
        """A synchronised joint move with a trapezoidal speed profile, like a UR movej: the slowest
        joint sets the time, every joint starts and stops together."""
        q0 = self.servo.q.copy()
        q1 = np.asarray(q1, float)
        d = np.abs(q1 - q0)
        v, a = self.vmax * speed, JOINT_ACC * speed
        k = int(np.argmax(np.where(d < v ** 2 / a, 2 * np.sqrt(d / a), d / v + v / a)))
        if d[k] < 1e-6:
            dur, f = 0.05, 0.5
        elif d[k] < v[k] ** 2 / a[k]:
            dur, f = 2 * math.sqrt(d[k] / a[k]), 0.5
        else:
            dur = d[k] / v[k] + v[k] / a[k]
            f = (v[k] / a[k]) / dur
        dur = max(dur, 0.1)
        t0 = self.eng.time

        def tgt(t):
            s_, ds = _trap((t - t0) / dur, f)
            return "q", q0 + (q1 - q0) * s_, (q1 - q0) * ds / dur
        self.q_ik = self.servo.q.copy()
        return tgt, (lambda: self.eng.time >= t0 + dur and np.abs(self.servo.q - q1).max() < 0.01)

    def _line(self, T0, T1, dur: float):
        t0 = self.eng.time
        from scipy.spatial.transform import Rotation as Rot, Slerp
        sl = Slerp([0, 1], Rot.from_matrix([T0[:3, :3], T1[:3, :3]]))
        rv = (Rot.from_matrix(T1[:3, :3]) * Rot.from_matrix(T0[:3, :3]).inv()).as_rotvec()

        def tgt(t):
            s, ds = _min_jerk((t - t0) / dur)
            T = np.eye(4)
            T[:3, :3] = sl([s]).as_matrix()[0]
            T[:3, 3] = T0[:3, 3] + (T1[:3, 3] - T0[:3, 3]) * s
            return "T", T, np.r_[(T1[:3, 3] - T0[:3, 3]) * ds / dur, rv * ds / dur]
        return tgt, (lambda: self.eng.time >= t0 + dur)

    def _rise(self, T_from: np.ndarray, z_want: float, z_min: float, speed: float = 0.5):
        """Straight up from ``T_from`` to height ``z_want`` (or as high as the arm can get, not below
        ``z_min``), solved up front with the full IK and done as a joint move — a Cartesian line whose IK
        fails part way silently stops short. Returns the height reached (via the generator's value)."""
        for z in np.arange(z_want, z_min - 1e-6, -0.05):
            T = T_from.copy()
            T[2, 3] = z
            q = self._solve(T)
            if q is not None:
                yield self._joint_move(q, speed)
                return float(z)
        return float(self._tcp()[2, 3])

    def _hold(self, seconds: float):
        q = self.servo.q.copy()
        t0 = self.eng.time
        return (lambda t: ("q", q, None)), (lambda: self.eng.time >= t0 + seconds)

    def _tcp(self) -> np.ndarray:
        return self.kin.forward(self.servo.q)

    def _beam_broken(self) -> bool:
        """The jaw's through-beam sensor: a light beam across the jaw at the TCP, between the pads.
        Broken = something that isn't the robot is between the fingers (a real catch gripper has one)."""
        from . import parts
        m, d = self.eng.model, self.eng.data
        p, R = self.eng.tcp_pose(self.rid)
        half = max(float(self._finger_cmd) - 0.008, 0.005)
        start = p - R[:, 1] * half
        gid = np.array([-1], np.int32)
        dist = mujoco.mj_ray(m, d, start, R[:, 1] * (2 * half), None, 1, -1, gid)
        if dist < 0 or dist > 1.0 or gid[0] < 0:
            return False
        oid = self.eng.object_of_geom(int(gid[0]))
        obj = self.eng.part_obj(oid) if oid else None
        return obj is not None and parts.is_part(obj)

    def _close(self, width: float) -> None:
        """Close the jaw (contact physics decides whether it holds)."""
        g = self.gr
        # the part between the fingers, for the engine's hold watch (which part it is doesn't steer anything)
        p = self._tcp()[:3, 3]
        near = [(float(np.linalg.norm(self.truth(pid)[0] - p)), pid) for pid in self._launched()]
        near = [n for n in near if n[0] < 0.12]
        self.eng.grip(self.rid, min(near)[1] if near else None)
        self._finger_cmd = self._finger_tgt                      # start from where the fingers are
        self._finger_tgt = max(0.0, width / 2 - 0.004)          # squeeze past the part: force-limited

    def _open(self, width: float | None = None) -> None:
        """Open the jaw — fully, or to ``width`` (letting go of a part without the fingers swinging out
        into whatever stands next to it)."""
        self.eng.release(self.rid)
        self._finger_cmd = self._finger_tgt
        self._finger_tgt = self.gr.stroke / 2 if width is None else min(self.gr.stroke / 2, width / 2)

    # choosing a part --------------------------------------------------------
    def _candidates(self) -> list[Track]:
        from . import snapping
        out = []
        now = self.eng.time
        for tr in self.tracker.tracks:
            if tr.id in self.done_tracks or not tr.converged:
                continue
            if tr.product.grip_width > self.gr.stroke - 0.02:
                continue
            p, v = tr.state_at(now)
            if np.linalg.norm(p - self._tcp()[:3, 3]) < 0.15:
                continue                              # the part in the jaw (or just let go of)
            if self.motion == "roll":
                if tr.flying or self.surface is None or not snapping.contains(self.surface, p[:2]):
                    continue                          # off the table (fell, or already placed)
            elif self.motion == "belt":
                if tr.flying:
                    continue
            elif not tr.flying:
                continue
            out.append(tr)
        if self.motion == "belt":                     # the one furthest downstream first
            out.sort(key=lambda tr: -tr.state_at(now)[0][1])
        else:
            out.sort(key=lambda tr: tr.first)
        return out

    def _grip_yaw(self, tr: Track, t: float, current: float) -> float:
        """Jaw direction (tool y) at time t: across the part's short side, the nearest of the
        symmetric choices to where the jaw points now."""
        if tr.product.period == 0:
            return current
        ye, _ = tr.yaw_at(t)
        base = ye + math.pi / 2                      # across the long side = along the short one
        # catching: a box whose long side fits the open jaw may be closed on either way round — the wrist
        # then never turns more than 45° (a 90° turn of a UR10e wrist takes longer than a drop)
        sym = math.pi / 2 if self.up and tr.product.size[0] <= self.gr.stroke - 0.035 else math.pi
        return current + _wrap(base - current, sym)

    def _catch_frame(self, pr: Product, pos, v, yaw: float, part_yaw: float) -> np.ndarray:
        """The glove pose for a catch, checked against the part's width across the open jaw.
        A cylinder is caught with the jaw closing across its line of flight (the tilt then never widens
        it across the jaw); a box keeps the jaw across its short side, and the glove tilts less until the
        upright box, seen along the jaw, fits the opening with room to spare."""
        v = np.asarray(v, float)
        if pr.shape == "cylinder":
            vh = v[:2]
            if np.linalg.norm(vh) > 0.2:
                yaw = yaw + _wrap(math.atan2(vh[0], -vh[1]) - yaw, math.pi)
            return glove_frame(pos, -v, yaw)
        L, W, H = pr.size
        ax = np.array([math.cos(part_yaw), math.sin(part_yaw), 0.0])
        ay = np.array([-ax[1], ax[0], 0.0])
        tilt = math.acos(min(1.0, max(-1.0, float(-v[2] / max(np.linalg.norm(v), 1e-9)))))
        for f in (1.0, 0.66, 0.33, 0.0):
            T = glove_frame(pos, -v, yaw, max_tilt=min(math.radians(45), tilt) * f + 1e-6)
            y = T[:3, 1]
            across = L * abs(ax @ y) + W * abs(ay @ y) + H * abs(y[2])
            if across <= self.gr.stroke - 0.035:
                return T
        return T

    def _tool_yaw_now(self) -> float:
        T = self._tcp()
        return math.atan2(T[1, 1], T[0, 1])

    # -------------------------------------------------------------------------
    def _behave(self):
        yield self._joint_move(self.q_ready, 0.6)
        while True:
            self.status = "Watching"
            yield self._hold(0.0)
            if self._li >= len(self.launches):
                open_ = [p for p in self.result.parts if p.outcome in ("not seen", "not attempted")]
                if not open_ or self.eng.time > self.launches[-1]["t"] + self._tail():
                    self.status = "Done"
                    return
            cands = self._candidates()
            if not cands:
                continue
            n_done = len(self.done_tracks)
            for tr in cands:
                if self.motion == "roll":
                    yield from self._pick_rolling(tr)
                elif self.motion == "belt":
                    yield from self._pick_from_belt(tr)
                else:
                    yield from self._catch(tr)
                if len(self.done_tracks) != n_done:
                    break
            else:
                yield self._hold(0.1)             # nothing to do yet: look again in a moment

    # ---- belt: conveyor tracking from above
    def _pick_from_belt(self, tr: Track):
        now = self.eng.time
        pr = tr.product
        hover = 0.12
        grasp_dz = pr.size[2] / 2 - min(self.gr.grip_depth, pr.size[2] * 0.45)   # TCP above the centre
        yaw0 = self._tool_yaw_now()
        # earliest time the arm can be above it (and still inside reach)
        t_i, q_i = None, None
        p_now, v_now = tr.state_at(now)
        vy = max(float(v_now[1]), 1e-3)
        lo, hi = PICK_WINDOW
        if p_now[1] > hi:                         # already past: gone
            self.done_tracks.add(tr.id)
            pid = self._match(tr)
            self._set(pid, "out of reach", "it left the pick window before the arm was free")
            return
        dt0 = max(0.35, (lo - p_now[1]) / vy)
        for dt in np.arange(dt0, (hi - p_now[1]) / vy, 0.15):
            p, _ = tr.state_at(now + dt)
            T = tool_frame(p + [0, 0, grasp_dz + hover], self._grip_yaw(tr, now + dt, yaw0), up=False)
            q = self._solve(T, fast=True)
            if q is None:
                continue
            if _move_time(self.servo.q, q, self.vmax * 0.9) * 1.1 + 0.1 < dt:
                t_i, q_i = now + dt, q
                break
        if t_i is None:
            return                                # try again at the next tick (it may still come into reach)
        if t_i - now > 2.0:
            return                                # too early to commit: keep watching, the fix gets better
        self.done_tracks.add(tr.id)
        pid = self._match(tr)
        self.status = f"Tracking the {pr.key}"
        if pid:
            self._pr[pid].err = {"at_commit": self._errors(tr, pid)}
        self.q_ik = self.servo.q.copy()
        yield self._joint_move(q_i, 0.9)
        # arrived early: wait over the spot, then pick the part up as it comes by
        yield self._hold(max(0.0, t_i - self.eng.time - 0.25))

        def follow(dz_fn, t0):
            def tgt(t):
                p, v = tr.state_at(t)
                dz, vz = dz_fn(t - t0)
                yaw = self._grip_yaw(tr, t, yaw_lock[0])
                yaw_lock[0] = yaw
                _, w = tr.yaw_at(t)
                T = tool_frame(p + [0, 0, grasp_dz + dz], yaw, up=False)
                return "T", T, np.r_[v[0], v[1], vz, 0, 0, w if pr.period else 0.0]
            return tgt
        yaw_lock = [self._tool_yaw_now()]
        # sync: ride above it, then come down with it
        t0 = self.eng.time
        yield follow(lambda s: (hover, 0.0), t0), (lambda: self.eng.time >= t0 + 0.25)
        t0 = self.eng.time
        down = 0.35

        def descend(s):
            k, dk = _min_jerk(s / down)
            return hover * (1 - k), -hover * dk / down
        yield follow(descend, t0), (lambda: self.eng.time >= t0 + down)
        if pid:
            self._pr[pid].err["at_grasp"] = self._errors(tr, pid)
        self._close(pr.grip_width)
        t0 = self.eng.time
        yield follow(lambda s: (0.0, 0.0), t0), (lambda: self.eng.time >= t0 + 0.12)
        t0 = self.eng.time
        lift = 0.3

        def up(s):
            k, dk = _min_jerk(s / lift)
            return 0.15 * k, 0.15 * dk / lift
        yield follow(up, t0), (lambda: self.eng.time >= t0 + lift)
        yield from self._place(pid, pr)

    def _grasp_dz(self, pr: Product) -> float:
        """Picking from above: how far the TCP is above the part's centre. A ball is held on its equator
        (the widest place — the squeeze can't push it up or down out of the jaw)."""
        if pr.rolls:                                       # a ball, or a bottle on its side: at its axis
            return 0.0
        return pr.size[2] / 2 - min(self.gr.grip_depth, pr.size[2] * 0.45)

    # ---- roll: a ball slowing down on a table
    def _roll_yaw(self, v: np.ndarray, current: float, tr: "Track | None" = None, t: float | None = None) -> float:
        """Jaw direction (tool y = the closing axis) for a ball rolling with velocity v: ALONG its heading.
        The prediction is least sure along the heading (timing / deceleration errors) and sure across it
        (a ball rolls straight); the jaw's opening (stroke − Ø) has slack along its closing axis, the pads'
        width across it. Either way round (180°): the nearest to where the jaw points now.
        A bottle on its side: always ACROSS its axis (the tracked axis direction + 90°) — which, rolling, is
        along its heading too; at rest it is the only way the jaw holds it."""
        if tr is not None and tr.product.shape == "bottle" and tr.n_yaw > 0:
            across = tr.yaw_at(t if t is not None else tr.t)[0] + math.pi / 2
            return current + _wrap(across - current, math.pi)
        if float(np.linalg.norm(v[:2])) < 0.05:
            return current                                # at rest: any direction holds a ball
        heading = math.atan2(v[1], v[0])
        return current + _wrap(heading - current, math.pi)

    def _pick_rolling(self, tr: "RollTrack"):
        from . import snapping
        now = self.eng.time
        pr = tr.product
        hover = 0.09                                       # low: the arm hides the ball from the camera
        yaw0 = self._tool_yaw_now()
        p_now, v_now = tr.state_at(now)
        if not snapping.contains(self.surface, p_now[:2]):
            return
        # the earliest time the arm can be above the ball's PREDICTED position (its joints' real speed and
        # acceleration limits), before it rolls off the table or out of reach
        t_i, q_i = None, None
        for dt in np.arange(0.3, 3.0, 0.1):
            p, v = tr.state_at(now + dt)
            if not snapping.contains(self.surface, p[:2], margin=-0.05):
                break                                     # would be gone over the edge by then
            T = tool_frame(p + [0, 0, hover], self._roll_yaw(v, yaw0, tr, now + dt), up=False)
            q = self._solve(T, fast=True)
            if q is None:
                continue
            if _move_time(self.servo.q, q, self.vmax * 0.9) * 1.1 + 0.1 < dt:
                t_i, q_i = now + dt, q
                break
        if t_i is None:
            return                                        # not reachable yet: look again next tick
        if t_i - now > 2.0:
            return                                        # too early to commit: the estimate keeps improving
        p_i, v_i = tr.state_at(t_i)
        yaw_c = self._roll_yaw(v_i, yaw0, tr, t_i)        # locked: a ball (a bottle) rolls straight
        # how sure is the prediction at the intercept, along and across the heading
        Pxy = tr.cov_at(t_i + 0.36)                       # ~ when the jaw closes
        s = float(np.linalg.norm(v_i[:2]))
        u_ = v_i[:2] / s if s > 1e-3 else np.array([math.cos(yaw_c), math.sin(yaw_c)])
        n_ = np.array([-u_[1], u_[0]])
        sig_along = math.sqrt(float(u_ @ Pxy @ u_))
        sig_across = math.sqrt(float(n_ @ Pxy @ n_))
        if sig_along > ROLL_COMMIT_SIGMA[0] or sig_across > ROLL_COMMIT_SIGMA[1]:
            # a fresh track (a few frames): the jaw would knock the ball rather than close on it, and the
            # chase after it costs more than waiting. Wait for more frames while it stays on the table.
            p_l, _ = tr.state_at(now + ROLL_COMMIT_WAIT)
            if snapping.contains(self.surface, p_l[:2], margin=-0.05):
                return
        self.done_tracks.add(tr.id)
        pid = self._match(tr)
        self.commit_log.append({
            "t": round(now, 3), "track": tr.id, "part": pid, "intercept_t": round(t_i, 3),
            "intercept_mm": [round(float(x) * 1000) for x in p_i], "speed_mm_s": round(s * 1000),
            "decel_mm_s2": round(-float(tr.x[6:8] @ u_) * 1000) if s > 1e-3 else None,
            "stops_in_s": round(tr.stop_time(), 2) if tr.stop_time() < 99 else None,
            "jaw_yaw_deg": round(math.degrees(_wrap(yaw_c, 2 * math.pi)), 1),
            "sigma_along_mm": round(sig_along * 1000, 1),
            "sigma_across_mm": round(sig_across * 1000, 1)})
        self.status = f"Tracking the {pr.key}"
        if pid:
            self._pr[pid].err = {"at_commit": self._errors(tr, pid)}
        self.q_ik = self.servo.q.copy()
        yield self._joint_move(q_i, 0.9)
        yield self._hold(max(0.0, t_i - self.eng.time - 0.03))     # early: wait over the spot

        def follow(dz_fn, t0):
            def tgt(t):
                p, v = tr.state_at(t)
                dz, vz = dz_fn(t - t0)
                T = tool_frame(p + [0, 0, self._grasp_dz(pr) + dz], yaw_c, up=False)
                return "T", T, np.r_[v[0], v[1], vz, 0, 0, 0]
            return tgt
        t0 = self.eng.time
        yield follow(lambda s_: (hover, 0.0), t0), (lambda: self.eng.time >= t0 + 0.06)
        t0 = self.eng.time
        down = 0.26

        def descend(s_):
            k, dk = _min_jerk(s_ / down)
            return hover * (1 - k), -hover * dk / down
        yield follow(descend, t0), (lambda: self.eng.time >= t0 + down)
        if pid:
            self._pr[pid].err["at_grasp"] = self._errors(tr, pid)
        self._close(pr.grip_width)
        t0 = self.eng.time
        yield follow(lambda s_: (0.0, 0.0), t0), (lambda: self.eng.time >= t0 + 0.12)
        t0 = self.eng.time
        lift = 0.3

        def up(s_):
            k, dk = _min_jerk(s_ / lift)
            return 0.15 * k, 0.15 * dk / lift
        yield follow(up, t0), (lambda: self.eng.time >= t0 + lift)
        yield from self._place(pid, pr)

    # ---- in the air: catch from below
    def _catch(self, tr: Track):
        pr = tr.product
        now = self.eng.time
        zc = self.task["zone"]["centre"][2]
        yaw0 = self._tool_yaw_now()

        def descending_time(z_level: float) -> float | None:
            p, v = tr.state_at(now)
            # p_z + v_z s - g s²/2 = z  → the later root
            a, b, c = -G / 2, v[2], p[2] - z_level
            disc = b * b - 4 * a * c
            if disc < 0:
                return None
            s = (-b - math.sqrt(disc)) / (2 * a)
            return now + s if s > 0.05 else None

        def wait_pose(t_c: float, yaw: float):
            p, v = tr.state_at(t_c)
            pre = p - K_MATCH * v * TAU / 2
            return self._catch_frame(pr, pre, v, yaw, tr.yaw_at(t_c)[0]), p, v

        plan = None
        # the softest catch the arm has time for: a long ride-along, a short one, or none (the palm takes it)
        for K_MATCH, TAU, TAU2 in CATCH_PROFILES:
            for dz in (0.2, 0.14, 0.08, 0.02, -0.04, -0.1, -0.17, -0.24):   # as high as it can make it: slower impact
                t_c = descending_time(zc + dz)
                if t_c is None:
                    continue
                yaw = self._grip_yaw(tr, t_c, yaw0)
                T, p, v = wait_pose(t_c, yaw)
                # seed from the ready pose (after a place the arm may still be turned tool-down), with the last
                # wrist joint already turned to the jaw's new direction (a tool facing up turns about wrist 3)
                q = None
                for sgn in (1.0, -1.0):
                    seed = self.q_ready.copy()
                    seed[-1] += sgn * _wrap(yaw - self._ready_yaw, 2 * math.pi)
                    q = self._solve(T, prefer=seed, fast=True)
                    if q is not None:
                        break
                if q is None:
                    continue
                # the arm must be in place when the ride-along starts; the last wrist joint (the jaw's turn) only
                # by the catch — it keeps turning while the arm moves with the part
                need_arm = _move_time(self.servo.q[:5], q[:5], self.vmax[:5], JOINT_ACC[:5]) * 1.05
                need_jaw = _move_time(self.servo.q[5:], q[5:], self.vmax[5:], JOINT_ACC[5:]) * 1.05
                if need_arm < (t_c - TAU) - now - 0.02 and need_jaw < t_c - now - 0.03:
                    plan = [t_c, q, yaw]
                    break
            if plan is not None:
                break
        if plan is None:
            # no catch in time yet: look again next frame — give up once it is below the lowest catch height
            if tr.state_at(now)[0][2] > zc - 0.26:
                return
            self.done_tracks.add(tr.id)
            pid = self._match(tr)
            self._set(pid, "out of reach", "the arm can't get under its path in time")
            return
        self.done_tracks.add(tr.id)
        pid = self._match(tr)
        t_c, q_w, yaw = plan
        if pid:
            self._pr[pid].err = {"at_commit": self._errors(tr, pid)}
        self.status = f"Catching the {pr.key}"
        self.commit_log.append({"t": round(now, 3), "t_catch": round(t_c, 3), "part": pid})
        # go under the path (re-aimed at every new frame: the target is the latest prediction)
        yaw_ref = [yaw]

        def under(t):
            yw = self._grip_yaw(tr, t_c, yaw_ref[0])
            yaw_ref[0] = yw
            T, _, _ = wait_pose(t_c, yw)
            return "T", T, None
        self.q_ik = q_w
        yield under, (lambda: self.eng.time >= t_c - TAU)
        # move with it: accelerate down its path, close as it arrives, then slow down
        T_w, p_c, v_c = wait_pose(t_c, yaw_ref[0])
        t_s = self.eng.time
        closed = [False]
        close_at = t_c - 0.5 * (self.gr.stroke - pr.grip_width) / 2 / FINGER_SPEED - 0.01

        def match(t):
            s = t - t_s
            if s <= TAU:
                pos = T_w[:3, 3] + K_MATCH * v_c * s * s / (2 * TAU)
                vel = K_MATCH * v_c * s / TAU
            else:
                r = min(s - TAU, TAU2)
                pos = p_c + K_MATCH * v_c * (r - r * r / (2 * TAU2))
                vel = K_MATCH * v_c * (1 - r / TAU2)
            _, w = tr.yaw_at(min(t, t_c))
            # the jaw aims for the part's yaw at the catch (a spinning part can turn faster than the wrist)
            T = self._catch_frame(pr, pos, v_c, yaw_ref[0], tr.yaw_at(t_c)[0])
            if not closed[0] and t >= close_at + 0.06:      # the beam never broke: close anyway
                fire()
            return "T", T, np.r_[vel, 0.0, 0.0, 0.0]

        def fire():
            if closed[0]:
                return
            closed[0] = True
            self._beam = None
            if pid:
                self._pr[pid].err["at_grasp"] = self._errors(tr, pid)
            self._close(pr.grip_width)
        # the jaw's through-beam: armed shortly before the part is due, closes the jaw the moment it breaks
        self._beam = (close_at - 0.12, fire)
        yield match, (lambda: self.eng.time >= t_s + TAU + TAU2)
        yield self._hold(0.15)
        yield from self._place(pid, pr)

    # ---- put it down squared on the table
    def _place(self, pid: str | None, pr: Product):
        held = self.eng.gripped(self.rid)
        if not held:
            if pid:
                dr = [d for d in self.eng.drops if d[2] == pid]
                self._set(pid, "missed", dr[-1][3] if dr else "it never ended up in the jaw")
            self._open()
            self.status = "Missed - back to ready"
            yield self._joint_move(self.q_ready, 1.0)
            return
        pid = held[0]
        self.status = "Placing"
        slot = self.slots[self._slot_i % len(self.slots)]
        self._slot_i += 1
        tb = self.cell.get(self.task["table"])
        yaw_tb = float(tb.pose.rpy[2])
        T_now = self._tcp()
        # where the part sits in the jaw, along the tool axis (+ = further out than the TCP), from the
        # gripper's geometry as a real cell knows it — not from the simulator: caught parts rest on the palm,
        # parts picked from above are held grip_depth below their top
        h = 2 * pr.rest_half                  # its height as it is held: a lying bottle's is its diameter
        if self.up:
            c_off = -(self.gr.pad[1] / 2 + 0.012) + h / 2
        else:
            c_off = self._grasp_dz(pr)
        # tool pointing down: the part's bottom is (c_off + h/2) below the TCP; set it down 4 mm above the table
        z_place = self.table_top + 0.004 + h / 2 + c_off
        # ...but the fingertips mustn't touch the table (the catch gripper's reach past its TCP; a part held
        # higher than that is let go from a few cm, standing still)
        tip = self.gr.pad[1] / 2 + 0.01 if self.gr.look == "catch" else 0.015
        z_place = max(z_place, self.table_top + (0.018 if self.gr.look == "catch" else 0.006) + tip)
        # the jaw closes across the short side: put the part's long side along the table's
        jaw = self._tool_yaw_now()
        want = yaw_tb + math.pi / 2 if pr.period else jaw
        if pr.shape == "bottle":
            # held across its diameter, its axis along the pads: laid down across the table (the jaw closing
            # along it), side by side with the others
            want = yaw_tb
        if pr.period and pr.shape != "bottle":
            # which way round is it held? the finger opening says (a real jaw reports its position)
            gap = float(self.eng.data.qpos[self.eng._grip[self.rid]["finger_q"]].sum())
            if abs(gap - pr.size[0]) + 0.005 < abs(gap - pr.size[1]):
                want = yaw_tb                         # closed across its long side
        # the jaw may hold the part either way round (and a square part at 90° too): any of those squares it
        step_ = math.pi / 2 if pr.period and pr.period < math.pi - 1e-6 and pr.shape != "bottle" else math.pi
        base = jaw + _wrap(want - jaw, step_)
        q_a, yaw, above = None, base, None
        for tries in range(3):                        # a spot it can't reach from here: the next one
            for k in (0, 1, -1, 2):
                yaw = base + k * step_
                above = tool_frame([slot[0], slot[1], z_place + (0.22 if self.up else 0.15)], yaw, up=False)
                q_a = self._solve(above)
                if q_a is not None:
                    break
            if q_a is not None:
                break
            slot = self.slots[self._slot_i % len(self.slots)]
            self._slot_i += 1
        if q_a is None:
            self._set(pid, "dropped", "couldn't reach the place on the table")
            self._open()
            yield self._joint_move(self.q_ready, 1.0)
            return
        if self.up:
            # caught facing up — braking after the catch may have taken the hand below the table top: rise
            # straight up well clear of the table first, then turn over on the way (a joint move from down
            # there sweeps the part through the table's edge and rips it out of the jaw)
            yield from self._rise(T_now, max(T_now[2, 3] + 0.08, self.table_top + 0.40), T_now[2, 3] + 0.08, speed=0.7)
        # a caught part is held only by the squeeze: turn it over more gently than a part picked from above
        yield self._joint_move(q_a, 0.6 if self.up else 0.9)
        down = tool_frame([slot[0], slot[1], z_place], yaw, up=False)
        yield self._line(self._tcp(), down, 0.45)
        still = self.eng.gripped(self.rid)
        gap = float(self.eng.data.qpos[self.eng._grip[self.rid]["finger_q"]].sum())
        self._open(gap + 0.025)                       # just clear of the part
        yield self._hold(0.15)
        T_rel = self._tcp()
        yield from self._rise(T_rel, above[2, 3], T_rel[2, 3] + 0.05, speed=1.0)
        if self.up:
            # the way back turns the hand over again: do it well above the table, or the wrist sweeps
            # across the table top and knocks over what is standing there
            yield from self._rise(above, max(above[2, 3], self.table_top + 0.45), above[2, 3], speed=1.0)
        if self._tcp()[2, 3] > self.table_top + 0.25:
            self._open()                              # wide open again for the next one — only clear of the table
        yield self._hold(0.2)
        # judged by where the part ends up: standing on the table near its spot
        from . import snapping
        r = self._pr[pid]
        c, _, yw, _ = self.truth(pid)
        bb = mujoco.mj_name2id(self.eng.model, mujoco.mjtObj.mjOBJ_BODY, pid)
        on_table = (self._resting_ok(pid)                         # standing (a lying bottle: lying)
                    and abs(c[2] - (self.table_top + self._rest_half(pid))) < 0.02
                    and snapping.contains(self.cell.get(self.task["table"]), c[:2])
                    and float(np.linalg.norm(c[:2] - slot[:2])) < 0.08)
        if on_table:
            self._set(pid, "placed")
            r.why = ""
            r.err["placed_off_square_deg"] = round(abs(math.degrees(_wrap(yw - yaw_tb, pr.period))) if pr.period else 0.0, 1)
        elif not still:
            self._set(pid, "dropped", "slipped out on the way to the table")
        else:
            self._set(pid, "dropped", "it didn't end up standing on the table")
        self.status = "Back to ready"
        if self.up:
            # move away from the table still facing down, and turn over above the catch zone (nothing stands
            # there): turning over above the table dipped the hand into what had just been put down
            Tr = self.kin.forward(self.q_ready)
            T_via = tool_frame([Tr[0, 3], Tr[1, 3], max(Tr[2, 3], self.table_top + 0.45)], self._tool_yaw_now(),
                               up=False)
            q_via = self._solve(T_via)
            if q_via is not None:
                yield self._joint_move(q_via, 1.0)
            self._open()                              # away from the table now: wide open for the next catch
        yield self._joint_move(self.q_ready, 1.0)

    def _tail(self) -> float:
        """How long after the last part enters it can still be in play."""
        if self.motion == "belt":
            return 3.5 / max(float(self.task.get("belt_speed", 0.2)), 0.05) + 2.0
        return 8.0 if self.motion == "roll" else 4.0

    # ---- the loop
    def steps(self, max_s: float | None = None):
        t_wall = time.perf_counter()
        if max_s is None:
            max_s = (self.launches[-1]["t"] if self.launches else 0.0) + self._tail() + 10.0
        while self.eng.time < max_s and self.status != "Done":
            yield from self.advance(CHUNK)
        res = self.result
        self._recheck()                               # what counts is where the parts are at the end
        for p in res.parts:
            if p.outcome == "not attempted":
                p.why = p.why or "the robot was busy or never got a good fix on it"
        res.tracking = {k: {"median": round(float(np.median(v)), 2), "p95": round(float(np.percentile(v, 95)), 2),
                            "n": len(v)} for k, v in self._err.items() if v}
        res.seconds = self.eng.time
        res.wall = time.perf_counter() - t_wall
        return res

    def run(self, max_s: float | None = None) -> Result:
        gen = self.steps(max_s)
        while True:
            try:
                next(gen)
            except StopIteration as e:
                return e.value


def run(seed: int = 0, motion: str | None = None, count: int | None = None, camera: str = "overhead",
        rolling: str = "ball", sensing: str = "depth", color_source: str = "sharp", **kw) -> Result:
    """Build a scene and run it headless."""
    sc = build(seed, motion, count, camera, rolling, sensing, color_source)
    return Episode(sc, **kw).run()


# --------------------------------------------------------------------------- the card in any cell
def _card_robot(cell, step: dict) -> str | None:
    for rid, prog in cell.programs.items():
        if any(st.get("id") == step.get("id") for st in prog.get("steps", [])):
            return rid
    return next((r.id for r in cell.robots()), None)


def task_from_cell(cell, rid: str | None, step: dict) -> dict:
    """What a moving-parts card works on in this cell (raises ValueError with a plain reason)."""
    rid = rid or _card_robot(cell, step)
    if rid is None or cell.objects.get(rid) is None:
        raise ValueError("Add a robot")
    motion = step.get("motion") or "belt"
    if motion not in MOTIONS:
        raise ValueError(f"motion must be one of {', '.join(MOTIONS)}")
    for key, what in (("table", "the table to put parts on"), ("camera", "the tracking camera")):
        if cell.objects.get(step.get(key) or "") is None:
            raise ValueError(f"Choose {what}")
    task = {"template": "moving", "seed": int(step.get("seed", 0)), "motion": motion, "robot": rid,
            "table": step["table"], "camera": step["camera"], "zone": step.get("zone") or {"centre": [0.75, 0.0, 0.95]},
            "products": step.get("products") or [], "launches": step.get("launches") or [],
            "instruction": INSTRUCTIONS[motion], "sensing": step.get("sensing") or "depth",
            "color_source": step.get("color_source") or "sharp"}
    if not task["products"] or not task["launches"]:
        raise ValueError("No parts to send in — load a moving-parts scene (load_random_scene template='moving')")
    missing = [l["part"] for l in task["launches"] if cell.objects.get(l["part"]) is None]
    if missing:
        raise ValueError(f"{len(missing)} of its parts aren't in the cell any more")
    task["parts"] = [l["part"] for l in task["launches"]]
    if motion == "roll":
        surf = cell.objects.get(step.get("surface") or "")
        if surf is None or surf.kind != "table":
            raise ValueError("Choose the table the balls roll on")
        task["surface"] = surf.id
        from . import snapping
        task["surface_top"] = snapping.top_z(surf)
    if motion == "belt":
        conv = cell.objects.get(step.get("conveyor") or "")
        if conv is None or conv.kind != "conveyor":
            raise ValueError("Choose the belt the parts ride on")
        task["conveyor"] = conv.id
        task["belt_speed"] = float(conv.params.get("speed", 0.2))
    return task


def check(cell, rid: str | None, step: dict) -> str | None:
    """Why this moving-parts card can't run (None = it can)."""
    from . import grippers as Gr
    try:
        task = task_from_cell(cell, rid, step)
    except ValueError as e:
        return str(e.args[0])
    g = Gr.of_robot(cell.get(task["robot"]).params)
    if g.type != "jaw":
        return f"Picking moving parts uses a jaw gripper (the {g.title} is a {g.type} gripper)"
    if task["motion"] not in ("belt", "roll") and g.look != "catch":
        return "Catching parts in the air needs the Catch gripper (it has a palm to land on)"
    widest = max(float(p["size"][1]) for p in task["products"])
    if widest > g.stroke - 0.02:
        return f"A part is {widest * 1000:.0f} mm across — the {g.title} opens to {g.stroke * 1000:.0f} mm"
    if task["motion"] == "belt" and not cell.get(task["conveyor"]).params.get("free"):
        return "The belt has an end stop — moving-part picking needs a free-running belt"
    return sensing_problem(task["motion"], task["sensing"], task["color_source"])


class Live:
    """A moving-parts card running in a session, advanced by however much simulated time the app
    (or a headless run) gives it."""

    def __init__(self, session, rid: str, step: dict):
        task = task_from_cell(session.cell, rid, step)
        self.step_id = step.get("id")
        session.engine.reset()
        self.ep = Episode(session=session, task=task, noise_mm=float(step.get("noise_mm", 1.5)))
        self._gen = self.ep.steps()
        self.budget = 0.0
        self.done = False
        self.result: Result | None = None
        self.error: str | None = None
        self.t = 0.0

    def tick(self, sim_seconds: float) -> None:
        self.budget = min(self.budget + sim_seconds, 0.25)
        if self.budget <= 0 and sim_seconds > 0:      # a chunk overshot last time: still move on (a caller
            self.budget = 1e-9                         # asking for the last few ms must not wait forever)
        while self.budget > 0 and not self.done:
            try:
                dt = next(self._gen)
            except StopIteration as e:
                self.done, self.result = True, e.value
                break
            except Exception as e:                              # a broken loop stops; the app says why
                self.done, self.error = True, f"{type(e).__name__}: {e}"
                break
            self.budget -= dt
            self.t += dt

    def run_all(self, limit_s: float = 600.0) -> None:
        while not self.done and self.t < limit_s:
            self.tick(1.0)

    def status(self) -> dict:
        ep = self.ep
        res = self.result or ep.result
        out = {"running": not self.done, "doing": ep.status if not self.done else "Done", "motion": ep.motion,
               "sensing": ep.sensing + (f" ({ep.color_source})" if ep.sensing == "color" else ""),
               "parts": len(res.parts), "launched": ep._li, "placed": res.placed, "outcomes": res.counts(),
               "tracks": [self._track(tr) for tr in ep.tracker.tracks], "sim_s": round(self.t, 1)}
        if self.done and self.result is not None:
            out["result"] = self.result.to_dict()
        if self.error:
            out["error"] = self.error
        return out

    def _track(self, tr: Track) -> dict:
        """What the robot believes about one part right now (from the camera only)."""
        t = self.ep.eng.time
        p, v = tr.state_at(t)
        d = {"track": tr.id, "product": tr.product.key, "in_flight": bool(tr.flying), "locked_on": tr.converged,
             "pos_mm": [round(float(x) * 1000) for x in p], "vel_mm_s": [round(float(x) * 1000) for x in v]}
        if isinstance(tr, RollTrack):
            # a ball's orientation: its heading, and (rolling without slipping) its spin ω = |v| / r
            # about the horizontal axis ẑ × v̂
            s = float(np.linalg.norm(v[:2]))
            d.update(heading_deg=round(math.degrees(math.atan2(v[1], v[0])), 1) if s > 0.02 else None,
                     spin_deg_s=round(math.degrees(s / tr.radius), 1),
                     decel_mm_s2=round(float(np.linalg.norm(tr.x[6:8])) * 1000),
                     stops_in_s=round(tr.stop_time(), 2) if tr.stop_time() < 99 else None)
        elif tr.product.period:
            yw, w = tr.yaw_at(t)
            d.update(yaw_deg=round(math.degrees(_wrap(yw, tr.product.period)), 1), spin_deg_s=round(math.degrees(w), 1))
        return d
