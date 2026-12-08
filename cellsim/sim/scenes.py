"""
Scene randomiser (PLAN §4.9, Phase 6b): random but reproducible training scenes.

A **template** says what kind of task a scene is ("pick & place", "pick by
colour"). :func:`build` turns a template and a **seed** into a complete cell:
a UR10e on a pedestal with a contact-mode gripper, a table of parts, a second
table to put one on, an overhead camera and a wrist camera — plus a **task**
(the instruction, which part, where to). The same template + seed always gives
the same scene, so every recorded episode can be rebuilt exactly.

What varies from seed to seed:

* which parts (a family: cans, bottles or boxes — each with the gripper made for
  it), how many, where on the table and turned how;
* their colours (always one part of the named colour), size, mass and friction;
* where the tables stand, the table colour, the lighting (brightness, key-light
  direction, tint) and the camera (position and field of view).

Plain data — no Qt; MuJoCo only through the normal cell → model path.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .cell import Cell
from .commands import CommandStack


@dataclass(frozen=True)
class Template:
    key: str
    title: str
    about: str
    count: tuple[int, int]               # how many parts on the table (inclusive)
    phrase: str                          # the instruction ({colour} {kind})


TEMPLATES: dict[str, Template] = {t.key: t for t in [
    Template("pick_place", "Pick & place", "1–3 parts on a table; move the named one to the other table",
             (1, 3), "move the {colour} {kind} to the other table"),
    Template("pick_colour", "Pick by colour", "3–5 parts in different colours; pick the one named",
             (3, 5), "pick the {colour} {kind} and put it on the other table"),
    Template("depalletize", "Depalletize", "A 2–3 layer box stack that may get knocked over; clear it onto "
             "the outfeed (or restack the fallen boxes first)", (8, 24), "depalletize the boxes onto the conveyor"),
    Template("moving", "Moving parts", "Parts on a running belt, falling, thrown across the cell, or balls rolling on a "
             "table; a static depth camera tracks them and the robot picks or catches each one "
             "(family = belt / fall / throw / roll / mixed)",
             (4, 10), "pick or catch the moving parts and place them squared on the table"),
]}


@dataclass(frozen=True)
class Family:
    key: str
    item: str                            # library item
    gripper: str
    word: str                            # what the instruction calls it
    gap: float                           # free space around each part (m) so the gripper fits


FAMILIES: dict[str, Family] = {f.key: f for f in [
    Family("can", "can", "robotiq_2f85", "can", 0.07),
    Family("bottle", "bottle", "jaw", "bottle", 0.08),
    Family("box", "small_box", "vacuum_cup", "box", 0.03),
]}

#: part colours (each is far from the others, so "the red one" is never ambiguous)
COLOURS: dict[str, tuple[float, float, float]] = {
    "red": (0.85, 0.18, 0.18), "orange": (0.95, 0.55, 0.15), "yellow": (0.95, 0.85, 0.2),
    "green": (0.25, 0.7, 0.3), "blue": (0.2, 0.4, 0.85), "purple": (0.55, 0.3, 0.75),
    "white": (0.95, 0.95, 0.95), "grey": (0.55, 0.57, 0.6),
}


@dataclass
class Scene:
    cell: Cell
    task: dict = field(default_factory=dict)


def check(template: str, family: str) -> None:
    if template not in TEMPLATES:
        raise ValueError(f"Unknown template '{template}'. Templates: {', '.join(TEMPLATES)}")
    if template == "moving":
        from .tracking import MOTIONS
        if family not in ("mixed", *MOTIONS):
            raise ValueError(f"Moving parts: family is how they move — {', '.join(MOTIONS)} or mixed")
        return
    if template == "depalletize" and family not in ("mixed", "box"):
        raise ValueError("Depalletizing is done with boxes (family 'box')")
    if family != "mixed" and family not in FAMILIES:
        raise ValueError(f"Unknown part family '{family}'. Families: mixed, {', '.join(FAMILIES)}")


def build(template: str = "pick_place", seed: int = 0, family: str = "mixed", grasp_noise_mm: float = 0.0,
          camera: str = "overhead", rolling: str = "ball", sensing: str = "depth",
          color_source: str = "sharp", roll_speed: float | None = None, roll_decel: float | None = None,
          roll_distance: float | None = None) -> Scene:
    """A random scene for ``template`` from ``seed`` (``family`` = "mixed" picks one per seed).
    ``grasp_noise_mm`` shifts the planned grasp off the part's centre (σ, mm): some grasps then
    miss or slip — the failures a model learns from. ``camera`` (template "moving" only): the tracking
    camera "overhead" (a gantry) or "base" (a mast on the robot's pedestal); ``rolling`` (family "roll"):
    what is rolled, "ball" or "bottle" (on its side); ``roll_speed`` (m/s), ``roll_decel`` (m/s²),
    ``roll_distance`` (m) (family "roll"): set the launch by hand instead of drawing it — at most two."""
    check(template, family)
    if template == "moving":                         # its own scene (sim/tracking.py)
        from . import tracking
        return tracking.build(seed, None if family == "mixed" else family, camera=camera, rolling=rolling,
                              sensing=sensing, color_source=color_source, roll_speed=roll_speed,
                              roll_decel=roll_decel, roll_distance=roll_distance)
    if template == "depalletize":                    # its own scene (sim/depal.py)
        from . import depal
        return depal.build(seed)
    tpl = TEMPLATES[template]
    rng = np.random.default_rng([int(seed), sum(map(ord, template))])
    fam = FAMILIES[family if family != "mixed" else str(rng.choice(sorted(FAMILIES)))]
    cell = Cell(name=f"{tpl.title} · seed {seed}")
    st = CommandStack(cell)
    run = st.run
    u = rng.uniform

    ped = run("add_object", {"item": "pedestal"})["id"]
    rob = run("add_object", {"item": "ur10e", "on": ped})["id"]
    run("mount_gripper", {"robot": rob, "gripper": fam.gripper, "mode": "contact"})
    grey = 0.5 + u(-0.08, 0.1)
    tcol = [grey + u(-0.03, 0.03), grey + u(-0.03, 0.03), grey + u(-0.03, 0.03), 1.0]
    t1 = run("add_object", {"item": "table", "object_name": "Table 1", "pos": [0.75 + u(-0.05, 0.05), u(-0.05, 0.05), 0],
                            "rpy": [0, 0, u(-0.08, 0.08)], "params": {"color": tcol}})["id"]
    t2 = run("add_object", {"item": "table", "object_name": "Table 2", "pos": [u(-0.05, 0.05), 0.95 + u(-0.03, 0.05), 0],
                            "rpy": [0, 0, math.pi / 2 + u(-0.08, 0.08)], "params": {"color": tcol}})["id"]

    # the parts: one of each colour drawn (so the named colour is unique)
    n = int(rng.integers(tpl.count[0], tpl.count[1] + 1))
    names = [str(c) for c in rng.choice(sorted(COLOURS), size=n, replace=False)]
    table = cell.get(t1)
    c, s = math.cos(table.pose.rpy[2]), math.sin(table.pose.rpy[2])
    placed: list[tuple[np.ndarray, float]] = []
    ids = []
    for cname in names:
        params = _part_params(fam, rng, cname)
        r = _footprint(fam, params) + fam.gap / 2
        for _ in range(200):
            lx, ly = u(-0.3, 0.3), u(-0.28, 0.28)          # the half of the table the arm reaches well
            xy = np.array(table.pose.pos[:2]) + [c * lx - s * ly, s * lx + c * ly]
            if all(np.linalg.norm(xy - p) > r + q for p, q in placed):
                break
        else:
            continue                                          # no room: fewer parts
        placed.append((xy, r))
        yaw = u(-math.pi, math.pi) if fam.key == "box" else 0.0
        ids.append((run("add_object", {"item": fam.item, "on": t1, "pos": [float(xy[0]), float(xy[1]), 0],
                                       "rpy": [0, 0, yaw], "params": params,
                                       "object_name": f"{cname.capitalize()} {fam.word}"})["id"], cname))
    part, colour = ids[int(rng.integers(len(ids)))]

    # cameras: a fixed camera beyond the far edge of the work table, looking back down at it (so the
    # arm reaching in from the other side doesn't hide the parts); a wrist camera on the robot
    far = np.array(table.pose.pos[:2]) + [c * (0.75 + u(-0.1, 0.1)) - s * u(-0.25, 0.25),
                                          s * (0.75 + u(-0.1, 0.1)) + c * u(-0.25, 0.25)]
    cam = run("add_object", {"item": "side_camera", "object_name": "Table camera",
                             "pos": [float(far[0]), float(far[1]), 0],
                             "params": {"mount_height": 1.75 + u(-0.15, 0.15), "fov": 55.0 + u(-4, 4),
                                        "aim": [float(table.pose.pos[0]) + u(-0.08, 0.08),
                                                float(table.pose.pos[1]) + u(-0.08, 0.08), 0.75]}})["id"]
    run("set_params", {"id": rob, "params": {"wrist_camera": True}})
    cell.lighting = {"key": round(u(0.6, 1.35), 3), "fill": round(u(0.5, 1.5), 3), "ambient": round(u(0.75, 1.25), 3),
                     "azimuth": round(u(-1.2, 1.2), 3),
                     "tint": [round(1 + u(-0.08, 0.08), 3), 1.0, round(1 + u(-0.08, 0.08), 3)]}

    # the expert's program: a checked pick & place (grasp optionally off-centre)
    # put it down somewhere on the near half of the other table (its local -x points at the robot)
    tb = cell.get(t2)
    lx, ly = u(-0.3, 0.0), u(-0.25, 0.25)
    c2, s2 = math.cos(tb.pose.rpy[2]), math.sin(tb.pose.rpy[2])
    place = [float(tb.pose.pos[0] + c2 * lx - s2 * ly), float(tb.pose.pos[1] + s2 * lx + c2 * ly), 0.75]
    run("generate_pick_place", {"part": part, "target": t2, "robot": rob, "pos": place})
    noise = [0.0, 0.0]
    if grasp_noise_mm > 0:
        noise = [float(v) for v in rng.normal(0.0, grasp_noise_mm / 1000.0, 2)]
        for stp in cell.programs[rob]["steps"][:3]:          # move above · pick · lift (part frame)
            stp["pos"][0] += noise[0]
            stp["pos"][1] += noise[1]
    task = {"template": template, "seed": int(seed), "family": fam.key, "gripper": fam.gripper,
            "instruction": tpl.phrase.format(colour=colour, kind=fam.word),
            "robot": rob, "part": part, "target": t2, "source": t1, "camera": cam,
            "parts": [p for p, _ in ids], "place_mm": [round(v * 1000) for v in place[:2]],
            "grasp_offset_mm": [round(v * 1000, 1) for v in noise]}
    cell.name = f"{tpl.title} · seed {seed}"
    return Scene(cell, task)


def _part_params(fam: Family, rng: np.random.Generator, colour: str) -> dict:
    u = rng.uniform
    rgb = np.clip(np.array(COLOURS[colour]) + rng.uniform(-0.04, 0.04, 3), 0, 1)
    p: dict = {"color": [*map(float, rgb), 1.0]}
    if fam.key == "can":
        p.update(size=[0.066, 0.066, u(0.10, 0.13)], mass=u(0.25, 0.45), friction=u(0.35, 0.6))
    elif fam.key == "bottle":
        p.update(size=[0.09, 0.09, u(0.24, 0.32)], mass=u(0.8, 1.7), friction=u(0.35, 0.6))
    else:
        p.update(size=[u(0.15, 0.28), u(0.12, 0.2), u(0.08, 0.2)], mass=u(0.4, 3.0), friction=u(0.5, 0.85))
    return p


def _footprint(fam: Family, params: dict) -> float:
    sx, sy = params["size"][:2]
    return 0.5 * math.hypot(sx, sy) if fam.key == "box" else 0.5 * sx


def describe() -> dict:
    """The templates and part families (for the UI and MCP)."""
    return {"templates": [{"template": t.key, "title": t.title, "about": t.about,
                           "parts": f"{t.count[0]}-{t.count[1]}"} for t in TEMPLATES.values()],
            "families": [{"family": f.key, "part": f.item, "gripper": f.gripper} for f in FAMILIES.values()]
            + [{"family": "mixed", "part": "one family per scene, chosen by the seed", "gripper": "matching"}]}
