"""
Robot programs: plain data, stored on the Cell as ``cell.programs[robot_id]``.

A program is a list of **steps**. Every motion step is one waypoint — a tool
pose *tied to an object* (``ref``): "120 mm above Carton 2", "on EUR pallet,
300 mm from its centre". Moving the pallet moves the waypoint with it, so a
program keeps working while the cell is rearranged (PLAN §2.4).

Step types (one card each in the program strip)::

    move   go to a waypoint — "joint" (free, fastest) or "linear" (straight)
    pick   straight move to the grasp point, then grip whatever part is there
    place  straight move to the release point, then let go
    wait   pause for ``seconds``
    palletize  a whole pallet from a conveyor: ``source`` (conveyor id),
           ``pallet`` (id) and ``pattern`` (see ``pallet_pattern``) — the planner
           expands it into a pick & place per box
    ai_pick  "pick the red can and put it on the pallet": ``instruction`` and the
           AI's ``decision`` (part, target, place_xy, reason …, see ``ai_pick.py``);
           the planner expands it into a pick & place

Everything is JSON (SI units: metres, radians) so commands can snapshot it for
undo and the API can hand it straight to Claude. No Qt / MuJoCo in here.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .cell import Cell, CellObject

STEP_TYPES = ("move", "pick", "place", "wait", "palletize", "ai_pick", "depalletize", "track_pick")
MOTIONS = ("joint", "linear")

#: Pointing straight down, yaw 0 (tool z = world -z).
DOWN = [math.pi, 0.0, 0.0]

DEFAULT_SETTINGS = {
    "speed": 0.7,        # fraction of the robot's maximum joint speed / of 1 m/s linear
    "approach": 0.15,    # m above a pick / place for the approach and retract waypoints
}

#: How each step type looks on its card (icon, tint) — shared by the UI.
STEP_STYLE = {
    "move": ("🟦", "#e8f0fe"),
    "pick": ("🟩", "#e3f6ec"),
    "place": ("🟥", "#fde8e8"),
    "wait": ("⏱", "#f1f3f5"),
    "palletize": ("📦", "#fff1d6"),
    "ai_pick": ("🤖", "#ece6ff"),
    "depalletize": ("📤", "#e2f4ef"),
    "track_pick": ("🎯", "#e3f0ff"),
}


# --------------------------------------------------------------------------- program dicts
def empty_program() -> dict:
    return {"steps": [], **DEFAULT_SETTINGS}


def program_of(cell: Cell, rid: str, create: bool = False) -> dict | None:
    prog = cell.programs.get(rid)
    if prog is None and create:
        prog = cell.programs[rid] = empty_program()
    return prog


def settings(prog: dict | None) -> dict:
    return {k: (prog or {}).get(k, v) for k, v in DEFAULT_SETTINGS.items()}


def all_step_ids(cell: Cell) -> set[str]:
    return {s["id"] for p in cell.programs.values() for s in p.get("steps", [])}


def new_step_id(cell: Cell) -> str:
    used = all_step_ids(cell)
    k = len(used) + 1
    while f"s{k}" in used:
        k += 1
    return f"s{k}"


def find_step(cell: Cell, sid: str) -> tuple[str, int, dict]:
    """(robot id, index, step) for a step id; KeyError with a clear message."""
    for rid, prog in cell.programs.items():
        for i, s in enumerate(prog.get("steps", [])):
            if s["id"] == sid:
                return rid, i, s
    raise KeyError(f"No program step '{sid}'. Steps: {sorted(all_step_ids(cell)) or 'none yet'}")


def make_step(stype: str, sid: str, **kw) -> dict:
    if stype not in STEP_TYPES:
        raise ValueError(f"Unknown step type '{stype}'. Known: {', '.join(STEP_TYPES)}")
    step = {"id": sid, "type": stype, "title": kw.get("title") or ""}
    if stype == "wait":
        step["seconds"] = float(kw.get("seconds", 1.0))
        return step
    if stype == "ai_pick":
        step.update(instruction=str(kw.get("instruction", "")), decision=kw.get("decision"),
                    speed=float(kw.get("speed", 1.0)))
        return step
    if stype == "depalletize":
        step.update(pallet=kw.get("pallet"), outfeed=kw.get("outfeed"), mode=str(kw.get("mode") or "continue"),
                    planner=str(kw.get("planner") or "teacher"))
        return step
    if stype == "track_pick":
        # picking parts that move (sim/tracking.py): what moves them and how they enter the cell
        step.update(motion=str(kw.get("motion") or "belt"), table=kw.get("table"), camera=kw.get("camera"),
                    conveyor=kw.get("conveyor"), surface=kw.get("surface"), zone=kw.get("zone"),
                    products=kw.get("products") or [],
                    launches=kw.get("launches") or [], noise_mm=float(kw.get("noise_mm", 1.5)),
                    seed=int(kw.get("seed", 0)),
                    # how the camera locates the parts: "depth", or "color" (its colour image alone, calibrated)
                    sensing=str(kw.get("sensing") or "depth"), color_source=str(kw.get("color_source") or "sharp"))
        if kw.get("roll") is not None:            # rolling parts: launch speed / slowing / distance set by hand
            step["roll"] = dict(kw["roll"])
        return step
    if stype == "palletize":
        from .pallet_pattern import DEFAULT_SPEC
        step.update(source=kw.get("source"), pallet=kw.get("pallet"),
                    pattern={**DEFAULT_SPEC, **(kw.get("pattern") or {})}, speed=float(kw.get("speed", 1.0)))
        return step
    step.update(ref=kw.get("ref"), pos=[float(v) for v in kw.get("pos", [0, 0, 0])],
                rpy=[float(v) for v in kw.get("rpy", DOWN)],
                motion="linear" if stype in ("pick", "place") else kw.get("motion", "joint"),
                speed=float(kw.get("speed", 1.0)))
    return step


# --------------------------------------------------------------------------- frames
def rpy_matrix(rpy) -> np.ndarray:
    r, p, y = (float(a) for a in rpy)
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def matrix_rpy(R) -> list[float]:
    R = np.asarray(R, float)
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(pitch)) > 1e-6:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:                                    # gimbal lock: put it all in yaw
        roll = 0.0
        yaw = math.atan2(-R[0, 1], R[1, 1])
    return [roll, pitch, yaw]


def object_frame(obj: CellObject | None) -> np.ndarray:
    """4x4 world transform of an object's frame (bottom-centre of its footprint)."""
    T = np.eye(4)
    if obj is not None:
        T[:3, :3] = rpy_matrix(obj.pose.rpy)
        T[:3, 3] = obj.pose.pos
    return T


def has_pose(step: dict) -> bool:
    """Does this step have one waypoint (move / pick / place)? Wait and Palletize don't."""
    return step.get("type") in ("move", "pick", "place")


def step_world(cell: Cell, step: dict) -> np.ndarray:
    """World 4x4 pose of a step's waypoint (tool frame). Raises KeyError if its
    reference object is gone (or it has no single waypoint, like a Palletize card)."""
    if not has_pose(step):
        raise KeyError(f"A {step.get('type')} step has no single waypoint")
    ref = step.get("ref")
    if ref is not None and ref not in cell.objects:
        raise KeyError(f"This step is tied to '{ref}', which is no longer in the cell")
    L = np.eye(4)
    L[:3, :3] = rpy_matrix(step["rpy"])
    L[:3, 3] = step["pos"]
    return object_frame(cell.objects.get(ref) if ref else None) @ L


def world_to_ref(cell: Cell, ref: str | None, T_world: np.ndarray) -> tuple[list[float], list[float]]:
    """(pos, rpy) of a world pose expressed in ``ref``'s frame."""
    Tr = object_frame(cell.objects.get(ref) if ref else None)
    L = np.linalg.inv(Tr) @ np.asarray(T_world, float)
    return [float(v) for v in L[:3, 3]], matrix_rpy(L[:3, :3])


def pose_matrix(pos, rpy) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(rpy)
    T[:3, 3] = pos
    return T


# --------------------------------------------------------------------------- presentation
def step_title(cell: Cell, step: dict) -> str:
    if step.get("title"):
        return step["title"]
    t = step["type"]
    if t == "wait":
        return f"Wait {step.get('seconds', 1.0):g} s"
    if t == "palletize":
        pal = cell.objects.get(step.get("pallet") or "")
        return f"Palletize {pal.name}" if pal else "Palletize"
    if t == "ai_pick":
        return f"AI: {step.get('instruction') or 'pick'}"
    if t == "depalletize":
        pal = cell.objects.get(step.get("pallet") or "")
        return f"Depalletize {pal.name}" if pal else "Depalletize"
    if t == "track_pick":
        rolled = ("bottles" if any(p.get("shape") == "bottle" for p in step.get("products") or [])
                  else "balls")
        return {"belt": "Pick off the moving belt", "fall": "Catch falling parts",
                "throw": "Catch thrown parts", "roll": f"Pick up rolling {rolled}"}.get(step.get("motion"),
                                                                                         "Pick moving parts")
    ref = cell.objects.get(step.get("ref") or "")
    if t == "move":
        return f"Waypoint · {ref.name}" if ref else "Waypoint"
    where = ref.name if ref else "the floor"
    return {"pick": f"Pick {where}", "place": f"Place on {where}"}[t]


def step_subtitle(cell: Cell, step: dict) -> str:
    t = step["type"]
    if t == "wait":
        return "pause"
    if t == "palletize":
        return palletize_summary(cell, step)
    if t == "ai_pick":
        return ai_summary(cell, step)
    if t == "depalletize":
        return depal_summary(cell, step)
    if t == "track_pick":
        return track_summary(cell, step)
    ref = cell.objects.get(step.get("ref") or "")
    mot = "straight" if step.get("motion") == "linear" else "free move"
    spd = f" · {step.get('speed', 1.0) * 100:.0f}%" if abs(step.get("speed", 1.0) - 1.0) > 1e-6 else ""
    if t == "pick":
        return f"grip{spd}"
    if t == "place":
        return f"release{spd}"
    return f"{mot}{spd}" + (f" · tied to {ref.name}" if ref and ref.kind != "robot" else "")


def describe_program(cell: Cell, rid: str) -> list[dict]:
    """Steps in mm / degrees for the API."""
    out = []
    for i, s in enumerate((program_of(cell, rid) or {}).get("steps", [])):
        d = {"step": s["id"], "index": i, "type": s["type"], "title": step_title(cell, s)}
        if s["type"] == "wait":
            d["seconds"] = s.get("seconds", 1.0)
        elif s["type"] == "ai_pick":
            dd = s.get("decision") or {}
            d.update(instruction=s.get("instruction"), speed_pct=round(s.get("speed", 1) * 100),
                     decided=bool(dd), summary=ai_summary(cell, s),
                     **({"part": dd.get("part"), "target": dd.get("target"), "reason": dd.get("reason"),
                         "planner": dd.get("planner"), "model": dd.get("model")} if dd else {}))
        elif s["type"] == "depalletize":
            d.update(pallet=s.get("pallet"), outfeed=s.get("outfeed"), mode=s.get("mode"), planner=s.get("planner"),
                     summary=depal_summary(cell, s))
        elif s["type"] == "track_pick":
            d.update(motion=s.get("motion"), parts=len(s.get("launches") or []), table=s.get("table"),
                     camera=s.get("camera"), conveyor=s.get("conveyor"), depth_noise_mm=s.get("noise_mm"),
                     sensing=s.get("sensing") or "depth", color_source=s.get("color_source") or "sharp",
                     summary=track_summary(cell, s))
            if s.get("motion") == "roll":
                from . import tracking
                d["roll_launch"] = {"set_by_hand": {k: v for k, v in (s.get("roll") or {}).items() if v is not None},
                                    "resolved": {k: (None if v is None else round(v, 4)) for k, v in
                                                 tracking.roll_resolved(s.get("roll") or {}).items()}}
        elif s["type"] == "palletize":
            d.update(source=s.get("source"), pallet=s.get("pallet"), speed_pct=round(s.get("speed", 1) * 100),
                     summary=palletize_summary(cell, s), **pattern_mm(s.get("pattern") or {}))
        else:
            d.update(relative_to=s.get("ref"), motion=s.get("motion"), speed_pct=round(s.get("speed", 1) * 100),
                     pos_mm=[round(v * 1000, 1) for v in s["pos"]],
                     rpy_deg=[round(math.degrees(v), 1) for v in s["rpy"]])
            try:
                T = step_world(cell, s)
                d["world_mm"] = [round(float(v) * 1000, 1) for v in T[:3, 3]]
            except KeyError as e:
                d["problem"] = str(e.args[0])
        out.append(d)
    return out


def pattern_mm(spec: dict) -> dict:
    """A pattern spec for the API (mm / degrees)."""
    out = {"pattern": spec.get("pattern"), "layers": spec.get("layers"),
           "gap_mm": round(float(spec.get("gap", 0)) * 1000, 1),
           "overhang_mm": round(float(spec.get("overhang", 0)) * 1000, 1)}
    for k in ("a", "b"):
        if spec.get(k) is not None:
            out["layout_odd_mm" if k == "a" else "layout_even_mm"] = [
                [round(x * 1000), round(y * 1000), round(math.degrees(yaw))] for x, y, yaw in spec[k]]
    return out


def ai_summary(cell: Cell, step: dict) -> str:
    """"Can 2 → EUR pallet · Claude" (or that it hasn't looked yet)."""
    d = step.get("decision")
    if not d:
        return "not decided yet — press Ask"
    p, t = cell.objects.get(d.get("part") or ""), cell.objects.get(d.get("target") or "")
    who = {"claude": "Claude", "offline": "offline", "mcp": "Claude (MCP)"}.get(d.get("planner"), d.get("planner"))
    return f"{p.name if p else d.get('part')} → {t.name if t else d.get('target')} · {who}"


DEPAL_MODES = {"continue": "keep going", "restack": "restack fallen boxes"}


def depal_summary(cell: Cell, step: dict) -> str:
    """"12 boxes → Outfeed · keep going · teacher" (or what's missing)."""
    from . import depal
    try:
        task = depal.task_from_cell(cell, None, step)
    except ValueError as e:
        return str(e.args[0]) if e.args else "not set up"
    out = cell.objects.get(step.get("outfeed") or "")
    pl = step.get("planner", "teacher")
    who = "teacher (sees everything)" if pl == "teacher" else f"model {pl[6:]}" if pl.startswith("model:") else pl
    return f"{len(task['boxes'])} boxes → {out.name if out else '?'} · {DEPAL_MODES.get(step.get('mode'), step.get('mode'))} · {who}"


def track_summary(cell: Cell, step: dict) -> str:
    """"6 parts · falling · depth camera 60 fps" (or what's missing)."""
    from . import tracking
    why = tracking.check(cell, None, step)
    if why:
        return why
    n = len(step.get("launches") or [])
    how = {"belt": "on a running belt", "fall": "falling", "throw": "thrown",
           "roll": "rolling"}.get(step.get("motion"), "")
    if step.get("sensing") == "color":
        return f"{n} parts {how} · located in the camera's colour image"
    return f"{n} parts {how} · seen by a static depth camera"


def palletize_summary(cell: Cell, step: dict) -> str:
    """"35 boxes · 5 layers · interlock" (or why it can't be worked out)."""
    from . import conveyor
    from .pallet_pattern import PATTERN_TITLES
    spec = step.get("pattern") or {}
    try:
        st = conveyor.boxes_of(cell, step)
    except (KeyError, ValueError) as e:
        return str(e.args[0]) if e.args else "not set up"
    return (f"{len(st.boxes)} boxes · {len(st.per_layer)} layers · "
            f"{PATTERN_TITLES.get(spec.get('pattern'), spec.get('pattern', '')).lower()}")


def copy_programs(cell: Cell) -> dict:
    return copy.deepcopy(cell.programs)
