"""
Smart placement shared by the UI (drag & drop) and the commands (``on=``).

Everything here is plain geometry on the Cell — no Qt, no MuJoCo — so a drag
in the viewport and Claude's ``add_robot(on="pedestal1")`` land on exactly the
same spot.

Rules (PLAN §2.2):
  * things land on the **top surface** of whatever is under them
    (pedestal, table, pallet, carton) or on the floor;
  * a robot dropped anywhere on a pedestal snaps to its **centre**; other items
    snap to a support's centre when within ``CENTRE_SNAP``;
  * otherwise positions snap to a **10 mm grid** (Alt turns snapping off);
  * on the floor, an item **aligns** with another object's centre line when
    within ``ALIGN_SNAP`` and a guide line is shown.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .cell import Cell, CellObject

GRID = 0.010
CENTRE_SNAP = 0.06
ALIGN_SNAP = 0.025
#: kinds whose top surface other things can stand on
SUPPORT_KINDS = ("pedestal", "table", "pallet", "conveyor", "box", "tray", "bag")

#: approximate base radius per robot model (m) — for footprints & guides
ROBOT_BASE_RADIUS = {"UR3e": 0.064, "UR5e": 0.075, "UR10e": 0.095, "UR16e": 0.095,
                     "UR20": 0.123, "UR30": 0.123, "FR3": 0.11}


def half_extents(kind: str, params: dict) -> tuple[float, float]:
    """Half footprint (x, y) in the object's own frame."""
    if kind == "robot":
        r = ROBOT_BASE_RADIUS.get(params.get("model", ""), 0.1)
        return r, r
    size = params.get("size", [0.3, 0.3, 0.3])
    return float(size[0]) / 2, float(size[1]) / 2


def height(kind: str, params: dict) -> float:
    if kind == "robot":
        return 0.0
    return float(params.get("size", [0, 0, 0])[2])


def top_z(obj: CellObject) -> float:
    return float(obj.pose.pos[2]) + height(obj.kind, obj.params)


def _yaw(obj: CellObject) -> float:
    return float(obj.pose.rpy[2])


def to_local(obj: CellObject, xy) -> np.ndarray:
    """World xy -> the object's footprint frame."""
    c, s = math.cos(_yaw(obj)), math.sin(_yaw(obj))
    d = np.asarray(xy[:2], float) - np.asarray(obj.pose.pos[:2], float)
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])


def contains(obj: CellObject, xy, margin: float = 0.0) -> bool:
    hx, hy = half_extents(obj.kind, obj.params)
    lx, ly = to_local(obj, xy)
    return abs(lx) <= hx + margin and abs(ly) <= hy + margin


def supports(cell: Cell, exclude: set[str] = frozenset()) -> list[CellObject]:
    return [o for o in cell.objects.values() if o.kind in SUPPORT_KINDS and o.id not in exclude]


def support_under(cell: Cell, xy, exclude: set[str] = frozenset(), below: float = math.inf) -> CellObject | None:
    """Highest support whose top contains ``xy`` (and is below ``below``)."""
    best = None
    for o in supports(cell, exclude):
        if contains(o, xy) and top_z(o) < below and (best is None or top_z(o) > top_z(best)):
            best = o
    return best


def riders(cell: Cell, oid: str, tol: float = 0.006) -> list[str]:
    """Objects standing on ``oid`` (recursively): they move with it."""
    base = cell.objects.get(oid)
    if base is None or base.kind not in SUPPORT_KINDS:
        return []
    out = []
    t = top_z(base)
    for o in cell.objects.values():
        if o.id != oid and abs(float(o.pose.pos[2]) - t) < tol and contains(base, o.pose.pos):
            out.append(o.id)
            out.extend(r for r in riders(cell, o.id, tol) if r not in out)
    return out


def place_on(cell: Cell, target_id: str, kind: str, params: dict, xy=None) -> list[float]:
    """Position (bottom-centre) for an item placed on ``target_id``: centred, or at
    ``xy`` (world) if given. Raises KeyError / ValueError with a clear reason."""
    tgt = cell.get(target_id)
    if tgt.kind not in SUPPORT_KINDS:
        raise ValueError(f"Can't place things on a {tgt.kind}; use one of: "
                         f"{', '.join(o.id for o in supports(cell)) or 'add a pedestal/table first'}")
    if xy is None:
        xy = tgt.pose.pos[:2]
    elif not contains(tgt, xy, margin=0.001):
        raise ValueError(f"Point is not on top of {tgt.name}")
    return [float(xy[0]), float(xy[1]), top_z(tgt)]


# --------------------------------------------------------------------------- drag snapping
@dataclass
class Snap:
    pos: list[float]
    support: str | None = None                 # id of what it stands on (None = floor)
    #: guide line segments [(p0, p1)] in world coordinates
    guides: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    label: str = ""


def ray_hit_surface(cell: Cell, origin, direction, exclude: set[str]) -> tuple[np.ndarray, CellObject | None] | None:
    """First support top (or the floor) hit by a view ray."""
    o, d = np.asarray(origin, float), np.asarray(direction, float)
    if abs(d[2]) < 1e-9:
        return None
    best_t, best = math.inf, None
    for s in supports(cell, exclude):
        t = (top_z(s) - o[2]) / d[2]
        if 0 < t < best_t and contains(s, o + t * d):
            best_t, best = t, s
    t_floor = -o[2] / d[2]
    if best is None:
        if t_floor <= 0:
            return None
        return o + t_floor * d, None
    return o + best_t * d, best


def snap_xy(cell: Cell, xy, kind: str, params: dict, exclude: set[str], free: bool = False,
            hint: CellObject | None = None) -> Snap:
    """Where an item of ``kind`` whose centre is near ``xy`` should land."""
    x, y = float(xy[0]), float(xy[1])
    sup = hint if hint is not None and contains(hint, (x, y), margin=0.0) else support_under(cell, (x, y), exclude)
    guides: list = []
    if sup is not None:
        cx, cy = sup.pose.pos[:2]
        z = top_z(sup)
        if not free and (kind == "robot" and sup.kind == "pedestal" or
                         math.hypot(x - cx, y - cy) < CENTRE_SNAP):
            x, y = float(cx), float(cy)
            hx, hy = half_extents(sup.kind, sup.params)
            guides.append((np.array([cx - hx, cy, z + 0.002]), np.array([cx + hx, cy, z + 0.002])))
            guides.append((np.array([cx, cy - hy, z + 0.002]), np.array([cx, cy + hy, z + 0.002])))
        elif not free:
            x, y = round(x / GRID) * GRID, round(y / GRID) * GRID
        return Snap([x, y, z], sup.id, guides, f"on {sup.name}")
    if not free:
        x, y = round(x / GRID) * GRID, round(y / GRID) * GRID
        best_x = best_y = None
        for o in cell.objects.values():
            if o.id in exclude:
                continue
            ox, oy = float(o.pose.pos[0]), float(o.pose.pos[1])
            if abs(x - ox) < ALIGN_SNAP and (best_x is None or abs(x - ox) < abs(x - best_x[0])):
                best_x = (ox, oy)
            if abs(y - oy) < ALIGN_SNAP and (best_y is None or abs(y - oy) < abs(y - best_y[1])):
                best_y = (ox, oy)
        if best_x:
            x = best_x[0]
        if best_y:
            y = best_y[1]
        if best_x:
            guides.append((np.array([x, best_x[1], 0.003]), np.array([x, y, 0.003])))
        if best_y:
            guides.append((np.array([best_y[0], y, 0.003]), np.array([x, y, 0.003])))
    return Snap([x, y, 0.0], None, guides, "on the floor")
