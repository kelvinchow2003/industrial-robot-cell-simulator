"""
Conveyors (PLAN §4.7): a belt that brings parts to the robot.

A conveyor object's frame is the usual footprint centre; parts flow along its
local **+x** and stop against an **end stop** at the +x end, where a
**photo-eye** sees them. ``params``::

    size   [length, width, belt height]  (m)
    speed  belt speed (m/s)
    feed   what it brings, or None:
           {"item": library key, "kind", "params" (the part's own params),
            "title", "turned": bool (part turned 90° on the belt),
            "count": int | None (None = as many as the programs pick)}

The parts a feed brings don't live in the Cell (they come and go); the
simulation pre-builds a **pool** of them, parked out of sight, and drops the
next one on the belt whenever its entry is clear. Their ids are
``"<conveyor id>.<n>"``. For planning, :func:`next_part` stands in for "the part
waiting at the end stop".

Pure data + geometry: no Qt, no MuJoCo.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .cell import Cell, CellObject, Pose

DEFAULT_SPEED = 0.3          # m/s
STOP = 0.02                  # end-stop plate thickness (m)
STOP_H = 0.05                # ...and height above the belt
GUIDE_H = 0.035              # side guide rails above the belt
BELT_T = 0.03                # belt / bed thickness
FEED_GAP = 0.06              # spacing the feeder keeps between parts (m)
ACCUM = 0.03                 # zero-pressure accumulation: queued parts wait this far apart (m)
MAX_POOL = 200
PARK_Z = -1.0                # parked pool parts wait under the floor (no collisions, hidden)


def is_conveyor(obj) -> bool:
    return obj is not None and obj.kind == "conveyor"


def feed(obj: CellObject) -> dict | None:
    return obj.params.get("feed") if is_conveyor(obj) else None


def make_feed(item_key: str, turned: bool = False, count: int | None = None, params: dict | None = None) -> dict:
    """A feed dict for a library part (raises ValueError with a plain reason)."""
    from . import parts
    from .library import find_item
    it = find_item(item_key)
    if it is None:
        raise ValueError(f"Unknown part '{item_key}' — use a part key from list_library")
    if it.kind not in parts.PART_KINDS:
        raise ValueError(f"{it.title} isn't a part — a conveyor brings cartons, bottles, trays, sacks or CAD parts")
    from .cell import KIND_DEFAULTS
    p = copy.deepcopy(KIND_DEFAULTS[it.kind])
    p.update(copy.deepcopy(it.params))
    p.update(copy.deepcopy(params or {}))
    p["dynamic"] = True
    parts.normalize(it.kind, p)
    if count is not None and not 1 <= int(count) <= MAX_POOL:
        raise ValueError(f"count must be 1-{MAX_POOL}")
    return {"item": it.key, "kind": it.kind, "params": p, "title": it.title, "turned": bool(turned),
            "count": None if count is None else int(count)}


def check_feed(conv: CellObject, fd: dict) -> str | None:
    """Why this part can't ride on this belt (None = fine)."""
    along, across, _ = dims_on_belt(fd)
    L, W = float(conv.params["size"][0]), float(conv.params["size"][1])
    if across > W - 0.01:
        return (f"The {fd['title']} is {across * 1000:.0f} mm across — wider than the {W * 1000:.0f} mm belt"
                + ("" if fd.get("turned") else "; turn it 90° or use a wider conveyor"))
    if along > L - STOP - 0.05:
        return f"The {fd['title']} is longer than the belt"
    return None


def dims_on_belt(fd: dict) -> tuple[float, float, float]:
    """(along the belt, across it, height) of a fed part."""
    sx, sy, sz = (float(v) for v in fd["params"]["size"])
    return (sy, sx, sz) if fd.get("turned") else (sx, sy, sz)


def belt_top(conv: CellObject) -> float:
    return float(conv.params["size"][2])


def frame(conv: CellObject) -> np.ndarray:
    from .program import object_frame
    return object_frame(conv)


def pick_local(conv: CellObject) -> tuple[np.ndarray, float]:
    """Where the waiting part's frame (bottom centre) is, in the conveyor frame, and its yaw."""
    fd = feed(conv)
    along = dims_on_belt(fd)[0] if fd else 0.3
    L = float(conv.params["size"][0])
    return np.array([L / 2 - STOP - along / 2 - 0.001, 0.0, belt_top(conv)]), (math.pi / 2 if fd and fd.get("turned")
                                                                                 else 0.0)


def entry_local(conv: CellObject) -> np.ndarray:
    fd = feed(conv)
    along = dims_on_belt(fd)[0] if fd else 0.3
    L = float(conv.params["size"][0])
    return np.array([-L / 2 + along / 2 + 0.02, 0.0, belt_top(conv) + 0.002])


def pick_world(conv: CellObject) -> np.ndarray:
    """4x4 world pose of the waiting part's frame."""
    from .program import pose_matrix
    p, yaw = pick_local(conv)
    return frame(conv) @ pose_matrix(p, [0, 0, yaw])


def next_part(conv: CellObject) -> CellObject | None:
    """A stand-in for the part waiting at the end stop (for planning and checks), id
    ``"<conveyor id>.next"``. Picks tie their waypoints to the conveyor itself."""
    fd = feed(conv)
    if fd is None:
        return None
    from .program import matrix_rpy
    T = pick_world(conv)
    return CellObject(f"{conv.id}.next", fd["kind"], f"{fd['title']} from {conv.name}",
                      Pose([float(v) for v in T[:3, 3]], matrix_rpy(T[:3, :3])), copy.deepcopy(fd["params"]))


def capacity(conv: CellObject) -> int:
    """How many fed parts fit on the belt nose to tail."""
    fd = feed(conv)
    if fd is None:
        return 0
    along = dims_on_belt(fd)[0]
    return max(1, int((float(conv.params["size"][0]) - STOP) // (along + FEED_GAP)))


def needed(cell: Cell, cid: str) -> int:
    """How many parts the robots' programs take from this conveyor."""
    from . import pallet_pattern as pp
    n = 0
    for prog in cell.programs.values():
        for st in prog.get("steps", []):
            if st["type"] == "pick" and st.get("ref") == cid:
                n += 1
            elif st["type"] == "palletize" and st.get("source") == cid:
                try:
                    n += len(boxes_of(cell, st).boxes)
                except (KeyError, ValueError):
                    pass
    return n


def pool_size(cell: Cell, conv: CellObject) -> int:
    """Parts to pre-build: the count if set, else what the programs pick (else a beltful)."""
    fd = feed(conv)
    if fd is None:
        return 0
    if fd.get("count"):
        return int(fd["count"])
    return int(min(MAX_POOL, max(needed(cell, conv.id), capacity(conv))))


def pool(cell: Cell, conv: CellObject, n: int | None = None) -> list[CellObject]:
    """The pre-built parts of a feed, parked in a row under the floor."""
    fd = feed(conv)
    if fd is None:
        return []
    n = pool_size(cell, conv) if n is None else n
    out = []
    for k in range(n):
        p = copy.deepcopy(fd["params"])
        out.append(CellObject(f"{conv.id}.{k + 1}", fd["kind"], f"{fd['title']} {k + 1}",
                              Pose(park_pos(conv, k), [0.0, 0.0, 0.0]), p))
    return out


def park_pos(conv: CellObject, k: int) -> list[float]:
    """Out of sight under the conveyor's own floor spot. Parked parts don't collide, so they
    may overlap — and keeping them close keeps the model's extent (camera, shadows) small."""
    return [float(conv.pose.pos[0]), float(conv.pose.pos[1]), PARK_Z - 0.001 * k]


def owner(pid: str) -> str | None:
    """The conveyor a pool part belongs to ("conveyor2.7" -> "conveyor2")."""
    if "." in str(pid):
        head, tail = str(pid).rsplit(".", 1)
        if tail.isdigit():
            return head
    return None


# --------------------------------------------------------------------------- palletize helpers
def boxes_of(cell: Cell, step: dict, robot_xy=None):
    """The ordered pallet stack of a Palletize card (see ``pallet_pattern.stack``)."""
    from . import pallet_pattern as pp
    src = cell.get(step["source"])
    fd = feed(src)
    if fd is None:
        raise ValueError(f"{src.name} has nothing to bring — give it a part first")
    pal = cell.get(step["pallet"])
    size = fd["params"]["size"]
    return pp.stack(pal.params["size"][:2], size, step.get("pattern") or pp.DEFAULT_SPEC, robot_xy)


def describe(conv: CellObject) -> dict:
    fd = feed(conv)
    L, W, H = (float(v) for v in conv.params["size"])
    v = float(conv.params.get("speed", DEFAULT_SPEED))
    out = {"length_mm": round(L * 1000), "width_mm": round(W * 1000), "belt_height_mm": round(H * 1000),
           "speed_mm_s": round(v * 1000)}
    if fd:
        along = dims_on_belt(fd)[0]
        out.update(feeds=fd["item"], part=fd["title"], part_turned=bool(fd.get("turned")),
                   part_mass_kg=fd["params"].get("mass"), count=fd.get("count") or "as needed",
                   seconds_between_parts=round((along + FEED_GAP) / max(v, 1e-3), 2),
                   first_part_arrives_s=round((L - STOP - along - 0.02) / max(v, 1e-3), 1))
    else:
        out["feeds"] = None
    return out
