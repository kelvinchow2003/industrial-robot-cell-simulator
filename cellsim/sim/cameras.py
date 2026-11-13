"""
Cameras (PLAN §4.9): what an AI model sees.

* A **camera object** (kind ``camera``) stands anywhere in the cell: its pose
  is where the lens is. ``params["aim"]`` sets where it looks — ``None`` keeps its
  own orientation (identity = straight down, image top = cell +y), an object id
  looks at that object, ``[x, y, z]`` at a point, ``"auto"`` at the middle of
  everything on the cell floor (re-aimed when things move).
* A **wrist camera** is a robot option (``params["wrist_camera"] = True``): it sits
  on the flange beside the gripper and looks along the tool at the TCP.

MuJoCo cameras look along their own **-z** with **+y** up in the image. Names in the
compiled model: ``"<camera id>/cam"`` and ``"<robot id>/wrist_cam"``.

Plain geometry — no Qt, no MuJoCo.
"""
from __future__ import annotations

import math

import numpy as np

from .cell import Cell, CellObject

DEFAULT_FOV = 58.0                 # vertical field of view (deg)
DEFAULT_RES = [640, 480]
#: wrist camera in the tool frame (m): beside the gripper near the flange, on the tool's -x side —
#: fingers close along the tool's y, so from here they frame the part instead of hiding it
WRIST_OFFSET = (-0.095, 0.0, 0.05)


def is_camera(obj) -> bool:
    return obj is not None and obj.kind == "camera"


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """3x3 rotation of a camera at ``eye`` looking at ``target`` (columns = camera x, y, z;
    the camera looks along -z with +y up in the image)."""
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    z = eye - target
    n = np.linalg.norm(z)
    if n < 1e-9:
        return np.eye(3)
    z /= n
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:                 # looking straight along "up": keep +x as image right
        x = np.array([1.0, 0.0, 0.0]) - z * z[0]
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def scene_centre(cell: Cell) -> np.ndarray:
    """The middle of what's worth looking at: everything except robots and cameras."""
    from . import snapping
    pts = [np.array(o.pose.pos, float) + [0, 0, snapping.height(o.kind, o.params) / 2]
           for o in cell.objects.values() if o.kind not in ("robot", "camera")]
    return np.mean(pts, axis=0) if pts else np.zeros(3)


def aim_point(cell: Cell, cam: CellObject) -> np.ndarray | None:
    from . import snapping
    aim = cam.params.get("aim")
    if aim is None:
        return None
    if aim == "auto":
        return scene_centre(cell)
    if isinstance(aim, str):
        o = cell.objects.get(aim)
        if o is None:
            return scene_centre(cell)
        return np.array(o.pose.pos, float) + [0, 0, snapping.height(o.kind, o.params) * 0.6]
    return np.asarray(aim, float)


def rotation(cell: Cell, cam: CellObject) -> np.ndarray:
    """World rotation of a camera object's lens frame."""
    from .program import rpy_matrix
    tgt = aim_point(cell, cam)
    if tgt is None:
        return rpy_matrix(cam.pose.rpy)
    return look_at(cam.pose.pos, tgt)


def wrist_rotation(tool_length: float) -> tuple[np.ndarray, np.ndarray]:
    """(position, rotation) of the wrist camera in the tool frame: it looks along the tool,
    just past the TCP (where the part will be), like a real wrist camera."""
    p = np.array(WRIST_OFFSET)
    return p, look_at(p, [0.0, 0.0, tool_length + 0.4], up=(0.0, -1.0, 0.0))


def names(cell: Cell) -> dict[str, str]:
    """Every camera in the cell: model camera name -> what to call it."""
    out = {}
    for o in cell.objects.values():
        if is_camera(o):
            out[f"{o.id}/cam"] = o.name
        elif o.kind == "robot" and o.params.get("wrist_camera"):
            out[f"{o.id}/wrist_cam"] = f"{o.name} wrist camera"
    return out


def resolve(cell: Cell, camera: str | None) -> str:
    """A camera given as an object id, a robot id (its wrist camera) or a model name -> the model
    camera name. None = the first camera object, else the first wrist camera."""
    cams = names(cell)
    if not cams:
        raise ValueError("No camera in the cell — add one (Library → Cameras) or turn on a robot's wrist camera")
    if camera is None:
        objs = [n for n in cams if not n.endswith("/wrist_cam")]
        return (objs or list(cams))[0]
    for cand in (camera, f"{camera}/cam", f"{camera}/wrist_cam"):
        if cand in cams:
            return cand
    raise ValueError(f"No camera '{camera}'. Cameras: {', '.join(cams)}")


def fovy(cell: Cell, name: str) -> float:
    oid = name.split("/")[0]
    o = cell.objects.get(oid)
    if is_camera(o):
        return float(o.params.get("fov", DEFAULT_FOV))
    return 70.0                                   # wrist camera: wide


def describe(cell: Cell, cam: CellObject) -> dict:
    R = rotation(cell, cam)
    look = -R[:, 2]
    return {"looks_at": cam.params.get("aim") or "its own orientation",
            "pitch_down_deg": round(math.degrees(math.asin(max(-1.0, min(1.0, -look[2])))), 1),
            "fov_deg": cam.params.get("fov", DEFAULT_FOV), "resolution": cam.params.get("resolution", DEFAULT_RES)}
