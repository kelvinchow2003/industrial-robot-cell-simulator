"""
Grippers (PLAN §4.2): what sits on a robot's flange and how it holds a part.

A robot's gripper is plain data on the robot: ``params["gripper"] = {"key":
"vacuum_cup", "mode": "assisted"}`` (+ optional overrides). Three ways of holding:

    vacuum   cups / foam pad on the part's top face      TCP = the pad face
    jaw      two fingers squeeze the part from the sides  TCP = between the fingertips
    clamp    side plates + tines close around a sack     TCP = the top plate (bag top)

Three grasp modes:

* **assisted** (demo default): when the gripper closes on a part that is really
  there in the simulation, a weld holds it. The part keeps its real mass and
  falls under real physics when released.
* **physical**: the same weld, but force-limited — it lets go as soon as the
  load is more than the cups / fingers can hold (engineering checks).
* **contact**: no weld at all. Fingers squeeze with their rated force and hold
  by friction; vacuum cups hold by a seal model (suction only while a cup sits
  flat on a face it fully covers; leaks on edges and sacks). Grasps succeed or
  fail on geometry and physics alone — what AI grasp training needs (PLAN §4.9).

Custom grippers come from a CAD file (STEP / STL / OBJ) with a TCP, a type and
a weight, stored like imported parts in ``%APPDATA%/CellSim/grippers``.

Plain data only (no Qt, no MuJoCo). Units SI.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

GRIPPER_TYPES = ("vacuum", "jaw", "clamp")
MODES = ("assisted", "physical", "contact")
DEFAULT_KEY = "vacuum_cup"

#: how close (m) a jaw's TCP must be to its grasp point to take hold
JAW_TOL_XY = 0.03
JAW_TOL_Z = 0.025
#: a jaw / clamp closes this much tighter than the part (m) — the squeeze
SQUEEZE = 0.002


@dataclass(frozen=True)
class GripperSpec:
    key: str
    title: str
    subtitle: str
    type: str                                 # vacuum | jaw | clamp
    mass: float                               # kg (adds to the robot's payload)
    tcp: tuple[float, float, float]           # TCP in the flange frame (m)
    #: vacuum: pad / cup-pattern footprint (L, W); jaw / clamp: finger pad (length, depth)
    pad: tuple[float, float] = (0.076, 0.076)
    stroke: float = 0.0                       # jaw / clamp: widest opening (m)
    min_width: float = 0.0                    # jaw / clamp: narrowest part it can hold (m)
    grip_depth: float = 0.025                 # jaw: how far below a part's top the fingers hold (m)
    max_part_kg: float = 10.0                 # rated part weight (vacuum force / finger friction)
    force_n: float = 250.0                    # physical mode: vacuum force or squeeze force (N)
    zones: int = 1                            # vacuum foam pads: independently switched zones
    accepts: tuple[str, ...] | None = None    # part kinds it can hold (None = any)
    look: str = "cup"                         # which geometry the scene builder draws
    color: tuple[float, float, float, float] = (0.22, 0.24, 0.27, 1.0)
    #: custom CAD gripper: entry dict from the gripper library
    cad: dict | None = field(default=None, compare=False, hash=False)

    @property
    def length(self) -> float:
        """Distance from the flange to the TCP along the tool axis (m)."""
        return float(self.tcp[2])


_BUILTIN = [
    GripperSpec("vacuum_cup", "Vacuum cup", "Ø76 cup · 0.6 kg", "vacuum", 0.6, (0, 0, 0.135),
                pad=(0.076, 0.076), max_part_kg=12.0, force_n=270.0, look="cup"),
    GripperSpec("vacuum_quad", "4-cup vacuum", "300×200 · 1.8 kg", "vacuum", 1.8, (0, 0, 0.17),
                pad=(0.30, 0.20), max_part_kg=25.0, force_n=470.0, look="quad"),
    GripperSpec("vacuum_foam", "Foam pad", "2 zones · 4.2 kg", "vacuum", 4.2, (0, 0, 0.19),
                pad=(0.50, 0.34), max_part_kg=40.0, force_n=1200.0, zones=2, look="foam"),
    GripperSpec("jaw", "Parallel jaw", "0–120 mm · 1.2 kg", "jaw", 1.2, (0, 0, 0.19),
                pad=(0.04, 0.03), stroke=0.12, min_width=0.004, grip_depth=0.022, max_part_kg=8.0,
                force_n=140.0, look="jaw"),
    GripperSpec("robotiq_2f85", "Robotiq 2F-85", "0–85 mm · 0.9 kg", "jaw", 0.925, (0, 0, 0.1558),
                pad=(0.022, 0.038), stroke=0.085, min_width=0.002, grip_depth=0.02, max_part_kg=5.0,
                force_n=100.0, look="robotiq_2f85"),
    # a fast pneumatic jaw for parts in motion (PLAN §19): tall pads and a palm plate that the
    # part lands on, so it can catch from below as well as pick from a moving belt
    GripperSpec("catch_jaw", "Catch gripper", "Fast jaw · 0–160 mm · 1.1 kg", "jaw", 1.1, (0, 0, 0.21),
                pad=(0.07, 0.11), stroke=0.16, min_width=0.03, grip_depth=0.05, max_part_kg=3.0,
                force_n=220.0, look="catch", color=(0.16, 0.45, 0.85, 1.0)),
    GripperSpec("bag_clamp", "Bag clamp", "Sacks · 4.5 kg", "clamp", 4.5, (0, 0, 0.16),
                pad=(0.60, 0.22), stroke=0.62, min_width=0.20, max_part_kg=30.0, force_n=600.0,
                accepts=("bag", "box"), look="clamp", color=(0.95, 0.62, 0.12, 1.0)),
]
GRIPPERS: dict[str, GripperSpec] = {g.key: g for g in _BUILTIN}
_LOADED = False


def load_custom(force: bool = False) -> None:
    """Register every custom (CAD) gripper from the gripper library folder."""
    global _LOADED
    if _LOADED and not force:
        return
    _LOADED = True
    for entry in list_entries():
        _register(entry)


def resolve(key: str) -> GripperSpec:
    load_custom()
    k = str(key).strip()
    g = GRIPPERS.get(k) or GRIPPERS.get(k.lower())
    if g is None:
        for spec in GRIPPERS.values():                 # also accept the title ("Robotiq 2F-85")
            if spec.title.lower() == k.lower() or spec.key == "custom_" + k.lower():
                return spec
        raise KeyError(f"Unknown gripper '{key}'. Available: {', '.join(GRIPPERS)}")
    return g


# --------------------------------------------------------------------------- a robot's gripper
def config(params: dict) -> dict:
    """The robot's gripper settings with defaults filled in."""
    cfg = dict(params.get("gripper") or {})
    cfg.setdefault("key", DEFAULT_KEY)
    cfg.setdefault("mode", "assisted")
    return cfg


def of_robot(params: dict) -> GripperSpec:
    """The robot's gripper spec, with its per-robot overrides applied (TCP, weight)."""
    cfg = config(params)
    try:
        g = resolve(cfg["key"])
    except KeyError:
        g = GripperSpec("missing", f"Missing gripper '{cfg['key']}'", "", "vacuum", 0.5, (0, 0, 0.1),
                        look="cup", color=(0.85, 0.2, 0.2, 1.0))
    changes = {}
    if cfg.get("tcp") is not None:
        changes["tcp"] = tuple(float(v) for v in cfg["tcp"])
    elif g.key == DEFAULT_KEY and params.get("tool_length") is not None:     # Phase 1–3 cells
        changes["tcp"] = (0.0, 0.0, float(params["tool_length"]))
    if cfg.get("mass") is not None:
        changes["mass"] = float(cfg["mass"])
    return replace(g, **changes) if changes else g


def mode(params: dict) -> str:
    return config(params)["mode"]


def tcp_offset(params: dict) -> np.ndarray:
    """TCP in the flange frame as the 6-vector the kinematics wants (x, y, z, rx, ry, rz)."""
    return np.array([*of_robot(params).tcp, 0.0, 0.0, 0.0], float)


def check_config(cfg: dict) -> dict:
    """Validate a gripper settings dict (raises ValueError with a plain reason)."""
    out = dict(cfg)
    out["key"] = resolve(out.get("key", DEFAULT_KEY)).key
    if out.get("mode", "assisted") not in MODES:
        raise ValueError("grasp mode must be 'assisted', 'physical' or 'contact'")
    if out.get("tcp") is not None:
        tcp = [float(v) for v in out["tcp"]]
        if len(tcp) != 3:
            raise ValueError("tcp must be [x, y, z]")
        if not 0.0 < tcp[2] < 1.0:
            raise ValueError("TCP must be 0–1000 mm out from the flange")
        out["tcp"] = tcp
    if out.get("mass") is not None and not 0.0 <= float(out["mass"]) <= 50.0:
        raise ValueError("gripper weight must be 0–50 kg")
    return out


# --------------------------------------------------------------------------- what it can hold
def _part_dims(part) -> tuple[float, float, float]:
    sx, sy, sz = (float(v) for v in part.params["size"])
    return sx, sy, sz


def width_across(part, axis_xy) -> float:
    """Width of the part along a horizontal direction given in the part frame."""
    sx, sy, _ = _part_dims(part)
    ax, ay = abs(float(axis_xy[0])), abs(float(axis_xy[1]))
    n = math.hypot(ax, ay) or 1.0
    ax, ay = ax / n, ay / n
    if part.kind == "bottle":
        return sx
    return ax * sx + ay * sy


def grasp_yaw(g: GripperSpec, part) -> float:
    """Tool yaw (part frame) to grip with: fingers close along the tool's Y axis, so a
    jaw turns 90° when the part only fits across its length. Vacuum: 0."""
    if g.type == "vacuum":
        return 0.0
    sx, sy, _ = _part_dims(part)
    fits = lambda w: g.min_width <= w <= g.stroke - SQUEEZE
    if fits(sy) or not fits(sx):
        return 0.0
    return math.pi / 2


def grasp_point(g: GripperSpec, part) -> list[float]:
    """Where the TCP goes to hold this part, in the part frame (bottom-centre origin)."""
    if part.params.get("grasp") is not None:
        x, y, z = (float(v) for v in part.params["grasp"])
    else:
        x, y, z = 0.0, 0.0, _part_dims(part)[2]
    if g.type == "jaw":
        h = _part_dims(part)[2]
        z = z - min(g.grip_depth, h / 2)
    return [x, y, z]


def grasp_frame(g: GripperSpec, part) -> np.ndarray:
    """4x4 tool pose in the part frame while holding it (tool z pointing down)."""
    yaw = grasp_yaw(g, part)
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1]])     # rotz(yaw) @ rotx(pi)
    T[:3, 3] = grasp_point(g, part)
    return T


def cant_grip(g: GripperSpec, part, tool_y_in_part=None) -> str | None:
    """Why this gripper can't hold this part (None = it can). ``tool_y_in_part``:
    the finger axis in the part frame if known (else the best grasp yaw is assumed)."""
    name = part.name
    if g.accepts is not None and part.kind not in g.accepts:
        return f"The {g.title} is made for sacks and cartons, not a {part.kind}"
    if g.type == "vacuum":
        mat = part.params.get("material", "")
        if mat == "woven sack" and g.look != "foam":
            return f"Vacuum leaks through a woven sack — use the Foam pad or the Bag clamp for {name}"
        if part.kind == "tray" and part.params.get("wrap", "tray") == "tray" and g.look == "cup":
            return f"A single cup can't hold {name} by the bottle caps — use the 4-cup vacuum or Foam pad"
        sx, sy, _ = _part_dims(part)
        small, big = sorted((sx, sy)), sorted(g.pad)
        if g.look != "cup" and (small[0] < 0.5 * big[0] or small[1] < 0.5 * big[1]):
            return (f"{name} ({sx*1000:.0f}×{sy*1000:.0f} mm) is too small for the {g.title} — "
                    f"its cups would hang off the edge")
        return None
    if tool_y_in_part is None:
        yaw = grasp_yaw(g, part)
        tool_y_in_part = [-math.sin(yaw), math.cos(yaw)]
    w = width_across(part, tool_y_in_part)
    if w > g.stroke - SQUEEZE:
        return f"{name} is {w*1000:.0f} mm wide — the {g.title} opens to {g.stroke*1000:.0f} mm"
    if w < g.min_width:
        return f"{name} is too thin for the {g.title} ({w*1000:.0f} mm)"
    return None


def overweight(g: GripperSpec, part) -> str | None:
    m = float(part.params.get("mass", 0.0))
    if m > g.max_part_kg:
        return f"{part.name} weighs {m:g} kg — the {g.title} is rated for {g.max_part_kg:g} kg"
    return None


def grasp_ok(g: GripperSpec, part, local_tcp) -> bool:
    """Is the TCP at ``local_tcp`` (part frame) where this gripper would take hold?"""
    from . import parts
    if g.type in ("vacuum", "clamp"):
        return parts.grasp_ok(part, local_tcp)
    gp = grasp_point(g, part)
    dxy = math.hypot(local_tcp[0] - gp[0], local_tcp[1] - gp[1])
    sx, sy, _ = _part_dims(part)
    along = max(sx, sy) / 2 if part.params.get("grasp") is None and part.kind in ("box", "tray", "bag") else 0
    return dxy <= JAW_TOL_XY + along and abs(local_tcp[2] - gp[2]) <= JAW_TOL_Z


def close_width(g: GripperSpec, part, tool_y_in_part) -> float:
    """Finger opening (m) when squeezing this part."""
    return max(0.0, width_across(part, tool_y_in_part) - SQUEEZE)


# --------------------------------------------------------------------------- Robotiq 2F-85
#: (ctrl, finger gap m) measured from the Menagerie model (driver joint ∝ ctrl)
_2F85_TABLE = [(0, 0.0852), (32, 0.0757), (64, 0.0656), (96, 0.0549), (128, 0.0438),
               (160, 0.0324), (192, 0.0207), (224, 0.0088), (255, 0.0004)]


def robotiq_ctrl(width: float) -> float:
    """Actuator command (0 open … 255 closed) for a finger gap (m)."""
    cs = [c for c, _ in _2F85_TABLE][::-1]
    ws = [w for _, w in _2F85_TABLE][::-1]
    return float(np.interp(width, ws, cs))


# --------------------------------------------------------------------------- custom CAD grippers
def grippers_dir() -> Path:
    base = os.environ.get("CELLSIM_GRIPPERS")
    if base:
        return Path(base)
    return Path(os.environ.get("APPDATA") or Path.home() / ".config") / "CellSim" / "grippers"


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40] or "gripper"


def prepare_mesh(path: str | Path, units: str = "auto", axis: str = "z"):
    """Load a gripper CAD file and put it in the flange frame: the tool points along +Z
    (``axis`` = the direction it points in the file), the back face sits on the flange
    (z = 0) and the model is centred on the tool axis. Returns (mesh, units used)."""
    from . import cad_import
    ax = str(axis).strip().lower()
    if ax not in ("z", "y", "x", "-z", "-y", "-x"):
        raise ValueError("axis must be x, y or z (optionally negative): the direction the tool points in the file")
    mesh, units_used, _ = cad_import.load_mesh(Path(path), units, "z")
    mesh = mesh.copy()
    R = {"z": np.eye(3),
         "y": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),       # file +Y -> tool +Z
         "x": np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float)}[ax[-1]]
    if ax.startswith("-"):
        R = np.diag([1.0, -1.0, -1.0]) @ R
    T = np.eye(4)
    T[:3, :3] = R
    mesh.apply_transform(T)
    lo, hi = mesh.bounds
    mesh.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    if float(mesh.bounds[1][2]) < 0.005:
        raise ValueError("That model is flat along the tool axis — check the axis setting")
    return mesh, units_used


def suggest_mass(mesh) -> float:
    """A guess at a gripper's weight from its CAD volume (mostly-hollow aluminium)."""
    vol = float(abs(mesh.volume)) if mesh.is_volume else float(mesh.convex_hull.volume) * 0.4
    return round(min(20.0, max(0.2, vol * 2700 * 0.35)), 2)


def import_gripper(path: str | Path, type: str = "vacuum", mass: float | None = None, tcp=None,
                   units: str = "auto", axis: str = "z", name: str | None = None, stroke: float | None = None,
                   max_part_kg: float | None = None, thumbnail: bytes | None = None) -> dict:
    """Import a gripper from CAD. The mesh is placed with its mounting face on the
    flange (lowest point along ``axis`` at the flange, centred on the axis), so the
    tool points away from the robot. ``tcp`` = [x, y, z] in the flange frame (m);
    default: the tip on the tool axis."""
    from . import cad_import
    if type not in GRIPPER_TYPES:
        raise ValueError(f"type must be one of {', '.join(GRIPPER_TYPES)}")
    path = Path(path)
    mesh, units_used = prepare_mesh(path, units, axis)
    ax = axis.lower()
    lo, hi = mesh.bounds
    length = float(hi[2])
    tcp = [0.0, 0.0, length] if tcp is None else [float(v) for v in tcp]
    if len(tcp) != 3 or not 0.0 < tcp[2] < 1.0:
        raise ValueError("tcp must be [x, y, z] with z 0–1000 mm from the flange")
    name = (name or path.stem).strip() or "Gripper"
    digest = hashlib.sha1(path.read_bytes() + f"{units_used}|{ax}".encode()).hexdigest()[:8]
    key = f"{_slug(name)}_{digest}"
    folder = grippers_dir() / key
    folder.mkdir(parents=True, exist_ok=True)
    visual = mesh
    if len(visual.faces) > cad_import.MAX_VISUAL_FACES:
        visual = visual.simplify_quadric_decimation(face_count=cad_import.MAX_VISUAL_FACES)
    visual.export(folder / "visual.stl")
    ext = [float(v) for v in hi - lo]
    if mass is None:
        mass = suggest_mass(mesh)
    if stroke is None:
        stroke = round(min(ext[0], ext[1]) * 0.8, 3) if type != "vacuum" else 0.0
    entry = {"key": key, "name": name, "source": str(path), "units": units_used, "axis": ax, "type": type,
             "mass": float(mass), "tcp": tcp, "size": ext, "stroke": float(stroke), "visual": "visual.stl",
             "max_part_kg": float(max_part_kg) if max_part_kg else (15.0 if type == "vacuum" else 8.0)}
    if thumbnail:
        (folder / "thumb.png").write_bytes(thumbnail)
    (folder / "gripper.json").write_text(json.dumps(entry, indent=2), encoding="utf-8")
    entry["dir"] = folder
    _register(entry)
    return entry


def list_entries() -> list[dict]:
    d = grippers_dir()
    if not d.exists():
        return []
    out = []
    for sub in sorted(d.iterdir()):
        f = sub / "gripper.json"
        if f.exists():
            try:
                e = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            e["dir"] = sub
            out.append(e)
    return out


def _register(entry: dict) -> GripperSpec:
    t = entry["type"]
    sx, sy = entry["size"][:2]
    g = GripperSpec("custom_" + entry["key"], entry["name"],
                    f"Custom {t} · {entry['mass']:g} kg", t, float(entry["mass"]), tuple(entry["tcp"]),
                    pad=(sx, sy) if t == "vacuum" else (0.03, 0.03), stroke=float(entry.get("stroke", 0.0)),
                    min_width=0.002, max_part_kg=float(entry.get("max_part_kg", 10.0)),
                    force_n=300.0, look="cad", cad=entry)
    GRIPPERS[g.key] = g
    from . import library
    library.register(library_item(g))
    return g


# --------------------------------------------------------------------------- library tiles
def library_item(g: GripperSpec):
    from .library import LibraryItem
    thumb = None
    if g.cad is not None:
        t = Path(g.cad["dir"]) / "thumb.png"
        thumb = str(t) if t.exists() else None
    return LibraryItem(g.key, g.title, g.subtitle, "Grippers", "gripper", {"gripper": g.key}, thumb=thumb)


def describe(params: dict) -> dict:
    """A robot's gripper as plain JSON (mm / kg) for the API."""
    g, cfg = of_robot(params), config(params)
    out = {"gripper": g.key, "title": g.title, "type": g.type, "mode": cfg["mode"], "mass_kg": g.mass,
           "tcp_mm": [round(v * 1000, 1) for v in g.tcp], "rated_part_kg": g.max_part_kg}
    if g.type != "vacuum":
        out["stroke_mm"] = round(g.stroke * 1000, 1)
    else:
        out["pad_mm"] = [round(v * 1000) for v in g.pad]
    if g.zones > 1:
        out["zones"] = g.zones
    return out
