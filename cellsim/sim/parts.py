"""
Parts: the things robots pick (PLAN §4.3).

    box     carton / case            L×W×H, weight          box collision
    bottle  bottle, can or ball      Ø, height, weight      cylinder collision (a ball: a sphere that rolls,
                                                            with rolling resistance)
    tray    multi-pack: N×M bottles  in a tray or shrink-wrapped, as compound primitives
    bag     sack                     L×W×H, weight          soft-contact box with a pillow look
    mesh    imported CAD part        see ``cad_import.py``: primitive / hull / convex pieces

Every part keeps ``params["size"]`` = its bounding box [L, W, H] (m), so placing,
snapping and stacking treat all parts alike, and a ``grasp`` point (part frame,
default: top centre) where a vacuum cup takes hold. A material sets friction,
bounce and the default colour.

Plain data and MJCF text only — no Qt. Units SI.
"""
from __future__ import annotations

import math

PART_KINDS = ("box", "bottle", "tray", "bag", "mesh")

#: friction, contact damping ratio (< 1 bounces), stiffness time constant (s), colour
MATERIALS: dict[str, dict] = {
    "cardboard": {"friction": 0.70, "damping": 1.0, "timeconst": 0.004, "color": [0.76, 0.60, 0.42, 1.0]},
    "plastic": {"friction": 0.45, "damping": 0.8, "timeconst": 0.004, "color": [0.55, 0.72, 0.88, 1.0]},
    "PET": {"friction": 0.40, "damping": 0.8, "timeconst": 0.004, "color": [0.70, 0.85, 0.92, 0.85]},
    "glass": {"friction": 0.35, "damping": 0.7, "timeconst": 0.003, "color": [0.55, 0.75, 0.62, 0.85]},
    "aluminium": {"friction": 0.40, "damping": 0.7, "timeconst": 0.003, "color": [0.80, 0.82, 0.85, 1.0]},
    "steel": {"friction": 0.35, "damping": 0.6, "timeconst": 0.003, "color": [0.55, 0.58, 0.62, 1.0]},
    "wood": {"friction": 0.55, "damping": 0.9, "timeconst": 0.004, "color": [0.72, 0.56, 0.38, 1.0]},
    "rubber": {"friction": 1.00, "damping": 1.0, "timeconst": 0.006, "color": [0.20, 0.21, 0.23, 1.0]},
    "woven sack": {"friction": 0.85, "damping": 1.0, "timeconst": 0.02, "color": [0.88, 0.85, 0.76, 1.0]},
    "paper sack": {"friction": 0.75, "damping": 1.0, "timeconst": 0.02, "color": [0.82, 0.72, 0.55, 1.0]},
}
DEFAULT_MATERIAL = {"box": "cardboard", "bottle": "PET", "tray": "PET", "bag": "woven sack", "mesh": "steel"}

#: density (kg/m³) used to suggest a weight for an imported CAD part
DENSITY = {"cardboard": 120, "plastic": 1050, "PET": 1380, "glass": 2500, "aluminium": 2700, "steel": 7850,
           "wood": 600, "rubber": 1100, "woven sack": 1200, "paper sack": 1200}

#: how far (m) the cup may be from a small part's grasp point and still take hold
POINT_GRASP_TOL = 0.03
#: ...and from a flat top face (boxes, trays, bags) — anywhere on the face works
FACE_GRASP_TOL = 0.02


def is_part(obj) -> bool:
    return obj is not None and obj.kind in PART_KINDS


def material(params: dict, kind: str = "box") -> dict:
    """The part's material; ``params["friction"]`` (set by the scene randomiser) overrides its friction."""
    name = params.get("material") or DEFAULT_MATERIAL.get(kind, "cardboard")
    m = MATERIALS.get(name, MATERIALS["cardboard"])
    if params.get("friction") is not None:
        m = {**m, "friction": float(params["friction"])}
    return m


def check_material(name: str) -> str:
    for m in MATERIALS:
        if m.lower() == str(name).strip().lower():
            return m
    raise ValueError(f"Unknown material '{name}'. Known: {', '.join(MATERIALS)}")


# --------------------------------------------------------------------------- derived params
def tray_size(p: dict) -> list[float]:
    d, h = float(p["item_diameter"]), float(p["item_height"])
    gap = 0.004
    pitch = d + gap
    wall = 0.006 if p.get("wrap", "tray") == "tray" else 0.002
    top = 0.016 if p.get("wrap", "tray") == "tray" else 0.004     # tray base + caps / film
    return [p["cols"] * pitch + 2 * wall, p["rows"] * pitch + 2 * wall, h + top]


def normalize(kind: str, params: dict) -> dict:
    """Fill in / validate derived values in place (size for trays and bottles,
    material names). Raises ValueError with a plain reason."""
    if kind not in PART_KINDS:
        return params
    if "material" in params:
        params["material"] = check_material(params["material"])
    if kind == "bottle" and params.get("shape") == "ball":
        d = float(params.get("diameter", params.get("size", [0.08])[0]))
        params["diameter"], params["size"] = d, [d, d, d]
    elif kind == "bottle":
        if "diameter" in params:
            d = float(params["diameter"])
            size = list(params.get("size", [d, d, 0.25]))
            params["size"] = [d, d, float(size[2])]
        else:
            size = params["size"]
            params["diameter"] = float(size[0])
            params["size"] = [float(size[0]), float(size[0]), float(size[2])]
    elif kind == "tray":
        for k in ("rows", "cols"):
            params[k] = int(params[k])
            if not 1 <= params[k] <= 12:
                raise ValueError(f"{k} must be 1-12")
        if params.get("wrap", "tray") not in ("tray", "shrink"):
            raise ValueError("wrap must be 'tray' or 'shrink'")
        params["size"] = tray_size(params)
    if "mass" in params and not float(params["mass"]) > 0:
        raise ValueError("weight must be positive")
    if min(float(v) for v in params.get("size", [1, 1, 1])) <= 0:
        raise ValueError("size values must be positive")
    return params


def grasp_local(obj) -> list[float]:
    """Where the cup takes hold, in the part frame (bottom-centre origin)."""
    g = obj.params.get("grasp")
    if g is not None:
        return [float(v) for v in g]
    return [0.0, 0.0, float(obj.params["size"][2])]


def grasp_ok(obj, local_tcp) -> bool:
    """Is a cup at ``local_tcp`` (part frame) close enough to grip this part?"""
    if obj.kind in ("box", "tray", "bag") and obj.params.get("grasp") is None:
        sx, sy, sz = (float(v) for v in obj.params["size"])
        return (abs(local_tcp[0]) <= sx / 2 + 0.01 and abs(local_tcp[1]) <= sy / 2 + 0.01
                and abs(local_tcp[2] - sz) <= FACE_GRASP_TOL)
    g = grasp_local(obj)
    return math.dist(g, [float(v) for v in local_tcp[:3]]) <= POINT_GRASP_TOL


# --------------------------------------------------------------------------- MJCF
def _f(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


#: a ball's rolling resistance (m): resisting torque = this × normal force (MuJoCo condim 6)
BALL_ROLLING = 0.001


def contact_attrs(params: dict, kind: str) -> str:
    m = material(params, kind)
    if kind == "bottle" and (params.get("shape") == "ball" or "rolling" in params):
        # a ball (or a bottle / can given a rolling resistance — rolled on its side) rolls: condim 6 adds
        # torsional and rolling friction, so it slows down as a real one does (without it MuJoCo's ball rolls
        # on for ever). Its torsional friction is small (a point or line contact)
        return (f'friction="{m["friction"]:.3g} 0.0005 {float(params.get("rolling", BALL_ROLLING)):.4g}" condim="6" '
                f'solref="{m["timeconst"]:.3g} {m["damping"]:.3g}" conaffinity="3"')
    # conaffinity 3: parts touch the world (1) and the robot's links (2), which touch nothing else
    return (f'friction="{m["friction"]:.3g} 0.01 0.001" solref="{m["timeconst"]:.3g} {m["damping"]:.3g}" '
            'conaffinity="3"'
            + (' solimp="0.7 0.95 0.006"' if kind == "bag" else ""))


def color(params: dict, kind: str) -> list[float]:
    return params.get("color") or material(params, kind)["color"]


VIS = 'contype="0" conaffinity="0" mass="0" group="1"'


def geoms_xml(obj, mesh_assets: dict | None = None) -> str:
    """The geoms of one part body (origin = bottom centre of its footprint)."""
    k, p, oid = obj.kind, obj.params, obj.id
    sx, sy, sz = (float(v) for v in p["size"])
    mass = float(p.get("mass", 1.0))
    con = contact_attrs(p, k)
    rgba = _f(color(p, k))
    if k == "box":
        return (f'<geom name="{oid}/geom" type="box" size="{sx/2:.6g} {sy/2:.6g} {sz/2:.6g}" pos="0 0 {sz/2:.6g}" '
                f'mass="{mass:.6g}" rgba="{rgba}" {con}/>')
    if k == "bottle":
        r = sx / 2
        if p.get("shape") == "ball":
            # a stripe round it shows it turning as it rolls
            return (f'<geom name="{oid}/geom" type="sphere" size="{r:.6g}" pos="0 0 {r:.6g}" '
                    f'mass="{mass:.6g}" rgba="{rgba}" {con}/>'
                    f'<geom type="cylinder" size="{r*1.004:.6g} {r*0.12:.6g}" pos="0 0 {r:.6g}" euler="1.5708 0 0" '
                    f'rgba="0.95 0.95 0.95 1" {VIS}/>')
        if p.get("shape", "bottle") == "can":
            return (f'<geom name="{oid}/geom" type="cylinder" size="{r:.6g} {sz/2:.6g}" pos="0 0 {sz/2:.6g}" '
                    f'mass="{mass:.6g}" rgba="{rgba}" {con}/>'
                    f'<geom type="cylinder" size="{r*0.86:.6g} 0.001" pos="0 0 {sz + 0.0005:.6g}" '
                    f'rgba="0.62 0.64 0.67 1" {VIS}/>')
        body_h = sz * 0.68
        neck_r, cap_h = max(r * 0.32, 0.012), 0.018
        shoulder_h = sz - body_h - cap_h
        return (f'<geom name="{oid}/geom" type="cylinder" size="{r:.6g} {body_h/2:.6g}" pos="0 0 {body_h/2:.6g}" '
                f'mass="{mass:.6g}" rgba="{rgba}" {con}/>'
                f'<geom type="cylinder" size="{(r + neck_r)/2:.6g} {shoulder_h/2:.6g}" '
                f'pos="0 0 {body_h + shoulder_h/2:.6g}" rgba="{rgba}" {VIS}/>'
                f'<geom name="{oid}/cap" type="cylinder" size="{neck_r:.6g} {cap_h/2:.6g}" pos="0 0 {sz - cap_h/2:.6g}" '
                f'mass="0" rgba="0.12 0.42 0.85 1" {con}/>'
                f'<geom type="cylinder" size="{r*1.003:.6g} {body_h*0.18:.6g}" pos="0 0 {body_h*0.55:.6g}" '
                f'rgba="0.92 0.30 0.25 1" {VIS}/>')
    if k == "tray":
        return _tray_xml(obj, con, rgba)
    if k == "bag":           # a filled sack: rounded edges, a slight dome (collision stays a soft box)
        r = sz * 0.36                                  # edge roll radius
        cx, cy = sx / 2 - r, sy / 2 - r
        out = [f'<geom name="{oid}/geom" type="box" size="{sx/2:.6g} {sy/2:.6g} {sz/2:.6g}" pos="0 0 {sz/2:.6g}" '
               f'mass="{mass:.6g}" rgba="{rgba}" group="3" {con}/>',
               f'<geom type="box" size="{cx:.6g} {sy/2:.6g} {sz/2 - 0.012:.6g}" pos="0 0 {sz/2:.6g}" rgba="{rgba}" {VIS}/>',
               f'<geom type="box" size="{sx/2:.6g} {cy:.6g} {sz/2 - 0.012:.6g}" pos="0 0 {sz/2:.6g}" rgba="{rgba}" {VIS}/>',
               f'<geom type="ellipsoid" size="{cx:.6g} {cy:.6g} {sz/2:.6g}" pos="0 0 {sz/2:.6g}" rgba="{rgba}" {VIS}/>']
        for x in (-cx, cx):
            for y in (-cy, cy):
                out.append(f'<geom type="cylinder" size="{r:.6g} {sz/2 - 0.012:.6g}" pos="{x:.6g} {y:.6g} '
                           f'{sz/2:.6g}" rgba="{rgba}" {VIS}/>')
        return "".join(out)
    if k == "mesh":
        return _mesh_xml(obj, con, rgba, mesh_assets)
    raise ValueError(k)


def _tray_xml(obj, con: str, rgba: str) -> str:
    p, oid = obj.params, obj.id
    rows, cols = int(p["rows"]), int(p["cols"])
    d, h = float(p["item_diameter"]), float(p["item_height"])
    sx, sy, sz = (float(v) for v in p["size"])
    shrink = p.get("wrap", "tray") == "shrink"
    base = 0.002 if shrink else 0.004
    mass = float(p.get("mass", 1.0))
    # mass shared by volume between the items and the tray
    v_item = math.pi * (d / 2) ** 2 * h
    v_tray = sx * sy * base * 6
    m_item = mass * v_item / (rows * cols * v_item + v_tray)
    m_tray = mass - m_item * rows * cols
    pitch = d + 0.004
    out = [f'<geom name="{oid}/geom" type="box" size="{sx/2:.6g} {sy/2:.6g} {base/2:.6g}" pos="0 0 {base/2:.6g}" '
           f'mass="{m_tray:.6g}" rgba="{"0.9 0.9 0.92 0.35" if shrink else "0.22 0.25 0.3 1"}" {con}/>']
    if not shrink:
        wall_h = 0.04
        for (x, y, hx, hy) in [(0, sy / 2 - 0.003, sx / 2, 0.003), (0, -sy / 2 + 0.003, sx / 2, 0.003),
                               (sx / 2 - 0.003, 0, 0.003, sy / 2), (-sx / 2 + 0.003, 0, 0.003, sy / 2)]:
            out.append(f'<geom type="box" size="{hx:.6g} {hy:.6g} {wall_h/2:.6g}" pos="{x:.6g} {y:.6g} {wall_h/2:.6g}" '
                       f'rgba="0.22 0.25 0.3 1" {VIS}/>')
    item = rgba
    for i in range(cols):
        for j in range(rows):
            x = (i - (cols - 1) / 2) * pitch
            y = (j - (rows - 1) / 2) * pitch
            out.append(f'<geom type="cylinder" size="{d/2:.6g} {h/2:.6g}" pos="{x:.6g} {y:.6g} {base + h/2:.6g}" '
                       f'mass="{m_item:.6g}" rgba="{item}" {con}/>')
            out.append(f'<geom type="cylinder" size="{d*0.16:.6g} 0.006" pos="{x:.6g} {y:.6g} {base + h + 0.006:.6g}" '
                       f'rgba="0.12 0.42 0.85 1" {VIS}/>')
    if shrink:   # the film: a flat top the cup can hold, plus a see-through wrap
        out.append(f'<geom type="box" size="{sx/2:.6g} {sy/2:.6g} 0.001" pos="0 0 {sz - 0.001:.6g}" '
                   f'mass="0" rgba="0.9 0.92 0.95 0.35" {con}/>')
        out.append(f'<geom type="box" size="{sx/2:.6g} {sy/2:.6g} {sz/2:.6g}" pos="0 0 {sz/2:.6g}" '
                   f'rgba="0.9 0.93 0.97 0.18" {VIS}/>')
    return "".join(out)


def _mesh_xml(obj, con: str, rgba: str, mesh_assets: dict | None) -> str:
    """CAD part: explicit inertia (from the mesh, scaled to the weight), a visual
    mesh and the fitted collision shapes. Falls back to a box if the library
    entry is missing (a cell opened on another PC)."""
    from . import cad_import
    p, oid = obj.params, obj.id
    sx, sy, sz = (float(v) for v in p["size"])
    mass = float(p.get("mass", 1.0))
    entry = cad_import.load_entry(p.get("part", ""))
    if entry is None or mesh_assets is None:
        return (f'<geom name="{oid}/geom" type="box" size="{sx/2:.6g} {sy/2:.6g} {sz/2:.6g}" pos="0 0 {sz/2:.6g}" '
                f'mass="{mass:.6g}" rgba="1 0.45 0.45 1" {con}/>')
    com = p.get("com") or entry["com"]
    I = [v * mass for v in entry["inertia_per_kg"]]      # full inertia about the COM, per kg
    out = [f'<inertial pos="{_f(com)}" mass="{mass:.6g}" fullinertia="{_f(I)}"/>']
    mesh_assets.setdefault(f"{entry['key']}/visual", str(entry["dir"] / entry["visual"]))
    out.append(f'<geom type="mesh" mesh="{entry["key"]}/visual" rgba="{rgba}" {VIS}/>')
    for n, c in enumerate(entry["collision"]):
        name = f'{oid}/geom' if n == 0 else f'{oid}/col{n}'
        common = f'name="{name}" mass="0" group="3" {con}'
        if c["type"] == "box":
            out.append(f'<geom type="box" size="{_f(c["half"])}" pos="{_f(c["pos"])}" {common}/>')
        elif c["type"] == "cylinder":
            out.append(f'<geom type="cylinder" size="{c["radius"]:.6g} {c["half_height"]:.6g}" pos="{_f(c["pos"])}" '
                       f'{common}/>')
        else:
            mkey = f"{entry['key']}/{c['file']}"
            mesh_assets.setdefault(mkey, str(entry["dir"] / c["file"]))
            out.append(f'<geom type="mesh" mesh="{mkey}" {common}/>')
    return "".join(out)
