"""
Import a CAD part (STEP / STL / OBJ) so it behaves right in physics (PLAN §4.3).

1. **Load** — STEP is tessellated with OpenCascade (OCP); STL / OBJ via trimesh.
   Units: STEP is always mm; for meshes they're guessed from the size and can be
   overridden. "Up" can be Z (CAD default) or Y (many OBJ exports).
2. **Frame** — the part is moved so its origin is the centre of its footprint at
   the bottom (the convention every object in a cell uses).
3. **Mass** — the inertia is computed from the mesh (uniform density) and stored
   *per kilogram*, so whatever weight the user types, MuJoCo gets exactly that
   mass with a matching inertia.
4. **Collision** — MuJoCo collides with convex shapes, so the importer fits the
   cheapest one that is honest: a box or cylinder primitive if the part is one,
   else its convex hull if it is nearly convex, else CoACD's convex pieces.
5. **Grasp point** — the top of the part above its centre (a ray cast), or
   wherever the user clicks.

Imported parts live in a library folder (``%APPDATA%/CellSim/parts`` or
``$CELLSIM_PARTS``), one sub-folder per part with ``part.json``, the meshes and
a thumbnail; cells refer to them by key. Re-importing the same file with the
same settings reuses the folder.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path

import numpy as np

from .parts import DENSITY, check_material

UNITS = {"mm": 0.001, "cm": 0.01, "m": 1.0, "in": 0.0254}
MAX_VISUAL_FACES = 40000
_ENTRIES: dict[str, dict] = {}


def parts_dir() -> Path:
    base = os.environ.get("CELLSIM_PARTS")
    if base:
        return Path(base)
    return Path(os.environ.get("APPDATA") or Path.home() / ".config") / "CellSim" / "parts"


# --------------------------------------------------------------------------- loading
def _load_step(path: Path):
    import trimesh
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError(f"Couldn't read the STEP file {path.name}")
    reader.TransferRoots()
    shape = reader.OneShape()
    BRepMesh_IncrementalMesh(shape, 0.1, False, 0.3, True)     # 0.1 mm chord, 0.3 rad angle
    verts, faces = [], []
    as_face = getattr(TopoDS, "Face_s", None) or TopoDS.Face      # name differs between OCP builds
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = as_face(exp.Current())
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            base = len(verts)
            for i in range(1, tri.NbNodes() + 1):
                p = tri.Node(i).Transformed(trsf)
                verts.append((p.X(), p.Y(), p.Z()))
            flip = face.Orientation() == TopAbs_REVERSED
            for i in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(i).Get()
                faces.append((base + a - 1, base + c - 1, base + b - 1) if flip else
                             (base + a - 1, base + b - 1, base + c - 1))
        exp.Next()
    if not faces:
        raise ValueError(f"{path.name} has no surfaces to import")
    mesh = trimesh.Trimesh(np.array(verts), np.array(faces), process=True)
    mesh.merge_vertices()
    return mesh


def load_mesh(path: str | Path, units: str = "auto", up: str = "z"):
    """(mesh in metres, Z up, bottom-centre origin; units used; source extent)."""
    import trimesh
    path = Path(path)
    if not path.exists():
        raise ValueError(f"File not found: {path}")
    ext = path.suffix.lower()
    if ext in (".step", ".stp"):
        mesh, native = _load_step(path), "mm"
    elif ext in (".stl", ".obj", ".ply", ".glb", ".gltf", ".off"):
        mesh = trimesh.load(str(path), force="mesh")
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
            raise ValueError(f"{path.name} has no triangles to import")
        native = None
    else:
        raise ValueError(f"Can't import '{ext}' files — use STEP, STL or OBJ")
    extent = float(np.max(mesh.extents))
    if units == "auto":
        units = native or ("mm" if extent >= 10 else "cm" if extent > 3 else "m")
    if units not in UNITS:
        raise ValueError(f"units must be one of auto, {', '.join(UNITS)}")
    mesh.apply_scale(UNITS[units])
    if up == "y":                       # Y-up export: turn it so Y becomes Z
        mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
    elif up != "z":
        raise ValueError("up must be 'z' or 'y'")
    lo, hi = mesh.bounds
    mesh.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    if np.max(mesh.extents) > 3.0:
        raise ValueError(f"The part would be {np.max(mesh.extents):.1f} m long — check the units")
    if np.min(mesh.extents) < 0.0005:
        raise ValueError("The part is flat (thinner than 0.5 mm) — check the units or the file")
    return mesh, units, extent


# --------------------------------------------------------------------------- analysis
def mass_properties(mesh) -> dict:
    """Volume, centre of mass and inertia per kg from the solid (its hull if the
    mesh isn't closed)."""
    solid, note = mesh, ""
    if not mesh.is_watertight or mesh.volume <= 0:
        solid, note = mesh.convex_hull, "The mesh isn't closed; weight is spread like its outer hull."
    vol = float(solid.volume)
    com = [float(v) for v in solid.center_mass]
    I = np.asarray(solid.moment_inertia, float) / max(vol, 1e-12)       # density 1 -> per kg
    return {"volume": vol, "com": com, "note": note,
            "inertia_per_kg": [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]}


def _top_z_at(mesh, x: float, y: float) -> float | None:
    """Highest surface point straight above (x, y): a vertical ray cast done with
    barycentric coordinates in numpy (no ray-tracing dependency needed)."""
    tri = np.asarray(mesh.triangles)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    v0, v1 = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2]
    v2 = np.array([x, y]) - a[:, :2]
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    ok = np.abs(den) > 1e-14
    den = np.where(ok, den, 1.0)
    u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    v = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
    if not hit.any():
        return None
    z = a[:, 2] + u * (b[:, 2] - a[:, 2]) + v * (c[:, 2] - a[:, 2])
    return float(np.max(z[hit]))


def default_grasp(mesh) -> list[float]:
    """The highest point of the part straight above its footprint centre."""
    z = _top_z_at(mesh, 0.0, 0.0)
    return [0.0, 0.0, float(mesh.bounds[1][2]) if z is None else z]


def grasp_at(mesh, x: float, y: float) -> list[float] | None:
    """Top surface point above (x, y) in the part frame, or None (a hole)."""
    z = _top_z_at(mesh, x, y)
    return None if z is None else [float(x), float(y), z]


def fit_collision(mesh, mode: str = "auto") -> tuple[list[dict], list, str]:
    """(collision shape specs, convex meshes to save, plain description)."""
    lo, hi = mesh.bounds
    L, W, H = (float(v) for v in hi - lo)
    vol = float(mesh.volume) if mesh.is_watertight else float(mesh.convex_hull.volume)
    centre = [0.0, 0.0, H / 2]
    hull = mesh.convex_hull
    if mode in ("auto", "box") and (mode == "box" or vol / (L * W * H) >= 0.95):
        return [{"type": "box", "half": [L / 2, W / 2, H / 2], "pos": centre}], [], "box (the part is a block)"
    round_ = abs(L - W) / max(L, W) < 0.03 and 0.93 <= vol / (math.pi * (L / 2) ** 2 * H) <= 1.02
    if mode in ("auto", "cylinder") and (mode == "cylinder" or round_):
        return ([{"type": "cylinder", "radius": max(L, W) / 2, "half_height": H / 2, "pos": centre}], [],
                "cylinder (the part is round)")
    if mode in ("auto", "hull") and (mode == "hull" or vol / float(hull.volume) >= 0.9):
        return [{"type": "mesh", "file": "col_0.stl"}], [hull], "its convex hull (the part is nearly convex)"
    import coacd
    import trimesh
    coacd.set_log_level("error")
    src = mesh
    if len(src.faces) > 20000:
        src = src.simplify_quadric_decimation(face_count=20000)
    pieces = coacd.run_coacd(coacd.Mesh(np.asarray(src.vertices), np.asarray(src.faces)),
                             threshold=0.05, max_convex_hull=16, preprocess_resolution=40)
    meshes = [trimesh.Trimesh(v, f).convex_hull for v, f in pieces]
    meshes = [m for m in meshes if m.volume > 1e-9]
    specs = [{"type": "mesh", "file": f"col_{i}.stl"} for i in range(len(meshes))]
    return specs, meshes, f"{len(meshes)} convex pieces (CoACD — the part has hollows)"


# --------------------------------------------------------------------------- library
def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40] or "part"


def suggest_mass(volume: float, material: str) -> float:
    return round(max(0.01, volume * DENSITY.get(material, 1000)), 3)


def import_part(path: str | Path, mass: float | None = None, material: str = "steel", units: str = "auto",
                up: str = "z", name: str | None = None, grasp: list | None = None,
                collision: str = "auto", thumbnail: bytes | None = None) -> dict:
    """Import a CAD file into the part library and return its entry (see module docs)."""
    material = check_material(material)
    if collision not in ("auto", "box", "cylinder", "hull", "decompose"):
        raise ValueError("collision must be auto, box, cylinder, hull or decompose")
    path = Path(path)
    mesh, units_used, _ = load_mesh(path, units, up)
    name = (name or path.stem).strip() or "Part"
    digest = hashlib.sha1(path.read_bytes() + f"{units_used}|{up}|{collision}".encode()).hexdigest()[:8]
    key = f"{_slug(name)}_{digest}"
    folder = parts_dir() / key
    folder.mkdir(parents=True, exist_ok=True)
    props = mass_properties(mesh)
    cached = folder / "part.json"
    if cached.exists():                                   # same file + settings: reuse the shapes
        entry = json.loads(cached.read_text(encoding="utf-8"))
    else:
        specs, meshes, how = fit_collision(mesh, collision)
        visual = mesh
        if len(visual.faces) > MAX_VISUAL_FACES:
            visual = visual.simplify_quadric_decimation(face_count=MAX_VISUAL_FACES)
        visual.export(folder / "visual.stl")
        for spec, m in zip([s for s in specs if s["type"] == "mesh"], meshes):
            m.export(folder / spec["file"])
        entry = {"key": key, "name": name, "source": str(path), "units": units_used, "up": up,
                 "size": [float(v) for v in mesh.extents], "visual": "visual.stl", "collision": specs,
                 "collision_note": how, **props}
    entry["name"] = name
    entry["material"] = material
    entry["mass"] = float(mass) if mass else suggest_mass(entry["volume"], material)
    entry["grasp"] = [float(v) for v in grasp] if grasp is not None else (entry.get("grasp") or default_grasp(mesh))
    if thumbnail:
        (folder / "thumb.png").write_bytes(thumbnail)
    cached.write_text(json.dumps(entry, indent=2), encoding="utf-8")
    _ENTRIES.pop(key, None)
    entry = load_entry(key)
    from . import library
    library.register(library_item(entry))
    return entry


def load_entry(key: str) -> dict | None:
    if key in _ENTRIES:
        return _ENTRIES[key]
    f = parts_dir() / key / "part.json"
    if not f.exists():
        return None
    entry = json.loads(f.read_text(encoding="utf-8"))
    entry["dir"] = f.parent
    _ENTRIES[key] = entry
    return entry


def list_entries() -> list[dict]:
    d = parts_dir()
    if not d.exists():
        return []
    out = []
    for sub in sorted(d.iterdir()):
        e = load_entry(sub.name) if (sub / "part.json").exists() else None
        if e is not None:
            out.append(e)
    return out


def library_item(entry: dict):
    from .library import LibraryItem
    L, W, H = (round(v * 1000) for v in entry["size"])
    thumb = entry["dir"] / "thumb.png"
    return LibraryItem(f"part_{entry['key']}", entry["name"], f"{L}×{W}×{H} · {entry['mass']:g} kg", "Parts",
                       "mesh", {"part": entry["key"], "size": list(entry["size"]), "mass": entry["mass"],
                                "material": entry["material"], "grasp": list(entry["grasp"])},
                       thumb=str(thumb) if thumb.exists() else None)
