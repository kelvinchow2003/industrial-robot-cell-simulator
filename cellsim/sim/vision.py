"""
What a camera sees (PLAN §4.9): colour, depth and which object every pixel belongs to.

* :func:`capture` renders a cell camera off-screen (MuJoCo's own renderer, so it
  works the same headless and in the app) into a :class:`Frame`.
* :func:`marked` draws **set-of-marks** on top: a number on every visible part, a
  letter on every place it could go (pallets, tables, conveyors). A VLM then
  answers "part 3 → place B" instead of guessing coordinates — and the marks are
  checked against the simulation, so the answer is always a real object.

The pixel → object map comes from MuJoCo's segmentation pass, so marks follow
whatever is actually visible (occluded parts get no mark).
"""
from __future__ import annotations

import io
import string
from dataclasses import dataclass, field

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import cameras, parts

#: what can be a place in an instruction ("on the pallet")
PLACE_KINDS = ("pallet", "table", "conveyor", "pedestal")

_RENDERERS: dict = {}


@dataclass
class Frame:
    camera: str
    rgb: np.ndarray                       # H x W x 3 uint8
    depth: np.ndarray                     # H x W metres along the view axis
    objects: np.ndarray                   # H x W int: index into ``ids`` (-1 = nothing / not an object)
    ids: list[str]
    K: np.ndarray                         # 3x3 intrinsics
    T: np.ndarray                         # 4x4 camera frame in the world (looks along -z, +y up)

    def pixels_of(self, oid: str) -> np.ndarray:
        if oid not in self.ids:
            return np.zeros((0, 2), int)
        v, u = np.nonzero(self.objects == self.ids.index(oid))
        return np.column_stack([u, v])

    def deproject(self, u: float, v: float) -> np.ndarray:
        """World point seen at pixel (u, v)."""
        z = float(self.depth[int(round(v)), int(round(u))])
        x = (u - self.K[0, 2]) / self.K[0, 0] * z
        y = -(v - self.K[1, 2]) / self.K[1, 1] * z
        return (self.T @ np.array([x, y, -z, 1.0]))[:3]

    def png(self, rgb: np.ndarray | None = None) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(self.rgb if rgb is None else rgb).save(buf, "PNG")
        return buf.getvalue()


def _renderer(model, w: int, h: int) -> mujoco.Renderer:
    key = (id(model), w, h)
    r = _RENDERERS.get(key)
    if r is None:
        for k in [k for k in _RENDERERS if k[0] != id(model)]:     # one model at a time
            _RENDERERS.pop(k).close()
        r = _RENDERERS[key] = mujoco.Renderer(model, h, w)
    return r


def capture(engine, camera: str | None = None, width: int = 640, height: int = 480) -> Frame:
    """Render ``camera`` (an object id, robot id = its wrist camera, or model camera name)."""
    name = cameras.resolve(engine.cell, camera)
    m, d = engine.model, engine.data
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, name)
    if cid < 0:
        raise ValueError(f"Camera '{name}' isn't in the simulation yet")
    width, height = int(min(width, m.vis.global_.offwidth)), int(min(height, m.vis.global_.offheight))
    r = _renderer(m, width, height)
    mujoco.mj_forward(m, d)
    r.update_scene(d, camera=name)
    rgb = r.render().copy()
    r.enable_depth_rendering()
    r.update_scene(d, camera=name)
    depth = r.render().copy()
    r.disable_depth_rendering()
    r.enable_segmentation_rendering()
    r.update_scene(d, camera=name)
    seg = r.render().copy()
    r.disable_segmentation_rendering()
    # geom -> cell object (parts, places) -> index
    ids: list[str] = []
    lut = np.full(m.ngeom + 1, -1, int)
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        while b > 0 and m.body_parentid[b] > 0:
            b = int(m.body_parentid[b])
        oid = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        obj = engine.part_obj(oid) or engine.cell.objects.get(oid)
        if obj is None or not (parts.is_part(obj) or obj.kind in PLACE_KINDS):
            continue
        if oid not in ids:
            ids.append(oid)
        lut[g] = ids.index(oid)
    gid = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
    objects = lut[np.clip(gid, -1, m.ngeom - 1)]
    objects[gid < 0] = -1
    fovy = float(m.cam_fovy[cid])
    f = (height / 2) / np.tan(np.radians(fovy) / 2)
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = d.cam_xmat[cid].reshape(3, 3)
    T[:3, 3] = d.cam_xpos[cid]
    return Frame(name, rgb, depth, objects, ids, K, T)


@dataclass
class Marks:
    frame: Frame
    image: np.ndarray                                  # the frame with marks drawn on it
    parts: dict[str, str] = field(default_factory=dict)      # "3" -> part id
    places: dict[str, str] = field(default_factory=dict)     # "B" -> place id
    at: dict[str, tuple[int, int]] = field(default_factory=dict)  # mark -> pixel

    def mark_of(self, oid: str) -> str | None:
        return next((k for k, v in {**self.parts, **self.places}.items() if v == oid), None)

    def png(self) -> bytes:
        return self.frame.png(self.image)

    def legend(self, engine) -> list[dict]:
        out = []
        for k, oid in [*self.parts.items(), *self.places.items()]:
            o = engine.part_obj(oid) or engine.cell.objects.get(oid)
            out.append({"mark": k, "id": oid, "name": o.name if o else oid, "kind": o.kind if o else "",
                        **({"colour": colour_name(o)} if o is not None and parts.is_part(o) else {}),
                        "pixel": list(self.at[k])})
        return out


def _anchor(px: np.ndarray) -> tuple[int, int]:
    """A pixel of the object near its centroid (works for L shapes and rings too)."""
    c = px.mean(axis=0)
    i = int(np.argmin(np.sum((px - c) ** 2, axis=1)))
    return int(px[i, 0]), int(px[i, 1])


def marked(engine, camera: str | None = None, width: int = 800, height: int = 600, min_px: int = 30,
           highlight: list[str] | None = None) -> Marks:
    """The camera image with a number on every visible part and a letter on every place."""
    fr = capture(engine, camera, width, height)
    mk = Marks(fr, fr.rgb.copy())
    n_part, n_place = 0, 0
    for oid in fr.ids:
        px = fr.pixels_of(oid)
        if len(px) < min_px:
            continue
        obj = engine.part_obj(oid) or engine.cell.objects.get(oid)
        if parts.is_part(obj):
            n_part += 1
            key = str(n_part)
            mk.parts[key] = oid
        else:
            key = string.ascii_uppercase[n_place % 26]
            n_place += 1
            mk.places[key] = oid
        mk.at[key] = _anchor(px)
    img = Image.fromarray(mk.image)
    draw = ImageDraw.Draw(img)
    size = max(14, int(height / 34))
    try:
        font = ImageFont.truetype("arialbd.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    hl = set(highlight or [])
    for key, (u, v) in mk.at.items():
        oid = mk.parts.get(key) or mk.places.get(key)
        is_part = key in mk.parts
        if oid in hl:
            px = fr.pixels_of(oid)
            edge = np.zeros(fr.objects.shape, bool)
            edge[px[:, 1], px[:, 0]] = True
            ring = edge & ~(np.roll(edge, 1, 0) & np.roll(edge, -1, 0) & np.roll(edge, 1, 1) & np.roll(edge, -1, 1))
            arr = np.asarray(img).copy()
            arr[ring] = [40, 200, 90]
            img = Image.fromarray(arr)
            draw = ImageDraw.Draw(img)
        r = size * 0.75
        fill = (30, 110, 235) if is_part else (235, 150, 20)
        if oid in hl:
            fill = (30, 170, 80)
        if is_part:
            draw.ellipse([u - r, v - r, u + r, v + r], fill=fill, outline=(255, 255, 255), width=2)
        else:
            draw.rounded_rectangle([u - r, v - r, u + r, v + r], radius=4, fill=fill, outline=(255, 255, 255), width=2)
        draw.text((u, v), key, fill=(255, 255, 255), font=font, anchor="mm")
    mk.image = np.asarray(img)
    return mk


# --------------------------------------------------------------------------- colours in words
_NAMED = {"red": (0.85, 0.2, 0.2), "orange": (0.95, 0.55, 0.15), "yellow": (0.95, 0.85, 0.2),
          "green": (0.25, 0.7, 0.3), "blue": (0.2, 0.4, 0.85), "light blue": (0.6, 0.78, 0.92),
          "purple": (0.55, 0.3, 0.75), "white": (0.95, 0.95, 0.95), "black": (0.1, 0.1, 0.1),
          "grey": (0.55, 0.57, 0.6), "silver": (0.8, 0.82, 0.85), "brown": (0.72, 0.55, 0.38),
          "beige": (0.88, 0.85, 0.76)}


def colour_name(obj) -> str:
    """The plain colour word for a part ("brown" carton, "red" can…)."""
    rgb = np.array(parts.color(obj.params, obj.kind)[:3], float)
    return min(_NAMED, key=lambda k: float(np.sum((np.array(_NAMED[k]) - rgb) ** 2)))


def project(engine, camera: str, points, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Where world points land in ``camera``'s image (pixels, (N, 2)) and whether each is in view
    (in front of the camera and inside the image). Uses the live camera pose (call after mj_forward)."""
    m, d = engine.model, engine.data
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    if cid < 0:
        raise ValueError(f"Camera '{camera}' isn't in the simulation")
    R, t = d.cam_xmat[cid].reshape(3, 3), d.cam_xpos[cid]
    f = (height / 2) / np.tan(np.radians(float(m.cam_fovy[cid])) / 2)
    pc = (np.asarray(points, float).reshape(-1, 3) - t) @ R          # camera frame (looks along -z)
    z = -pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = width / 2 + f * pc[:, 0] / z
        v = height / 2 - f * pc[:, 1] / z
    px = np.column_stack([u, v])
    ok = (z > 1e-3) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return px, ok
