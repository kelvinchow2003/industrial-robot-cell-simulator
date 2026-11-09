"""
Render a thumbnail for every library item (assets/thumbnails/<key>.png).

Each item is built alone, rendered with MuJoCo's off-screen renderer and cut
out with the segmentation buffer, so tiles get a transparent background that
works in light and dark themes.

    python scripts/build_thumbnails.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cellsim.sim.cell import Cell  # noqa: E402
from cellsim.sim.commands import CommandStack  # noqa: E402
from cellsim.sim.library import ITEMS  # noqa: E402
from cellsim.sim.scene_builder import build_model  # noqa: E402

OUT = ROOT / "assets" / "thumbnails"
W, H = 480, 360          # render size; saved at half for crisp downscaling
SAVE = (192, 144)


def render(item) -> Image.Image:
    s = CommandStack(Cell())
    s.run("add_object", {"item": item.key})
    model, info, _ = build_model(s.cell)
    data = mujoco.MjData(model)
    for rid, joints in info.robot_joints.items():
        for name, v in zip(joints, info.robot_home[rid]):
            data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]] = v
    mujoco.mj_forward(model, data)
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    keep = [g for g in range(model.ngeom) if g != floor and model.geom_group[g] < 3]
    lo = np.min([data.geom_xpos[g] - model.geom_rbound[g] for g in keep], axis=0)
    hi = np.max([data.geom_xpos[g] + model.geom_rbound[g] for g in keep], axis=0)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (lo + hi) / 2
    cam.azimuth, cam.elevation = 135, -24
    cam.distance = 1.55 * float(np.linalg.norm(hi - lo))
    with mujoco.Renderer(model, H, W) as r:
        r.update_scene(data, cam)
        rgb = r.render().copy()
        r.enable_segmentation_rendering()
        r.update_scene(data, cam)
        seg = r.render()
    objid, objtype = seg[..., 0], seg[..., 1]
    mask = (objtype == int(mujoco.mjtObj.mjOBJ_GEOM)) & (objid != floor) & (objid >= 0)
    img = Image.fromarray(np.dstack([rgb, (mask * 255).astype(np.uint8)]), "RGBA")
    bbox = img.getchannel("A").getbbox()
    if bbox:
        img = img.crop(bbox)
    img.thumbnail((SAVE[0] - 16, SAVE[1] - 16), Image.LANCZOS)
    canvas = Image.new("RGBA", SAVE, (0, 0, 0, 0))
    canvas.paste(img, ((SAVE[0] - img.width) // 2, (SAVE[1] - img.height) // 2), img)
    return canvas


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for it in ITEMS:
        render(it).save(OUT / f"{it.key}.png")
        print("wrote", it.key)
