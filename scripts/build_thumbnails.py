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


def _subtree(model, root: int) -> set[int]:
    out = {root}
    for b in range(model.nbody):
        p = b
        while p > 0:
            if p == root:
                out.add(b)
                break
            p = model.body_parentid[p]
    return out


def render(item) -> Image.Image:
    s = CommandStack(Cell())
    gripper = item.kind == "gripper"
    if gripper:      # mounted on a robot so the real geometry is used; only the gripper is kept
        s.run("add_object", {"item": "ur10e"})
        s.run("mount_gripper", {"gripper": item.params["gripper"]})
    else:
        s.run("add_object", {"item": item.key})
    model, info, _ = build_model(s.cell)
    data = mujoco.MjData(model)
    for rid, joints in info.robot_joints.items():
        for name, v in zip(joints, info.robot_home[rid]):
            data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]] = v
    for gb in info.robot_gripper.values():          # fingers open, as in the app
        for j in gb.finger_joints:
            data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]] = gb.spec.stroke / 2
    hidden = set()
    for cid, pool in info.feeds.items():            # a conveyor: two of its parts queued at the end stop
        from cellsim.sim import conveyor
        conv = s.cell.get(cid)
        T = conveyor.pick_world(conv)
        along = conveyor.dims_on_belt(conveyor.feed(conv))[0]
        for k, part in enumerate(pool):
            b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, part.id)
            if k < 2:
                adr = model.jnt_qposadr[model.body_jntadr[b]]
                data.qpos[adr:adr + 3] = T[:3, 3] - T[:3, 0] * k * (along + conveyor.ACCUM)
                q = np.zeros(4)
                mujoco.mju_mat2Quat(q, T[:3, :3].flatten())
                data.qpos[adr + 3:adr + 7] = q
            else:
                hidden.add(b)
    mujoco.mj_forward(model, data)
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    keep = [g for g in range(model.ngeom) if g != floor and model.geom_group[g] < 3
            and model.geom_bodyid[g] not in hidden]
    if gripper:
        rid = next(iter(info.robot_tool))
        tool = _subtree(model, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, info.robot_tool[rid]))
        keep = [g for g in keep if model.geom_bodyid[g] in tool]
    lo = np.min([data.geom_xpos[g] - model.geom_rbound[g] for g in keep], axis=0)
    hi = np.max([data.geom_xpos[g] + model.geom_rbound[g] for g in keep], axis=0)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (lo + hi) / 2
    cam.azimuth, cam.elevation = 135, (-12 if gripper else -24)
    cam.distance = (1.9 if gripper else 1.55) * float(np.linalg.norm(hi - lo))
    with mujoco.Renderer(model, H, W) as r:
        r.update_scene(data, cam)
        rgb = r.render().copy()
        r.enable_segmentation_rendering()
        r.update_scene(data, cam)
        seg = r.render()
    objid, objtype = seg[..., 0], seg[..., 1]
    mask = (objtype == int(mujoco.mjtObj.mjOBJ_GEOM)) & (objid != floor) & (objid >= 0)
    if gripper or hidden:
        mask &= np.isin(objid, keep)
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
    only = sys.argv[1:]          # e.g. "gripper" -> just the gripper tiles
    for it in ITEMS:
        if only and it.kind not in only and it.key not in only:
            continue
        if it.thumb:                 # imported parts / grippers keep their own thumbnail
            continue
        render(it).save(OUT / f"{it.key}.png")
        print("wrote", it.key)
