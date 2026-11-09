"""
Generate MuJoCo models (MJCF) for every supported UR arm from official data.

Kinematics come from UR's own ``Universal_Robots_ROS2_Description`` (ported in
``cellsim/core/ur_kinematics_data.py``), so MuJoCo's forward kinematics match
``cellsim.core.kinematics`` exactly (a test checks this to 0.1 mm).

Meshes are UR's visual meshes with their authentic shell colours: each link's
``.stl`` is split by the per-triangle palette in its ``.col`` sidecar into one
sub-mesh per material (light link grey, dark joint grey, black, UR blue),
welded and decimated for laptop GPUs.

Physics:
  * link masses from UR's published physical parameters (UR20/UR30 values are
    approximate where UR hasn't published them);
  * centre of mass and inertia from each link's convex hull, scaled to that mass;
  * convex-hull collision geoms (contype 2 / conaffinity 1, so a robot never
    collides with itself but does hit parts, tables and other cell objects);
  * position actuators with UR-like torque limits, gravity compensated.

    python scripts/build_ur_mjcf.py [--src <UR GUI Simulator repo>]

Writes ``assets/robots/<model>/<model>.xml`` + ``meshes/``.
"""
from __future__ import annotations

import argparse
import math
import shutil
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cellsim.core.kinematics import _origin_matrix  # noqa: E402
from cellsim.core.mesh_color import load_face_palette  # noqa: E402
from cellsim.core.ur_kinematics_data import FLANGE_RPY, TOOL0_RPY, UR_URDF  # noqa: E402

DEFAULT_SRC = Path.home() / "Desktop" / "UR GUI Sim" / "UR-GUI-Simulator" / "assets"
DST = ROOT / "assets" / "robots"

LINKS = ["base", "shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3"]
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]

#: library name -> core name, link masses (base..wrist3, kg), joint torque limits (Nm), position gain
MODELS = {
    "UR3e":  ("UR3e",  [2.0, 1.98, 3.4445, 1.437, 0.871, 0.805, 0.261], [56, 56, 28, 12, 12, 12], 1200),
    "UR5e":  ("UR5e",  [4.0, 3.761, 8.058, 2.846, 1.37, 1.3, 0.365], [150, 150, 150, 28, 28, 28], 2500),
    "UR10e": ("UR10e", [4.0, 7.369, 13.051, 3.989, 2.1, 1.98, 0.615], [330, 330, 150, 56, 56, 56], 5000),
    "UR16e": ("UR16e", [4.0, 7.369, 10.45, 4.321, 2.18, 2.033, 0.907], [330, 330, 150, 56, 56, 56], 5000),
    "UR20":  ("UR20e", [7.0, 16.343, 29.632, 7.879, 3.054, 3.126, 0.846], [738, 738, 433, 150, 150, 150], 12000),
    "UR30":  ("UR30e", [7.0, 16.343, 26.0, 7.2, 3.054, 3.126, 0.846], [738, 738, 433, 150, 150, 150], 12000),
}

TARGET_FACES_PER_LINK = 6000   # whole link; split proportionally across its materials
MIN_FACES = 150


def _quat(T: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(T[:3, :3]).ravel())
    return q


def _f(v, digits=7) -> str:
    return " ".join(f"{float(x):.{digits}g}" for x in v)


def _load_link(src: Path, rel: str, offset: np.ndarray):
    """Mesh in the link frame, plus per-face palette (or None)."""
    stl = src / rel.replace(".dae", ".stl")
    mesh = trimesh.load(stl, force="mesh", process=False)   # keep face order for .col
    pal = load_face_palette(str(stl))
    mesh.apply_transform(offset)
    if pal is not None and len(pal[1]) != len(mesh.faces):
        pal = None
    return mesh, pal


def _simplify(mesh: trimesh.Trimesh, target: int) -> trimesh.Trimesh:
    mesh = mesh.copy()
    mesh.merge_vertices(digits_vertex=6)       # UR STLs are triangle soup: weld first
    if len(mesh.faces) > 1.5 * max(target, MIN_FACES):
        mesh = mesh.simplify_quadric_decimation(face_count=max(target, MIN_FACES))
    return mesh


def build(name: str, src: Path) -> dict:
    core, masses, torques, kp = MODELS[name]
    spec = UR_URDF[core]
    out = DST / name.lower()
    if out.exists():
        shutil.rmtree(out)
    (out / "meshes").mkdir(parents=True)

    materials: dict[tuple, str] = {}
    mesh_assets: list[str] = []
    link_geoms: dict[str, list[str]] = {}
    inertials: dict[str, str] = {}
    tri0 = tri1 = 0

    for li, link in enumerate(LINKS):
        mesh, pal = _load_link(src, spec["paths"][link], _origin_matrix(*spec["offsets"][link]))
        tri0 += len(mesh.faces)
        geoms = []
        groups = ([(tuple(int(c) for c in (209, 209, 209)), np.arange(len(mesh.faces)))] if pal is None else
                  [(tuple(int(c) for c in pal[0][k]), np.nonzero(pal[1] == k)[0])
                   for k in range(len(pal[0]))])
        for gi, (rgb, faces) in enumerate(groups):
            if len(faces) == 0:
                continue
            sub = mesh.submesh([faces], append=True)
            target = int(TARGET_FACES_PER_LINK * len(faces) / len(mesh.faces))
            sub = _simplify(sub, target)
            tri1 += len(sub.faces)
            mname = f"{link}_{gi}"
            sub.export(out / "meshes" / f"{mname}.stl")
            mesh_assets.append(f'    <mesh name="{mname}" file="{mname}.stl"/>')
            mat = materials.setdefault(rgb, f"mat{len(materials)}")
            geoms.append(f'<geom class="visual" mesh="{mname}" material="{mat}"/>')
        # collision + inertia from the convex hull of the whole link
        hull = mesh.convex_hull
        hname = f"{link}_hull"
        hull.export(out / "meshes" / f"{hname}.stl")
        mesh_assets.append(f'    <mesh name="{hname}" file="{hname}.stl"/>')
        geoms.append(f'<geom class="collision" mesh="{hname}"/>')
        link_geoms[link] = geoms
        m = masses[li]
        props = hull.mass_properties               # density 1
        I = np.asarray(props.inertia) * (m / props.volume)
        com = props.center_mass
        inertials[link] = (f'<inertial pos="{_f(com)}" mass="{m:g}" '
                           f'fullinertia="{_f([I[0,0], I[1,1], I[2,2], I[0,1], I[0,2], I[1,2]])}"/>')

    mats = "\n".join(f'    <material name="{n}" rgba="{r/255:.3f} {g/255:.3f} {b/255:.3f} 1" '
                     f'specular="0.35" shininess="0.3"/>' for (r, g, b), n in materials.items())

    # body tree: each joint origin (fixed) then a hinge about local +Z — UR's URDF exactly
    ind = "    "
    lines = [f'{ind}<body name="base" childclass="ur">', f"{ind}  {inertials['base']}"]
    lines += [f"{ind}  {g}" for g in link_geoms["base"]]
    depth = 1
    for i, (jname, link) in enumerate(zip(JOINTS, LINKS[1:])):
        T = _origin_matrix(*spec["joints"][i])
        pad = ind + "  " * depth
        lines.append(f'{pad}<body name="{link}_link" pos="{_f(T[:3, 3])}" quat="{_f(_quat(T))}">')
        lines.append(f"{pad}  {inertials[link]}")
        rng = "-3.14159 3.14159" if jname == "elbow" else "-6.28319 6.28319"
        size = "big" if i < 2 else ("mid" if i == 2 else "small")
        lines.append(f'{pad}  <joint name="{jname}_joint" class="{size}" range="{rng}"/>')
        lines += [f"{pad}  {g}" for g in link_geoms[link]]
        depth += 1
    pad = ind + "  " * depth
    flange = _origin_matrix(0, 0, 0, *FLANGE_RPY)
    tool0 = flange @ _origin_matrix(0, 0, 0, *TOOL0_RPY)
    lines.append(f'{pad}<site name="flange" quat="{_f(_quat(flange))}"/>')
    lines.append(f'{pad}<site name="tool0" quat="{_f(_quat(tool0))}"/>')
    for d in range(depth - 1, -1, -1):
        lines.append(ind + "  " * d + "</body>")

    big, mid, small = torques[0], torques[2], torques[3]
    acts = []
    for i, jname in enumerate(JOINTS):
        tq = torques[i]
        cr = "-3.14159 3.14159" if jname == "elbow" else "-6.28319 6.28319"
        k = kp * tq / torques[0]
        k = max(k, kp * 0.15)
        acts.append(f'    <general name="{jname}" joint="{jname}_joint" class="ur" ctrlrange="{cr}" '
                    f'forcerange="{-tq} {tq}" gainprm="{k:.6g}" biasprm="0 {-k:.6g} {-k/10:.6g}"/>')

    s = kp / 5000.0
    xml = f"""<mujoco model="{name}">
  <!-- Generated by scripts/build_ur_mjcf.py from UR's official description data. Do not edit. -->
  <compiler angle="radian" meshdir="meshes" autolimits="true"/>
  <default>
    <default class="ur">
      <joint axis="0 0 1" armature="{0.1 * s:.4g}"/>
      <general biastype="affine"/>
      <default class="big"><joint damping="{10 * s:.4g}"/></default>
      <default class="mid"><joint damping="{5 * s:.4g}"/></default>
      <default class="small"><joint damping="{2 * s:.4g}"/></default>
      <default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="2" mass="0"/></default>
      <default class="collision"><geom type="mesh" contype="2" conaffinity="1" group="3" mass="0"
        rgba="0.9 0.4 0.3 0.4"/></default>
      <site size="0.004" rgba="0.2 0.5 0.9 0.5" group="4"/>
    </default>
  </default>
  <asset>
{mats}
{chr(10).join(mesh_assets)}
  </asset>
  <worldbody>
{chr(10).join(lines)}
  </worldbody>
  <actuator>
{chr(10).join(acts)}
  </actuator>
</mujoco>
"""
    (out / f"{name.lower()}.xml").write_text(xml, encoding="utf-8")
    mujoco.MjModel.from_xml_path(str(out / f"{name.lower()}.xml"))   # must compile
    mb = sum(p.stat().st_size for p in (out / "meshes").iterdir()) / 1e6
    return {"model": name, "tris_in": tri0, "tris_out": tri1, "mb": round(mb, 2), "materials": len(materials)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC,
                    help="folder containing meshes/<model>/visual/*.stl + .col")
    ap.add_argument("models", nargs="*", default=list(MODELS))
    a = ap.parse_args()
    for n in a.models:
        t0 = time.perf_counter()
        print(build(n, a.src), f"{time.perf_counter() - t0:.1f}s")
