"""
Generate the Franka Research 3 MuJoCo model (MJCF) in CellSim's robot conventions.

Source: MuJoCo Menagerie's ``franka_fr3`` (Apache-2.0), itself derived from Franka's
``franka_description`` URDF. This script reshapes it the way ``build_ur_mjcf.py`` shapes
the UR arms, so the cell builder, the gripper mount and the engine treat it the same:

  * a fixed ``base`` body (link 0), then ``fr3_link1`` … ``fr3_link7`` with hinge joints
    ``fr3_joint1`` … ``fr3_joint7`` about local +Z — Franka's URDF chain exactly, so MuJoCo
    FK == ``cellsim.core`` FK (``tests/test_robots.py`` checks it to 0.1 mm);
  * the joint limits from Franka's FR3 datasheet (slightly tighter than Menagerie's);
  * visual meshes decimated for laptop GPUs; one convex hull per link for collision
    (contype 2 / conaffinity 1: the arm never collides with itself, but does hit parts);
  * ``flange`` and ``tool0`` sites on link 7 (107 mm out); tool0 is turned -45° about the
    flange axis like the Franka Hand mount, so a jaw gripper sits as it does on the real arm;
  * position actuators with FR3 torque limits (87 Nm joints 1–4, 12 Nm joints 5–7).

    python scripts/build_fr3_mjcf.py --src <mujoco_menagerie>/franka_fr3

Writes ``assets/robots/fr3/fr3.xml`` + ``meshes/``.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cellsim.core.franka_models import FR3_CHAIN, FR3_LIMITS, FR3_TORQUE  # noqa: E402

DST = ROOT / "assets" / "robots" / "fr3"
TARGET_FACES = 5000           # per visual sub-mesh at most
MIN_FACES = 120


def _f(v, digits=7) -> str:
    return " ".join(f"{float(x):.{digits}g}" for x in v)


def _simplify(mesh: trimesh.Trimesh, target: int) -> trimesh.Trimesh:
    mesh = mesh.copy()
    mesh.merge_vertices(digits_vertex=6)
    if len(mesh.faces) > 1.5 * max(target, MIN_FACES):
        mesh = mesh.simplify_quadric_decimation(face_count=max(target, MIN_FACES))
    return mesh


def build(src: Path) -> None:
    tree = ET.parse(src / "fr3.xml")
    root = tree.getroot()
    mats = {m.get("name"): m.get("rgba") for m in root.iter("material")}
    files = {(m.get("name") or Path(m.get("file")).stem): m.get("file") for m in root.iter("mesh")}

    if DST.exists():
        shutil.rmtree(DST)
    (DST / "meshes").mkdir(parents=True)

    # per link: visual (mesh, material) list, collision mesh, inertial element
    links: dict[str, dict] = {}
    for body in root.iter("body"):
        name = body.get("name")
        if not name.startswith("fr3_link"):
            continue
        vis, coll = [], None
        for g in body.findall("geom"):
            if g.get("class") == "visual":
                vis.append((g.get("mesh"), g.get("material")))
            elif g.get("class") == "collision":
                coll = g.get("mesh")
        links[name] = {"vis": vis, "coll": coll, "inertial": body.find("inertial")}

    assets: list[str] = []
    geoms: dict[str, list[str]] = {}
    total0 = total1 = 0
    for name, L in links.items():
        out = []
        for mesh_name, mat in L["vis"]:
            m = trimesh.load(src / "assets" / files[mesh_name], force="mesh", process=False)
            total0 += len(m.faces)
            m = _simplify(m, TARGET_FACES)
            total1 += len(m.faces)
            m.export(DST / "meshes" / f"{mesh_name}.stl")
            assets.append(f'    <mesh name="{mesh_name}" file="{mesh_name}.stl"/>')
            out.append(f'<geom class="visual" mesh="{mesh_name}" material="{mat}"/>')
        hull = trimesh.load(src / "assets" / files[L["coll"]], force="mesh").convex_hull
        hname = f"{name}_hull"
        hull.export(DST / "meshes" / f"{hname}.stl")
        assets.append(f'    <mesh name="{hname}" file="{hname}.stl"/>')
        out.append(f'<geom class="collision" mesh="{hname}"/>')
        geoms[name] = out

    def inertial(name: str) -> str:
        e = links[name]["inertial"]
        if e is None:
            return ""
        return (f'<inertial pos="{e.get("pos")}" quat="{e.get("quat")}" mass="{e.get("mass")}" '
                f'diaginertia="{e.get("diaginertia")}"/>')

    from cellsim.core.kinematics import _origin_matrix
    import mujoco

    def quat(T):
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.ascontiguousarray(T[:3, :3]).ravel())
        return q

    ind = "    "
    lines = [f'{ind}<body name="base" childclass="fr3">']
    lines += [f"{ind}  {g}" for g in geoms["fr3_link0"]]
    depth = 1
    lo, hi = FR3_LIMITS
    for i, origin in enumerate(FR3_CHAIN["joints"]):
        T = _origin_matrix(*origin)
        pad = ind + "  " * depth
        link = f"fr3_link{i + 1}"
        cls = "big" if i < 4 else "small"
        lines.append(f'{pad}<body name="{link}" pos="{_f(T[:3, 3])}" quat="{_f(quat(T))}">')
        lines.append(f"{pad}  {inertial(link)}")
        lines.append(f'{pad}  <joint name="fr3_joint{i + 1}" class="{cls}" range="{lo[i]:.4f} {hi[i]:.4f}"/>')
        lines += [f"{pad}  {g}" for g in geoms[link]]
        depth += 1
    pad = ind + "  " * depth
    F = _origin_matrix(*FR3_CHAIN["flange"])
    T0 = F @ _origin_matrix(*FR3_CHAIN["tool0"])
    lines.append(f'{pad}<site name="flange" pos="{_f(F[:3, 3])}" quat="{_f(quat(F))}"/>')
    lines.append(f'{pad}<site name="tool0" pos="{_f(T0[:3, 3])}" quat="{_f(quat(T0))}"/>')
    for d in range(depth - 1, -1, -1):
        lines.append(f"{ind}{'  ' * d}</body>")

    acts = []
    for i in range(7):
        kp = 4500 if i < 2 else 3500 if i < 4 else 2000
        acts.append(f'    <general name="fr3_joint{i + 1}" joint="fr3_joint{i + 1}" class="fr3" '
                    f'ctrlrange="{lo[i]:.4f} {hi[i]:.4f}" forcerange="-{FR3_TORQUE[i]:g} {FR3_TORQUE[i]:g}" '
                    f'gainprm="{kp}" biasprm="0 -{kp} -{kp // 10}"/>')

    mat_xml = "\n".join(f'    <material name="{n}" rgba="{c}" specular="0.35" shininess="0.3"/>'
                        for n, c in mats.items())
    xml = f"""<mujoco model="FR3">
  <!-- Generated by scripts/build_fr3_mjcf.py from MuJoCo Menagerie's franka_fr3 (Apache-2.0). Do not edit. -->
  <compiler angle="radian" meshdir="meshes" autolimits="true"/>
  <default>
    <default class="fr3">
      <joint axis="0 0 1" armature="0.1"/>
      <general biastype="affine"/>
      <default class="big"><joint damping="5"/></default>
      <default class="small"><joint damping="2"/></default>
      <default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="2" mass="0"/></default>
      <default class="collision"><geom type="mesh" contype="2" conaffinity="1" group="3" mass="0"
        rgba="0.9 0.4 0.3 0.4"/></default>
      <site size="0.004" rgba="0.2 0.5 0.9 0.5" group="4"/>
    </default>
  </default>
  <asset>
{mat_xml}
{chr(10).join(assets)}
  </asset>
  <worldbody>
{chr(10).join(lines)}
  </worldbody>
  <actuator>
{chr(10).join(acts)}
  </actuator>
</mujoco>
"""
    (DST / "fr3.xml").write_text(xml, encoding="utf-8")
    shutil.copy(src / "LICENSE", DST / "LICENSE")
    print(f"FR3: {total0} -> {total1} visual triangles; wrote {DST / 'fr3.xml'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="mujoco_menagerie/franka_fr3")
    build(ap.parse_args().src)
