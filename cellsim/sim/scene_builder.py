"""
Compile a :class:`Cell` into a MuJoCo model.

The world (floor, lights, sky) and simple objects are written as MJCF; robots
are loaded from their own MJCF and *attached* with a per-instance prefix
(``robot1/…``) so any number of robots can share one model.

Convention: an object's pose is the **centre of its footprint** (bottom face),
so dropping something "on the floor" is just z = 0, and stacking is z = height.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from xml.sax.saxutils import quoteattr

import math

import mujoco
import numpy as np

from . import cameras, conveyor, parts
from .cell import Cell, CellObject
from .gripper_mjcf import GripperBuild, add_gripper
from .library import ROBOTS
from .mathutil import rpy_to_quat

TIMESTEP = 0.002
RAIL_WIDTH = 0.03                # a table's optional rail (m)
#: the rail is steel: a ball bounces off it (its contact wins over the part's, priority 2). Direct solref
#: (stiffness 1/s², damping 1/s) — light damping, so a rubber ball comes back with e ≈ 0.6 of its speed
RAIL_SOLREF = (20000.0, 45.0)
RAIL_FRICTION = 0.3
#: robot arm joint armature (kg·m²): see build_spec
ARM_ARMATURE = 1.0e4

WORLD_TEMPLATE = """
<mujoco model={name}>
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{timestep}" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual>
    <global offwidth="2560" offheight="1600" azimuth="135" elevation="-22"/>
    <quality shadowsize="4096" offsamples="4"/>
    <headlight ambient="0.30 0.30 0.32" diffuse="0.28 0.28 0.28" specular="0.05 0.05 0.05"/>
    <rgba haze="0.90 0.92 0.94 1"/>
    <map znear="0.01" zfar="60" shadowclip="4"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.96 0.97 0.98" rgb2="0.80 0.83 0.87" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.86 0.87 0.89" rgb2="0.83 0.84 0.87"
             mark="edge" markrgb="0.66 0.69 0.73" width="400" height="400"/>
    <material name="floor" texture="grid" texrepeat="2 2" texuniform="true" reflectance="0"/>
{assets}
  </asset>
  <worldbody>
    <light name="key" pos="3 -3 6" dir="-0.45 0.45 -1" directional="true" castshadow="true"
           diffuse="0.45 0.45 0.45" specular="0.1 0.1 0.1"/>
    <light name="fill" pos="-3 3 4" dir="0.5 -0.5 -1" directional="true" castshadow="false" diffuse="0.18 0.18 0.2"/>
    <geom name="floor" type="plane" size="15 15 1" material="floor" friction="0.9 0.01 0.001"/>
{objects}
  </worldbody>
</mujoco>
"""


def _f(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def _pose_attrs(obj: CellObject) -> str:
    return f'pos="{_f(obj.pose.pos)}" quat="{_f(rpy_to_quat(obj.pose.rpy))}"'


def _rgba(obj: CellObject) -> str:
    return _f(obj.params.get("color", [0.7, 0.7, 0.7, 1.0]))


def _part_xml(obj: CellObject, mesh_assets: dict) -> str:
    """Any part (carton, bottle, tray, sack, CAD part): see ``parts.geoms_xml``."""
    joint = f'<freejoint name="{obj.id}/free"/>' if obj.params.get("dynamic", True) else ""
    body = f'    <body name="{obj.id}" {_pose_attrs(obj)}>{joint}{parts.geoms_xml(obj, mesh_assets)}</body>'
    return body


def _table_xml(obj: CellObject) -> str:
    sx, sy, h = (float(v) for v in obj.params["size"])
    top = 0.04
    leg = 0.05
    # optional: the top tilted about the table's long (x) axis by "tilt" degrees — a table that isn't level
    # (positive lowers the -y side) — and a "rail" {"height", "side": ±1} along a long edge, on the top
    tilt = math.radians(float(obj.params.get("tilt", 0.0) or 0.0))
    rail = obj.params.get("rail") or None
    inner = [f'<geom name="{obj.id}/top" type="box" size="{sx/2:.6g} {sy/2:.6g} {top/2:.6g}" '
             f'pos="0 0 {-top/2:.6g}" rgba="{_rgba(obj)}"/>']
    if rail:
        rh, rw = float(rail.get("height", 0.06)), RAIL_WIDTH
        ry = float(rail.get("side", -1)) * (sy / 2 - rw / 2)
        inner.append(f'<geom name="{obj.id}/rail" type="box" size="{sx/2:.6g} {rw/2:.6g} {rh/2:.6g}" '
                     f'pos="0 {ry:.6g} {rh/2:.6g}" rgba="0.55 0.57 0.6 1" priority="2" condim="3" '
                     f'friction="{RAIL_FRICTION:g} 0.005 0.0001" solref="-{RAIL_SOLREF[0]:g} -{RAIL_SOLREF[1]:g}"/>')
    parts = [f'<body name="{obj.id}/surface" pos="0 0 {h:.6g}" euler="{tilt:.6g} 0 0">{"".join(inner)}</body>']
    lx, ly = sx / 2 - leg, sy / 2 - leg
    for i, (x, y) in enumerate([(lx, ly), (-lx, ly), (lx, -ly), (-lx, -ly)]):
        parts.append(f'<geom name="{obj.id}/leg{i}" type="box" size="{leg/2:.6g} {leg/2:.6g} {(h-top)/2:.6g}" '
                     f'pos="{x:.6g} {y:.6g} {(h-top)/2:.6g}" rgba="0.3 0.32 0.35 1"/>')
    return f'    <body name="{obj.id}" {_pose_attrs(obj)}>{"".join(parts)}</body>'


def _pedestal_xml(obj: CellObject) -> str:
    sx, sy, h = (float(v) for v in obj.params["size"])
    return (f'    <body name="{obj.id}" {_pose_attrs(obj)}>'
            f'<geom name="{obj.id}/geom" type="box" size="{sx/2:.6g} {sy/2:.6g} {h/2:.6g}" '
            f'pos="0 0 {h/2:.6g}" rgba="{_rgba(obj)}"/>'
            f'<geom name="{obj.id}/plate" type="box" size="{sx/2+0.02:.6g} {sy/2+0.02:.6g} 0.008" '
            f'pos="0 0 0.008" rgba="0.18 0.19 0.21 1"/></body>')


def _pallet_xml(obj: CellObject) -> str:
    """Wooden pallet: deck boards + blocks + bottom boards (visual), one solid
    deck slab for contact so cartons stack on a flat surface."""
    sx, sy, h = (float(v) for v in obj.params["size"])
    deck, bottom = 0.15 * h, 0.15 * h
    block_h = h - deck - bottom
    wood, dark = _rgba(obj), "0.55 0.42 0.28 1"
    vis = 'contype="0" conaffinity="0" group="1"'
    parts = [f'<geom name="{obj.id}/deck" type="box" size="{sx/2:.6g} {sy/2:.6g} {deck/2:.6g}" '
             f'pos="0 0 {h - deck/2:.6g}" rgba="{wood}" group="3"/>']
    n = 7
    bw = sy / (2 * n - 1) * 1.6
    for i in range(n):
        y = -sy / 2 + bw / 2 + i * (sy - bw) / (n - 1)
        parts.append(f'<geom type="box" size="{sx/2:.6g} {bw/2:.6g} {deck/2:.6g}" pos="0 {y:.6g} {h - deck/2:.6g}" '
                     f'rgba="{wood}" {vis}/>')
    bx = 0.145 / 2
    for x in (-sx / 2 + bx, 0.0, sx / 2 - bx):
        for y in (-sy / 2 + bx, 0.0, sy / 2 - bx):
            parts.append(f'<geom type="box" size="{bx:.6g} {bx:.6g} {block_h/2:.6g}" '
                         f'pos="{x:.6g} {y:.6g} {bottom + block_h/2:.6g}" rgba="{dark}"/>')
        parts.append(f'<geom type="box" size="{bx:.6g} {sy/2:.6g} {bottom/2:.6g}" pos="{x:.6g} 0 {bottom/2:.6g}" '
                     f'rgba="{wood}"/>')
    return f'    <body name="{obj.id}" {_pose_attrs(obj)}>{"".join(parts)}</body>'


def _conveyor_xml(obj: CellObject) -> str:
    """Belt conveyor, flow along local +x: a rubber belt on a frame with legs, side guides
    and an end stop (all solid), rollers and a photo-eye (looks only)."""
    L, W, H = (float(v) for v in obj.params["size"])
    t, frame = conveyor.BELT_T, _rgba(obj)
    vis = 'contype="0" conaffinity="0" group="1"'
    g = [f'<geom name="{obj.id}/belt" type="box" size="{L/2:.6g} {W/2:.6g} {t/2:.6g}" pos="0 0 {H - t/2:.6g}" '
         f'rgba="0.12 0.13 0.14 1" friction="0.005 0.005 0.0001" priority="1"/>']
    # ^ the belt moves with what is on it, so it doesn't brake parts: the engine drives
    #   them (friction-limited) instead — see Engine._feeds_tick
    for s in (-1, 1):
        y = s * (W / 2 + 0.03)
        g.append(f'<geom type="box" size="{L/2:.6g} 0.03 0.05" pos="0 {y:.6g} {H - 0.04:.6g}" rgba="{frame}" {vis}/>')
        g.append(f'<geom name="{obj.id}/guide{(s + 1) // 2}" type="box" size="{L/2:.6g} 0.006 {conveyor.GUIDE_H/2:.6g}" '
                 f'pos="0 {s * (W / 2 + 0.006):.6g} {H + conveyor.GUIDE_H/2:.6g}" rgba="0.78 0.80 0.83 1"/>')
        nlegs = 2 + int(L > 2.5)
        for i in range(nlegs):
            x = -L / 2 + 0.12 + i * (L - 0.24) / (nlegs - 1)
            g.append(f'<geom type="box" size="0.025 0.025 {(H - 0.09)/2:.6g}" pos="{x:.6g} {s * (W/2 + 0.03):.6g} '
                     f'{(H - 0.09)/2:.6g}" rgba="0.30 0.32 0.35 1" {vis}/>')
    for x in (-L / 2, L / 2):
        g.append(f'<geom type="cylinder" size="{t/2 + 0.012:.6g} {W/2:.6g}" pos="{x:.6g} 0 {H - t/2:.6g}" '
                 f'quat="0.7071068 0.7071068 0 0" rgba="0.62 0.64 0.67 1" {vis}/>')
    g.append(f'<geom type="box" size="0.02 {W/2 + 0.03:.6g} 0.02" pos="0 0 0.25" rgba="0.30 0.32 0.35 1" {vis}/>')
    if not obj.params.get("free"):                       # a free-running belt has no end stop / photo-eye
        g.append(f'<geom name="{obj.id}/stop" type="box" size="{conveyor.STOP/2:.6g} {W/2:.6g} {conveyor.STOP_H/2:.6g}" '
                 f'pos="{L/2 - conveyor.STOP/2:.6g} 0 {H + conveyor.STOP_H/2:.6g}" rgba="0.98 0.75 0.15 1"/>')
        xe = L / 2 - conveyor.STOP - 0.05                    # photo-eye just before the stop
        for s in (-1, 1):
            g.append(f'<geom type="box" size="0.012 0.012 0.03" pos="{xe:.6g} {s * (W/2 + 0.04):.6g} {H + 0.04:.6g}" '
                     f'rgba="0.15 0.16 0.18 1" {vis}/>')
        g.append(f'<geom type="cylinder" size="0.0025 {W/2 + 0.03:.6g}" pos="{xe:.6g} 0 {H + 0.04:.6g}" '
                 f'quat="0.7071068 0.7071068 0 0" rgba="0.95 0.2 0.2 0.55" {vis}/>')
    # direction chevrons on the frame side so you can see which way it runs
    for x in (-L / 4, L / 4):
        for s in (-1, 1):
            g.append(f'<geom type="box" size="0.035 0.002 0.012" pos="{x:.6g} {s * (W/2 + 0.061):.6g} {H - 0.04:.6g}" '
                     f'euler="0 0.6 0" rgba="0.98 0.75 0.15 1" {vis}/>')
            g.append(f'<geom type="box" size="0.035 0.002 0.012" pos="{x:.6g} {s * (W/2 + 0.061):.6g} {H - 0.06:.6g}" '
                     f'euler="0 -0.6 0" rgba="0.98 0.75 0.15 1" {vis}/>')
    return f'    <body name="{obj.id}" {_pose_attrs(obj)}>{"".join(g)}</body>'


def _camera_xml(cell: Cell, obj: CellObject) -> str:
    """A small camera: housing behind the lens, the lens looking along the body's -z (looks only)."""
    R = cameras.rotation(cell, obj)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    vis = 'contype="0" conaffinity="0" group="1"'
    fov = float(obj.params.get("fov", cameras.DEFAULT_FOV))
    return (f'    <body name="{obj.id}" pos="{_f(obj.pose.pos)}" quat="{_f(q)}">'
            f'<camera name="{obj.id}/cam" fovy="{fov:.4g}"/>'
            f'<geom type="box" size="0.045 0.035 0.03" pos="0 0 0.045" rgba="{_rgba(obj)}" {vis}/>'
            f'<geom type="cylinder" size="0.022 0.012" pos="0 0 0.006" rgba="0.05 0.05 0.06 1" {vis}/>'
            f'<geom type="cylinder" size="0.016 0.002" pos="0 0 -0.006" rgba="0.25 0.45 0.85 0.9" {vis}/>'
            f'</body>')


SIMPLE_BUILDERS = {"table": _table_xml, "pedestal": _pedestal_xml, "pallet": _pallet_xml,
                   "conveyor": _conveyor_xml}


@lru_cache(maxsize=8)
def _robot_spec_cached(model: str) -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(ROBOTS[model].mjcf))


@dataclass
class BuildInfo:
    """What the engine needs to know about a compiled cell."""
    #: object id -> root body name in the compiled model
    body_of: dict[str, str] = field(default_factory=dict)
    #: robot id -> (joint names, actuator names, home qpos)
    robot_joints: dict[str, list[str]] = field(default_factory=dict)
    robot_actuators: dict[str, list[str]] = field(default_factory=dict)
    robot_home: dict[str, tuple[float, ...]] = field(default_factory=dict)
    #: robot id -> base body's pose relative to the robot's object frame
    robot_base_local: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    #: robot id -> tool body / TCP site names
    robot_tool: dict[str, str] = field(default_factory=dict)
    robot_tcp: dict[str, str] = field(default_factory=dict)
    #: robot id -> its gripper (actuator / body names already prefixed)
    robot_gripper: dict[str, GripperBuild] = field(default_factory=dict)
    #: (robot id, part id) -> weld equality name (inactive until the tool grips that part)
    welds: dict[tuple[str, str], str] = field(default_factory=dict)
    #: conveyor id -> the parts its feed brings (pre-built, parked until they are fed)
    feeds: dict[str, list] = field(default_factory=dict)


def build_spec(cell: Cell) -> tuple[mujoco.MjSpec, BuildInfo]:
    info = BuildInfo()
    xml_objects = []
    mesh_assets: dict[str, str] = {}          # mesh name -> file (imported CAD parts)
    for obj in cell.objects.values():
        if obj.kind in SIMPLE_BUILDERS:
            xml_objects.append(SIMPLE_BUILDERS[obj.kind](obj))
            info.body_of[obj.id] = obj.id
        elif parts.is_part(obj):
            xml_objects.append(_part_xml(obj, mesh_assets))
            info.body_of[obj.id] = obj.id
        if cameras.is_camera(obj):
            xml_objects.append(_camera_xml(cell, obj))
            info.body_of[obj.id] = obj.id
        if conveyor.is_conveyor(obj) and conveyor.feed(obj):
            info.feeds[obj.id] = conveyor.pool(cell, obj)
            for p in info.feeds[obj.id]:
                xml_objects.append(_part_xml(p, mesh_assets))
    assets = "\n".join(f'    <mesh name={quoteattr(n)} file={quoteattr(f)} inertia="convex"/>'
                       for n, f in mesh_assets.items())
    xml = WORLD_TEMPLATE.format(name=quoteattr(cell.name), timestep=TIMESTEP, objects="\n".join(xml_objects),
                                assets=assets)
    spec = mujoco.MjSpec.from_string(xml)

    for obj in cell.robots():
        entry = ROBOTS[obj.params["model"]]
        child = _robot_spec_cached(entry.model).copy()
        for key in list(child.keys):
            child.delete(key)
        for body in child.bodies:
            if body.name != "world":
                body.gravcomp = 1.0
        base = child.body(entry.base_body)
        info.robot_base_local[obj.id] = (np.array(base.pos, float), np.array(base.quat, float))
        frame = spec.worldbody.add_frame(pos=obj.pose.pos, quat=rpy_to_quat(obj.pose.rpy))
        prefix = f"{obj.id}/"
        for j in child.joints:
            # The arm is position-driven (the runner writes its joints every step), so contact
            # forces must not move it inside a step either — otherwise a part held by friction /
            # suction "follows" an arm that jiggles and creeps away. Huge reflected inertia makes
            # the arm as stiff as the real one is to a part; it never changes how it is driven.
            j.armature = ARM_ARMATURE
        for g in child.geoms:
            # The same reason: a driven arm can't be pushed back by a table it passes through, so the
            # solver would shake it instead (and the gripper with it — friction-held parts got dragged
            # off). Arm links only touch movable parts (conaffinity 3, see parts.contact_attrs);
            # reaching into furniture is the planner's business.
            if g.contype == 2:
                g.conaffinity = 0
        joint_names = [j.name for j in child.joints]       # arm only: read BEFORE the gripper is added,
        actuator_names = [a.name for a in child.actuators]  # and before attach renames them in place
        gb = add_gripper(child, obj.params, flange_body=entry.flange_body)
        if obj.params.get("wrist_camera"):                      # beside the gripper, looking at the TCP
            from .grippers import of_robot
            p, R = cameras.wrist_rotation(of_robot(obj.params).length)
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, R.flatten())
            tool = child.body("tool")
            tool.add_camera(name="wrist_cam", pos=p, quat=q, fovy=70.0)
            tool.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.022, 0.018, 0.015], pos=p + R[:, 2] * 0.016,
                          quat=q, rgba=[0.13, 0.14, 0.16, 1], contype=0, conaffinity=0, group=1, mass=0)
        spec.attach(child, prefix=prefix, frame=frame)
        gb.fingers = [prefix + n for n in gb.fingers]
        gb.finger_joints = [prefix + n for n in gb.finger_joints]
        gb.bodies = [prefix + n for n in gb.bodies]
        gb.robotiq = prefix + gb.robotiq if gb.robotiq else None
        gb.suction = [(prefix + body, *rest) for body, *rest in gb.suction]
        info.robot_gripper[obj.id] = gb
        info.body_of[obj.id] = prefix + entry.base_body
        info.robot_joints[obj.id] = [prefix + n for n in joint_names]
        info.robot_actuators[obj.id] = [prefix + n for n in actuator_names]
        info.robot_home[obj.id] = entry.home
        info.robot_tool[obj.id] = prefix + "tool"
        info.robot_tcp[obj.id] = prefix + "tcp"

    # one (inactive) weld per robot x movable part: switched on when the tool grips it
    pool = [p for ps in info.feeds.values() for p in ps]
    for rid in info.robot_tool:
        for obj in [*cell.objects.values(), *pool]:
            if parts.is_part(obj) and obj.params.get("dynamic", True):
                eq = spec.add_equality(name=f"grip/{rid}/{obj.id}", type=mujoco.mjtEq.mjEQ_WELD,
                                       objtype=mujoco.mjtObj.mjOBJ_BODY, name1=info.robot_tool[rid],
                                       name2=obj.id, active=False, solref=[0.005, 1.0],
                                       data=[0.0] * 10 + [1.0, 0.0])
                info.welds[(rid, obj.id)] = eq.name
    return spec, info


def build_model(cell: Cell) -> tuple[mujoco.MjModel, BuildInfo, mujoco.MjSpec]:
    spec, info = build_spec(cell)
    model = spec.compile()
    if cell.lighting:
        apply_lighting(model, cell.lighting)
    return model, info, spec


def apply_lighting(model: mujoco.MjModel, lt: dict) -> None:
    """Scene lighting from the randomiser: ``key`` / ``fill`` / ``ambient`` scale the studio lights,
    ``azimuth`` (rad) turns the key light about the vertical, ``tint`` = rgb multiplier."""
    tint = np.asarray(lt.get("tint", [1.0, 1.0, 1.0]), float)
    for name, k in (("key", lt.get("key", 1.0)), ("fill", lt.get("fill", 1.0))):
        i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, name)
        if i < 0:
            continue
        model.light_diffuse[i] = np.clip(model.light_diffuse[i] * float(k) * tint, 0, 1)
        if name == "key" and lt.get("azimuth"):
            a = float(lt["azimuth"])
            c, s_ = np.cos(a), np.sin(a)
            dx, dy, dz = model.light_dir[i]
            model.light_dir[i] = [c * dx - s_ * dy, s_ * dx + c * dy, dz]
    model.vis.headlight.ambient[:] = np.clip(np.asarray(model.vis.headlight.ambient) * float(lt.get("ambient", 1.0)),
                                             0, 1)
