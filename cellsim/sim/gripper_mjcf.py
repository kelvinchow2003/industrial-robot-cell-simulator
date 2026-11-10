"""
Build a gripper onto a robot's MjSpec (before the robot is attached to the cell).

Every gripper gets a ``tool`` body on the flange (carrying the gripper's mass)
and a ``tcp`` site. Jaws and clamps get two fingers on slide joints driven by
position actuators; the Robotiq 2F-85 is Menagerie's model, attached as is.
Vacuum grippers get one ``pad`` body per zone.

Gripper geoms are visual only: holding is done by the engine (a weld when the
gripper closes on a part — in physical mode a *force-limited* one that lets go
when the cups / fingers can't hold the load, see ``Engine.grip``). The fingers
close to the part's width so it looks right.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import mujoco

from . import grippers as G

MENAGERIE = Path(__file__).resolve().parents[2] / "assets" / "third_party" / "menagerie"
GEOM = mujoco.mjtGeom
VIS = dict(contype=0, conaffinity=0, group=2)
DARK, STEEL, ALU, RUBBER = [0.22, 0.24, 0.27, 1], [0.72, 0.75, 0.79, 1], [0.82, 0.84, 0.87, 1], [0.12, 0.13, 0.15, 1]


@dataclass
class GripperBuild:
    """Names (un-prefixed) of what the engine drives, filled in by :func:`add_gripper`."""
    spec: G.GripperSpec
    mode: str
    fingers: list[str] = field(default_factory=list)          # finger actuators (slide: half-gap each)
    finger_joints: list[str] = field(default_factory=list)
    robotiq: str | None = None                                  # the 2F-85's single actuator
    bodies: list[str] = field(default_factory=list)             # every body of the gripper

    @property
    def physical(self) -> bool:
        return self.mode == "physical"


def _geom(body, gtype, size, pos, rgba, **kw):
    return body.add_geom(type=gtype, size=list(size) + [0] * (3 - len(size)), pos=list(pos), rgba=list(rgba),
                         **VIS, **kw)


def _hub(tool, h: float = 0.03) -> None:
    """ISO 9409 adapter plate + quick changer."""
    _geom(tool, GEOM.mjGEOM_CYLINDER, [0.042, h / 2], [0, 0, h / 2], DARK)


# --------------------------------------------------------------------------- vacuum
def _pad_body(tool, name: str, pos, b: GripperBuild):
    pad = tool.add_body(name=name, pos=list(pos), mass=0.05, inertia=[1e-5] * 3, gravcomp=1.0)
    b.bodies.append(name)
    return pad


def _cup(body, x, y, z_lip, r, b: GripperBuild, h: float = 0.016) -> None:
    """A bellows cup whose lip is at ``z_lip`` (body frame)."""
    _geom(body, GEOM.mjGEOM_CYLINDER, [r * 0.55, 0.012], [x, y, z_lip - h - 0.012], STEEL)
    _geom(body, GEOM.mjGEOM_CYLINDER, [r, h / 2], [x, y, z_lip - h / 2], RUBBER)


def _vacuum(tool, g: G.GripperSpec, b: GripperBuild) -> None:
    L = g.length
    _hub(tool)
    if g.look == "cup":
        tube = L - 0.03 - 0.016
        _geom(tool, GEOM.mjGEOM_CYLINDER, [0.018, tube / 2], [0, 0, 0.03 + tube / 2], STEEL)
        pad = _pad_body(tool, "pad0", [0, 0, 0], b)
        _cup(pad, 0, 0, L, 0.038, b)
    elif g.look == "quad":
        sx, sy = g.pad
        frame_z = L - 0.06
        _geom(tool, GEOM.mjGEOM_CYLINDER, [0.025, (frame_z - 0.03) / 2], [0, 0, (frame_z + 0.03) / 2], STEEL)
        _geom(tool, GEOM.mjGEOM_BOX, [sx / 2, 0.015, 0.012], [0, 0, frame_z], ALU)
        for x in (-sx / 2 + 0.03, sx / 2 - 0.03):
            _geom(tool, GEOM.mjGEOM_BOX, [0.015, sy / 2, 0.012], [x, 0, frame_z + 0.012], ALU)
        pad = _pad_body(tool, "pad0", [0, 0, 0], b)
        for x in (-sx / 2 + 0.03, sx / 2 - 0.03):
            for y in (-sy / 2 + 0.03, sy / 2 - 0.03):
                _cup(pad, x, y, L, 0.025, b, h=0.02)
    else:   # foam: housing + one foam block per zone
        sx, sy = g.pad
        foam_h, house_h = 0.018, 0.05
        col = L - foam_h - house_h
        _geom(tool, GEOM.mjGEOM_CYLINDER, [0.03, (col - 0.03) / 2], [0, 0, (col + 0.03) / 2], STEEL)
        _geom(tool, GEOM.mjGEOM_BOX, [sx / 2, sy / 2, house_h / 2], [0, 0, col + house_h / 2], ALU)
        _geom(tool, GEOM.mjGEOM_BOX, [sx / 2 + 0.004, 0.012, 0.012], [0, sy / 2 - 0.03, col - 0.006],
              list(g.color))
        n = max(1, g.zones)
        zw = sx / n
        for k in range(n):
            x = -sx / 2 + zw * (k + 0.5)
            pad = _pad_body(tool, f"pad{k}", [x, 0, 0], b)
            shade = [0.16, 0.17, 0.19, 1] if k % 2 == 0 else [0.24, 0.25, 0.28, 1]
            _geom(pad, GEOM.mjGEOM_BOX, [zw / 2 - 0.002, sy / 2, foam_h / 2], [0, 0, L - foam_h / 2], shade)


# --------------------------------------------------------------------------- jaw / clamp (slide fingers)
def _finger(tool, side: int, g: G.GripperSpec, b: GripperBuild, z0: float, look: str):
    """One finger on a slide joint along tool ±Y; joint value = half the opening."""
    name = f"finger{'R' if side > 0 else 'L'}"
    f = tool.add_body(name=name, pos=[0, 0, 0], mass=0.15, inertia=[2e-4, 2e-4, 5e-5], gravcomp=1.0)
    b.bodies.append(name)
    f.add_joint(name=name + "_joint", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, side, 0],
                range=[0, g.stroke / 2], damping=5.0, armature=0.01)
    b.finger_joints.append(name + "_joint")
    L = g.length
    s = side
    if look == "jaw":
        t, w = 0.012, g.pad[0]
        tip = L + 0.015
        _geom(f, GEOM.mjGEOM_BOX, [w / 2, t / 2, (tip - z0) / 2], [0, s * t / 2, (z0 + tip) / 2], STEEL)
        _geom(f, GEOM.mjGEOM_BOX, [w / 2, 0.003, g.pad[1] / 2], [0, s * 0.003, L], RUBBER)
        return f
    # clamp: tall side plate with tines tucking under the sack
    t, w = 0.014, g.pad[0]
    bottom = L + 0.13
    _geom(f, GEOM.mjGEOM_BOX, [w / 2, t / 2, (bottom - z0) / 2], [0, s * t / 2, (z0 + bottom) / 2], list(g.color))
    for k in range(4):
        x = -w / 2 + 0.05 + k * (w - 0.1) / 3
        _geom(f, GEOM.mjGEOM_BOX, [0.015, 0.035, 0.006], [x, -s * 0.03, bottom - 0.006], STEEL)
    _geom(f, GEOM.mjGEOM_BOX, [w / 2 - 0.02, 0.003, 0.05], [0, s * 0.003, L + 0.07], RUBBER)
    return f


def _slide_gripper(spec: mujoco.MjSpec, tool, g: G.GripperSpec, b: GripperBuild) -> None:
    L = g.length
    _hub(tool)
    if g.look == "jaw":
        body_top = L - 0.13
        _geom(tool, GEOM.mjGEOM_BOX, [0.035, g.stroke / 2 + 0.012, 0.025], [0, 0, body_top + 0.025], DARK)
        _geom(tool, GEOM.mjGEOM_BOX, [0.02, g.stroke / 2 + 0.006, 0.006], [0, 0, body_top + 0.056], STEEL)  # rail
        _geom(tool, GEOM.mjGEOM_CYLINDER, [0.035, (body_top - 0.03) / 2], [0, 0, (body_top + 0.03) / 2], STEEL)
        z0 = body_top + 0.05
    else:
        beam_z = L - 0.035
        _geom(tool, GEOM.mjGEOM_CYLINDER, [0.035, (beam_z - 0.03) / 2], [0, 0, (beam_z + 0.03) / 2], STEEL)
        _geom(tool, GEOM.mjGEOM_BOX, [0.05, g.stroke / 2 + 0.04, 0.025], [0, 0, beam_z], list(g.color))
        _geom(tool, GEOM.mjGEOM_BOX, [g.pad[0] / 2 - 0.03, g.pad[1] / 2, 0.006], [0, 0, L - 0.006], DARK)   # clamp plate
        _geom(tool, GEOM.mjGEOM_BOX, [g.pad[0] / 2 - 0.03, 0.012, 0.012], [0, 0, L - 0.024], STEEL)
        z0 = beam_z - 0.02
    for side in (1, -1):
        _finger(tool, side, g, b, z0, g.look)
    for j in b.finger_joints:
        a = spec.add_actuator(name=j.replace("_joint", "_act"), target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=400.0, dampratio=1.0)      # fingers only animate: nothing to squeeze
        a.ctrlrange = [0, g.stroke / 2]
        b.fingers.append(a.name)


# --------------------------------------------------------------------------- Robotiq 2F-85 (Menagerie)
@lru_cache(maxsize=1)
def _robotiq_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(MENAGERIE / "robotiq_2f85" / "2f85.xml"))


def _robotiq(spec: mujoco.MjSpec, tool, g: G.GripperSpec, b: GripperBuild) -> None:
    gs = _robotiq_spec().copy()
    for body in gs.bodies:
        if body.name != "world":
            body.gravcomp = 1.0
            b.bodies.append("2f85/" + body.name)
    for geom in gs.geoms:                          # Menagerie's collision geoms: visual only here
        geom.contype = geom.conaffinity = 0
    act = gs.actuators[0].name
    gs.option.impratio, gs.option.cone = spec.option.impratio, spec.option.cone   # the cell's options win
    # Menagerie's fingers close along its X; turn it 90° so they close along the tool's Y
    frame = tool.add_frame(quat=[0.7071068, 0, 0, 0.7071068])
    spec.attach(gs, prefix="2f85/", frame=frame)
    b.robotiq = "2f85/" + act


# --------------------------------------------------------------------------- custom CAD
def _cad(spec: mujoco.MjSpec, tool, g: G.GripperSpec, b: GripperBuild) -> None:
    e = g.cad
    mesh_name = "gripper_" + e["key"]
    if not any(m.name == mesh_name for m in spec.meshes):
        spec.add_mesh(name=mesh_name, file=str(Path(e["dir"]) / e["visual"]))
    tool.add_geom(type=GEOM.mjGEOM_MESH, meshname=mesh_name, rgba=[0.55, 0.58, 0.63, 1], mass=0, **VIS)


# --------------------------------------------------------------------------- entry point
def add_gripper(spec: mujoco.MjSpec, params: dict, flange_body: str = "wrist_3_link",
                flange_site: str = "tool0") -> GripperBuild:
    """Add the robot's gripper (``params``: the robot's params) to its spec."""
    g = G.of_robot(params)
    b = GripperBuild(g, G.mode(params))
    site = spec.site(flange_site)
    tool = spec.body(flange_body).add_body(name="tool", pos=site.pos, quat=site.quat, mass=max(0.05, g.mass),
                                           inertia=[0.002, 0.002, 0.002], gravcomp=1.0)
    b.bodies.append("tool")
    if g.type == "vacuum" and g.look != "cad":
        _vacuum(tool, g, b)
    elif g.look == "robotiq_2f85":
        _robotiq(spec, tool, g, b)
    elif g.look in ("jaw", "clamp"):
        _slide_gripper(spec, tool, g, b)
    elif g.look == "cad":
        _cad(spec, tool, g, b)
    else:
        _vacuum(tool, G.GRIPPERS[G.DEFAULT_KEY], b)
    tool.add_site(name="tcp", pos=list(g.tcp), size=[0.004, 0, 0], group=4)
    return b
