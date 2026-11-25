"""
Build a gripper onto a robot's MjSpec (before the robot is attached to the cell).

Every gripper gets a ``tool`` body on the flange (carrying the gripper's mass)
and a ``tcp`` site. Jaws and clamps get two fingers on slide joints driven by
position actuators; the Robotiq 2F-85 is Menagerie's model, attached as is.
Vacuum grippers get one ``pad`` body per zone.

In assisted / physical mode the gripper geoms are visual only: holding is done
by the engine (a weld when the gripper closes on a part — in physical mode a
*force-limited* one that lets go when the cups / fingers can't hold the load,
see ``Engine.grip``). The fingers close to the part's width so it looks right.

In **contact** mode nothing is welded: finger pads, cup lips and foam collide
with parts, finger actuators squeeze with the gripper's rated force, and each
cup / foam zone records where it seals (``GripperBuild.suction``) so the engine
can apply suction only while it really covers a face.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import mujoco

from . import grippers as G

MENAGERIE = Path(__file__).resolve().parents[2] / "assets" / "third_party" / "menagerie"
GEOM = mujoco.mjtGeom
VIS = dict(contype=0, conaffinity=0, group=2)
#: contact mode: gripper geoms that touch parts (rubber pads / lips grip; steel slides)
#: (contype 4 / conaffinity 1: they touch parts, tables and the floor, never the robot or each other)
PAD = dict(contype=4, conaffinity=1, condim=4, friction=[0.9, 0.02, 0.001], solref=[0.004, 1.0])
STEEL_TOUCH = dict(contype=4, conaffinity=1, condim=3, friction=[0.3, 0.005, 0.0001])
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
    #: contact-mode vacuum: one entry per cup / foam zone —
    #: (body, centre of the sealing face in that body's frame, sample points (x, y) on the face
    #:  relative to the centre, "cup" = the whole rim must seal | "foam" = seals where covered)
    suction: list[tuple] = field(default_factory=list)

    @property
    def physical(self) -> bool:
        return self.mode == "physical"

    @property
    def contact(self) -> bool:
        return self.mode == "contact"


def _geom(body, gtype, size, pos, rgba, touch: dict | None = None, **kw):
    """A gripper geom: looks only, or (``touch`` = PAD / STEEL_TOUCH, contact mode) one parts collide with."""
    g = body.add_geom(type=gtype, size=list(size) + [0] * (3 - len(size)), pos=list(pos), rgba=list(rgba),
                      **VIS, **kw)
    if touch:
        for k, v in touch.items():
            setattr(g, k, v)
    return g


def _ring(r: float, n: int = 8) -> list[tuple[float, float]]:
    return [(0.0, 0.0)] + [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]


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
    _geom(body, GEOM.mjGEOM_CYLINDER, [r, h / 2], [x, y, z_lip - h / 2], RUBBER, touch=PAD if b.contact else None)
    if b.contact:
        b.suction.append((body.name, (x, y, z_lip), _ring(r * 0.85), "cup"))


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
            _geom(pad, GEOM.mjGEOM_BOX, [zw / 2 - 0.002, sy / 2, foam_h / 2], [0, 0, L - foam_h / 2], shade,
                  touch=PAD if b.contact else None)
            if b.contact:
                hx, hy = zw / 2 - 0.012, sy / 2 - 0.012
                grid = [(hx * i / 2, hy * j / 2) for i in (-2, -1, 0, 1, 2) for j in (-2, -1, 0, 1, 2)]
                b.suction.append((pad.name, (0.0, 0.0, L), grid, "foam"))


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
    # contact mode: the rubber pad stands 1.5 mm proud of the finger so it is what touches the part
    proud, pad, steel = (0.0015, PAD, STEEL_TOUCH) if b.contact else (0.0, None, None)
    if look == "catch":                     # tall pads, fingertips well past the TCP: a part lands between them
        t, w = 0.012, g.pad[0]
        tip = L + g.pad[1] / 2 + 0.01
        _geom(f, GEOM.mjGEOM_BOX, [w / 2, t / 2, (tip - z0) / 2], [0, s * t / 2, (z0 + tip) / 2], list(g.color),
              touch=steel)
        _geom(f, GEOM.mjGEOM_BOX, [w / 2, 0.003, g.pad[1] / 2], [0, s * (0.003 - proud), L], RUBBER, touch=pad)
        return f
    if look == "jaw":
        t, w = 0.012, g.pad[0]
        tip = L + 0.015
        _geom(f, GEOM.mjGEOM_BOX, [w / 2, t / 2, (tip - z0) / 2], [0, s * t / 2, (z0 + tip) / 2], STEEL, touch=steel)
        _geom(f, GEOM.mjGEOM_BOX, [w / 2, 0.003, g.pad[1] / 2], [0, s * (0.003 - proud), L], RUBBER, touch=pad)
        return f
    # clamp: tall side plate with tines tucking under the sack
    t, w = 0.014, g.pad[0]
    bottom = L + 0.13
    _geom(f, GEOM.mjGEOM_BOX, [w / 2, t / 2, (bottom - z0) / 2], [0, s * t / 2, (z0 + bottom) / 2], list(g.color),
          touch=steel)
    for k in range(4):
        x = -w / 2 + 0.05 + k * (w - 0.1) / 3
        # tines: looks only — they sit at a fixed depth, so on a taller sack they'd crush it into the plate
        _geom(f, GEOM.mjGEOM_BOX, [0.015, 0.035, 0.006], [x, -s * 0.03, bottom - 0.006], STEEL)
    _geom(f, GEOM.mjGEOM_BOX, [w / 2 - 0.02, 0.003, 0.05], [0, s * (0.003 - proud), L + 0.07], RUBBER, touch=pad)
    return f


def _slide_gripper(spec: mujoco.MjSpec, tool, g: G.GripperSpec, b: GripperBuild) -> None:
    L = g.length
    _hub(tool)
    if g.look == "catch":
        palm = L - g.pad[1] / 2 - 0.012           # the palm plate's top: a part's bottom rests here
        _geom(tool, GEOM.mjGEOM_BOX, [0.04, g.stroke / 2 + 0.016, 0.03], [0, 0, palm - 0.045], DARK)
        _geom(tool, GEOM.mjGEOM_CYLINDER, [0.035, (palm - 0.09) / 2], [0, 0, (palm - 0.06) / 2 + 0.015], STEEL)
        # foam palm: the part lands on it (contact mode), between the open fingers
        _geom(tool, GEOM.mjGEOM_BOX, [g.pad[0] / 2, g.stroke / 2, 0.006], [0, 0, palm - 0.006], RUBBER,
              touch=PAD if b.contact else None)
        z0 = palm - 0.02
    elif g.look == "jaw":
        body_top = L - 0.13
        _geom(tool, GEOM.mjGEOM_BOX, [0.035, g.stroke / 2 + 0.012, 0.025], [0, 0, body_top + 0.025], DARK)
        _geom(tool, GEOM.mjGEOM_BOX, [0.02, g.stroke / 2 + 0.006, 0.006], [0, 0, body_top + 0.056], STEEL)  # rail
        _geom(tool, GEOM.mjGEOM_CYLINDER, [0.035, (body_top - 0.03) / 2], [0, 0, (body_top + 0.03) / 2], STEEL)
        z0 = body_top + 0.05
    else:
        beam_z = L - 0.035
        _geom(tool, GEOM.mjGEOM_CYLINDER, [0.035, (beam_z - 0.03) / 2], [0, 0, (beam_z + 0.03) / 2], STEEL)
        _geom(tool, GEOM.mjGEOM_BOX, [0.05, g.stroke / 2 + 0.04, 0.025], [0, 0, beam_z], list(g.color))
        _geom(tool, GEOM.mjGEOM_BOX, [g.pad[0] / 2 - 0.03, g.pad[1] / 2, 0.006], [0, 0, L - 0.006], DARK,   # clamp plate
              touch=STEEL_TOUCH if b.contact else None)
        _geom(tool, GEOM.mjGEOM_BOX, [g.pad[0] / 2 - 0.03, 0.012, 0.012], [0, 0, L - 0.024], STEEL)
        z0 = beam_z - 0.02
    for side in (1, -1):
        _finger(tool, side, g, b, z0, g.look)
    # the fingers are geared together (rack and pinion): they open and close symmetrically, so a
    # squeezed part can't slide sideways in the jaws taking both fingers with it
    spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1=b.finger_joints[0], name2=b.finger_joints[1],
                      objtype=mujoco.mjtObj.mjOBJ_JOINT, data=[0, 1, 0, 0, 0] + [0] * 7, solref=[0.005, 1.0])
    for j in b.finger_joints:
        a = spec.add_actuator(name=j.replace("_joint", "_act"), target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        if b.contact:
            # squeeze with the rated force: saturated whenever the finger is held 5+ mm short of its target
            a.set_to_position(kp=g.force_n / 0.005, dampratio=1.0)
            a.forcelimited, a.forcerange = True, [-g.force_n, g.force_n]
        else:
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
    for geom in gs.geoms:
        # Menagerie's collision geoms are visual only here — except, in contact mode, the finger
        # pads (the links' convex hulls bulge into the gap and would land on top of the part)
        pad = b.contact and (geom.contype or geom.conaffinity) and "pad" in (geom.name or "")
        geom.contype, geom.conaffinity = (4, 1) if pad else (0, 0)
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
    elif g.look in ("jaw", "clamp", "catch"):
        _slide_gripper(spec, tool, g, b)
    elif g.look == "cad":
        _cad(spec, tool, g, b)
    else:
        _vacuum(tool, G.GRIPPERS[G.DEFAULT_KEY], b)
    tool.add_site(name="tcp", pos=list(g.tcp), size=[0.004, 0, 0], group=4)
    return b
