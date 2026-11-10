"""
The simulation engine: owns the MuJoCo model/data for one Cell.

* Structural changes (add/remove/re-param) rebuild the model.
* Pose-only changes (a drag) update the compiled model in place — no recompile,
  so dragging stays smooth even with heavy robot meshes.
"""
from __future__ import annotations

import time

import mujoco
import numpy as np

from . import grippers as G
from . import parts
from .cell import Cell
from .mathutil import compose, rpy_to_quat
from .scene_builder import BuildInfo, build_model


def _id(model, kind, name: str) -> int:
    i = mujoco.mj_name2id(model, kind, name)
    if i < 0:
        raise KeyError(f"'{name}' not found in compiled model")
    return i


class Engine:
    def __init__(self, cell: Cell):
        self.cell = cell
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.info = BuildInfo()
        self.build_seconds = 0.0
        self.rebuild()

    # ---- building -----------------------------------------------------------
    def rebuild(self) -> None:
        t0 = time.perf_counter()
        self.model, self.info, self._spec = build_model(self.cell)
        self.data = mujoco.MjData(self.model)
        self.build_seconds = time.perf_counter() - t0
        self._root_to_object = {_id(self.model, mujoco.mjtObj.mjOBJ_BODY, b): oid
                                for oid, b in self.info.body_of.items()}
        m, J = self.model, mujoco.mjtObj.mjOBJ_JOINT
        self._qadr = {r: np.array([m.jnt_qposadr[_id(m, J, n)] for n in js]) for r, js in self.info.robot_joints.items()}
        self._dadr = {r: np.array([m.jnt_dofadr[_id(m, J, n)] for n in js]) for r, js in self.info.robot_joints.items()}
        self._act = {r: np.array([_id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in a])
                     for r, a in self.info.robot_actuators.items()}
        self._tcp = {r: _id(m, mujoco.mjtObj.mjOBJ_SITE, n) for r, n in self.info.robot_tcp.items()}
        self._tool = {r: _id(m, mujoco.mjtObj.mjOBJ_BODY, n) for r, n in self.info.robot_tool.items()}
        self._weld = {k: _id(m, mujoco.mjtObj.mjOBJ_EQUALITY, n) for k, n in self.info.welds.items()}
        A = mujoco.mjtObj.mjOBJ_ACTUATOR
        self._grip = {}
        for rid, gb in self.info.robot_gripper.items():
            self._grip[rid] = {
                "build": gb,
                "fingers": np.array([_id(m, A, n) for n in gb.fingers], int),
                "finger_q": np.array([m.jnt_qposadr[_id(m, J, n)] for n in gb.finger_joints], int),
                "robotiq": _id(m, A, gb.robotiq) if gb.robotiq else None,
            }
        self.reset()

    def reset(self) -> None:
        """Back to t = 0: robots in their taught pose, every object where the cell says,
        nothing gripped."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.eq_active[:] = 0
        self._holds: dict[str, dict] = {}       # rid -> the grip being carried (see grip())
        self.drops: list[tuple] = []            # (t, rid, part, why) — grips that let go (physical mode)
        for rid in self._grip:
            self.open_gripper(rid, snap=True)
        self.reset_robots()
        self.sync_poses()

    def robot_rest_q(self, rid: str) -> tuple[float, ...]:
        q = self.cell.objects[rid].params.get("q") if rid in self.cell.objects else None
        return tuple(q) if q is not None else self.info.robot_home[rid]

    def reset_robots(self) -> None:
        """Put every robot in its rest pose (``params['q']``, else home)."""
        for rid in self.info.robot_joints:
            self.set_robot_joints(rid, self.robot_rest_q(rid))
        mujoco.mj_forward(self.model, self.data)

    def to_xml(self) -> str:
        return self._spec.to_xml()

    # ---- robots -------------------------------------------------------------
    def set_robot_joints(self, rid: str, q, qd=None) -> None:
        """Drive a robot exactly along a planned path: real URs follow their
        trajectory, physics matters for the parts (PLAN §3.3). The actuators
        hold the same target so the arm stays put when the program ends."""
        self.data.qpos[self._qadr[rid]] = q
        self.data.qvel[self._dadr[rid]] = 0.0 if qd is None else qd
        self.data.ctrl[self._act[rid]] = q

    def robot_joints(self, rid: str) -> np.ndarray:
        return self.data.qpos[self._qadr[rid]].copy()

    def tcp_pose(self, rid: str) -> tuple[np.ndarray, np.ndarray]:
        """World position and 3x3 rotation of a robot's TCP (tip of the tool)."""
        sid = self._tcp[rid]
        return self.data.site_xpos[sid].copy(), self.data.site_xmat[sid].reshape(3, 3).copy()

    # ---- gripping (PLAN §4.2) -----------------------------------------------
    def gripper(self, rid: str) -> G.GripperSpec:
        return self._grip[rid]["build"].spec

    def physical(self, rid: str) -> bool:
        return self._grip[rid]["build"].physical

    def set_gripper_width(self, rid: str, width: float, snap: bool = False) -> None:
        """Drive the fingers to an opening (m); ``snap`` also puts them there now."""
        gr = self._grip.get(rid)
        if gr is None:
            return
        g = gr["build"].spec
        width = float(np.clip(width, 0.0, g.stroke))
        if len(gr["fingers"]):
            self.data.ctrl[gr["fingers"]] = width / 2
            if snap:
                self.data.qpos[gr["finger_q"]] = width / 2
        if gr["robotiq"] is not None:
            self.data.ctrl[gr["robotiq"]] = G.robotiq_ctrl(width)

    def open_gripper(self, rid: str, snap: bool = False) -> None:
        gr = self._grip.get(rid)
        if gr is not None:
            self.set_gripper_width(rid, gr["build"].spec.stroke, snap)

    def grip_capacity(self, rid: str, part: str) -> dict:
        """What the gripper can hold on this part: pull-off and shear force (N), torque (N·m).
        Vacuum: the cups' force (pull), × friction (slide), × pad size (peel).
        Jaw / clamp: squeeze × friction on two fingers, any direction."""
        g = self.gripper(rid)
        mu = parts.material(self.cell.objects[part].params, self.cell.objects[part].kind)["friction"]
        if g.type == "vacuum":
            return {"pull": g.force_n, "shear": mu * g.force_n, "torque": g.force_n * min(g.pad) / 4}
        f = 2 * mu * g.force_n
        return {"pull": f, "shear": f, "torque": f * max(g.pad) / 2}

    def grip(self, rid: str, part: str | None, width: float | None = None) -> None:
        """Close the gripper on ``part``: weld it to the tool where it is right now (no
        jump) and close the fingers to its width. The weld's load is watched every
        step (peak grip load for the report); in **physical** mode it lets go as soon
        as the load exceeds what the cups / fingers can hold."""
        g = self.gripper(rid)
        if g.type != "vacuum":
            self.set_gripper_width(rid, 0.0 if width is None else width)
        if part is None:
            return
        eq = self._weld[(rid, part)]
        b1, b2 = self._tool[rid], _id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.info.body_of[part])
        d = self.data
        R1 = d.xmat[b1].reshape(3, 3)
        q1inv = np.zeros(4)
        mujoco.mju_negQuat(q1inv, d.xquat[b1])
        rel = np.zeros(4)
        mujoco.mju_mulQuat(rel, q1inv, d.xquat[b2])
        self.model.eq_data[eq, :3] = 0.0                                   # anchor at part origin
        self.model.eq_data[eq, 3:6] = R1.T @ (d.xpos[b2] - d.xpos[b1])     # part origin in tool frame
        self.model.eq_data[eq, 6:10] = rel
        self.model.eq_data[eq, 10] = 1.0
        d.eq_active[eq] = 1
        self._holds[rid] = {"part": part, "eq": eq, "cap": self.grip_capacity(rid, part), "peak": 0.0,
                            "peak_what": "", "ema": {}, "physical": self.physical(rid), "t0": d.time}

    def grip_load(self, rid: str) -> tuple[float, str]:
        """Peak load of the current grip as a fraction of what it can hold, and which limit."""
        h = self._holds.get(rid)
        return (h["peak"], h["peak_what"]) if h else (0.0, "")

    #: settle time after closing before the load counts (the weld pulls the part in)
    _GRIP_SETTLE = 0.05
    #: the load is low-pass filtered with this time constant (s): cups and finger pads are
    #: compliant, and the planned path's 20 ms samples give one-step acceleration spikes
    _LOAD_TAU = 0.03

    def _watch_grips(self) -> None:
        d = self.data
        for rid, h in list(self._holds.items()):
            eq = h["eq"]
            if not d.eq_active[eq]:
                continue
            if d.time - h["t0"] < self._GRIP_SETTLE:
                continue
            rows = np.flatnonzero((d.efc_type[:d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY)
                                  & (d.efc_id[:d.nefc] == eq))
            if len(rows) < 6:
                continue
            f = -d.efc_force[rows[:3]]                       # force on the part (world)
            tq = float(np.linalg.norm(d.efc_force[rows[3:6]]))
            z = d.site_xmat[self._tcp[rid]].reshape(3, 3)[:, 2]   # tool axis, pointing out of the gripper
            pull = max(0.0, float(f @ -z))
            shear = float(np.linalg.norm(f - (f @ z) * z))
            cap, ema = h["cap"], h["ema"]
            k = min(1.0, self.model.opt.timestep / self._LOAD_TAU)
            for name, v in (("pull", pull), ("shear", shear), ("torque", tq)):
                ema[name] = ema.get(name, v) + (v - ema.get(name, v)) * k
            loads = {n: ema[n] / cap[n] for n in ema}
            what = max(loads, key=loads.get)
            ratio = loads[what]
            if ratio > h["peak"]:
                h["peak"], h["peak_what"] = ratio, what
            if ratio > 1.0 and h["physical"]:
                d.eq_active[eq] = 0
                unit = "N·m" if what == "torque" else "N"
                nd = 1 if what == "torque" else 0
                how = {"pull": "pulled off", "shear": "slid off sideways", "torque": "tipped out"}[what]
                self.drops.append((d.time, rid, h["part"],
                                   f"{how}: needed {ema[what]:.{nd}f} {unit}, the {self.gripper(rid).title} "
                                   f"holds {cap[what]:.{nd}f} {unit}"))

    def release(self, rid: str) -> None:
        for (r, _), eq in self._weld.items():
            if r == rid:
                self.data.eq_active[eq] = 0
        self._holds.pop(rid, None)
        self.open_gripper(rid)

    def gripped(self, rid: str) -> list[str]:
        """Parts the gripper holds right now."""
        return [p for (r, p), eq in self._weld.items() if r == rid and self.data.eq_active[eq]]

    # ---- poses (cheap, no recompile) ---------------------------------------
    def sync_poses(self, only: str | None = None) -> None:
        """Push Cell poses into the compiled model/data."""
        for oid, body_name in self.info.body_of.items():
            if only and oid != only:
                continue
            obj = self.cell.objects.get(oid)
            if obj is None:
                continue
            bid = _id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            pos, quat = np.array(obj.pose.pos, float), rpy_to_quat(obj.pose.rpy)
            if oid in self.info.robot_base_local:
                pos, quat = compose(pos, quat, *self.info.robot_base_local[oid])
            jnt = self.model.body_jntadr[bid]
            if jnt >= 0 and self.model.jnt_type[jnt] == mujoco.mjtJoint.mjJNT_FREE:
                adr, dof = self.model.jnt_qposadr[jnt], self.model.jnt_dofadr[jnt]
                self.data.qpos[adr:adr + 3] = pos
                self.data.qpos[adr + 3:adr + 7] = quat
                self.data.qvel[dof:dof + 6] = 0.0
            else:
                self.model.body_pos[bid] = pos
                self.model.body_quat[bid] = quat
        mujoco.mj_forward(self.model, self.data)

    # ---- stepping -----------------------------------------------------------
    def step(self, seconds: float, control=None) -> int:
        """Advance physics; ``control(engine)`` runs before every physics step
        (the program runner drives the robots from it)."""
        n = max(1, int(round(seconds / self.model.opt.timestep)))
        for _ in range(n):
            if control is not None:
                control(self)
            mujoco.mj_step(self.model, self.data)
            if self._holds:
                self._watch_grips()
        return n

    @property
    def time(self) -> float:
        return float(self.data.time)

    # ---- queries ------------------------------------------------------------
    def object_of_geom(self, geom_id: int) -> str | None:
        if geom_id < 0:
            return None
        body = self.model.geom_bodyid[geom_id]
        # Walk up to the body we registered (robot links -> robot base).
        while body > 0:
            if body in self._root_to_object:
                return self._root_to_object[body]
            body = self.model.body_parentid[body]
        return None

    def object_world_pose(self, oid: str) -> tuple[np.ndarray, np.ndarray]:
        bid = _id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.info.body_of[oid])
        return self.data.xpos[bid].copy(), self.data.xquat[bid].copy()

    def state_summary(self) -> dict:
        objs = []
        for oid, obj in self.cell.objects.items():
            entry = {"id": oid, "kind": obj.kind, "name": obj.name,
                     **({"model": obj.params["model"]} if obj.kind == "robot" else
                        {"size_mm": [round(v * 1000) for v in obj.params.get("size", [])]}),
                     **({"mass_kg": obj.params.get("mass"), "material": obj.params.get("material")}
                        if parts.is_part(obj) else {}),
                     "pose_mm_deg": {"pos": [round(v * 1000, 1) for v in obj.pose.pos],
                                     "rpy": [round(float(np.degrees(v)), 2) for v in obj.pose.rpy]}}
            if parts.is_part(obj) and oid in self.info.body_of:
                p, _ = self.object_world_pose(oid)
                entry["sim_pos_mm"] = [round(float(v) * 1000, 1) for v in p]
            if obj.kind == "robot":
                entry["joints_deg"] = [round(float(np.degrees(v)), 2) for v in self.robot_joints(oid)]
                entry["gripper"] = G.config(obj.params)["key"]
            objs.append(entry)
        return {"cell": self.cell.name, "sim_time_s": round(self.time, 3), "objects": objs}
