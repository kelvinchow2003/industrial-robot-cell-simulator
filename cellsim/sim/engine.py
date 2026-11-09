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
        self.reset()

    def reset(self) -> None:
        """Back to t = 0: robots at home, every object where the cell says."""
        mujoco.mj_resetData(self.model, self.data)
        for rid, joints in self.info.robot_joints.items():
            self.set_robot_joints(rid, self.info.robot_home[rid])
        self.sync_poses()

    def to_xml(self) -> str:
        return self._spec.to_xml()

    # ---- robots -------------------------------------------------------------
    def set_robot_joints(self, rid: str, q) -> None:
        for name, val in zip(self.info.robot_joints[rid], q):
            jid = _id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            self.data.qpos[self.model.jnt_qposadr[jid]] = val
            self.data.qvel[self.model.jnt_dofadr[jid]] = 0.0
        for name, val in zip(self.info.robot_actuators[rid], q):
            aid = _id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            self.data.ctrl[aid] = val

    def robot_joints(self, rid: str) -> np.ndarray:
        out = []
        for name in self.info.robot_joints[rid]:
            jid = _id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            out.append(self.data.qpos[self.model.jnt_qposadr[jid]])
        return np.array(out)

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
    def step(self, seconds: float) -> int:
        n = max(1, int(round(seconds / self.model.opt.timestep)))
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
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
                     **({"mass_kg": obj.params.get("mass")} if obj.kind == "box" else {}),
                     "pose_mm_deg": {"pos": [round(v * 1000, 1) for v in obj.pose.pos],
                                     "rpy": [round(float(np.degrees(v)), 2) for v in obj.pose.rpy]}}
            if obj.kind == "box" and oid in self.info.body_of:
                p, _ = self.object_world_pose(oid)
                entry["sim_pos_mm"] = [round(float(v) * 1000, 1) for v in p]
            if obj.kind == "robot":
                entry["joints_deg"] = [round(float(np.degrees(v)), 2) for v in self.robot_joints(oid)]
            objs.append(entry)
        return {"cell": self.cell.name, "sim_time_s": round(self.time, 3), "objects": objs}
