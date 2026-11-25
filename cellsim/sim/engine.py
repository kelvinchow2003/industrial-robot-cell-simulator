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

from . import cameras, conveyor
from . import grippers as G
from . import parts
from .cell import Cell, CellObject
from .mathutil import compose, rpy_to_quat
from .scene_builder import BuildInfo, build_model


def _pose_mat(p, yaw: float) -> np.ndarray:
    T = np.eye(4)
    c, s = np.cos(yaw), np.sin(yaw)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = p
    return T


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
            gbodies = {_id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in gb.bodies}
            self._grip[rid] = {
                "build": gb,
                "fingers": np.array([_id(m, A, n) for n in gb.fingers], int),
                "finger_q": np.array([m.jnt_qposadr[_id(m, J, n)] for n in gb.finger_joints], int),
                "robotiq": _id(m, A, gb.robotiq) if gb.robotiq else None,
                # contact mode: the geoms that touch parts, and the cups / foam zones that seal
                "touch": np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] in gbodies
                                   and m.geom_contype[g]], int),
                "suction": [(_id(m, mujoco.mjtObj.mjOBJ_BODY, body), np.array(c, float),
                             np.array(pts, float), kind) for body, c, pts, kind in gb.suction],
            }
        self._build_feeds()
        # Sleeping (MuJoCo 4): a settled pallet stack costs nothing until something touches it.
        # Robots are driven by writing their joints, so their trees must never sleep.
        m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SLEEP)
        for rid, b in self._tool.items():
            m.tree_sleep_policy[m.body_treeid[b]] = int(mujoco.mjtSleepPolicy.mjSLEEP_NEVER)
        self.reset()

    # ---- conveyors: feeds, belts, photo-eyes (PLAN §4.7) ----------------------
    def _build_feeds(self) -> None:
        m = self.model
        B = mujoco.mjtObj.mjOBJ_BODY
        self._pool: dict[str, CellObject] = {}
        self._feed: dict[str, dict] = {}
        for cid, ps in self.info.feeds.items():
            bids = np.array([_id(m, B, p.id) for p in ps], int)
            jnt = m.body_jntadr[bids]
            geoms = [np.flatnonzero(m.geom_bodyid == b) for b in bids]
            self._feed[cid] = {"ids": [p.id for p in ps], "bids": bids, "qadr": m.jnt_qposadr[jnt],
                               "dadr": m.jnt_dofadr[jnt], "geoms": geoms,
                               "contype": [m.geom_contype[g].copy() for g in geoms],
                               "conaff": [m.geom_conaffinity[g].copy() for g in geoms],
                               "alpha": [m.geom_rgba[g, 3].copy() for g in geoms],
                               "park": np.array([p.pose.pos for p in ps], float).reshape(-1, 3),
                               "next": 0, "last": -1.0}
            for p in ps:
                self._pool[p.id] = p
        # every free part body the belts may carry: (part id, body, dof address, mass, friction, Izz)
        rows = []
        for oid, obj in [*self.cell.objects.items(), *self._pool.items()]:
            if not parts.is_part(obj) or not obj.params.get("dynamic", True):
                continue
            b = _id(m, B, obj.id)
            sx, sy, _ = (float(v) for v in obj.params["size"])
            mass = float(m.body_subtreemass[b])
            rows.append((oid, b, int(m.jnt_dofadr[m.body_jntadr[b]]), mass,
                         parts.material(obj.params, obj.kind)["friction"], mass * (sx * sx + sy * sy) / 12))
        self._riders = rows
        self._rider_bids = np.array([r[1] for r in rows], int)
        # for sink conveyors: each rider's position address and geoms (to take it out of the cell)
        self._rider_qadr = [int(m.jnt_qposadr[m.body_jntadr[r[1]]]) for r in rows]
        self._rider_geoms = [np.flatnonzero(m.geom_bodyid == r[1]) for r in rows]
        self._rider_look = [(m.geom_contype[g].copy(), m.geom_conaffinity[g].copy(), m.geom_rgba[g, 3].copy())
                            for g in self._rider_geoms]
        self._rider_size = [tuple(float(v) for v in (self.part_obj(r[0]).params["size"][:2])) for r in rows]
        sz = np.array([[float(v) for v in self.part_obj(r[0]).params["size"][:3]] for r in rows]).reshape(-1, 3)
        # box corners in each part's frame (bottom-centre origin), for where it touches what it rests on
        self._rider_corners = np.stack([sz * [sx / 2, sy / 2, 0.0] + sz * [0, 0, z]
                                        for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, 1.0)], 1)   # (N, 8, 3)
        self._rider_mid = sz * [0.0, 0.0, 0.5]

    def _park(self, cid: str, k: int, hide: bool) -> None:
        f, m = self._feed[cid], self.model
        g = f["geoms"][k]
        if hide:
            m.geom_contype[g] = 0
            m.geom_conaffinity[g] = 0
            m.geom_rgba[g, 3] = 0.0
        else:
            m.geom_contype[g] = f["contype"][k]
            m.geom_conaffinity[g] = f["conaff"][k]
            m.geom_rgba[g, 3] = f["alpha"][k]

    def _belts(self) -> list[tuple]:
        out = []
        for o in self.cell.objects.values():
            if conveyor.is_conveyor(o):
                T = conveyor.frame(o)
                L, W, H = (float(v) for v in o.params["size"])
                out.append((o, T[:3, 3], T[:3, :3], L, W, H, float(o.params.get("speed", conveyor.DEFAULT_SPEED))))
        return out

    def _belt(self, cid: str):
        return next((b for b in self._belts_cache if b[0].id == cid), None)

    @staticmethod
    def _on_belt(belt, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(mask of positions resting on this belt, their belt-local coordinates)."""
        _, o, R, L, W, H, _ = belt
        loc = (pos - o) @ R
        on = (np.abs(loc[:, 0]) <= L / 2 + 0.01) & (np.abs(loc[:, 1]) <= W / 2 + 0.01) & \
             (loc[:, 2] > H - 0.02) & (loc[:, 2] < H + 0.03)
        return on, loc

    def _feeds_tick(self) -> None:
        """Before each physics step: hold parked parts, feed the next part when the entry is
        clear, and drive everything resting on a belt (friction-limited, so parts queue
        up against the end stop and push on each other like on a real accumulating belt)."""
        d = self.data
        for cid, f in self._feed.items():
            n = f["next"]
            if n < len(f["ids"]):
                qa, da = f["qadr"][n:], f["dadr"][n:]
                d.qpos[qa[:, None] + np.arange(3)] = f["park"][n:]
                d.qpos[qa[:, None] + np.arange(3, 7)] = [1.0, 0, 0, 0]
                d.qvel[da[:, None] + np.arange(6)] = 0.0
                belt = self._belt(cid)
                if belt is not None and d.time - f["last"] > 0.15 and self._entry_clear(belt):
                    self._spawn(cid, belt)
        if not len(self._rider_bids):
            return
        for i, park in self._sunk.items():               # taken away by a sink conveyor: hold them out of sight
            qa, dof = self._rider_qadr[i], self._riders[i][2]
            d.qpos[qa:qa + 3] = park
            d.qpos[qa + 3:qa + 7] = [1.0, 0, 0, 0]
            d.qvel[dof:dof + 6] = 0.0
        held = self._held_bodies()
        pos = self._rider_points()
        d.xfrc_applied[self._rider_bids] = 0.0
        for belt in self._belts_cache:
            if belt[6] == 0:
                continue
            on, loc = self._on_belt(belt, pos)
            R, v, L, H = belt[2], belt[6], belt[3], belt[5]
            if belt[0].params.get("free"):
                self._free_belt(belt, on, loc, held)
                continue
            # zero-pressure accumulation: front to back, each part runs until it is ACCUM behind
            # the part ahead (or touches the end stop), then waits — no back-pressure on the pick.
            # A part being lifted off still blocks the queue until it is clear of the belt.
            over = (np.abs(loc[:, 0]) <= L / 2 + 0.01) & (np.abs(loc[:, 1]) <= belt[4] / 2 + 0.01) &                    (loc[:, 2] > H - 0.02) & (loc[:, 2] < H + 0.6)
            idx = np.flatnonzero(over)
            idx = idx[np.argsort(-loc[idx, 0])]
            limit, first = L / 2 - conveyor.STOP, True
            for i in idx:
                oid, b, dof, mass, mu, izz = self._riders[i]
                Rb = d.xmat[b].reshape(3, 3)
                c, s_ = abs(Rb[:, 0] @ R[:, 0]), abs(Rb[:, 1] @ R[:, 0])
                ah = (c * self._rider_size[i][0] + s_ * self._rider_size[i][1]) / 2      # half length along the belt
                room = limit - (loc[i, 0] + ah) - (0.0 if first else conveyor.ACCUM)
                limit, first = loc[i, 0] - ah, False
                if b in held or not on[i] or i in self._sunk:
                    continue
                if belt[0].params.get("sink") and room <= 0.01:       # reached the end: taken away
                    self._sink(i, belt)
                    continue
                vel = d.qvel[dof:dof + 3]
                run = float(np.clip(room / 0.12, 0.0, 1.0)) * v                    # ease into the queue
                want = R[:, 0] * run - R[:, 1] * (loc[i, 1] / 0.3)          # run along, drift to the middle
                dv = want - vel
                dv -= R[:, 2] * (dv @ R[:, 2])
                F = mass * dv / 0.05
                fmax = mu * mass * 9.81
                nf = float(np.linalg.norm(F))
                if nf > fmax:
                    F *= fmax / nf
                d.xfrc_applied[b, :3] = F
                # turn square to the belt (guides do this on a real conveyor)
                yaw = np.arctan2(Rb[:, 0] @ R[:, 1], Rb[:, 0] @ R[:, 0])
                err = float(np.remainder(yaw + np.pi / 4, np.pi / 2) - np.pi / 4)
                wz = float((Rb @ d.qvel[dof + 3:dof + 6]) @ R[:, 2])
                tz = float(np.clip(izz * (-err / 0.4 - wz) / 0.05, -fmax * 0.05, fmax * 0.05))
                d.xfrc_applied[b, 3:6] = R[:, 2] * tz

    def _free_belt(self, belt, on, loc, held) -> None:
        """A free-running belt (``params["free"]``, PLAN §19): no guides squaring or centring the
        parts, no end stop and no queue — every part rides at belt speed, keeping whatever angle
        and offset it landed with, and what nobody picks runs off the end (taken away)."""
        d = self.data
        R, v, L = belt[2], belt[6], belt[3]
        for i in np.flatnonzero(on):
            oid, b, dof, mass, mu, izz = self._riders[i]
            if b in held or i in self._sunk:
                continue
            if loc[i, 0] > L / 2 - 0.02:                  # off the end: into the reject bin
                self._sink(i, belt)
                continue
            vel = d.qvel[dof:dof + 3]
            dv = R[:, 0] * v - vel
            dv -= R[:, 2] * (dv @ R[:, 2])
            F = mass * dv / 0.05
            fmax = mu * mass * 9.81
            nf = float(np.linalg.norm(F))
            if nf > fmax:
                F *= fmax / nf
            d.xfrc_applied[b, :3] = F
            # the belt carries the part without turning it (rubber grips its base): damp any spin
            Rb = d.xmat[b].reshape(3, 3)
            wz = float((Rb @ d.qvel[dof + 3:dof + 6]) @ R[:, 2])
            d.xfrc_applied[b, 3:6] = R[:, 2] * float(np.clip(-izz * wz / 0.05, -fmax * 0.05, fmax * 0.05))

    def _rider_points(self) -> np.ndarray:
        """For every free part: its middle (x, y) at the height of its lowest corner — the point
        that says what it rests on, upright or lying on a side."""
        d, b = self.data, self._rider_bids
        R = d.xmat[b].reshape(-1, 3, 3)
        mid = d.xpos[b] + np.einsum("nij,nj->ni", R, self._rider_mid)
        low = (d.xpos[b][:, None, :] + np.einsum("nij,nkj->nki", R, self._rider_corners))[:, :, 2].min(1)
        return np.column_stack([mid[:, :2], low])

    def _sink(self, i: int, belt) -> None:
        """A sink conveyor takes rider ``i`` away: parked under the floor, no contacts, hidden."""
        m, g = self.model, self._rider_geoms[i]
        m.geom_contype[g] = 0
        m.geom_conaffinity[g] = 0
        m.geom_rgba[g, 3] = 0.0
        self._sunk[i] = np.array([belt[1][0], belt[1][1], conveyor.PARK_Z - 0.3 - 0.01 * len(self._sunk)])
        self.data.xfrc_applied[self._riders[i][1]] = 0.0

    def taken_away(self) -> list[str]:
        """Parts a sink conveyor has taken out of the cell so far."""
        return [self._riders[i][0] for i in getattr(self, "_sunk", {})]

    def _entry_clear(self, belt) -> bool:
        conv = belt[0]
        along = conveyor.dims_on_belt(conveyor.feed(conv))[0]
        if not len(self._rider_bids):
            return True
        _, o, R, L, W, H, _ = belt
        loc = (self._rider_points() - o) @ R
        # the last part's centre must be a part length + the gap past where the next one appears
        x_in = conveyor.entry_local(conv)[0]
        busy = (loc[:, 0] < x_in + along + conveyor.FEED_GAP) & (loc[:, 0] > -L / 2 - 0.3) & \
               (np.abs(loc[:, 1]) < W / 2 + 0.05) & (loc[:, 2] > H - 0.05) & (loc[:, 2] < H + 0.6)
        return not bool(busy.any())

    def _spawn(self, cid: str, belt) -> None:
        f, d = self._feed[cid], self.data
        k = f["next"]
        conv = belt[0]
        T = conveyor.frame(conv) @ _pose_mat(conveyor.entry_local(conv),
                                             np.pi / 2 if conveyor.feed(conv).get("turned") else 0.0)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, T[:3, :3].flatten())
        qa, da = f["qadr"][k], f["dadr"][k]
        d.qpos[qa:qa + 3] = T[:3, 3]
        d.qpos[qa + 3:qa + 7] = q
        d.qvel[da:da + 3] = belt[2][:, 0] * belt[6]
        d.qvel[da + 3:da + 6] = 0.0
        self._park(cid, k, hide=False)
        f["next"], f["last"] = k + 1, d.time

    def feed_ready(self, cid: str) -> str | None:
        """The part the photo-eye at the end of conveyor ``cid`` sees, settled at the pick
        spot (None = nothing there yet)."""
        conv = self.cell.objects.get(cid)
        belt = self._belt(cid)
        if conv is None or belt is None or not len(self._rider_bids):
            return None
        on, loc = self._on_belt(belt, self._rider_points())
        px = conveyor.pick_local(conv)[0][0]
        for i in np.flatnonzero(on):
            oid, b, dof, *_ = self._riders[i]
            if abs(loc[i, 0] - px) < 0.03 and abs(loc[i, 1]) < 0.03 and \
                    np.linalg.norm(self.data.qvel[dof:dof + 3]) < 0.05:
                return oid
        return None

    def fed(self) -> list[str]:
        """Pool parts that have been put on a belt so far."""
        return [pid for f in self._feed.values() for pid in f["ids"][:f["next"]]]

    def part_obj(self, pid: str) -> CellObject | None:
        """A part by id: one in the cell, or one a conveyor brought."""
        return self.cell.objects.get(pid) or self._pool.get(pid)

    def reset(self) -> None:
        """Back to t = 0: robots in their taught pose, every object where the cell says,
        nothing gripped."""
        mujoco.mj_resetData(self.model, self.data)
        for eq in self._weld.values():          # grip welds off (the Robotiq's linkage constraints stay on)
            self.data.eq_active[eq] = 0
        self._holds: dict[str, dict] = {}       # rid -> the grip being carried (see grip())
        #: (t, rid, part, why[, kind]) — grips that let go (physical / contact); kind "missed" =
        #: a contact grip that never took hold, else "dropped"
        self.drops: list[tuple] = []
        self._suck: dict[str, float] = {}       # contact mode: rid -> vacuum on since (sim time)
        self._seal: dict[str, dict] = {}        # rid -> {body: suction force (N)} from the last seal check
        self._qfrc_suck = np.zeros(self.model.nv)
        self._tick = 0
        for cid, f in self._feed.items():
            f["next"], f["last"] = 0, -1.0
            for k in range(len(f["ids"])):
                self._park(cid, k, hide=True)
            qa = f["qadr"]
            if len(qa):
                self.data.qpos[qa[:, None] + np.arange(3)] = f["park"]
        self._belts_cache = self._belts()
        for i in getattr(self, "_sunk", {}):             # parts a sink conveyor took away come back
            g = self._rider_geoms[i]
            m = self.model
            m.geom_contype[g], m.geom_conaffinity[g], m.geom_rgba[g, 3] = self._rider_look[i]
        self._sunk: dict[int, np.ndarray] = {}           # rider index -> where it is parked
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

    def contact(self, rid: str) -> bool:
        """Contact grasp mode: no weld — friction and suction hold the part (or don't)."""
        return self._grip[rid]["build"].contact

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
            self.vacuum(rid, False)

    def vacuum(self, rid: str, on: bool) -> None:
        """Contact mode: switch a vacuum gripper's suction on / off."""
        if on and rid in self._grip and self._grip[rid]["suction"]:
            self._suck.setdefault(rid, self.time)
        else:
            self._suck.pop(rid, None)
            self._seal.pop(rid, None)

    def grip_capacity(self, rid: str, part: str) -> dict:
        """What the gripper can hold on this part: pull-off and shear force (N), torque (N·m).
        Vacuum: the cups' force (pull), × friction (slide), × pad size (peel).
        Jaw / clamp: squeeze × friction on two fingers, any direction."""
        g = self.gripper(rid)
        obj = self.part_obj(part)
        mu = parts.material(obj.params, obj.kind)["friction"]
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
        if self.contact(rid):
            # nothing is attached: fingers close as far as the part lets them (rated force), cups suck
            if g.type == "vacuum":
                self.vacuum(rid, True)
            else:
                self.set_gripper_width(rid, 0.0)
            self._holds[rid] = {"part": part, "contact": True, "peak": 0.0, "peak_what": "", "ema": {},
                                "t0": self.data.time, "held": False, "lost": None}
            if part is not None:
                self._wake(part)
            return
        if g.type != "vacuum":
            self.set_gripper_width(rid, 0.0 if width is None else width)
        if part is None:
            return
        eq = self._weld[(rid, part)]
        b1, b2 = self._tool[rid], _id(self.model, mujoco.mjtObj.mjOBJ_BODY, part)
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
        self._wake(part)                                        # it may be asleep on a stack
        self._holds[rid] = {"part": part, "eq": eq, "cap": self.grip_capacity(rid, part), "peak": 0.0,
                            "peak_what": "", "ema": {}, "physical": self.physical(rid), "t0": d.time}

    def _wake(self, part: str) -> None:
        b = _id(self.model, mujoco.mjtObj.mjOBJ_BODY, part)
        jnt = self.model.body_jntadr[b]
        if jnt >= 0:
            self.data.qvel[self.model.jnt_dofadr[jnt]] += 1e-6

    def _held_bodies(self) -> set[int]:
        """Bodies a gripper is carrying right now (welded, or held by contact)."""
        d, out = self.data, set()
        for h in self._holds.values():
            if h.get("contact"):
                if h["held"] and h["part"]:
                    out.add(_id(self.model, mujoco.mjtObj.mjOBJ_BODY, h["part"]))
            elif d.eq_active[h["eq"]]:
                out.add(int(self.model.eq_obj2id[h["eq"]]))
        return out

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
            if h.get("contact"):
                continue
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

    # ---- contact mode: suction seal + friction-hold watch (PLAN §4.9) -------
    #: how far (m) the face may be from a cup lip and still seal; how uneven it may be under the lip
    SEAL_GAP = 0.003
    SEAL_FLAT = 0.003
    #: seal checks and hold checks run every N physics steps (rays are the costly part)
    _CHECK_EVERY = 4
    #: in contact mode a part counts as dropped after it has been out of the grip this long (s)
    _LOST_AFTER = 0.08
    #: contact mode: time the fingers / vacuum get to take hold before the grip is judged (s)
    _CONTACT_SETTLE = 0.2
    #: the vacuum leaks through these materials (fraction of the force kept); foam seals better
    _LEAK = {"woven sack": (0.1, 0.6), "paper sack": (0.7, 0.9)}

    def _seal_check(self, rid: str) -> dict[int, float]:
        """Suction force (N) on each body the vacuum seals on. A cup seals only if every point
        of its rim lands on one face of one movable body, close and flat; a foam zone pulls in
        proportion to how much of it is covered."""
        m, d = self.model, self.data
        gr = self._grip[rid]
        g = gr["build"].spec
        cups = gr["suction"]
        per = g.force_n / max(1, len(cups))
        groups = np.array([1, 0, 0, 1, 0, 0], np.uint8)        # collision geoms only (parts: 0 or 3)
        gid = np.zeros(1, np.int32)
        out: dict[int, float] = {}
        app: dict[int, list] = {}
        for body, c, pts, kind in cups:
            R = d.xmat[body].reshape(3, 3)
            n = R[:, 2]                                         # out of the gripper, towards the part
            start = d.xpos[body] + R @ c - n * 0.004
            hits = []
            for x, y in pts:
                p0 = start + R[:, 0] * x + R[:, 1] * y
                dist = mujoco.mj_ray(m, d, p0, n, groups, 1, -1, gid)
                b = int(m.geom_bodyid[gid[0]]) if gid[0] >= 0 else -1
                hits.append((b, dist, p0))
            bodies = [b for b, dist, _ in hits if b > 0 and 0 <= dist <= 0.004 + self.SEAL_GAP
                      and m.body_jntnum[b] > 0]
            if not bodies:
                continue
            b = max(set(bodies), key=bodies.count)
            mine = [(dist, p0) for bb, dist, p0 in hits if bb == b and 0 <= dist <= 0.004 + self.SEAL_GAP]
            dists = [dd for dd, _ in mine]
            if kind == "cup":
                if len(mine) < len(hits) or max(dists) - min(dists) > self.SEAL_FLAT:
                    continue                                    # over an edge or a bump: it leaks
                frac = 1.0
            else:
                frac = len(mine) / len(hits)
            oid = self._root_to_object.get(b)
            obj = self.part_obj(oid) if oid else None
            leak = self._LEAK.get(obj.params.get("material", "") if obj else "", (1.0, 1.0))
            f = per * frac * leak[1 if kind == "foam" else 0]
            if f <= 0:
                continue
            out[b] = out.get(b, 0.0) + f
            pc = np.mean([p0 + n * dd for dd, p0 in mine], axis=0)
            app.setdefault(b, []).append((f, pc, n))
        self._seal[rid] = {"bodies": out, "at": app}
        return out

    def _apply_suction(self) -> None:
        """Put this tick's suction forces into qfrc_applied (replacing last tick's)."""
        m, d = self.model, self.data
        d.qfrc_applied -= self._qfrc_suck
        self._qfrc_suck[:] = 0.0
        for rid in self._suck:
            for b, forces in self._seal.get(rid, {}).get("at", {}).items():
                for f, pc, n in forces:
                    mujoco.mj_applyFT(m, d, -n * f, np.zeros(3), pc, b, self._qfrc_suck)
        d.qfrc_applied += self._qfrc_suck

    def _touching(self, rid: str, b: int) -> tuple[float, float, float, bool]:
        """Contacts between the gripper and body ``b``: (total normal force, total friction
        force, friction it could take = Σ μ·N, whether ``b`` also touches anything else)."""
        m, d = self.model, self.data
        touch = self._grip[rid]["touch"]
        if not len(touch) or not d.ncon:
            return 0.0, 0.0, 0.0, bool(d.ncon)
        g1, g2 = d.contact.geom1[:d.ncon], d.contact.geom2[:d.ncon]
        b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
        mine = (np.isin(g1, touch) & (b2 == b)) | (np.isin(g2, touch) & (b1 == b))
        idx = np.flatnonzero(mine)
        other = bool(np.any(((b1 == b) | (b2 == b)) & ~mine))
        fn = ft = cap = 0.0
        f6 = np.zeros(6)
        for i in idx:
            mujoco.mj_contactForce(m, d, int(i), f6)
            mu = float(d.contact.friction[i][0])
            fn += max(0.0, f6[0])
            ft += float(np.hypot(f6[1], f6[2]))
            cap += mu * max(0.0, f6[0])
        return fn, ft, cap, other

    def _watch_contact(self, rid: str, h: dict) -> None:
        """Contact mode: is the part still in the gripper (touching the pads / sealed)? How close
        is it to slipping (friction used / friction available, pull vs suction)? Report a grip
        that never took hold or a part that slipped out."""
        d = self.data
        if h["part"] is None:
            return
        b = _id(self.model, mujoco.mjtObj.mjOBJ_BODY, h["part"])
        suck = self._seal.get(rid, {}).get("bodies", {}).get(b, 0.0) if rid in self._suck else 0.0
        fn, ft, cap, resting = self._touching(rid, b)
        g = self.gripper(rid)
        held = suck > 0 if g.type == "vacuum" else fn > 1e-3
        t = d.time
        settled = t - h["t0"] >= self._CONTACT_SETTLE
        if held:
            h["held"], h["lost"] = True, None
        elif h["held"]:                                   # it was in the gripper: slipping out?
            h["lost"] = h["lost"] if h["lost"] is not None else t
            if t - h["lost"] >= self._LOST_AFTER:
                self.drops.append((t, rid, h["part"], "slipped out of the gripper", "dropped"))
                h["held"], h["part"] = False, None
        elif settled:                                     # never took hold
            self.drops.append((t, rid, h["part"], "the cups didn't seal on it" if g.type == "vacuum"
                               else "the fingers didn't hold it", "missed"))
            h["part"] = None
        if not held or not settled or resting:       # the load counts while it is carried in the air
            return
        loads = {"shear": ft / cap if cap > 1e-6 else 0.0}
        if suck > 0:
            loads["pull"] = max(0.0, 1.0 - fn / suck)
        k = min(1.0, self.model.opt.timestep * self._CHECK_EVERY / self._LOAD_TAU)
        ema = h["ema"]
        for name, v in loads.items():
            ema[name] = ema.get(name, v) + (v - ema.get(name, v)) * k
        what = max(ema, key=ema.get)
        if ema[what] > h["peak"]:
            h["peak"], h["peak_what"] = ema[what], what

    def release(self, rid: str) -> None:
        for (r, _), eq in self._weld.items():
            if r == rid:
                self.data.eq_active[eq] = 0
        self._holds.pop(rid, None)
        self.open_gripper(rid)

    def gripped(self, rid: str) -> list[str]:
        """Parts the gripper holds right now."""
        h = self._holds.get(rid)
        if h is not None and h.get("contact"):
            return [h["part"]] if h["held"] and h["part"] else []
        return [p for (r, p), eq in self._weld.items() if r == rid and self.data.eq_active[eq]]

    # ---- poses (cheap, no recompile) ---------------------------------------
    def sync_poses(self, only: str | None = None) -> None:
        """Push Cell poses into the compiled model/data."""
        for oid, body_name in self.info.body_of.items():
            if only and oid != only and not (self.cell.objects.get(oid) is not None
                                             and self.cell.objects[oid].kind == "camera"):
                continue
            obj = self.cell.objects.get(oid)
            if obj is None:
                continue
            bid = _id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            pos, quat = np.array(obj.pose.pos, float), rpy_to_quat(obj.pose.rpy)
            if obj.kind == "camera":                              # aimed cameras re-aim when things move
                quat = np.zeros(4)
                mujoco.mju_mat2Quat(quat, cameras.rotation(self.cell, obj).flatten())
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
        self._belts_cache = self._belts()             # a conveyor may have been moved
        self.wake_all()                               # a moved part must not stay asleep where it was
        # with sleeping on, static bodies (pallets, robot bases) keep their cached pose:
        # recompute everything once with it off
        flags = self.model.opt.enableflags
        self.model.opt.enableflags = flags & ~int(mujoco.mjtEnableBit.mjENBL_SLEEP)
        mujoco.mj_forward(self.model, self.data)
        self.model.opt.enableflags = flags

    def wake_all(self) -> None:
        """Wake every sleeping tree (all at once, so no half-woken sleep cycle is left)."""
        if self.model.ntree:
            self.data.tree_asleep[:] = -(mujoco.mjMINAWAKE + 1)

    # ---- stepping -----------------------------------------------------------
    def step(self, seconds: float, control=None) -> int:
        """Advance physics; ``control(engine)`` runs before every physics step
        (the program runner drives the robots from it)."""
        n = max(1, int(round(seconds / self.model.opt.timestep)))
        for _ in range(n):
            if control is not None:
                control(self)
            if self._belts_cache:
                self._feeds_tick()
            check = self._tick % self._CHECK_EVERY == 0
            self._tick += 1
            if self._suck or self._qfrc_suck.any():
                if check:
                    for rid in self._suck:
                        self._seal_check(rid)
                self._apply_suction()
            mujoco.mj_step(self.model, self.data)
            if self._holds:
                self._watch_grips()
                if check:
                    for rid, h in list(self._holds.items()):
                        if h.get("contact"):
                            self._watch_contact(rid, h)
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
        bid = _id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.info.body_of.get(oid, oid))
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
            if conveyor.is_conveyor(obj):
                entry.update(conveyor.describe(obj))
                if oid in self._feed:
                    entry["parts_fed"] = self._feed[oid]["next"]
                    entry["part_waiting"] = self.feed_ready(oid)
            objs.append(entry)
        return {"cell": self.cell.name, "sim_time_s": round(self.time, 3), "objects": objs}
