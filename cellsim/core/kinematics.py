"""
robot/kinematics.py
==================================================================
Forward / inverse kinematics and trajectory generation for UR arms.

Everything is implemented in pure NumPy against the standard DH table
in :mod:`robot.ur_models`, so it works with zero extra dependencies.
If ``ikpy`` is installed it is *not* required — the built-in damped
least-squares IK is robust enough for jogging and offline planning.

Conventions
-----------
* Joint vector ``q``      : 6 angles in **radians**.
* Pose (UR convention)   : ``[x, y, z, rx, ry, rz]`` — position in
  **metres**, orientation as an **axis-angle rotation vector** (rad),
  identical to what ``get_actual_tcp_pose`` / ``movel`` use.
* Homogeneous transform  : 4x4 ``numpy.ndarray``.
==================================================================
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import math

import numpy as np

from .ur_models import URModel
from .ur_kinematics_data import UR_URDF, FLANGE_RPY, TOOL0_RPY


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Fixed-axis XYZ Euler (URDF convention) -> 3x3 rotation."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _origin_matrix(x, y, z, roll, pitch, yaw) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = _rpy_matrix(roll, pitch, yaw)
    T[:3, 3] = [x, y, z]
    return T


#: Canonical **non-singular** ready configuration (radians), used as the start
#: pose for planned jobs.
#:
#: The obvious-looking ``[0, -90°, 0, -90°, 0, 0]`` is a trap: ``q3 = 0`` puts
#: the arm dead straight (elbow singularity) and ``q5 = 0`` aligns joints 4 and
#: 6 (wrist singularity), so every job would start and end sitting on two
#: singularities at once. This pose keeps joint 5 a full 90° from alignment and
#: the elbow 80° from straight, on every UR model in the registry
#: (σ_min 0.13–0.42, all within joint limits).
READY_Q = np.radians(np.array([0.0, -100.0, -100.0, -70.0, 90.0, 0.0]))

#: Compact **travel** configuration (radians) — the posture to be in while the
#: whole robot is being moved by a 7th axis.
#:
#: Sliding the base with the arm still stretched out drags the arm bodily
#: through whatever it was reaching over. This folds the arm in to a 441 mm
#: horizontal sweep (against 783 mm for :data:`READY_Q`) while staying above
#: z≈180 mm, non-singular (σ≈0.21) and within joint limits on every UR model.
TRAVEL_Q = np.radians(np.array([0.0, -90.0, -150.0, -30.0, 90.0, 0.0]))


def _rotz(q: float) -> np.ndarray:
    c, s = np.cos(q), np.sin(q)
    T = np.eye(4)
    T[0, 0] = c; T[0, 1] = -s; T[1, 0] = s; T[1, 1] = c
    return T


# ===========================================================================
#  SO(3) / SE(3) helpers
# ===========================================================================
def rotvec_to_matrix(rv: np.ndarray) -> np.ndarray:
    """Rodrigues: axis-angle rotation vector -> 3x3 rotation matrix."""
    rv = np.asarray(rv, dtype=float)
    theta = np.linalg.norm(rv)
    if theta < 1e-12:
        return np.eye(3)
    k = rv / theta
    K = np.array([[0, -k[2], k[1]],
                  [k[2], 0, -k[0]],
                  [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def matrix_to_rotvec(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> axis-angle rotation vector."""
    R = np.asarray(R, dtype=float)
    angle = np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    if angle < 1e-9:
        return np.zeros(3)
    if abs(angle - np.pi) < 1e-6:
        # near 180deg — use the most stable diagonal element
        idx = int(np.argmax(np.diag(R)))
        axis = np.zeros(3)
        axis[idx] = np.sqrt(max((R[idx, idx] + 1.0) / 2.0, 0.0))
        # fill remaining components
        j, k = (idx + 1) % 3, (idx + 2) % 3
        axis[j] = R[j, idx] / (2 * axis[idx]) if axis[idx] > 1e-9 else 0.0
        axis[k] = R[k, idx] / (2 * axis[idx]) if axis[idx] > 1e-9 else 0.0
        return axis / np.linalg.norm(axis) * angle
    rx = (R[2, 1] - R[1, 2])
    ry = (R[0, 2] - R[2, 0])
    rz = (R[1, 0] - R[0, 1])
    axis = np.array([rx, ry, rz]) / (2 * np.sin(angle))
    return axis * angle


def pose_to_matrix(pose: np.ndarray) -> np.ndarray:
    """[x,y,z,rx,ry,rz] -> 4x4 homogeneous transform."""
    pose = np.asarray(pose, dtype=float)
    T = np.eye(4)
    T[:3, :3] = rotvec_to_matrix(pose[3:6])
    T[:3, 3] = pose[:3]
    return T


def matrix_to_pose(T: np.ndarray) -> np.ndarray:
    """4x4 homogeneous transform -> [x,y,z,rx,ry,rz]."""
    T = np.asarray(T, dtype=float)
    return np.concatenate([T[:3, 3], matrix_to_rotvec(T[:3, :3])])


def rpy_to_rotvec(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convenience: XYZ Euler (rad) -> rotation vector."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return matrix_to_rotvec(Rz @ Ry @ Rx)


# ===========================================================================
#  Kinematic solver
# ===========================================================================
@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    iterations: int
    pos_error: float          # metres
    rot_error: float          # radians


class Kinematics:
    """FK/IK/Jacobian for a specific :class:`URModel` — or any serial arm whose model
    carries a ``chain`` in the same URDF convention (e.g. the 7-joint Franka FR3, see
    :mod:`franka_models`). ``dof`` is the joint count; a redundant arm (dof > 6) resolves
    its spare freedom in IK by pulling towards ``model.rest`` and away from joint limits."""

    def __init__(self, model: URModel):
        self.model = model
        self.q_min = np.asarray(model.q_min, dtype=float)
        self.q_max = np.asarray(model.q_max, dtype=float)
        self.dof = len(self.q_min)
        self.is_ur = getattr(model, "chain", None) is None
        self._tcp = np.eye(4)           # tool0 -> TCP offset
        self._base = np.eye(4)          # world -> robot base (mount) transform
        self.base_height = 0.0          # metres the base is lifted (pedestal)
        if self.is_ur:
            self._load_urdf(model.name)
            # kept for any legacy reference; kinematics now use the URDF chain
            self.a = np.asarray(model.a, dtype=float)
            self.d = np.asarray(model.d, dtype=float)
        else:
            self._load_chain(model.chain)

    def _load_urdf(self, name: str) -> None:
        """Load UR's exact per-joint origins + tool frames for this model."""
        spec = UR_URDF[name]
        # fixed transform for each joint origin (before the revolute Rz(q_i))
        self._O = [_origin_matrix(*j) for j in spec["joints"]]
        self._flange = _origin_matrix(0, 0, 0, *FLANGE_RPY)   # wrist_3 -> flange
        self._tool0 = _origin_matrix(0, 0, 0, *TOOL0_RPY)     # flange  -> tool0
        self._flange_tcp = self._flange @ self._tool0 @ self._tcp
        self._offsets = spec["offsets"]                       # mesh mount offsets
        self._mesh_paths = spec["paths"]

    def _load_chain(self, chain: dict) -> None:
        """A generic chain: joint origins, then flange and tool0 as (x, y, z, r, p, y)."""
        self._O = [_origin_matrix(*j) for j in chain["joints"]]
        self._flange = _origin_matrix(*chain["flange"])
        self._tool0 = _origin_matrix(*chain["tool0"])
        self._flange_tcp = self._flange @ self._tool0 @ self._tcp
        self._offsets, self._mesh_paths = {}, {}
        rest = getattr(self.model, "rest", None)
        self._rest = np.asarray(rest if rest else (self.q_min + self.q_max) / 2, float)

    # ---- configuration ----------------------------------------------------
    def set_model(self, model: URModel) -> None:
        self.__init__(model)

    def set_tcp(self, pose: Optional[np.ndarray]) -> None:
        """Set the TCP offset from tool0 ([x,y,z,rx,ry,rz])."""
        self._tcp = np.eye(4) if pose is None else pose_to_matrix(pose)
        self._flange_tcp = self._flange @ self._tool0 @ self._tcp      # wrist_3 -> TCP, for fk_frames

    def set_base_height(self, z: float) -> None:
        """Mount the whole robot ``z`` metres above the floor (e.g. on a
        pedestal). Every FK frame — and therefore the rendered twin, the
        collision capsules, and the world-frame poses IK solves against — is
        lifted by ``z``, so a box placed under the base raises the robot instead
        of being buried in the floor. ``z=0`` restores a floor-mounted robot.

        Only the base's Z is changed; any X/Y position or rotation set via
        :meth:`set_base_pose` (e.g. by dragging the robot's origin gizmo) is
        preserved, so the pedestal height and a repositioned robot coexist."""
        self.base_height = float(z)
        self._base[2, 3] = float(z)

    def set_base_pose(self, T: np.ndarray) -> None:
        """Set the full world→base transform (position + orientation). Used to
        drag/rotate the whole robot around the cell. FK/IK/collision/rendering
        all follow, since every FK frame is premultiplied by this base."""
        self._base = np.asarray(T, float).reshape(4, 4).copy()
        self.base_height = float(self._base[2, 3])

    def base_pose(self) -> np.ndarray:
        """Current world→base transform (position + orientation)."""
        return self._base.copy()

    # ---- forward kinematics (exact UR URDF chain) ------------------------
    def fk_frames(self, q: np.ndarray) -> List[np.ndarray]:
        """
        Link frames for the whole chain::

            [0] base            [4] wrist_1_link
            [1] shoulder_link   [5] wrist_2_link
            [2] upper_arm_link  [6] wrist_3_link
            [3] forearm_link    [7] TCP (tool0 * tcp offset)

        (a ``dof``-joint arm in general: [0] base, [1..dof] its links, [dof + 1] TCP)

        Each joint applies its fixed origin then rotates about local +Z by q_i,
        exactly as UR's URDF does — so these frames drive both the Jacobian and
        the placement of UR's real visual meshes.
        """
        frames = [self._base.copy()]              # base lifted by any mount height
        F = self._base
        for i, qi in enumerate(np.asarray(q, dtype=float).tolist()):   # python floats: ~2x faster here
            c, s = math.cos(qi), math.sin(qi)
            F = F @ self._O[i] @ np.array(((c, -s, 0.0, 0.0), (s, c, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0),
                                           (0.0, 0.0, 0.0, 1.0)))
            frames.append(F)
        frames.append(F @ self._flange_tcp)       # index dof + 1: TCP
        return frames

    def tool0(self, q: np.ndarray) -> np.ndarray:
        """The UR tool0 frame (flange TCP) without any extra tool offset."""
        return self.fk_frames(q)[self.dof] @ self._flange @ self._tool0

    def forward(self, q: np.ndarray, tcp: bool = True) -> np.ndarray:
        """Base->TCP (tcp=True) or base->tool0 (tcp=False) transform."""
        return self.fk_frames(q)[-1] if tcp else self.tool0(q)

    def fk_pose(self, q: np.ndarray, tcp: bool = True) -> np.ndarray:
        """FK returning the UR pose vector [x,y,z,rx,ry,rz]."""
        return matrix_to_pose(self.forward(q, tcp=tcp))

    # ---- mesh mounting helpers -------------------------------------------
    def mesh_offset(self, link: str) -> np.ndarray:
        """4x4 visual mesh offset for a link ('base','shoulder',...,'wrist_3')."""
        return _origin_matrix(*self._offsets[link])

    def mesh_path(self, link: str) -> str:
        return self._mesh_paths[link]

    # ---- Jacobian ---------------------------------------------------------
    def jacobian(self, q: np.ndarray, tcp: bool = True) -> np.ndarray:
        """Geometric Jacobian 6 x dof in the base frame (all joints revolute, +Z)."""
        frames = self.fk_frames(q)
        return self._jacobian_from(frames, (frames[-1] if tcp else self.tool0(q))[:3, 3])

    @staticmethod
    def _jacobian_from(frames, o_end) -> np.ndarray:
        # joint i axis/position = z/origin of the link frame it produces
        F = np.asarray(frames[1:-1])
        z, r = F[:, :3, 2], o_end - F[:, :3, 3]
        J = np.empty((6, len(F)))
        # cross product written out: np.cross is ~10x slower on tiny arrays
        J[0] = z[:, 1] * r[:, 2] - z[:, 2] * r[:, 1]
        J[1] = z[:, 2] * r[:, 0] - z[:, 0] * r[:, 2]
        J[2] = z[:, 0] * r[:, 1] - z[:, 1] * r[:, 0]
        J[3:] = z.T
        return J

    # ---- inverse kinematics (damped least squares) ------------------------
    def inverse(
        self,
        target_pose: np.ndarray,
        q_init: Optional[np.ndarray] = None,
        tcp: bool = True,
        max_iter: int = 150,
        tol_pos: float = 5e-4,      # 0.5 mm — ample for jogging & planning
        tol_rot: float = 5e-3,      # ~0.3 deg
        damping: float = 0.03,
    ) -> IKResult:
        """
        Solve IK numerically from a seed configuration.

        Returns the joint solution nearest ``q_init`` — ideal for jogging
        and for stitching Cartesian trajectories where continuity matters.
        """
        q = (np.asarray(q_init, dtype=float).copy()
             if q_init is not None else self._mid_config())
        T_target = pose_to_matrix(target_pose)
        p_t = T_target[:3, 3]
        R_t = T_target[:3, :3]

        pos_err = rot_err = np.inf
        it = 0
        for it in range(1, max_iter + 1):
            frames = self.fk_frames(q)
            T = frames[-1] if tcp else frames[self.dof] @ self._flange @ self._tool0
            p = T[:3, 3]
            R = T[:3, :3]
            e_pos = p_t - p
            e_rot = matrix_to_rotvec(R_t @ R.T)      # orientation error (base frame)
            err = np.concatenate([e_pos, e_rot])
            pos_err = float(np.linalg.norm(e_pos))
            rot_err = float(np.linalg.norm(e_rot))
            if pos_err < tol_pos and rot_err < tol_rot:
                break
            J = self._jacobian_from(frames, p)
            # damped least squares: dq = J^T (J J^T + λ²I)^-1 e
            JJt = J @ J.T + (damping ** 2) * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, err)
            if self.dof > 6:
                dq += self._null_step(q, J, JJt)
            dq = np.clip(dq, -0.4, 0.4)              # step limit for stability
            q = q + dq
            q = np.clip(q, self.q_min, self.q_max)

        success = pos_err < tol_pos and rot_err < tol_rot
        return IKResult(q=self._wrap(q), success=success, iterations=it,
                        pos_error=pos_err, rot_error=rot_err)

    #: how hard a redundant arm's spare freedom is pulled towards the rest posture / away
    #: from its joint limits (per IK iteration, in the Jacobian's null space)
    NULL_GAIN = 0.15

    def _null_step(self, q: np.ndarray, J: np.ndarray, JJt: np.ndarray) -> np.ndarray:
        """A step that doesn't move the tool (null space of J) towards ``rest``, pushing
        harder near a joint limit — so the elbow stays where an operator expects it and a
        long straight move doesn't creep into a limit."""
        span = self.q_max - self.q_min
        u = (q - self.q_min) / span                               # 0 … 1 across each joint's range
        grad = (self._rest - q) / span * 0.5
        grad += 0.002 * (1.0 / np.maximum(u, 0.05) ** 2 - 1.0 / np.maximum(1 - u, 0.05) ** 2)
        N = np.eye(self.dof) - np.linalg.pinv(J, rcond=1e-4) @ J      # exact: never fights the tool error
        return self.NULL_GAIN * (N @ grad)

    def _mid_config(self) -> np.ndarray:
        if not self.is_ur:
            return self._rest.copy()
        return np.array([0.0, -np.pi / 2, 0.0, -np.pi / 2, 0.0, 0.0])

    def _wrap(self, q: np.ndarray) -> np.ndarray:
        """Wrap joints into (-pi, pi] for a canonical representation (on a non-UR arm a
        joint whose wrapped value would leave its limits — FR3 joint 6 runs 0.5…4.5 rad —
        is kept as it is)."""
        w = (q + np.pi) % (2 * np.pi) - np.pi
        if self.is_ur:
            return w
        return np.where((w >= self.q_min) & (w <= self.q_max), w, q)

    # ---- reachability -----------------------------------------------------
    def in_limits(self, q: np.ndarray) -> bool:
        q = np.asarray(q)
        return bool(np.all(q >= self.q_min) and np.all(q <= self.q_max))


# ===========================================================================
#  Trajectory generation
# ===========================================================================
class TrajectoryPlanner:
    """Interpolators for joint- and Cartesian-space motions."""

    def __init__(self, kin: Kinematics):
        self.kin = kin

    @staticmethod
    def _quintic(s: np.ndarray) -> np.ndarray:
        """Minimum-jerk time scaling 0->1 (smooth accel at endpoints)."""
        return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5

    def joint_move(self, q0, q1, steps: int = 50) -> np.ndarray:
        """MoveJ interpolation in joint space (quintic time scaling)."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        s = self._quintic(np.linspace(0, 1, steps))
        return q0[None, :] + s[:, None] * (q1 - q0)[None, :]

    def linear_move(self, pose0, pose1, steps: int = 50,
                    seed: Optional[np.ndarray] = None,
                    max_iter: int = 150
                    ) -> Tuple[np.ndarray, bool]:
        """
        MoveL: straight-line TCP path with SLERP orientation, solved to
        joints by IK at each sample. Returns (q_path, all_reachable).

        ``max_iter`` caps the per-sample IK so a planner can afford to run this
        for every straight leg of a job — the chained seed means each sample
        starts one step from its answer, so a low cap is not a loss of accuracy.
        """
        pose0 = np.asarray(pose0, float)
        pose1 = np.asarray(pose1, float)
        p0, p1 = pose0[:3], pose1[:3]
        R0 = rotvec_to_matrix(pose0[3:])
        R1 = rotvec_to_matrix(pose1[3:])
        # relative rotation as axis-angle for SLERP
        dR = matrix_to_rotvec(R1 @ R0.T)

        s = self._quintic(np.linspace(0, 1, steps))
        q_path = np.zeros((steps, self.kin.dof))
        q_seed = (np.asarray(seed, float) if seed is not None
                  else self.kin.inverse(pose0).q)
        ok = True
        for i, si in enumerate(s):
            p = p0 + si * (p1 - p0)
            R = rotvec_to_matrix(dR * si) @ R0
            pose = np.concatenate([p, matrix_to_rotvec(R)])
            res = self.kin.inverse(pose, q_init=q_seed, max_iter=max_iter)
            ok = ok and res.success
            q_path[i] = res.q
            q_seed = res.q
        return q_path, ok

    def time_parameterize(self, q_path: np.ndarray,
                          qd_max: Optional[np.ndarray] = None,
                          dt: float = 0.008) -> np.ndarray:
        """Return timestamps (s) for each waypoint honouring joint speed caps."""
        qd_max = (np.asarray(qd_max) if qd_max is not None
                  else np.asarray(self.kin.model.qd_max))
        times = [0.0]
        for i in range(1, len(q_path)):
            dq = np.abs(q_path[i] - q_path[i - 1])
            seg = float(np.max(dq / qd_max)) if np.any(qd_max > 0) else dt
            times.append(times[-1] + max(seg, dt))
        return np.asarray(times)
