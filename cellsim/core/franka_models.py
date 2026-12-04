"""
Franka Research 3 (FR3): kinematic chain and datasheet limits.

The chain is Franka's ``franka_description`` URDF: each joint applies a fixed origin
(xyz, rpy) and then rotates about its local +Z — the same convention as the UR data in
:mod:`ur_kinematics_data`, so :class:`~cellsim.core.kinematics.Kinematics` runs both.

Limits are Franka's FR3 datasheet values ("Robot and interface specifications").
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List

_H = math.pi / 2

#: joint origins (x, y, z, roll, pitch, yaw), flange (link 8) and the tool0 mount
FR3_CHAIN = {
    "joints": [
        (0.0, 0.0, 0.333, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, -_H, 0.0, 0.0),
        (0.0, -0.316, 0.0, _H, 0.0, 0.0),
        (0.0825, 0.0, 0.0, _H, 0.0, 0.0),
        (-0.0825, 0.384, 0.0, -_H, 0.0, 0.0),
        (0.0, 0.0, 0.0, _H, 0.0, 0.0),
        (0.088, 0.0, 0.0, _H, 0.0, 0.0),
    ],
    "flange": (0.0, 0.0, 0.107, 0.0, 0.0, 0.0),
    # turned -45° about the flange axis, like the Franka Hand: a jaw then closes along the
    # direction the arm's last link "faces"
    "tool0": (0.0, 0.0, 0.0, 0.0, 0.0, -math.pi / 4),
}

#: (q_min, q_max) in rad — FR3 datasheet
FR3_LIMITS = (
    [-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159],
    [2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159],
)
FR3_QD_MAX = [2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26]      # rad/s
FR3_TORQUE = [87, 87, 87, 87, 12, 12, 12]                    # Nm


@dataclass(frozen=True)
class ArmModel:
    """A non-UR arm, shaped like :class:`~cellsim.core.ur_models.URModel` where the rest of
    the code reads it (name, payload, reach, limits, speeds)."""
    name: str
    family: str
    payload_kg: float
    reach_mm: float
    q_min: List[float]
    q_max: List[float]
    qd_max: List[float]
    chain: dict
    #: a comfortable mid posture: the IK's default seed, and where the spare (7th) degree of
    #: freedom is pulled towards so a straight move doesn't drift the elbow around
    rest: List[float] = field(default_factory=list)
    JOINT_NAMES: tuple = ()

    @property
    def dof(self) -> int:
        return len(self.q_min)


ARM_MODELS: Dict[str, ArmModel] = {
    "FR3": ArmModel(
        name="FR3", family="FR3", payload_kg=3.0, reach_mm=855.0,
        q_min=FR3_LIMITS[0], q_max=FR3_LIMITS[1], qd_max=FR3_QD_MAX, chain=FR3_CHAIN,
        rest=[0.0, -0.3, 0.0, -2.2, 0.0, 2.0, math.pi / 4],
        JOINT_NAMES=("Joint 1", "Joint 2", "Joint 3", "Joint 4", "Joint 5", "Joint 6", "Joint 7"),
    ),
}
