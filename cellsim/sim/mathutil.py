"""Small rotation helpers (MuJoCo quaternions are w, x, y, z)."""
from __future__ import annotations

import math

import numpy as np


def rpy_to_quat(rpy) -> np.ndarray:
    """Fixed-axis roll (X), pitch (Y), yaw (Z): R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    r, p, y = (float(a) * 0.5 for a in rpy)
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def quat_mul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_rotate(q, v) -> np.ndarray:
    qv = np.array([0.0, *v])
    qc = np.array([q[0], -q[1], -q[2], -q[3]])
    return quat_mul(quat_mul(q, qv), qc)[1:]


def compose(pos_a, quat_a, pos_b, quat_b) -> tuple[np.ndarray, np.ndarray]:
    """Pose a ∘ pose b."""
    return np.asarray(pos_a) + quat_rotate(quat_a, pos_b), quat_mul(quat_a, quat_b)
