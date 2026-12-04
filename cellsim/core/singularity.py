"""
robot/singularity.py
==================================================================
The three places a UR arm loses a degree of freedom — named, measured,
and explained.

A generic Jacobian conditioning number tells you *that* the arm is in
trouble; it doesn't tell you *which* trouble, and so it can't tell you how
to get out of it. UR arms have exactly three singular families, each with
its own fix, so this module measures each one directly in units an operator
can act on:

    * **wrist**    — joint 5 near 0 (or ±180°) aligns the axes of joints 4
      and 6: they fight over the same rotation and the controller
      protective-stops. Measured as ``|q5|`` in degrees from alignment.
      *Fix: yaw the tool, or grip with a wrist offset so q5 stays away from 0.*

    * **elbow**    — joint 3 near 0 (or ±180°) puts the arm dead straight,
      with no way to move radially. Measured in degrees from straight.
      *Fix: bring the target closer to the base so the arm keeps a bend.*

    * **shoulder** — the wrist centre passing close to the vertical axis
      through joint 1 makes joint 1 have to spin arbitrarily fast. Measured
      as that horizontal distance in millimetres.
      *Fix: route the path away from directly above/below the base.*

The smallest singular value of the Jacobian (``sigma_min``) is kept as a
catch-all for combinations none of the three named tests trips on its own.

Why this matters more for the exported program than for the twin: the twin
interpolates in joint space, where a singularity is merely a slow spot. The
real controller running ``movel`` interpolates in Cartesian space, where the
same pose demands infinite joint speed and faults. A pose the simulation
glides through can stop the real robot.

Other arms (the 7-joint Franka FR3) don't have these three named families —
its spare joint lets it move around most of them — so for those only the
Jacobian margin is measured (``kin.is_ur`` False).

Thresholds are *warnings by default* — a job that grazes a singularity often
still runs — but :class:`SingularityLimits` can promote them to hard
failures for a cell that must never risk a protective stop.
==================================================================
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

WRIST = "wrist"
ELBOW = "elbow"
SHOULDER = "shoulder"
JACOBIAN = "jacobian"

#: Which joint index each named singularity is read from (for reporting).
_JOINT_OF = {WRIST: 4, ELBOW: 2}


# ===========================================================================
#  Limits
# ===========================================================================
@dataclass
class SingularityLimits:
    """How close to each singularity is too close.

    Defaults are deliberately modest — tight enough to catch a genuine
    lock-up, loose enough not to cry wolf on a job that runs fine. They are
    the margins UR's own documentation warns about, expressed in the units
    each one is naturally read in.
    """
    enabled: bool = True
    fail: bool = False          # True ⇒ a breach fails the job like a collision
    wrist_deg: float = 8.0      # |q5| from axis alignment
    elbow_deg: float = 4.0      # from dead straight
    shoulder_mm: float = 120.0  # wrist-centre distance from the J1 axis
    sigma_min: float = 0.03     # catch-all Jacobian margin

    def scaled(self, factor: float) -> "SingularityLimits":
        """The same limits, tightened (<1) or relaxed (>1)."""
        f = max(float(factor), 0.0)
        return SingularityLimits(
            enabled=self.enabled, fail=self.fail,
            wrist_deg=self.wrist_deg * f, elbow_deg=self.elbow_deg * f,
            shoulder_mm=self.shoulder_mm * f, sigma_min=self.sigma_min * f)


@dataclass
class SingularityHit:
    """One sample that came too close to one of the singularities."""
    kind: str
    value: float                # measured margin, in `unit`
    limit: float                # the threshold it broke
    unit: str
    sigma: float = 0.0          # Jacobian margin at the same sample

    def describe(self) -> str:
        """A one-line, actionable explanation — the *type*, the number, the fix."""
        v, l = self.value, self.limit
        if self.kind == WRIST:
            return (f"wrist singularity — joint 5 is {v:.1f}° from aligning "
                    f"joints 4 and 6 (limit {l:.0f}°); yaw the tool or grip with "
                    f"a wrist offset so joint 5 stays away from 0")
        if self.kind == ELBOW:
            return (f"elbow singularity — the arm is {v:.1f}° from dead straight "
                    f"(limit {l:.0f}°); bring the target closer to the base so "
                    f"the elbow keeps a bend")
        if self.kind == SHOULDER:
            return (f"shoulder singularity — the wrist centre is only {v:.0f} mm "
                    f"outside the shoulder-offset cylinder (limit {l:.0f} mm), "
                    f"where joint 1 has to spin arbitrarily fast; route the path "
                    f"further out from the base axis")
        return (f"near-singular posture — Jacobian margin σ={v:.3f} "
                f"(limit {l:.2f}); the arm has little dexterity left here")

    def short(self) -> str:
        unit = self.unit
        return f"{self.kind} ({self.value:.1f}{unit})"


# ===========================================================================
#  Measures
# ===========================================================================
def _wrap_deg(a: float) -> float:
    """Angle folded to [0, 180] degrees."""
    d = abs(np.degrees((float(a) + np.pi) % (2 * np.pi) - np.pi))
    return float(min(d, 180.0 - d))


def wrist_margin(q) -> float:
    """Degrees joint 5 sits away from aligning joints 4 and 6 (0 = singular)."""
    return _wrap_deg(np.asarray(q, float)[4])


def elbow_margin(q) -> float:
    """Degrees the arm sits away from dead straight (0 = singular)."""
    return _wrap_deg(np.asarray(q, float)[2])


_OFFSET_MM: dict = {}


def _shoulder_offset_mm(kin, q0) -> float:
    """The arm's fixed lateral offset from the joint-1 axis, in millimetres.

    A UR's wrist centre never lies *on* the joint-1 axis: the shoulder and
    wrist offsets displace it sideways by a constant (174.2 mm on a UR10e,
    133.3 on a UR5e, 112.4 on a UR3). With ``q1 = 0`` the whole arm plane is the
    base's XZ plane pushed sideways by exactly that amount, whatever the other
    joints do — so one FK evaluation reads it off, and it is cached per model.
    """
    key = getattr(getattr(kin, "model", None), "name", id(kin))
    off = _OFFSET_MM.get(key)
    if off is None:
        probe = np.array([0.0, -1.0, 0.5, 0.2, 1.2, 0.3])
        frames = kin.fk_frames(probe)
        local = frames[0][:3, :3].T @ (frames[5][:3, 3] - frames[0][:3, 3])
        off = abs(float(local[1])) * 1000.0
        _OFFSET_MM[key] = off
    return off


def shoulder_margin(kin, q) -> float:
    """Millimetres the wrist centre sits outside the shoulder-singular cylinder.

    The singularity is *not* the wrist centre reaching the joint-1 axis — it
    physically cannot (see :func:`_shoulder_offset_mm`). It is the wrist centre
    reaching the cylinder of that offset radius around the axis, where joint 1
    becomes indeterminate and has to spin arbitrarily fast. So the margin is the
    horizontal distance **minus** the offset, which reaches 0 exactly where the
    Jacobian does.

    Measured in the *base's own* frame, so it stays correct for a robot on a
    rail, a pedestal, or mounted at an angle — this is about the arm's own
    geometry, not where the cell happens to put it.
    """
    q = np.asarray(q, float)
    frames = kin.fk_frames(q)
    local = frames[0][:3, :3].T @ (frames[5][:3, 3] - frames[0][:3, 3])
    radius_mm = float(np.hypot(local[0], local[1])) * 1000.0
    return max(radius_mm - _shoulder_offset_mm(kin, q), 0.0)


def sigma_min(kin, q) -> float:
    """Smallest singular value of the Jacobian — the catch-all margin."""
    try:
        return float(np.linalg.svd(kin.jacobian(np.asarray(q, float)),
                                   compute_uv=False)[-1])
    except Exception:                                   # noqa: BLE001
        return 0.0


def _named(kin) -> bool:
    """Does this arm have UR's three named singular families?"""
    return getattr(kin, "is_ur", True)


def measure(kin, q) -> dict:
    """Every margin for one configuration, for reporting or plotting."""
    if not _named(kin):
        return {WRIST: np.inf, ELBOW: np.inf, SHOULDER: np.inf, JACOBIAN: sigma_min(kin, q)}
    return {WRIST: wrist_margin(q), ELBOW: elbow_margin(q),
            SHOULDER: shoulder_margin(kin, q), JACOBIAN: sigma_min(kin, q)}


# ===========================================================================
#  Checks
# ===========================================================================
def check(kin, q, limits: Optional[SingularityLimits] = None
          ) -> Optional[SingularityHit]:
    """The worst singularity this configuration breaches, or None if clear.

    Named singularities are tested before the generic Jacobian one, so the
    report names something the operator can act on whenever it can.
    """
    lim = limits or SingularityLimits()
    if not lim.enabled:
        return None
    sig = sigma_min(kin, q)
    if not _named(kin):
        if lim.sigma_min > 0 and sig < lim.sigma_min:
            return SingularityHit(JACOBIAN, sig, lim.sigma_min, "", sig)
        return None

    wr = wrist_margin(q)
    el = elbow_margin(q)
    sh = shoulder_margin(kin, q)
    # rank by how deeply each is breached, so the tightest one is reported
    breaches: List[Tuple[float, SingularityHit]] = []
    if lim.wrist_deg > 0 and wr < lim.wrist_deg:
        breaches.append((wr / lim.wrist_deg,
                         SingularityHit(WRIST, wr, lim.wrist_deg, "°", sig)))
    if lim.elbow_deg > 0 and el < lim.elbow_deg:
        breaches.append((el / lim.elbow_deg,
                         SingularityHit(ELBOW, el, lim.elbow_deg, "°", sig)))
    if lim.shoulder_mm > 0 and sh < lim.shoulder_mm:
        breaches.append((sh / lim.shoulder_mm,
                         SingularityHit(SHOULDER, sh, lim.shoulder_mm, " mm", sig)))
    if breaches:
        breaches.sort(key=lambda b: b[0])
        return breaches[0][1]
    if lim.sigma_min > 0 and sig < lim.sigma_min:
        return SingularityHit(JACOBIAN, sig, lim.sigma_min, "", sig)
    return None


def first_singularity(kin, q_path, limits: Optional[SingularityLimits] = None,
                      stride: int = 1) -> Tuple[int, Optional[SingularityHit]]:
    """Index of the first sample that breaches a limit, with the hit (or -1)."""
    lim = limits or SingularityLimits()
    if not lim.enabled:
        return -1, None
    step = max(1, int(stride))
    for i in range(0, len(q_path), step):
        hit = check(kin, q_path[i], lim)
        if hit is not None:
            return i, hit
    return -1, None


def worst_margins(kin, q_path, stride: int = 1) -> dict:
    """The tightest margin of each kind over a whole path (for a summary line)."""
    step = max(1, int(stride))
    out = {WRIST: np.inf, ELBOW: np.inf, SHOULDER: np.inf, JACOBIAN: np.inf}
    for i in range(0, len(q_path), step):
        m = measure(kin, q_path[i])
        for k, v in m.items():
            out[k] = min(out[k], v)
    return out


def summarise(kin, q_path, stride: int = 1) -> str:
    """One line describing how close a path came to each singularity."""
    if q_path is None or len(q_path) == 0:
        return ""
    m = worst_margins(kin, q_path, stride)
    if not _named(kin):
        return f"closest approach — σ={m[JACOBIAN]:.3f}"
    return (f"closest approach — wrist {m[WRIST]:.0f}°, elbow {m[ELBOW]:.0f}° "
            f"from straight, shoulder {m[SHOULDER]:.0f} mm, σ={m[JACOBIAN]:.3f}")
