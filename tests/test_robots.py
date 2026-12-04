"""Generated robot models (UR arms, Franka FR3): compile, match the exact kinematics, hold their pose."""
import mujoco
import numpy as np
import pytest

from cellsim.core.kinematics import Kinematics
from cellsim.core.ur_models import get_model
from cellsim.sim.library import ROBOTS


@pytest.mark.parametrize("name", sorted(ROBOTS))
def test_fk_matches_core_within_0_1mm(name):
    entry = ROBOTS[name]
    m = mujoco.MjModel.from_xml_path(str(entry.mjcf))
    d = mujoco.MjData(m)
    kin = Kinematics(get_model(entry.core_model))
    site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tool0")
    rng = np.random.default_rng(0)
    n = entry.dof
    for _ in range(25):
        q = rng.uniform(np.maximum(kin.q_min, -np.pi), np.minimum(kin.q_max, np.pi))
        d.qpos[:n] = q
        mujoco.mj_kinematics(m, d)
        T = kin.tool0(q)
        assert np.linalg.norm(d.site_xpos[site] - T[:3, 3]) < 1e-4
        assert np.allclose(d.site_xmat[site].reshape(3, 3), T[:3, :3], atol=1e-6)


@pytest.mark.parametrize("name", sorted(ROBOTS))
def test_holds_home_pose_under_gravity(name):
    entry = ROBOTS[name]
    spec = mujoco.MjSpec.from_file(str(entry.mjcf))
    for b in spec.bodies:
        b.gravcomp = 1.0
    m = spec.compile()
    d = mujoco.MjData(m)
    n = entry.dof
    d.qpos[:n] = d.ctrl[:n] = entry.home
    for _ in range(1000):          # 2 s
        mujoco.mj_step(m, d)
    assert np.max(np.abs(d.qpos[:n] - entry.home)) < np.radians(0.5)
