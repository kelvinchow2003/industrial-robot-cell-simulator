"""Franka Research 3: a 7-joint arm placed, taught and run like the UR arms."""
import math

import numpy as np
import pytest

from cellsim.core.kinematics import Kinematics, matrix_to_pose
from cellsim.core.ur_models import get_model
from cellsim.session import Session
from cellsim.sim import planner
from cellsim.sim.cell import Cell
from cellsim.sim.commands import CommandError
from cellsim.sim.library import ROBOTS, find_item, resolve_robot


def _cell():
    """FR3 on a table, a bottle beside it on the same table, a second table to place on."""
    s = Session(Cell(name="fr3"))
    run = s.stack.run
    t1 = run("add_object", {"item": "table", "pos": [0, 0, 0]})["id"]
    rob = run("add_object", {"item": "fr3", "on": t1, "pos": [-0.35, 0, 0.75]})["id"]
    part = run("add_object", {"item": "can", "on": t1, "pos": [0.15, 0.15, 0.75]})["id"]
    t2 = run("add_object", {"item": "table", "pos": [-0.2, -0.8, 0]})["id"]
    return s, dict(t1=t1, rob=rob, part=part, t2=t2)


def test_library_and_names():
    assert find_item("fr3").kind == "robot" and find_item("fr3").params == {"model": "FR3"}
    assert "Franka" in find_item("fr3").title
    for name in ("fr3", "FR3", "Franka Research 3", "franka"):
        assert resolve_robot(name) == "FR3"
    e = ROBOTS["FR3"]
    assert e.dof == 7 and e.payload_kg == 3.0 and abs(e.reach_m - 0.855) < 1e-9 and not e.is_ur


def test_ik_round_trip_and_null_space_keeps_the_posture():
    kin = Kinematics(get_model("FR3"))
    home = np.array(ROBOTS["FR3"].home)
    T = kin.forward(home)
    assert T[:3, :3] == pytest.approx(np.diag([1.0, -1.0, -1.0]), abs=1e-6)     # tool straight down
    rng = np.random.default_rng(1)
    for _ in range(30):
        tgt = T.copy()
        tgt[:3, 3] += rng.uniform([-0.15, -0.3, -0.3], [0.2, 0.3, 0.1])
        r = kin.inverse(matrix_to_pose(tgt), q_init=home)
        assert r.success and kin.in_limits(r.q)
        assert np.linalg.norm(kin.forward(r.q)[:3, 3] - tgt[:3, 3]) < 1e-3
        assert abs(r.q[2]) < 0.6          # the spare joint stays near its rest, no wild elbow


def test_pick_and_place_runs_under_physics():
    s, ids = _cell()
    s.stack.run("mount_gripper", {"robot": ids["rob"], "gripper": "robotiq_2f85"})
    res = s.stack.run("generate_pick_place", {"part": ids["part"], "target": ids["t2"], "pos": [-0.1, -0.55]})
    assert res["robot"] == ids["rob"] and len(res["steps"]) == 6
    plan = s.plan(ids["rob"])
    assert plan.level == "ok", [(sp.id, sp.reason) for sp in plan.steps]
    assert plan.q.shape[1] == 7
    rep = s.run_headless()
    assert [e["event"] for e in rep["events"]] == ["grip", "release"] and rep["missed_picks"] == 0
    can = next(p for p in rep["parts"] if p["id"] == ids["part"])
    assert can["pos_mm"][2] == pytest.approx(750, abs=8)            # standing on the second table
    assert can["pos_mm"][:2] == pytest.approx([-100, -550], abs=10)


def test_reach_and_payload_are_the_fr3s():
    s, ids = _cell()
    far = planner.P.pose_matrix([1.4, 0, 0.9], [math.pi, 0, 0])
    r = planner.reach_check(s.cell, ids["rob"], far)
    assert r.level == "bad" and "FR3" in r.reason
    near = planner.P.pose_matrix([0.1, 0.1, 0.95], [math.pi, 0, 0])
    assert planner.reach_check(s.cell, ids["rob"], near).level == "ok"


def test_set_pose_takes_seven_joints_within_range():
    s, ids = _cell()
    q = list(ROBOTS["FR3"].home)
    s.stack.run("set_robot_pose", {"robot": ids["rob"], "q": q})
    with pytest.raises(CommandError, match="7 joint angles"):
        s.stack.run("set_robot_pose", {"robot": ids["rob"], "q": q[:6]})
    with pytest.raises(CommandError, match="Joint 4"):
        s.stack.run("set_robot_pose", {"robot": ids["rob"], "q": q[:3] + [0.5] + q[4:]})


def test_switching_model_drops_a_pose_of_the_wrong_size():
    s, ids = _cell()
    s.stack.run("set_robot_pose", {"robot": ids["rob"], "q": list(ROBOTS["FR3"].home)})
    s.stack.run("set_params", {"id": ids["rob"], "params": {"model": "ur5e"}})
    assert "q" not in s.cell.get(ids["rob"]).params
    assert planner.start_q(s.cell, ids["rob"]).shape == (6,)


def test_urscript_is_refused_with_a_reason():
    s, ids = _cell()
    with pytest.raises(ValueError, match="Universal Robots"):
        planner.to_urscript(s.cell, ids["rob"])
