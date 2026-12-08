"""Picking moving parts (PLAN §19): the scenes, the free-running belt, the catch gripper, depth-only
perception, the Kalman tracker, live runs on a belt and in the air, the card and the API."""
import math

import mujoco
import numpy as np
import pytest

from cellsim.api.backends import HeadlessBackend
from cellsim.session import Session
from cellsim.sim import grippers as G
from cellsim.sim import scenes, tracking as TR

BELT_SEED = 0
FALL_SEED = 1


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))


def test_scenes_are_reproducible_and_come_with_a_card():
    for motion in TR.MOTIONS:
        a, b = TR.build(3, motion), scenes.build("moving", 3, motion)
        assert a.cell.to_dict() == b.cell.to_dict() and a.task == b.task
        t = a.task
        (st,) = a.cell.programs[t["robot"]]["steps"]
        assert st["type"] == "track_pick" and st["motion"] == motion
        assert TR.check(a.cell, t["robot"], st) is None
        assert Session(a.cell).plan(t["robot"]).level in ("ok", "warn")
        times = [l["t"] for l in t["launches"]]
        assert times == sorted(times) and len(times) == len(t["parts"])
        want = "jaw" if motion in ("belt", "roll") else "catch_jaw"
        assert G.of_robot(a.cell.get(t["robot"]).params).key == want
    with pytest.raises(ValueError, match="motion"):
        TR.build(0, "teleport")
    with pytest.raises(ValueError, match="how they move"):
        scenes.build("moving", 0, "can")


def test_the_card_says_what_is_missing():
    sc = TR.build(0, "fall")
    rid = sc.task["robot"]
    st = sc.cell.programs[rid]["steps"][0]
    sc.cell.get(rid).params["gripper"] = {"key": "jaw", "mode": "contact"}
    assert "Catch gripper" in TR.check(sc.cell, rid, st)
    sc.cell.get(rid).params["gripper"] = {"key": "vacuum_cup", "mode": "contact"}
    assert "jaw" in TR.check(sc.cell, rid, st)
    belt = TR.build(0, "belt")
    st = belt.cell.programs[belt.task["robot"]]["steps"][0]
    belt.cell.get(belt.task["conveyor"]).params["free"] = False
    assert "end stop" in TR.check(belt.cell, belt.task["robot"], st)


def test_free_belt_and_catch_gripper_geometry():
    sc = TR.build(0, "belt")
    s = Session(sc.cell)
    m = s.engine.model
    conv = sc.task["conveyor"]
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{conv}/stop") < 0       # no end stop
    fall = Session(TR.build(0, "fall").cell)
    rid = next(iter(fall.engine.info.robot_joints))
    gr = fall.engine._grip[rid]
    assert len(gr["fingers"]) == 2 and len(gr["touch"]) >= 3                      # two fingers + the palm


def test_a_part_rides_the_free_belt_at_its_angle_and_runs_off_the_end():
    sc = TR.build(BELT_SEED, "belt", count=1)
    ep = TR.Episode(sc)
    ep._behaviour = iter(())                       # the arm stays out of it
    l = ep.launches[0]
    eng = ep.eng
    eng.step(l["t"] + 1.5, control=ep._control)
    c, v, yaw, _ = ep.truth(l["part"])
    q = np.array(l["quat"])
    yaw0 = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    assert abs(v[1] - sc.task["belt_speed"]) < 0.02 and abs(v[0]) < 0.01       # belt speed, no drift sideways
    assert abs(math.remainder(yaw - yaw0, math.pi)) < math.radians(3)           # not squared up by guides
    eng.step(3.5 / sc.task["belt_speed"], control=ep._control)
    assert l["part"] in eng.taken_away()                                        # off the end: reject bin


def test_depth_perception_measures_a_part_on_the_belt():
    sc = TR.build(BELT_SEED, "belt", count=1)
    ep = TR.Episode(sc, noise_mm=1.5)
    ep._behaviour = iter(())
    l = ep.launches[0]
    eng = ep.eng
    eng.step(l["t"] + 0.95 / sc.task["belt_speed"], control=ep._control)       # well inside the camera's view
    c, v, yaw, _ = ep.truth(l["part"])
    dets = ep.percep.frame()
    (d,) = [d for d in dets if np.linalg.norm(d.centre - c) < 0.05]
    assert d.product == l["product"]
    assert np.linalg.norm(d.centre - c) < 0.006
    pr = ep.prod[d.product]
    if pr.period:
        assert abs(math.degrees(TR._wrap(d.yaw - yaw, pr.period))) < 3
    # ...and the tracker has its velocity
    tr = next(tr for tr in ep.tracker.tracks if np.linalg.norm(tr.state_at(eng.time)[0] - c) < 0.05)
    assert tr.converged and not tr.flying
    assert np.linalg.norm(tr.state_at(eng.time)[1] - v) < 0.02


def test_kalman_track_follows_a_ballistic_flight():
    pr = TR.Product("can", "cylinder", (0.06, 0.06, 0.11), 0.3, (1, 0, 0))
    rng = np.random.default_rng(0)
    p0, v0, g = np.array([0.7, 0, 2.3]), np.array([0.3, -0.2, 0.8]), np.array([0, 0, -9.81])
    tr = None
    for k in range(30):
        t = k / 60
        p = p0 + v0 * t + 0.5 * g * t * t
        d = TR.Detection(t, p + rng.normal(0, 0.003, 3), None, "can", 0, 100, 0)
        tr = TR.Track(d, pr, [(0.0, None)]) if tr is None else (tr.update(d) or tr)
    assert tr.flying and tr.converged
    pe, ve = tr.state_at(0.45)                       # predicted ahead: where the catch would be
    p, v = p0 + v0 * 0.45 + 0.5 * g * 0.45 ** 2, v0 + g * 0.45
    assert np.linalg.norm(pe - p) < 0.01 and np.linalg.norm(ve - v) < 0.05


def test_launched_parts_keep_their_spin():
    """Regression: a sleeping body given a velocity woke up tumbling (MuJoCo restores a stale velocity)."""
    sc = TR.build(FALL_SEED, "fall", count=1)
    ep = TR.Episode(sc)
    ep._behaviour = iter(())
    l = ep.launches[0]
    eng = ep.eng
    eng.step(l["t"] + 0.1, control=ep._control)
    _, _, _, w = ep.truth(l["part"])
    assert abs(w - l["spin"][2]) < 0.3


def test_picks_parts_off_a_moving_belt():
    res = TR.run(BELT_SEED, "belt", count=2)
    assert res.placed >= 1, res.to_dict()
    for p in res.parts:
        if p.outcome == "placed":
            assert p.err["at_commit"]["pos_mm"] < 10 and p.err["at_commit"]["vel_mm_s"] < 30
            assert p.err["placed_off_square_deg"] < 8


def test_catches_a_falling_part():
    res = TR.run(FALL_SEED, "fall", count=1)
    (p,) = res.parts
    assert p.outcome == "placed", res.to_dict()
    assert p.err["at_commit"]["pos_mm"] < 10 and p.err["at_commit"]["vel_mm_s"] < 60
    assert res.tracking["pos_mm"]["median"] < 6


def test_sphere_fit_finds_a_ball_from_its_visible_cap():
    """The camera sees only the upper cap of a ball, with depth noise: the free (Kåsa) fit gives the
    radius — which ball it is — and the known-radius Gauss-Newton fit the centre."""
    rng = np.random.default_rng(1)
    c, r = np.array([0.9, -0.3, 0.79]), 0.04
    th = rng.uniform(0, 2 * np.pi, 200)
    el = rng.uniform(0.15, np.pi / 2, 200)               # the cap above ~10 mm over the table
    pts = c + r * np.column_stack([np.cos(el) * np.cos(th), np.cos(el) * np.sin(th), np.sin(el)])
    pts = pts + rng.normal(0, 0.0015, pts.shape)
    c0, R = TR.fit_sphere(pts)
    assert abs(R - r) < 0.006
    ce, rms = TR.fit_sphere_r(pts, c0, r)
    assert np.linalg.norm(ce - c) < 0.0015 and rms < 0.003
    balls = [TR.Product("ball", "sphere", (0.08,) * 3, 0.1, (1, 1, 0)),
             TR.Product("softball", "sphere", (0.094,) * 3, 0.15, (0, 1, 0))]
    assert TR._ball(pts, balls)[1].key == "ball"


def test_a_ball_rolls_and_slows_as_the_physics_says():
    """MuJoCo's ball (condim 6, rolling resistance μ_r) slows at a = 5/7·μ_r·g/r, rolling without slipping."""
    sc = TR.build(0, "roll", count=1)
    ep = TR.Episode(sc)
    ep._behaviour = iter(())
    l = ep.launches[0]
    r = sc.cell.get(l["part"]).params["size"][0] / 2
    ep.eng.step(l["t"] + 0.2, control=ep._control)
    (c1, v1, _, _), t1 = ep.truth(l["part"]), ep.eng.time
    ep.eng.step(1.0, control=ep._control)
    (c2, v2, _, _), t2 = ep.truth(l["part"]), ep.eng.time
    s1, s2 = np.linalg.norm(v1[:2]), np.linalg.norm(v2[:2])
    a_th = TR.roll_decel(l["mu_roll"], r)
    # launched rolling (no skid): just the rolling-resistance slow-down since the launch
    assert abs(s1 - (np.linalg.norm(l["vel"][:2]) - a_th * (t1 - l["t"]))) < 0.02
    a = (s1 - s2) / (t2 - t1)
    assert abs(a - a_th) < 0.03
    assert abs(c2[2] - (sc.task["surface_top"] + r)) < 0.004       # on the table, not bouncing


def _roll_alone(sc, seconds):
    """The scene's first ball launched with the robot standing still; its true path (t, centre, velocity)."""
    ep = TR.Episode(sc)
    ep._behaviour = iter(())
    pid = ep.launches[0]["part"]
    ep.eng.step(ep.launches[0]["t"] + 0.05, control=ep._control)
    out = []
    for _ in range(int(seconds / 0.05)):
        ep.eng.step(0.05, control=ep._control)
        c, v, _, _ = ep.truth(pid)
        out.append((ep.eng.time, c.copy(), v.copy()))
    return ep, out


def test_a_tilted_table_curves_the_ball_downhill_as_the_launcher_aimed():
    """Tilt 0.6° (down towards +x): aimed up the slope, the ball curves down it and stops about where the
    launcher's own model said (roll_path); the robot isn't told."""
    sc = TR.build(0, "roll", count=1, tilt=0.6)
    top = sc.cell.get(sc.task["surface"]).params
    assert top["tilt"] == 0.6 and "rail" not in top
    l = sc.task["launches"][0]
    ep, path = _roll_alone(sc, 6.0)
    vx = [v[0] for _, _, v in path if np.linalg.norm(v[:2]) > 0.05]
    assert vx[-1] - vx[0] > 0.05                        # the sideways velocity grows downhill: a curve
    r = sc.cell.get(l["part"]).params["size"][0] / 2
    a_rr = TR.roll_decel(l["mu_roll"], r)
    ang = math.atan2(l["vel"][0], l["vel"][1])
    rest = TR.roll_path(l["pos"][0], ang, np.linalg.norm(l["vel"][:2]), a_rr, TR.roll_slope_acc(0.6))[-1]
    # it comes (almost) to rest: the slope is below its rolling resistance. MuJoCo's soft rolling friction
    # lets it creep on down the slope at ~1 cm/s (a real ball would stop) — see ROLL_TILT_MAX
    t_stop = next(t for t, _, v in path if np.linalg.norm(v[:2]) < 0.02)
    assert np.linalg.norm(path[-1][2][:2]) < 0.015
    c_stop = next(c for t, c, _ in path if t >= t_stop)
    assert abs(c_stop[0] - rest[0]) < 0.06


def test_a_ball_bounces_off_the_rail_back_into_reach():
    sc = TR.build(0, "roll", count=1, rail=True)
    rail_x = sc.task["rail"]["x"]
    ep, path = _roll_alone(sc, 6.0)
    vx = np.array([v[0] for _, _, v in path])
    assert vx.max() > 0.08 and vx.min() < -0.05         # towards the rail, then back off it
    r = sc.cell.get(sc.task["parts"][0]).params["size"][0] / 2
    c = path[-1][1]
    assert c[0] < rail_x - r - 0.03 and np.hypot(c[0], c[1]) < 1.2     # at rest clear of the rail, in reach


def test_tilt_and_rail_only_for_rolling_balls():
    with pytest.raises(ValueError):
        TR.build(0, "belt", tilt=0.5)
    with pytest.raises(ValueError):
        TR.build(0, "roll", rolling="bottle", rail=True)
    with pytest.raises(ValueError):
        TR.build(0, "roll", tilt=2.0)
    a, b = TR.build(3, "roll", count=2), TR.build(3, "roll", count=2, tilt=0.0, rail=False)
    assert a.task["launches"] == b.task["launches"]     # without them: the scene as before


def test_roll_launch_set_by_hand():
    """roll_speed / roll_decel / roll_distance replace the random draws; any two fix the third, and the
    rest of the scene (its random draws) stays as it was."""
    base = TR.build(3, "roll", count=3)
    sc = TR.build(3, "roll", count=3, roll_speed=0.7, roll_decel=0.15)
    for l in sc.task["launches"]:
        r = sc.cell.get(l["part"]).params["size"][0] / 2
        assert abs(np.linalg.norm(l["vel"][:2]) - 0.7) < 1e-9
        assert abs(TR.roll_decel(l["mu_roll"], r) - 0.15) < 1e-3
    assert [l["pos"][1] for l in sc.task["launches"]] == [l["pos"][1] for l in base.task["launches"]]
    assert [l["t"] for l in sc.task["launches"]] == [l["t"] for l in base.task["launches"]]
    sc = TR.build(3, "roll", count=2, roll_speed=0.6, roll_distance=1.2)      # → a = v²/2d = 0.15
    for l in sc.task["launches"]:
        r = sc.cell.get(l["part"]).params["size"][0] / 2
        assert abs(TR.roll_decel(l["mu_roll"], r) - 0.15) < 1e-3
    sc = TR.build(3, "roll", count=2, roll_decel=0.2, roll_distance=1.0)      # → v = √(2·a·d)
    for l in sc.task["launches"]:
        assert abs(np.linalg.norm(l["vel"][:2]) - math.sqrt(0.4)) < 2e-3
    for bad in ({"roll_speed": 0.5, "roll_decel": 0.1, "roll_distance": 1.0}, {"roll_speed": 9.0},
                {"roll_speed": 3.0, "roll_distance": 0.2}):               # all three; too fast; a = 22.5 m/s²
        with pytest.raises(ValueError):
            TR.build(3, "roll", **bad)
    with pytest.raises(ValueError):
        TR.build(3, "belt", roll_speed=0.5)
    with pytest.raises(ValueError):                                         # too weak to hold it on the slope
        TR.build(3, "roll", tilt=0.8, roll_decel=0.1)


def test_a_hand_set_ball_rolls_as_set():
    """Physics check: launched at 0.6 m/s with 0.15 m/s² set, MuJoCo's ball stops about d = v²/2a away."""
    sc = TR.build(0, "roll", count=1, roll_speed=0.6, roll_decel=0.15)
    l = sc.task["launches"][0]
    ep, path = _roll_alone(sc, 6.0)
    t_stop, c_stop = next((t, c) for t, c, v in path if t > l["t"] + 0.3 and np.linalg.norm(v[:2]) < 0.02)
    start = np.array(l["pos"][:2])
    assert abs(np.linalg.norm(c_stop[:2] - start) - 0.6 ** 2 / (2 * 0.15)) < 0.15


def test_roll_track_learns_the_deceleration_and_predicts_where_it_stops():
    pr = TR.Product("ball", "sphere", (0.08,) * 3, 0.1, (1, 1, 0))
    rng = np.random.default_rng(0)
    p0, u, s0, a = np.array([0.9, -1.0, 0.79]), np.array([0.1, 1.0, 0]) / np.hypot(0.1, 1), 0.8, 0.22
    tr = None
    for k in range(40):
        t = k / 60
        p = p0 + u * (s0 * t - 0.5 * a * t * t)
        d = TR.Detection(t, p + rng.normal(0, 0.0007, 3), None, "ball", 0, 150, 0)
        tr = TR.RollTrack(d, pr, [(0.75, None)]) if tr is None else (tr.update(d) or tr)
    assert not tr.flying and tr.converged
    decel = -float(tr.x[6:9] @ u)
    assert abs(decel - a) < 0.06
    rest = p0 + u * s0 ** 2 / (2 * a)
    pe, ve = tr.state_at(10.0)                                   # long after it stopped: at rest, not rolling back
    assert np.linalg.norm(ve) == 0 and np.linalg.norm(pe - rest) < 0.12


def test_a_camera_on_the_robot_base_sees_the_rolling_ball():
    """The tracking camera on a mast fixed to the robot's pedestal (no gantry): it looks out over the table at
    an angle, sees the ball from where it's launched, and the sphere fit still finds its centre."""
    sc = TR.build(100, "roll", count=1, camera="base")
    cam = sc.cell.get(sc.task["camera"])
    ped = next(o for o in sc.cell.objects.values() if o.kind == "pedestal")
    assert np.hypot(*(np.array(cam.pose.pos[:2]) - ped.pose.pos[:2])) < 0.25 and sc.task["camera_mount"] == "base"
    ep = TR.Episode(sc)
    ep._behaviour = iter(())
    l = ep.launches[0]
    ep.eng.step(l["t"] + 0.05, control=ep._control)
    errs = []
    while ep.eng.time < l["t"] + 2.0:
        ep.eng.step(1 / 60, control=ep._control)
        dets = ep.percep.frame()
        c = ep.truth(l["part"])[0]
        if dets:
            errs.append(min(np.linalg.norm(d.centre - c) for d in dets))
    assert len(errs) > 80 and np.median(errs) < 0.004            # (of ~117 frames: the arm hides it in some)
    assert TR.build(100, "roll", count=1).task["camera_mount"] == "overhead"     # the default is unchanged


def test_picks_up_rolling_balls():
    res = TR.run(0, "roll", count=2)
    assert res.placed >= 1, res.to_dict()
    for p in res.parts:
        if p.outcome == "placed":
            assert p.err["at_commit"]["pos_mm"] < 10 and p.err["at_grasp"]["pos_mm"] < 20


def test_api_and_mcp_methods():
    b = HeadlessBackend()
    with pytest.raises(Exception, match="moving"):
        b.call("moving_status", {})
    b.call("execute", {"command": "random_scene", "args": {"template": "moving", "seed": FALL_SEED, "family": "fall"}})
    prog = b.call("get_program", {})
    (step,) = [st for r in prog["programs"] for st in r["steps"]]
    assert step["type"] == "track_pick" and step["motion"] == "fall" and step["status"] != "bad"
    rep = b.call("run_program", {"seconds": 3})
    st = rep["moving_parts"]
    assert st["launched"] >= 1 and "outcomes" in st
    live = b.call("moving_status", {})
    assert live["motion"] == "fall"
    for tr in live["tracks"]:
        assert set(tr) >= {"pos_mm", "vel_mm_s", "in_flight", "locked_on"}


def test_a_bottle_rolls_on_its_side_and_slows_as_the_physics_says():
    """A full bottle rolled on its side is a solid cylinder: it rolls straight and slows at a = 2/3·μ_r·g/r."""
    sc = TR.build(0, "roll", count=1, rolling="bottle")
    ep = TR.Episode(sc)
    ep._behaviour = iter(())
    l = ep.launches[0]
    r = sc.cell.get(l["part"]).params["size"][0] / 2
    ep.eng.step(l["t"] + 0.2, control=ep._control)
    (c1, v1, _, _), t1 = ep.truth(l["part"]), ep.eng.time
    ep.eng.step(1.0, control=ep._control)
    (c2, v2, _, _), t2 = ep.truth(l["part"]), ep.eng.time
    a = (np.linalg.norm(v1[:2]) - np.linalg.norm(v2[:2])) / (t2 - t1)
    assert abs(a - TR.roll_decel(l["mu_roll"], r, "bottle")) < 0.03
    turn = math.degrees(abs(math.atan2(v2[1], v2[0]) - math.atan2(v1[1], v1[0])))
    assert turn < 2.0                                               # straight
    assert abs(c2[2] - (sc.task["surface_top"] + r)) < 0.003        # on its side, on the table


def test_lying_bottle_fit_finds_axis_centre_and_product():
    """Depth points on the visible half of a lying bottle (body + narrower neck): the axis from the blob's long
    direction, the axis line from a known-radius circle fit on the body's top, the centre of mass from the base end."""
    rng = np.random.default_rng(3)
    r, L = 0.033, 0.205
    ax = np.array([math.cos(0.4), math.sin(0.4), 0.0])
    n = np.array([-ax[1], ax[0], 0.0])
    c = np.array([0.9, -0.2, 0.75 + r])
    pts = []
    for s in np.arange(-L / 2, L / 2, 0.004):
        rr = r if s < -L / 2 + 0.68 * L else 0.012               # body, then a thin neck
        for th in np.linspace(-1.2, 1.2, 14):
            pts.append(c + ax * s + n * rr * math.sin(th) + [0, 0, rr * math.cos(th) - (r - rr) * 0])
    pw = np.array(pts) + rng.normal(0, 0.0015, (len(pts), 3))
    prods = [TR.Product("water", "bottle", (0.066, 0.066, 0.205), 0.5, (0, 0, 1)),
             TR.Product("juice", "bottle", (0.081, 0.081, 0.26), 1.0, (1, 0.5, 0))]
    ce, pr, axe = TR._lying_bottle(pw, prods, [(0.75, None)])
    assert pr.key == "water"
    com = c + ax * (-L / 2 + TR.BOTTLE_BODY / 2 * L)          # the body's middle: the centre of mass
    assert np.linalg.norm(ce - com) < 0.006
    assert abs(abs(float(axe @ ax)) - 1) < 1e-3


def test_picks_up_rolling_bottles():
    res = TR.run(0, "roll", count=2, rolling="bottle")
    assert res.placed >= 1, res.to_dict()


# --------------------------------------------------------------------------- colour-only sensing
def test_ball_outline_rays_give_its_centre_on_the_plane():
    """A sphere's outline, seen from a calibrated camera, is a cone of rays each passing at exactly r from the
    centre. With the centre on the plane one radius above the table, fitting those rays recovers it."""
    from cellsim.sim import color_track as CT
    o = np.array([0.1, -0.2, 1.75])
    r, c = 0.038, np.array([0.95, -0.4, 0.75 + 0.038])
    ax = (c - o) / np.linalg.norm(c - o)
    half = math.asin(r / np.linalg.norm(c - o))                       # the outline cone's half-angle
    e1 = np.cross(ax, [0, 0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax, e1)
    phis = np.linspace(0, 2 * math.pi, 60, endpoint=False)[:40]       # a third of the outline hidden
    D = np.array([math.cos(half) * ax + math.sin(half) * (math.cos(p) * e1 + math.sin(p) * e2) for p in phis])
    D += np.random.default_rng(0).normal(0, 2e-4, D.shape)            # ~0.3 px of edge noise
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    ce, rms = CT.fit_ball_on_plane(o, D, r, c[2], c[:2] + [0.03, -0.02])
    assert np.linalg.norm(ce - c) < 0.002 and rms < 0.001


def test_colour_sensing_is_refused_for_parts_in_the_air():
    assert TR.sensing_problem("roll", "color") is None and TR.sensing_problem("belt", "color") is None
    assert "depth" in TR.sensing_problem("fall", "color") and "depth" in TR.sensing_problem("throw", "color")
    assert TR.sensing_problem("roll", "sonar") and TR.sensing_problem("roll", "color", "webcam")
    with pytest.raises(ValueError, match="air"):
        TR.build(FALL_SEED, "fall", sensing="color")


def test_card_switches_between_depth_and_colour():
    b = HeadlessBackend()
    b.call("execute", {"command": "random_scene", "args": {"template": "moving", "seed": 0, "family": "roll",
                                                          "sensing": "color"}})
    (step,) = [st for r in b.call("get_program", {})["programs"] for st in r["steps"]]
    assert step["sensing"] == "color" and step["color_source"] == "sharp" and step["status"] != "bad"
    b.call("execute", {"command": "update_step", "args": {"step": step["step"], "sensing": "depth"}})
    (step,) = [st for r in b.call("get_program", {})["programs"] for st in r["steps"]]
    assert step["sensing"] == "depth"
    b.call("execute", {"command": "random_scene", "args": {"template": "moving", "seed": FALL_SEED,
                                                          "family": "fall"}})
    (step,) = [st for r in b.call("get_program", {})["programs"] for st in r["steps"]]
    with pytest.raises(Exception, match="depth camera"):
        b.call("execute", {"command": "update_step", "args": {"step": step["step"], "sensing": "color"}})


def test_colour_camera_alone_locates_the_rolling_ball():
    """No depth: the ball is found in the colour image (its hue), its centre from its outline's rays and the
    table it rolls on. Within a few millimetres, as good as the depth camera's sphere fit."""
    sc = TR.build(100, "roll", count=1, sensing="color")
    assert sc.task["sensing"] == "color"
    ep = TR.Episode(sc)
    ep._behaviour = iter(())
    l = ep.launches[0]
    ep.eng.step(l["t"] + 0.05, control=ep._control)
    errs, covs = [], []
    while ep.eng.time < l["t"] + 1.5:
        ep.eng.step(1 / 60, control=ep._control)
        dets = ep.percep.frame()
        c = ep.truth(l["part"])[0]
        if dets:
            d = min(dets, key=lambda d: np.linalg.norm(d.centre - c))
            assert d.product == l["product"] and d.cov is not None
            errs.append(np.linalg.norm(d.centre - c))
            covs.append(d.cov)
    assert len(errs) > 50 and np.median(errs) < 0.003, (len(errs), np.median(errs))
    # its uncertainty is a few mm, and longer along the line of sight than across it
    w = np.linalg.eigvalsh(covs[0][:2, :2])
    assert 0.0005 < math.sqrt(w[0]) <= math.sqrt(w[1]) < 0.01
