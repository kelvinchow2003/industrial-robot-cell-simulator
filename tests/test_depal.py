"""Depalletizing with recovery: the scene, the outfeed, the closed loop, knocks, restacking, the card,
recording, training samples and the API."""
import math

import numpy as np
import pytest

from cellsim.api.backends import HeadlessBackend
from cellsim.session import Session
from cellsim.sim import depal, program as P, scenes
from cellsim.sim import datasets as D
from cellsim.train import data

SEED = 16                  # 2 layers of 4 boxes: the quickest scene


@pytest.fixture(autouse=True)
def _data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))


def test_scenes_are_reproducible_and_come_with_a_card():
    a, b = depal.build(SEED), scenes.build("depalletize", SEED, "box")
    assert a.cell.to_dict() == b.cell.to_dict() and a.task == b.task
    t = a.task
    assert len(t["boxes"]) == len(t["slots"]) >= 4 and t["mode"] in depal.MODES and t["knock"]["kind"] in depal.KNOCKS
    rid = t["robot"]
    (st,) = a.cell.programs[rid]["steps"]
    assert st["type"] == "depalletize" and st["pallet"] == t["pallet"] and st["outfeed"] == t["conveyor"]
    assert depal.check(a.cell, rid, st) is None
    assert Session(a.cell).plan(rid).level == "ok"
    sizes = {tuple(round(v, 4) for v in a.cell.get(bx).params["size"]) for bx in t["boxes"]}
    assert len(sizes) == 1                                      # one box size per scene …
    other = depal.build(SEED + 1).task["box_size"]
    assert other != t["box_size"]                               # … varied between scenes
    with pytest.raises(ValueError, match="mode"):
        depal.build(SEED, mode="juggle")


def test_the_card_reads_any_cell():
    sc = depal.build(SEED, "continue", "none")
    rid, cell = sc.task["robot"], sc.cell
    st = cell.programs[rid]["steps"][0]
    task = depal.task_from_cell(cell, rid, st)
    assert sorted(task["boxes"]) == sorted(sc.task["boxes"]) and len(task["slots"]) == len(sc.task["slots"])
    assert {s["layer"] for s in task["slots"]} == {s["layer"] for s in sc.task["slots"]}
    assert "boxes" in P.depal_summary(cell, st)
    # problems are explained
    cell.get(task["boxes"][0]).params["size"] = [0.2, 0.2, 0.2]
    assert "one size" in depal.check(cell, rid, st)
    sc = depal.build(SEED, "continue", "none")
    st = sc.cell.programs[rid]["steps"][0]
    sc.cell.get(rid).params["gripper"] = {"key": "robotiq_2f85", "mode": "contact"}
    assert "vacuum" in depal.check(sc.cell, rid, dict(st))
    assert "camera" not in (depal.check(sc.cell, rid, {**st, "planner": "teacher"}) or "")


def test_the_outfeed_takes_boxes_away_even_lying_on_a_side():
    sc = depal.build(SEED, "continue", "none")
    s = Session(sc.cell)
    eng, task = s.engine, sc.task
    conv = sc.cell.get(task["conveyor"])
    Tc = P.object_frame(conv)
    h = float(conv.params["size"][2])
    upright, on_side = task["boxes"][-1], task["boxes"][-2]
    l, w, bh = task["box_size"]
    for pid, at, roll in ((upright, -0.6, 0.0), (on_side, 0.0, math.pi / 2)):
        p = Tc @ np.array([at, 0, 0, 1.0])
        lift = (w / 2 if roll else 0.0) + 0.005
        o = sc.cell.get(pid)
        o.pose.pos = [float(p[0]), float(p[1]), h + lift]
        o.pose.rpy = [roll, 0.0, float(conv.pose.rpy[2])]
    eng.sync_poses()
    eng.step(0.5)
    assert depal._on_belt(eng, on_side), "a box on its side counts as on the belt"
    eng.step(8.0)
    assert set(eng.taken_away()) == {upright, on_side}
    gone = depal.boxes(eng, task)
    assert gone[upright].gone and gone[on_side].gone
    eng.reset()                                              # a reset brings them back
    assert eng.taken_away() == []
    assert np.allclose(eng.object_world_pose(upright)[0], sc.cell.get(upright).pose.pos, atol=1e-6)


def test_slots_and_free_places():
    sc = depal.build(SEED, "restack", "none")
    s = Session(sc.cell)
    eng, task = s.engine, sc.task
    depal.settle(eng, 1.0)
    bs = depal.boxes(eng, task)
    assert all(depal.slot_of(b, task) is not None for b in bs.values())
    assert depal.free_slot(bs, task) is None
    # take a top-layer box off (park it on the floor beside the pallet): its place is free again
    top = max(task["slots"], key=lambda sl: sl["layer"])
    who = next(b for b in bs.values() if depal.slot_of(b, task) == task["slots"].index(top))
    o = sc.cell.get(who.id)
    o.pose.pos = [o.pose.pos[0], o.pose.pos[1] + 1.3, 0.0]
    eng.sync_poses()
    bs = depal.boxes(eng, task)
    i = depal.free_slot(bs, task, exclude=who.id)
    assert i is not None and task["slots"][i]["layer"] == top["layer"]
    # the teacher puts a fallen box that lies flat back in its place (restack) …
    g = depal.candidates(eng, task, "restack")[0]
    assert g.box == who.id and g.to == "slot"
    # … and in continue mode it goes to the outfeed, the highest box first
    g = depal.candidates(eng, task, "continue")[0]
    assert g.to == "conveyor" and g.box != who.id


def test_the_teacher_clears_boxes_and_the_loop_survives_a_knock():
    sc = depal.build(SEED, "continue", "none")
    ep = depal.Episode(sc)
    res = ep.run(max_picks=3)
    assert res.picks().get("success", 0) >= 2, res.to_dict()
    bs = depal.boxes(ep.eng, sc.task)
    assert sum(1 for b in bs.values() if b.gone or depal._on_belt(ep.eng, b.id)) >= 2
    # a knock while it works: the boxes move, the next look sees them where they are
    before = {b.id: b.origin.copy() for b in depal.boxes(ep.eng, sc.task).values()}
    ep.request_knock(speed=1.4, angle=math.pi / 2, from_layer=0)
    for _ in ep._settle(4.0):
        pass
    assert len(ep.knocks) == 1 and ep.knocks[0]
    moved = [k for k, v in before.items() if np.linalg.norm(depal.boxes(ep.eng, sc.task)[k].origin - v) > 0.05]
    assert moved
    g = depal.teacher(ep.eng, sc.task, kin_check=ep._teacher_ok)
    assert g is not None and np.allclose(g.point[:2], depal.boxes(ep.eng, sc.task)[g.box].up_face()[0][:2], atol=0.15)


def test_a_model_chooser_points_and_depth_gives_the_face(monkeypatch):
    from cellsim.sim import vision
    sc = depal.build(SEED, "continue", "none")
    ep = depal.Episode(sc)
    g0 = depal.teacher(ep.eng, sc.task, kin_check=ep.reachable)
    w, h = ep.size
    fr = vision.capture(ep.eng, sc.task["camera"], w, h)
    px, ok = vision.project(ep.eng, ep.cams["top"], [g0.point], w, h)
    assert ok[0]
    oracle = lambda rgb, text: (px[0, 0] / w, px[0, 1] / h)          # noqa: E731
    g = depal.model_chooser(oracle)(ep)
    assert g.box == g0.box
    assert np.linalg.norm(g.point - g0.point) < 0.03 and g.normal @ g0.normal > 0.98
    n = depal.plane_normal(fr, px[0, 0], px[0, 1])
    assert n is not None and n[2] > 0.98
    # pointing near the box's edge: the cup still goes to the middle of its face (segmentation), unless refine=False
    b = depal.boxes(ep.eng, sc.task)[g0.box]
    c, _, _ = b.up_face()
    off = c + np.array([0.04, 0.04, 0.0])
    po, ok = vision.project(ep.eng, ep.cams["top"], [off], w, h)
    near_edge = lambda rgb, text: (po[0, 0] / w, po[0, 1] / h)       # noqa: E731
    g = depal.model_chooser(near_edge)(ep)
    assert g.box == g0.box and np.linalg.norm(g.point[:2] - c[:2]) < 0.015
    g = depal.model_chooser(near_edge, refine=False)(ep)
    assert np.linalg.norm(g.point[:2] - c[:2]) > 0.04


def test_recording_labels_every_pick_and_training_uses_them(tmp_path):
    D.generate("dp", episodes=1, template="depalletize", family="box", seed=SEED, fps=5, size=(160, 120),
               cameras=("top",))
    info, eps = D.load("dp")
    (e,) = eps
    looks = e["labels"]["top"]["looks"]
    assert looks and e["template"] == "depalletize" and e["tasks"][0] in depal.INSTRUCTIONS.values()
    assert all(0 <= lk["frame"] < e["length"] for lk in looks)
    ok = [lk for lk in looks if lk["outcome"] == "success" and lk["uv"]]
    eps_, S, A, E = data.episodes_table("dp")
    pp = data.PickPointSamples.build("dp", eps_, A, E)
    assert len(pp) == len(ok) and np.all((pp.uv > 0) & (pp.uv < 1))
    frames = data.frames("dp", "top", (80, 60))
    assert frames.shape[0] == e["length"]


def test_a_session_runs_the_card_live_and_takes_knocks():
    sc = depal.build(SEED, "continue", "none")
    s = Session(sc.cell)
    s.start_run()
    assert s.live is not None and s.playing
    for _ in range(150):                      # 15 s of wall time at 1×
        s.tick(0.1)
    st = s.live.status()
    assert st["running"] and st["picks"].get("success", 0) >= 1
    assert s.knock() == {"knocked": True, "while": "running"}
    for _ in range(20):
        s.tick(0.1)
    assert s.live.status()["knocks"] == 1
    rep = s.report()
    assert rep["depalletize"]["boxes"] == len(sc.task["boxes"])
    s.reset()
    assert s.live is None and s.engine.taken_away() == []


def test_api_and_mcp_methods():
    b = HeadlessBackend()
    b.call("execute", {"command": "random_scene", "args": {"template": "depalletize", "seed": SEED}})
    prog = b.call("get_program", {})
    (step,) = [st for r in prog["programs"] for st in r["steps"]]
    assert step["type"] == "depalletize" and step["status"] == "ok"
    res = b.call("depalletize", {"step": step["step"], "mode": "restack"})
    assert res["ready"] and "restack" in res["summary"]
    with pytest.raises(Exception, match="mode"):
        b.call("depalletize", {"mode": "juggle"})
    rep = b.call("run_program", {"seconds": 20})
    assert rep["depalletize"]["picks"].get("success", 0) >= 1
    assert b.call("depal_status", {})["boxes"] > 0
    k = b.call("knock_stack", {"speed_mps": 1.0, "direction_deg": 90})
    assert "knocked" in k
