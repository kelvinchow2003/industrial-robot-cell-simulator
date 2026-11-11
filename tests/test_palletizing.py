"""Phase 5: conveyors (feed, belt, photo-eye), pallet patterns, the Palletize card, diagnostics."""
import math

import numpy as np
import pytest

from cellsim.api.backends import HeadlessBackend
from cellsim.session import Session
from cellsim.sim import conveyor
from cellsim.sim import pallet_pattern as pp
from cellsim.sim import planner
from cellsim.sim.cell import Cell
from cellsim.sim.commands import CommandError

EUR = (1.2, 0.8)
CARTON = (0.4, 0.3, 0.25)


def _cell(robot: str = "ur20", pallet_y: float = -0.85):
    """Robot on a pedestal; the conveyor brings cartons to its +y side; a EUR pallet on its -y side."""
    s = Session(Cell(name="pallet"))
    run = s.stack.run
    ped = run("add_object", {"item": "pedestal"})["id"]
    rob = run("add_object", {"item": robot, "on": ped})["id"]
    pal = run("add_object", {"item": "eur_pallet", "pos": [0, pallet_y, 0]})["id"]
    conv = run("add_object", {"item": "conveyor", "pos": [-0.6, 0.85, 0]})["id"]
    run("mount_gripper", {"gripper": "vacuum_quad"})
    return s, dict(rob=rob, pal=pal, conv=conv)


# --------------------------------------------------------------------------- patterns
def test_patterns_fit_and_interlock():
    c = pp.counts(EUR, CARTON, pp.DEFAULT_SPEC)
    assert c["column"] == 8 and c["interlock"] == 7
    a, b = pp.layouts(EUR, CARTON, {"pattern": "interlock"})
    assert pp.bridging(a, b, *CARTON[:2]) < 0.8                  # even layers really bridge the seams
    assert pp.check(EUR, CARTON, {"pattern": "interlock", "layers": 5}) == []
    assert any("seams line up" in w for w in pp.check(EUR, CARTON, {"pattern": "column", "layers": 5}))
    # small boxes: interlock beats a plain grid
    assert pp.counts(EUR, (0.25, 0.2, 0.18), pp.DEFAULT_SPEC)["interlock"] >= 18
    # stack order: bottom layer first, farthest from the robot first, each box tucked from an open side
    st = pp.stack(EUR, CARTON, {"pattern": "interlock", "layers": 2}, robot_xy_local=(0.0, 1.0))
    assert [b.layer for b in st.boxes] == [0] * 7 + [1] * 7
    first = st.boxes[0]
    assert first.y < 0 and first.tuck == (0.0, 0.0)              # far side, nothing next to it yet
    assert all(b.tuck == (0.0, 1.0) for b in st.boxes[2:7])      # later ones slide in from the robot's side
    assert st.boxes[7].z == pytest.approx(0.25)


def test_custom_layout_problems_are_explained():
    over = {"pattern": "custom", "layers": 2, "a": [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]}
    assert any("overlap" in w for w in pp.check(EUR, CARTON, over))
    hang = {"pattern": "custom", "layers": 1, "a": [[0.55, 0.0, 0.0]]}
    assert any("hang 150 mm over" in w for w in pp.check(EUR, CARTON, hang))
    tight = {**pp.DEFAULT_SPEC, "gap": 0.0}
    assert any("no room to set them down" in w for w in pp.check(EUR, CARTON, tight))


# --------------------------------------------------------------------------- conveyor
def test_conveyor_feeds_queues_and_sees_parts():
    s = Session(Cell())
    cid = s.stack.run("add_object", {"item": "conveyor", "rpy": [0, 0, 0.5]})["id"]
    conv = s.cell.get(cid)
    assert conveyor.feed(conv)["item"] == "carton" and conveyor.capacity(conv) == 4
    e = s.engine
    e.step(12.0)
    fed = e.fed()
    assert len(fed) == 4                                           # a beltful (no program needs more)
    assert e.feed_ready(cid) == f"{cid}.1"                         # the photo-eye sees the first one
    # they queue 30 mm apart (zero-pressure accumulation), square to the belt, on the belt
    R = conveyor.frame(conv)[:3, :3]
    xs = sorted((float((e.object_world_pose(p)[0] - conv.pose.pos) @ R[:, 0]) for p in fed), reverse=True)
    gaps = -np.diff(xs) - 0.4
    assert np.all(np.abs(gaps - conveyor.ACCUM) < 0.01), gaps
    first = e.object_world_pose(f"{cid}.1")[0]
    assert np.linalg.norm(first - conveyor.pick_world(conv)[:3, 3]) < 0.01
    st = e.state_summary()["objects"][0]
    assert st["parts_fed"] == 4 and st["part_waiting"] == f"{cid}.1"


def test_feed_is_set_by_dropping_a_part_and_checked():
    s = Session(Cell())
    cid = s.stack.run("add_object", {"item": "conveyor_empty"})["id"]
    assert conveyor.feed(s.cell.get(cid)) is None and cid not in s.engine.info.feeds
    s.stack.run("set_params", {"id": cid, "params": {"feed": "small_box"}})        # what a tile drop does
    assert conveyor.feed(s.cell.get(cid))["title"] == "Small box" and len(s.engine.info.feeds[cid]) >= 1
    s.stack.run("set_params", {"id": cid, "params": {"feed": {"item": "sack", "turned": True}}})
    assert "wider than the 600 mm belt" in conveyor.check_feed(s.cell.get(cid), conveyor.feed(s.cell.get(cid)))
    with pytest.raises(CommandError, match="isn't a part"):
        s.stack.run("set_params", {"id": cid, "params": {"feed": "eur_pallet"}})
    s.stack.undo()
    s.stack.undo()
    assert conveyor.feed(s.cell.get(cid)) is None


# --------------------------------------------------------------------------- palletize
def test_palletize_card_plans_every_box():
    s, ids = _cell()
    res = s.stack.run("palletize", {"pattern": "interlock", "layers": 5})
    assert res["boxes"] == 35 and res["boxes_per_layer"] == 7 and res["stack_height_mm"] == 1250
    assert res["robot"] == ids["rob"] and res["source"] == ids["conv"] and res["load_kg"] == 280
    plan = s.plan(ids["rob"])
    sp = plan.steps[0]
    assert sp.type == "palletize" and len(sp.boxes) == 35
    assert plan.level == "ok", [(b.title, b.reason) for b in sp.boxes if b.level != "ok"]
    # every pick waits for the photo-eye first, then grips; one release per box
    kinds = [e[1] for e in plan.events]
    assert kinds.count("need") == kinds.count("grip") == kinds.count("release") == 35
    # the arm keeps one posture over the conveyor (no reaching back over itself)
    picks = {tuple(np.round(m[3], 2)) for b in sp.boxes for m in b.moves if m[0] == "pick"}
    assert len(picks) == 1
    # the conveyor's pool grew to what the card needs
    assert len(s.engine.info.feeds[ids["conv"]]) == 35
    assert "35 boxes · 5 layers · interlock" in s.report()["robots"][0]["steps"][0]["title"] or \
        "35 boxes" in planner.P.step_subtitle(s.cell, s.cell.programs[ids["rob"]]["steps"][0])


def test_palletizing_runs_with_physics():
    s, ids = _cell()
    layout = [[0.402, -0.202, 0.0], [-0.002, -0.202, 0.0], [-0.406, -0.202, 0.0]]
    s.stack.run("palletize", {"layout": layout, "layers": 2})
    s.stack.run("set_program_settings", {"speed": 1.0})
    rep = s.run_headless()
    pal = rep["pallets"][0]
    assert pal["boxes_placed"] == 6 and pal["stable"] and pal["problems"] == [], pal
    assert rep["missed_picks"] == 0 and rep["dropped_parts"] == []
    assert rep["parts_fed"][ids["conv"]] == 6
    assert rep["robots"][0]["waited_for_parts_s"] > 3                 # the first carton has to ride the belt
    assert 0 < rep["robots"][0]["peak_grip_load_pct"] < 100
    assert pal["boxes_per_hour"] > 200
    # every box sits where the pattern says
    plan = s.plan(ids["rob"])
    for b, (sid, k, part, _) in zip(plan.steps[0].boxes, s.runner.placed):
        p, _ = s.engine.object_world_pose(part)
        assert np.linalg.norm(p - b.T_part[:3, 3]) < 0.015


def test_report_flags_a_box_that_falls_off():
    s, ids = _cell()
    s.stack.run("palletize", {"layout": [[0.62, 0.0, math.pi / 2]], "layers": 1, "overhang": 0.15})
    s.stack.run("set_program_settings", {"speed": 1.0})
    rep = s.run_headless(extra=2.0)
    prob = rep["pallets"][0]["problems"]
    assert prob and prob[0]["problem"] in ("fell", "tipped") and "edge" in prob[0]["fix"]
    assert rep["pallets"][0]["stable"] is False


def test_out_of_reach_boxes_are_skipped_with_the_reason():
    s, ids = _cell(robot="ur10e", pallet_y=-1.05)
    s.stack.run("palletize", {"pattern": "column", "layers": 1})
    sp = s.plan(ids["rob"]).steps[0]
    bad = [b for b in sp.boxes if b.level == "bad"]
    assert bad and len(bad) < len(sp.boxes) and "Out of reach" in bad[0].reason
    assert sp.level == "warn" and f"{len(bad)} of 8 boxes can't be placed" in sp.reason
    txt = planner.to_urscript(s.cell, ids["rob"])
    assert txt.count("# SKIPPED Box") == len(bad)


def test_edit_pattern_undo_and_urscript():
    s, ids = _cell()
    st = s.stack.run("palletize", {"pattern": "column", "layers": 1})["step"]
    res = s.stack.run("palletize", {"step": st, "pattern": "interlock", "layers": 3})
    assert res["boxes"] == 21 and len(s.cell.programs[ids["rob"]]["steps"]) == 1
    with pytest.raises(CommandError, match="no waypoint to move"):
        s.stack.run("update_step", {"step": st, "pos": [0, 0, 0]})
    s.stack.run("update_step", {"step": st, "speed": 0.5})
    s.stack.undo()
    s.stack.undo()
    card = s.cell.programs[ids["rob"]]["steps"][0]
    assert card["pattern"]["pattern"] == "column" and card["pattern"]["layers"] == 1
    txt = planner.to_urscript(s.cell, ids["rob"])
    assert txt.count("get_standard_digital_in(0)") == 8 and txt.count("# Box ") == 8
    assert "set_payload(9.8)" in txt                                # 8 kg carton + 1.8 kg 4-cup vacuum


def test_palletize_needs_a_feed_and_a_gripper_that_fits():
    s, ids = _cell()
    s.stack.run("set_params", {"id": ids["conv"], "params": {"feed": None}})
    with pytest.raises(CommandError, match="Add a conveyor and drop a carton on it"):
        s.stack.run("palletize", {})
    s.stack.run("set_params", {"id": ids["conv"], "params": {"feed": "sack"}})
    with pytest.raises(CommandError, match="Vacuum leaks through a woven sack"):
        s.stack.run("palletize", {})


def test_pick_from_a_conveyor_waits_for_the_part():
    s, ids = _cell()
    tab = s.stack.run("add_object", {"item": "table", "pos": [0.9, 0, 0], "rpy": [0, 0, math.pi / 2]})["id"]
    s.stack.run("remove_object", {"id": ids["pal"]})
    s.stack.run("generate_pick_place", {"part": ids["conv"], "target": tab})
    steps = s.cell.programs[ids["rob"]]["steps"]
    assert steps[1]["type"] == "pick" and steps[1]["ref"] == ids["conv"]
    assert s.plan(ids["rob"]).level == "ok"
    rep = s.run_headless()
    assert [e["event"] for e in rep["events"]] == ["grip", "release"]
    assert rep["events"][0]["part"] == f"{ids['conv']}.1"
    assert rep["robots"][0]["waited_for_parts_s"] > 3
    assert rep["run_time_s"] > rep["cycle_time_s"]


def test_claude_builds_a_palletizing_cell():
    b = HeadlessBackend()
    ex = lambda c, a: b.call("execute", {"command": c, "args": a})      # noqa: E731
    ped = ex("add_object", {"item": "pedestal"})["id"]
    ex("add_object", {"item": "ur20", "on": ped})
    ex("add_object", {"item": "eur_pallet", "pos": [0, -0.85, 0]})
    conv = ex("add_object", {"kind": "conveyor", "pos": [-0.6, 0.85, 0], "params": {"feed": {"item": "carton"}}})["id"]
    ex("mount_gripper", {"gripper": "vacuum_quad"})
    lib = b.call("list_library", {})
    assert {"conveyor", "conveyor_long"} <= {i["item"] for i in lib["items"]}
    prev = b.call("preview_pallet", {"source": conv, "pattern": "column", "layers": 4})
    assert prev["boxes"] == 32 and prev["other_patterns"]["interlock"] == 7 and prev["box_mm"] == [400, 300, 250]
    res = ex("palletize", {"pattern": "interlock", "layers": 5})
    assert res["boxes"] == 35
    prog = b.call("get_program", {})["programs"][0]["steps"][0]
    assert prog["type"] == "palletize" and prog["boxes"] == 35 and prog["status"] == "ok"
    assert prog["pattern"] == "interlock" and prog["layers"] == 5 and "box_problems" not in prog
    st = b.call("get_state", {})
    c = next(o for o in st["objects"] if o["kind"] == "conveyor")
    assert c["feeds"] == "carton" and c["speed_mm_s"] == 300
    b.close()
