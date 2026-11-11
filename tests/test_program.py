"""Phase 2: programs — pick & place generation, planning, physics runs, undo, URScript, API."""
import math

import pytest

from cellsim.api.backends import HeadlessBackend
from cellsim.session import Session
from cellsim.sim import planner
from cellsim.sim import program as P
from cellsim.sim.cell import Cell
from cellsim.sim.commands import CommandError, UpdateStep


def _cell():
    """UR10e on a pedestal, carton on a table to one side, pallet to the other."""
    s = Session(Cell(name="pp"))
    run = s.stack.run
    ped = run("add_object", {"item": "pedestal"})["id"]
    rob = run("add_object", {"item": "ur10e", "on": ped})["id"]
    pal = run("add_object", {"item": "eur_pallet", "pos": [0, -0.95, 0]})["id"]
    tab = run("add_object", {"item": "table", "pos": [0.95, 0, 0]})["id"]
    box = run("add_object", {"item": "carton", "on": tab})["id"]
    return s, dict(ped=ped, rob=rob, pal=pal, tab=tab, box=box)


def test_pick_and_place_runs_under_physics():
    s, ids = _cell()
    res = s.stack.run("generate_pick_place", {"part": ids["box"], "target": ids["pal"]})
    assert res["robot"] == ids["rob"] and len(res["steps"]) == 6
    assert [st["type"] for st in s.cell.programs[ids["rob"]]["steps"]] == \
        ["move", "pick", "move", "move", "place", "move"]
    plan = s.plan(ids["rob"])
    assert plan.level == "ok", [(sp.id, sp.reason) for sp in plan.steps]
    assert 3.0 < plan.duration < 15.0
    rep = s.run_headless()
    kinds = [e["event"] for e in rep["events"]]
    assert kinds == ["grip", "release"] and rep["missed_picks"] == 0
    carton = next(p for p in rep["parts"] if p["id"] == ids["box"])
    # landed on the pallet deck, centred
    assert carton["pos_mm"] == pytest.approx([0, -950, 144], abs=6)
    assert rep["robots"][0]["places_per_hour"] > 200


def test_generate_is_one_undo_step_and_redo_keeps_ids():
    s, ids = _cell()
    res = s.stack.run("generate_pick_place", {"part": ids["box"], "target": ids["pal"]})
    s.stack.undo()
    assert not s.cell.programs.get(ids["rob"], {}).get("steps")
    s.stack.redo()
    assert [st["id"] for st in s.cell.programs[ids["rob"]]["steps"]] == res["steps"]


def test_waypoints_follow_the_objects_they_are_tied_to():
    s, ids = _cell()
    s.stack.run("generate_pick_place", {"part": ids["box"], "target": ids["pal"]})
    place = s.cell.programs[ids["rob"]]["steps"][4]
    before = P.step_world(s.cell, place)[:3, 3].copy()
    s.stack.run("move_object", {"id": ids["pal"], "pos": [-0.3, -0.95, 0]})
    after = P.step_world(s.cell, place)[:3, 3]
    assert after - before == pytest.approx([-0.3, 0, 0])
    rep = s.run_headless()
    carton = next(p for p in rep["parts"] if p["id"] == ids["box"])
    assert carton["pos_mm"][:2] == pytest.approx([-300, -950], abs=6)


def test_unreachable_target_is_red_with_a_reason():
    s, ids = _cell()
    s.stack.run("move_object", {"id": ids["pal"], "pos": [0, -2.6, 0]})
    s.stack.run("generate_pick_place", {"part": ids["box"], "target": ids["pal"]})
    plan = s.plan(ids["rob"])
    bad = [sp for sp in plan.steps if sp.level == "bad"]
    assert bad and "Out of reach" in bad[0].reason and "mm too far" in bad[0].reason
    assert s.report()["robots"][0]["status"] == "bad"


def test_jog_add_waypoint_and_undo():
    s, ids = _cell()
    rob = ids["rob"]
    with pytest.raises(CommandError, match="Out of reach"):
        s.stack.run("jog_tool", {"robot": rob, "pos": [3.0, 0, 1.0]})
    r = s.stack.run("jog_tool", {"robot": rob, "pos": [0.6, 0.3, 0.9]})
    assert r["reach"] in ("ok", "warn")
    tcp = planner.tcp_world(s.cell, rob)
    assert tcp[:3, 3] == pytest.approx([0.6, 0.3, 0.9], abs=1e-3)
    assert tcp[:3, 2] == pytest.approx([0, 0, -1], abs=1e-3)          # pointing down
    # the engine shows the arm there too
    p, _ = s.engine.tcp_pose(rob)
    assert p == pytest.approx([0.6, 0.3, 0.9], abs=1e-3)
    w = s.stack.run("add_waypoint", {"robot": rob})
    assert w["world_mm"] == pytest.approx([600, 300, 900], abs=1)
    s.stack.undo()
    s.stack.undo()
    assert "q" not in s.cell.get(rob).params and not s.cell.programs.get(rob, {}).get("steps")


def test_step_edits_reorder_delete_and_merge():
    s, ids = _cell()
    st = s.stack
    st.run("generate_pick_place", {"part": ids["box"], "target": ids["pal"]})
    steps = s.cell.programs[ids["rob"]]["steps"]
    sid = steps[3]["id"]
    n_undo = len(st._undo)
    for k in range(5):         # a marker drag
        st.execute(UpdateStep(step=sid, world_pos=[0.1 * k, -0.9, 0.7]), merge=True)
    st.end_merge()
    assert len(st._undo) == n_undo + 1
    assert P.step_world(s.cell, s.cell.programs[ids["rob"]]["steps"][3])[:3, 3] == \
        pytest.approx([0.4, -0.9, 0.7])
    st.run("update_step", {"step": sid, "motion": "linear", "speed": 0.5})
    assert s.cell.programs[ids["rob"]]["steps"][3]["motion"] == "linear"
    st.run("add_step", {"type": "wait", "seconds": 0.5, "index": 0})
    assert s.cell.programs[ids["rob"]]["steps"][0]["type"] == "wait"
    st.run("move_step", {"step": s.cell.programs[ids["rob"]]["steps"][0]["id"], "index": 99})
    assert s.cell.programs[ids["rob"]]["steps"][-1]["type"] == "wait"
    st.run("remove_step", {"step": sid})
    assert len(s.cell.programs[ids["rob"]]["steps"]) == 6
    with pytest.raises(CommandError, match="No program step"):
        st.run("remove_step", {"step": "s999"})
    # deleting the robot takes its program; undo brings both back
    st.run("remove_object", {"id": ids["rob"]})
    assert ids["rob"] not in s.cell.programs
    st.undo()
    assert len(s.cell.programs[ids["rob"]]["steps"]) == 6


def test_missed_pick_is_reported():
    s, ids = _cell()
    st = s.stack
    st.run("generate_pick_place", {"part": ids["box"], "target": ids["pal"]})
    pick = s.cell.programs[ids["rob"]]["steps"][1]
    st.run("update_step", {"step": pick["id"], "ref": "", })
    st.run("update_step", {"step": pick["id"], "world_pos": [0.6, 0.5, 0.75]})   # over the bare table
    assert "Nothing to grip" in s.plan(ids["rob"]).step(pick["id"]).reason
    rep = s.run_headless()
    assert rep["missed_picks"] == 1
    carton = next(p for p in rep["parts"] if p["id"] == ids["box"])
    assert carton["moved_mm"] < 10                                   # still on the table


def test_urscript_export():
    s, ids = _cell()
    s.stack.run("generate_pick_place", {"part": ids["box"], "target": ids["pal"]})
    txt = planner.to_urscript(s.cell, ids["rob"], s.plan(ids["rob"]))
    # pick and place each slow down for their last 80 mm, as in the simulation: 2 movels apiece
    assert txt.count("movej(") == 2 and txt.count("movel(") == 6 and txt.count("v=0.250") == 2
    assert "set_tcp(p[0.00000, 0.00000, 0.13500" in txt and "set_standard_digital_out(0, True)" in txt
    assert txt.strip().endswith("cellsim_program()")
    # base frame: the carton on the table (+x in the cell) is behind the UR base (-x)
    first_movel = next(line for line in txt.splitlines() if "movel(" in line)
    assert first_movel.strip().startswith("movel(p[-0.95")


def test_programs_survive_save_and_open(tmp_path):
    s, ids = _cell()
    s.stack.run("generate_pick_place", {"part": ids["box"], "target": ids["pal"]})
    s.stack.run("jog_tool", {"robot": ids["rob"], "pos": [0.5, 0.4, 1.0]})
    path = tmp_path / "pp.cell"
    s.cell.save(path)
    s2 = Session(Cell.load(path))
    assert s2.cell.programs == s.cell.programs
    assert s2.cell.get(ids["rob"]).params["q"] == s.cell.get(ids["rob"]).params["q"]
    assert s2.plan(ids["rob"]).duration == pytest.approx(s.plan(ids["rob"]).duration)


def test_step_and_seek():
    s, ids = _cell()
    s.stack.run("generate_pick_place", {"part": ids["box"], "target": ids["pal"]})
    first = s.step_to_next()
    plan = s.plan(ids["rob"])
    assert first == plan.steps[0].id and s.run_time == pytest.approx(plan.steps[0].t1, abs=0.01)
    s.seek(plan.duration / 2)
    assert s.run_time == pytest.approx(plan.duration / 2, abs=0.01)
    q, _ = plan.at(s.run_time)
    assert s.engine.robot_joints(ids["rob"]) == pytest.approx(q, abs=5e-3)   # within one 2 ms physics step


def test_headless_api_drives_programs(tmp_path):
    b = HeadlessBackend()
    ex = lambda c, a: b.call("execute", {"command": c, "args": a})  # noqa: E731
    ped = ex("add_object", {"item": "pedestal"})["id"]
    rob = ex("add_object", {"item": "ur10e", "on": ped})["id"]
    pal = ex("add_object", {"item": "eur_pallet", "pos": [0, -0.95, 0]})["id"]
    tab = ex("add_object", {"item": "table", "pos": [0.95, 0, 0]})["id"]
    box = ex("add_object", {"item": "carton", "on": tab})["id"]
    ex("generate_pick_place", {"part": box, "target": pal})
    prog = b.call("get_program", {})["programs"][0]
    assert prog["robot"] == rob and all(st["status"] == "ok" for st in prog["steps"])
    assert b.call("check_reach", {"robot": rob, "pos": [4, 0, 1]})["reach"] == "bad"
    rep = b.call("run_program", {})
    assert rep["missed_picks"] == 0
    out = b.call("export_urscript", {"path": str(tmp_path / "pp")})
    assert (tmp_path / "pp.script").read_text().count("movel(") == 6 and out["written"].endswith(".script")
    b.close()


def test_travel_height_clears_neighbours_and_low_moves_are_flagged():
    """A carton from a table onto a pallet that already holds cartons: the generated
    travel height keeps the carried carton above everything (nothing gets knocked),
    and a hand-lowered travel move is flagged before it is ever run."""
    s = Session(Cell())
    run = s.stack.run
    ped = run("add_object", {"item": "pedestal"})["id"]
    rob = run("add_object", {"item": "ur10e", "on": ped})["id"]
    pal = run("add_object", {"item": "eur_pallet", "pos": [0, -0.95, 0]})["id"]
    for x, y in [(-0.3, -0.2), (0.15, -0.2), (-0.3, 0.15)]:
        run("add_object", {"item": "carton", "on": pal, "pos": [x, -0.95 + y, 0]})
    tab = run("add_object", {"item": "table", "pos": [1.05, 0, 0], "rpy": [0, 0, math.pi / 2]})["id"]
    box = run("add_object", {"item": "carton", "on": tab})["id"]
    run("generate_pick_place", {"part": box, "target": pal, "pos": [0.15, -0.8, 0]})
    assert s.plan(rob).level == "ok", [(sp.id, sp.reason) for sp in s.plan(rob).steps]
    rep = s.run_headless()
    assert rep["knocked_parts"] == [] and rep["missed_picks"] == 0
    carton = next(p for p in rep["parts"] if p["id"] == box)
    assert carton["pos_mm"] == pytest.approx([150, -800, 144], abs=6)
    # drag the travel waypoint down to just above the pallet cartons: flagged
    travel = s.cell.programs[rob]["steps"][3]
    w = P.step_world(s.cell, travel)[:3, 3]
    run("update_step", {"step": travel["id"], "world_pos": [w[0], w[1], 0.55]})
    sp = s.plan(rob).step(travel["id"])
    assert sp.level == "warn" and "would hit" in sp.reason
