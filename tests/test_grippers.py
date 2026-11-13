"""Phase 4: grippers — library, mounting, re-fitting, assisted / physical grasp, custom CAD grippers.
Phase 6b: contact grasp mode (friction + suction seal, no weld)."""
import math

import numpy as np
import pytest

from cellsim.api.backends import HeadlessBackend
from cellsim.session import Session
from cellsim.sim import grippers as G
from cellsim.sim import planner
from cellsim.sim.cell import Cell
from cellsim.sim.commands import CommandError


def _cell(part_item: str, robot: str = "ur10e"):
    """Robot on a pedestal, the part on a table in front of it, an empty table to its side."""
    s = Session(Cell(name="grippers"))
    run = s.stack.run
    ped = run("add_object", {"item": "pedestal"})["id"]
    rob = run("add_object", {"item": robot, "on": ped})["id"]
    t1 = run("add_object", {"item": "table", "pos": [0.75, 0, 0]})["id"]
    part = run("add_object", {"item": part_item, "on": t1})["id"]
    t2 = run("add_object", {"item": "table", "pos": [0, 0.95, 0], "rpy": [0, 0, math.pi / 2]})["id"]
    return s, dict(rob=rob, part=part, t1=t1, t2=t2)


#: every built-in gripper with a part it is made for
CASES = [("vacuum_cup", "small_box", "ur10e"), ("vacuum_quad", "carton", "ur10e"), ("vacuum_foam", "sack", "ur30"),
         ("jaw", "bottle", "ur10e"), ("robotiq_2f85", "can", "ur10e"), ("bag_clamp", "sack", "ur30")]


def test_every_gripper_builds_in_every_mode():
    for key in G.GRIPPERS:
        for mode in G.MODES:
            s, ids = _cell("carton")
            res = s.stack.run("mount_gripper", {"gripper": key, "mode": mode})
            assert res["gripper"] == key and res["mode"] == mode
            eng = s.engine
            assert len(eng.info.robot_joints[ids["rob"]]) == 6        # fingers aren't arm joints
            # the TCP site sits exactly where the kinematics put the tool tip
            p, _ = eng.tcp_pose(ids["rob"])
            T = planner.tcp_world(s.cell, ids["rob"])
            assert np.linalg.norm(p - T[:3, 3]) < 1e-3


@pytest.mark.parametrize("mode", ["assisted", "physical"])
@pytest.mark.parametrize("key,item,robot", CASES)
def test_pick_and_place_with_every_gripper(key, item, robot, mode):
    s, ids = _cell(item, robot)
    s.stack.run("mount_gripper", {"gripper": key, "mode": mode})
    s.stack.run("generate_pick_place", {"part": ids["part"], "target": ids["t2"]})
    plan = s.plan(ids["rob"])
    assert plan.level == "ok", [(sp.id, sp.reason) for sp in plan.steps]
    rep = s.run_headless()
    assert [e["event"] for e in rep["events"]] == ["grip", "release"], rep["events"]
    part = next(p for p in rep["parts"] if p["id"] == ids["part"])
    assert part["pos_mm"][:2] == pytest.approx([0, 950], abs=6)                 # on the second table
    assert part["pos_mm"][2] == pytest.approx(750, abs=3)
    assert 0 < rep["robots"][0]["peak_grip_load_pct"] < 100
    assert rep["knocked_parts"] == [] and rep["dropped_parts"] == []


def test_jaw_grips_lower_and_turns_to_fit():
    s, ids = _cell("bottle")
    s.stack.run("mount_gripper", {"gripper": "jaw"})
    steps = planner.pick_place_steps(s.cell, ids["rob"], ids["part"], ids["t2"])
    pick = steps[1]
    h = s.cell.get(ids["part"]).params["size"][2]
    assert pick["pos"][2] == pytest.approx(h - G.GRIPPERS["jaw"].grip_depth)      # fingers below the cap
    # a 250 x 140 box only fits the 120 mm jaw... nowhere; a 100 x 300 one fits across its width
    box = s.stack.run("add_object", {"item": "small_box", "params": {"size": [0.30, 0.10, 0.1], "mass": 1.0},
                                     "pos": [0.75, 0.3, 0.75]})["id"]
    g = G.of_robot(s.cell.get(ids["rob"]).params)
    assert G.grasp_yaw(g, s.cell.get(box)) == 0.0
    s.stack.run("set_params", {"id": box, "params": {"size": [0.10, 0.30, 0.1]}})
    assert G.grasp_yaw(g, s.cell.get(box)) == pytest.approx(math.pi / 2)
    s.stack.run("set_params", {"id": box, "params": {"size": [0.25, 0.20, 0.1]}})
    with pytest.raises(CommandError, match="opens to 120 mm"):
        s.stack.run("generate_pick_place", {"part": box, "target": ids["t2"]})


def test_wrong_gripper_is_refused_with_a_reason():
    s, ids = _cell("sack", "ur30")
    with pytest.raises(CommandError, match="Vacuum leaks through a woven sack"):
        s.stack.run("generate_pick_place", {"part": ids["part"], "target": ids["t2"]})
    s.stack.run("mount_gripper", {"gripper": "bag_clamp"})
    bottle = s.stack.run("add_object", {"item": "bottle", "pos": [0.75, 0.3, 0.75]})["id"]
    with pytest.raises(CommandError, match="made for sacks"):
        s.stack.run("generate_pick_place", {"part": bottle, "target": ids["t2"]})
    with pytest.raises(CommandError, match="Unknown gripper"):
        s.stack.run("mount_gripper", {"gripper": "magnet"})
    with pytest.raises(CommandError, match="mount it on a robot"):
        s.stack.run("add_object", {"item": "jaw"})


def test_gripper_weight_counts_against_payload():
    s, ids = _cell("sack", "ur20")                        # 25 kg sack on a 20 kg robot
    s.stack.run("mount_gripper", {"gripper": "bag_clamp"})
    s.stack.run("generate_pick_place", {"part": ids["part"], "target": ids["t2"]})
    pick = s.plan(ids["rob"]).steps[1]
    assert pick.level == "warn" and "Bag clamp (4.5 kg) = 29.5 kg" in pick.reason


def test_swapping_gripper_refits_the_program_and_undoes():
    s, ids = _cell("can")
    s.stack.run("generate_pick_place", {"part": ids["part"], "target": ids["t2"]})
    before = [dict(st) for st in s.cell.programs[ids["rob"]]["steps"]]
    res = s.stack.run("mount_gripper", {"gripper": "robotiq_2f85"})
    assert res["steps_refitted"] == 6
    after = s.cell.programs[ids["rob"]]["steps"]
    assert after[1]["pos"][2] == pytest.approx(before[1]["pos"][2] - 0.02)        # pick lower, between fingers
    assert s.plan(ids["rob"]).level == "ok"
    rep = s.run_headless()
    can = next(p for p in rep["parts"] if p["id"] == ids["part"])
    assert can["pos_mm"] == pytest.approx([0, 950, 750], abs=6)                   # still lands on the spot
    # going back to a vacuum puts the pick back on the top face (from wherever it is now)
    s.stack.run("mount_gripper", {"gripper": "vacuum_cup"})
    assert s.cell.programs[ids["rob"]]["steps"][1]["pos"] == pytest.approx(before[1]["pos"], abs=1e-9)
    s.stack.undo()
    s.stack.undo()
    assert G.config(s.cell.get(ids["rob"]).params)["key"] == "vacuum_cup"
    assert s.cell.programs[ids["rob"]]["steps"][1]["pos"] == pytest.approx(before[1]["pos"])


def test_refit_warns_when_the_new_gripper_cant_do_a_pick():
    s, ids = _cell("bottle")                              # Ø90 > the 2F-85's 85 mm
    s.stack.run("generate_pick_place", {"part": ids["part"], "target": ids["t2"]})
    res = s.stack.run("mount_gripper", {"gripper": "robotiq_2f85"})
    assert any("opens to 85 mm" in w for w in res["warnings"])


def test_physical_grasp_drops_an_overloaded_part():
    s, ids = _cell("carton")                              # 8 kg carton on one Ø76 cup, full speed
    s.stack.run("mount_gripper", {"mode": "physical"})
    s.stack.run("generate_pick_place", {"part": ids["part"], "target": ids["t2"]})
    s.stack.run("set_program_settings", {"speed": 1.0})
    rep = s.run_headless()
    drop = [e for e in rep["events"] if e["event"] == "dropped"]
    assert drop and drop[0]["part"] == ids["part"] and "Vacuum cup holds" in drop[0]["why"]
    assert rep["dropped_parts"] == [ids["part"]]
    # the same move in assisted mode carries it (and reports the grip was overloaded)
    s.stack.run("mount_gripper", {"mode": "assisted"})
    rep = s.run_headless()
    assert rep["dropped_parts"] == [] and rep["robots"][0]["peak_grip_load_pct"] > 100


@pytest.mark.parametrize("key,item,robot", CASES)
def test_contact_grasp_carries_by_friction_and_suction(key, item, robot):
    """Contact mode: nothing is welded — pads squeeze with the rated force, cups seal."""
    s, ids = _cell(item, robot)
    s.stack.run("mount_gripper", {"gripper": key, "mode": "contact"})
    s.stack.run("generate_pick_place", {"part": ids["part"], "target": ids["t2"]})
    rep = s.run_headless()
    assert [e["event"] for e in rep["events"]] == ["grip", "release"], rep["events"]
    assert not s.engine.data.eq_active[list(s.engine._weld.values())].any()
    part = next(p for p in rep["parts"] if p["id"] == ids["part"])
    assert part["pos_mm"][:2] == pytest.approx([0, 950], abs=16)      # a tall bottle swings a little
    assert part["pos_mm"][2] == pytest.approx(750, abs=3)
    assert 0 < rep["robots"][0]["peak_grip_load_pct"] < 90
    assert rep["knocked_parts"] == [] and rep["dropped_parts"] == []


def test_contact_vacuum_fails_for_physical_reasons():
    # too heavy for the cup's 270 N: it seals, but the part pulls off as the arm lifts
    s, ids = _cell("small_box")
    s.stack.run("mount_gripper", {"mode": "contact"})
    s.stack.run("set_params", {"id": ids["part"], "params": {"mass": 30.0}})
    s.stack.run("generate_pick_place", {"part": ids["part"], "target": ids["t2"]})
    rep = s.run_headless()
    assert rep["dropped_parts"] == [ids["part"]], rep["events"]
    assert "slipped out" in next(e for e in rep["events"] if e["event"] == "dropped")["why"]
    # a cup that hangs over the edge of the box doesn't seal at all
    s, ids = _cell("small_box")
    s.stack.run("mount_gripper", {"mode": "contact"})
    sx = s.cell.get(ids["part"]).params["size"][0]
    s.stack.run("set_params", {"id": ids["part"], "params": {"grasp": [sx / 2 - 0.01, 0, 0.18]}})
    s.stack.run("generate_pick_place", {"part": ids["part"], "target": ids["t2"]})
    rep = s.run_headless()
    miss = [e for e in rep["events"] if e["event"] == "missed"]
    assert miss and "didn't seal" in miss[0]["why"], rep["events"]
    part = next(p for p in rep["parts"] if p["id"] == ids["part"])
    assert part["pos_mm"][:2] == pytest.approx([750, 0], abs=3)        # still where it was


def test_contact_jaw_misses_when_it_closes_beside_the_part():
    s, ids = _cell("bottle")
    s.stack.run("mount_gripper", {"gripper": "jaw", "mode": "contact"})
    s.stack.run("generate_pick_place", {"part": ids["part"], "target": ids["t2"]})
    s.start_run()
    eng = s.engine
    # something knocked the bottle 6 cm sideways after the run started: the fingers close on air
    # (the geometric pre-check still lets them try — physics decides)
    jnt = eng.model.body_jntadr[eng.model.body(ids["part"]).id]
    eng.data.qpos[eng.model.jnt_qposadr[jnt]] += 0.06
    while not s.runner.done:
        eng.step(0.1, control=s.runner)
    rep = s.report()
    assert rep["missed_picks"] == 1 and rep["dropped_parts"] == [], rep["events"]


def test_old_cells_keep_their_tool_length():
    s, ids = _cell("carton")
    rob = s.cell.get(ids["rob"])
    rob.params["tool_length"] = 0.2                       # a Phase 1–3 cell
    assert G.of_robot(rob.params).length == pytest.approx(0.2)
    assert planner.tool_length(rob.params) == pytest.approx(0.2)


def test_urscript_sets_tcp_and_payload():
    s, ids = _cell("can")
    s.stack.run("mount_gripper", {"gripper": "robotiq_2f85"})
    s.stack.run("generate_pick_place", {"part": ids["part"], "target": ids["t2"]})
    txt = planner.to_urscript(s.cell, ids["rob"])
    assert "set_tcp(p[0.00000, 0.00000, 0.15580" in txt and "set_payload(0.925)" in txt
    assert "set_payload(1.275)   # + Can" in txt and "Robotiq 2F-85: close" in txt


def test_custom_cad_gripper(tmp_path, monkeypatch):
    import trimesh
    monkeypatch.setenv("CELLSIM_GRIPPERS", str(tmp_path / "lib"))
    m = trimesh.creation.cylinder(radius=0.04, height=0.15)                    # along Z...
    m.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0]))   # ...now along +Y
    m.apply_translation([0.3, 0.2, 0.1])                  # anywhere in the file: it gets centred on the axis
    f = tmp_path / "tool.stl"
    (m.apply_scale(1000) or m).export(f)                  # in mm
    e = G.import_gripper(f, type="vacuum", mass=1.4, axis="y", name="Suction tube")
    assert e["units"] == "mm" and e["size"][2] == pytest.approx(0.15, abs=1e-3)
    assert e["tcp"] == pytest.approx([0, 0, 0.15], abs=1e-3)
    key = "custom_" + e["key"]
    s, ids = _cell("carton")
    res = s.stack.run("mount_gripper", {"gripper": key})
    assert res["title"] == "Suction tube" and res["mass_kg"] == 1.4
    s.stack.run("generate_pick_place", {"part": ids["part"], "target": ids["t2"]})
    rep = s.run_headless()
    assert [x["event"] for x in rep["events"]] == ["grip", "release"]
    # a cell using it reopens on a PC without it: shown as a red stand-in, nothing crashes
    d = s.cell.to_dict()
    G.GRIPPERS.pop(key)
    s2 = Session(Cell.from_dict(d))
    assert G.of_robot(s2.cell.get(ids["rob"]).params).key == "missing"


def test_claude_mounts_and_configures_a_gripper():
    b = HeadlessBackend()
    call = b.call
    call("execute", {"command": "add_object", "args": {"item": "ur10e"}})
    lib = call("list_library", {})
    assert {"vacuum_cup", "jaw", "robotiq_2f85", "bag_clamp"} <= {g["gripper"] for g in lib["grippers"]}
    assert all(i["kind"] != "gripper" for i in lib["items"])
    res = call("execute", {"command": "mount_gripper", "args": {"gripper": "jaw", "mode": "physical",
                                                                  "tcp": [0, 0, 0.2], "mass": 1.5}})
    assert res["tcp_mm"] == [0, 0, 200] and res["mass_kg"] == 1.5 and res["mode"] == "physical"
    got = call("get_gripper", {})
    assert got["gripper"] == "jaw" and got["stroke_mm"] == 120
    state = call("get_state", {})
    assert next(o for o in state["objects"] if o["kind"] == "robot")["gripper"] == "jaw"
