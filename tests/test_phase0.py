import json

import numpy as np
import pytest

from cellsim.sim.cell import Cell
from cellsim.sim.commands import CommandError, CommandStack, MoveObject, command_catalog
from cellsim.sim.engine import Engine


def make_cell() -> CommandStack:
    s = CommandStack()
    s.run("add_object", {"kind": "pedestal"})
    s.run("add_object", {"kind": "robot", "pos": [0, 0, 0.6]})
    s.run("add_object", {"kind": "table", "pos": [0.8, 0, 0]})
    s.run("add_object", {"kind": "box", "pos": [0.8, 0, 1.0], "params": {"mass": 3.0}})
    return s


def test_undo_redo_roundtrip():
    s = make_cell()
    before = json.dumps(s.cell.to_dict(), sort_keys=True)
    s.run("move_object", {"id": "box4", "pos": [0.5, 0.1, 0.0]})
    s.run("remove_object", {"id": "table3"})
    assert "table3" not in s.cell.objects
    s.undo(); s.undo()
    assert json.dumps(s.cell.to_dict(), sort_keys=True) == before
    s.redo()
    assert s.cell.get("box4").pose.pos == [0.5, 0.1, 0.0]


def test_drag_merges_into_one_undo_step():
    s = make_cell()
    for x in np.linspace(0.8, 0.2, 30):
        s.execute(MoveObject(id="box4", pos=[float(x), 0, 0]), merge=True)
    s.end_merge()
    assert s.cell.get("box4").pose.pos[0] == pytest.approx(0.2)
    s.undo()
    assert s.cell.get("box4").pose.pos == [0.8, 0, 1.0]


def test_bad_commands_are_rejected_cleanly():
    s = make_cell()
    with pytest.raises(CommandError):
        s.run("add_object", {"kind": "spaceship"})
    with pytest.raises(CommandError):
        s.run("move_object", {"id": "nope", "pos": [0, 0, 0]})
    with pytest.raises(CommandError):
        s.run("add_object", {"kind": "robot", "params": {"model": "UR99"}})
    with pytest.raises(CommandError):
        s.run("add_object", {"kind": "box", "colour": "red"})
    assert {c["name"] for c in command_catalog()} >= {"new_cell", "add_object", "move_object"}


def test_cell_file_roundtrip(tmp_path):
    s = make_cell()
    p = tmp_path / "demo.cell"
    s.cell.save(p)
    assert Cell.load(p).to_dict() == s.cell.to_dict()


def test_physics_box_lands_on_table_and_robot_holds_home():
    s = make_cell()
    e = Engine(s.cell)
    e.step(2.0)
    pos, _ = e.object_world_pose("box4")
    assert pos[2] == pytest.approx(0.75, abs=0.005)       # table top
    home = np.array([0, -1.5708, 1.5708, -1.5708, -1.5708, 0])
    assert np.abs(e.robot_joints("robot2") - home).max() < np.radians(0.1)


def test_drag_updates_model_without_rebuild():
    s = make_cell()
    e = Engine(s.cell)
    model_before = e.model
    s.run("move_object", {"id": "robot2", "pos": [0.3, 0.2, 0.6], "rpy": [0, 0, 1.0]})
    e.sync_poses("robot2")
    assert e.model is model_before
    pos, _ = e.object_world_pose("robot2")
    assert pos == pytest.approx([0.3, 0.2, 0.6], abs=1e-9)


def test_multiple_robots_namespaced():
    s = make_cell()
    s.run("add_object", {"kind": "robot", "pos": [2, 0, 0], "params": {"model": "UR10e"}})
    e = Engine(s.cell)
    assert len(e.info.robot_joints) == 2
    e.step(0.5)
    assert e.model.nu == 12
