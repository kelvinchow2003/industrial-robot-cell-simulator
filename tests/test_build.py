"""Phase 1 Build-mode commands: library items, place-on, carry, rotate, duplicate, model swap."""
import math

import numpy as np
import pytest

from cellsim.session import Session
from cellsim.sim import snapping
from cellsim.sim.cell import Cell
from cellsim.sim.commands import CommandError, CommandStack, MoveObject


def test_robot_on_pedestal_by_id():
    s = CommandStack()
    ped = s.run("add_object", {"item": "pedestal", "pos": [1.0, 0.5, 0]})["id"]
    r = s.run("add_object", {"item": "ur10e", "on": ped})
    assert s.cell.get(r["id"]).pose.pos == pytest.approx([1.0, 0.5, 0.6])
    assert r["name"] == "UR10e"
    with pytest.raises(CommandError, match="Can't place things on a robot"):
        s.run("add_object", {"item": "carton", "on": r["id"]})
    with pytest.raises(CommandError, match="No object"):
        s.run("add_object", {"item": "ur20", "on": "pedestal99"})


def test_moving_and_rotating_a_pedestal_carries_the_robot():
    s = CommandStack()
    ped = s.run("add_object", {"item": "pedestal"})["id"]
    rob = s.run("add_object", {"item": "ur20", "on": ped, "pos": [0.05, 0.0, 0]})["id"]
    for k in range(10):   # a drag
        s.execute(MoveObject(id=ped, pos=[0.1 * k, 0.2, 0]), merge=True)
    s.end_merge()
    assert s.cell.get(rob).pose.pos == pytest.approx([0.95, 0.2, 0.6])
    s.run("rotate_object", {"id": ped, "degrees": 90})
    assert s.cell.get(rob).pose.pos == pytest.approx([0.9, 0.25, 0.6])
    assert s.cell.get(rob).pose.rpy[2] == pytest.approx(math.pi / 2)
    s.undo(); s.undo()
    assert s.cell.get(rob).pose.pos == pytest.approx([0.05, 0, 0.6])
    assert s.cell.get(ped).pose.pos == pytest.approx([0, 0, 0])


def test_cartons_ride_on_a_pallet_but_not_neighbours():
    s = CommandStack()
    pal = s.run("add_object", {"item": "eur_pallet"})["id"]
    on = s.run("add_object", {"item": "carton", "on": pal, "pos": [0.3, 0.1, 0]})["id"]
    off = s.run("add_object", {"item": "carton", "pos": [2.0, 0, 0]})["id"]
    s.run("move_object", {"id": pal, "pos": [0, 1, 0]})
    assert s.cell.get(on).pose.pos == pytest.approx([0.3, 1.1, 0.144])
    assert s.cell.get(off).pose.pos == pytest.approx([2.0, 0, 0])


def test_model_swap_accepts_aliases_and_renames():
    s = CommandStack()
    r = s.run("add_object", {"kind": "robot"})["id"]
    assert s.cell.get(r).params["model"] == "UR10e"
    s.run("set_params", {"id": r, "params": {"model": "ur30e"}})
    assert s.cell.get(r).params["model"] == "UR30"
    assert s.cell.get(r).name == "UR30"
    with pytest.raises(CommandError, match="Available"):
        s.run("set_params", {"id": r, "params": {"model": "UR99"}})


def test_duplicate_rename_and_unique_names():
    s = CommandStack()
    a = s.run("add_object", {"item": "ur10e"})["id"]
    b = s.run("duplicate_object", {"id": a})["id"]
    assert s.cell.get(b).name == "UR10e 2"
    assert s.cell.get(b).pose.pos[0] > 0.5
    s.run("rename_cell", {"name": "Palletizer demo"})
    assert s.cell.name == "Palletizer demo"
    s.undo()
    assert s.cell.name == "Untitled cell"


def test_snap_drop_rules():
    cell = Cell()
    s = CommandStack(cell)
    ped = s.run("add_object", {"item": "pedestal", "pos": [1.0, 0, 0]})["id"]
    s.run("add_object", {"item": "table", "pos": [-1.0, 0, 0]})
    # robot anywhere on the pedestal -> centre, top
    snap = snapping.snap_xy(cell, (1.13, 0.12), "robot", {"model": "UR10e"}, set())
    assert snap.pos == pytest.approx([1.0, 0.0, 0.6]) and snap.support == ped
    # carton on the table, off-centre -> 10 mm grid, table height
    snap = snapping.snap_xy(cell, (-0.7234, 0.2011), "box", {"size": [0.4, 0.3, 0.25]}, set())
    assert snap.pos == pytest.approx([-0.72, 0.2, 0.75])
    # floor near the pedestal's centre line -> aligned with a guide
    snap = snapping.snap_xy(cell, (1.013, 1.5), "pallet", {"size": [1.2, 0.8, 0.144]}, set())
    assert snap.pos == pytest.approx([1.0, 1.5, 0.0]) and snap.guides
    # Alt (free): no snapping
    snap = snapping.snap_xy(cell, (1.013, 1.5), "pallet", {"size": [1.2, 0.8, 0.144]}, set(), free=True)
    assert snap.pos == pytest.approx([1.013, 1.5, 0.0])
    # a view ray from above hits the pedestal top, not the floor
    hit, sup = snapping.ray_hit_surface(cell, [1.0, 0, 3], [0, 0, -1], set())
    assert sup.id == ped and hit[2] == pytest.approx(0.6)
    hit, sup = snapping.ray_hit_surface(cell, [1.0, 0, 3], [0, 0, -1], {ped})
    assert sup is None and hit[2] == pytest.approx(0.0)


@pytest.mark.parametrize("model", ["UR10e", "UR20", "UR30"])
def test_batch1_robot_on_pedestal_simulates(model):
    ses = Session(Cell())
    ped = ses.stack.run("add_object", {"item": "pedestal"})["id"]
    rid = ses.stack.run("add_object", {"item": model.lower(), "on": ped})["id"]
    pal = ses.stack.run("add_object", {"item": "eur_pallet", "pos": [1.2, 0, 0]})["id"]
    box = ses.stack.run("add_object", {"item": "carton", "on": pal})["id"]
    home = np.array(ses.engine.robot_joints(rid))
    ses.engine.step(2.0)
    assert np.max(np.abs(ses.engine.robot_joints(rid) - home)) < np.radians(0.5)
    z = ses.engine.object_world_pose(box)[0][2]
    assert z == pytest.approx(0.144, abs=0.003)      # carton rests on the pallet deck


def test_taller_pedestal_lifts_robot_and_undo_restores():
    s = CommandStack()
    ped = s.run("add_object", {"item": "pedestal"})["id"]
    rob = s.run("add_object", {"item": "ur10e", "on": ped})["id"]
    s.run("set_params", {"id": ped, "params": {"size": [0.4, 0.4, 0.9]}})
    assert s.cell.get(rob).pose.pos[2] == pytest.approx(0.9)
    s.undo()
    assert s.cell.get(rob).pose.pos[2] == pytest.approx(0.6)
    with pytest.raises(CommandError, match="positive"):
        s.run("set_params", {"id": ped, "params": {"size": [0.4, 0, 0.9]}})


def test_dispatcher_lists_library():
    from cellsim.api.dispatch import Dispatcher
    ses = Session(Cell())
    lib = Dispatcher(ses, lambda w, h, c: b"", "test").handle("list_library", {})
    assert {r["model"] for r in lib["robots"]} >= {"UR10e", "UR20", "UR30"}
    assert "eur_pallet" in {i["item"] for i in lib["items"]}
