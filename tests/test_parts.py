"""Phase 3: part kinds, materials, CAD import (mass, inertia, collision fit, grasp), stacking."""
import math

import mujoco
import numpy as np
import pytest

from cellsim.session import Session
from cellsim.sim import cad_import, library
from cellsim.sim.cell import Cell
from cellsim.sim.commands import CommandError


@pytest.fixture(autouse=True)
def part_library(tmp_path, monkeypatch):
    """Every test gets its own empty part library folder."""
    monkeypatch.setenv("CELLSIM_PARTS", str(tmp_path / "parts"))
    cad_import._ENTRIES.clear()
    yield tmp_path / "parts"
    cad_import._ENTRIES.clear()


def _step_file(path, shape_fn):
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    w = STEPControl_Writer()
    w.Transfer(shape_fn(), STEPControl_AsIs)
    w.Write(str(path))
    return path


def _cylinder():
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    return BRepPrimAPI_MakeCylinder(40.0, 60.0).Shape()           # mm


def _bracket():
    """An L-bracket (not convex): 120 x 40 x 10 base + 10 x 40 x 80 upright, mm."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    base = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 120.0, 40.0, 10.0).Shape()
    up = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 10.0, 40.0, 90.0).Shape()
    return BRepAlgoAPI_Fuse(base, up).Shape()


def _robot_cell():
    s = Session(Cell())
    run = s.stack.run
    ped = run("add_object", {"item": "pedestal"})["id"]
    rob = run("add_object", {"item": "ur10e", "on": ped})["id"]
    pal = run("add_object", {"item": "eur_pallet", "pos": [0, -0.95, 0]})["id"]
    tab = run("add_object", {"item": "table", "pos": [0.95, 0, 0]})["id"]
    return s, rob, pal, tab


def test_step_part_weighs_what_you_type(tmp_path):
    f = _step_file(tmp_path / "puck.step", _cylinder)
    e = cad_import.import_part(f, mass=2.5, material="steel")
    assert e["units"] == "mm" and e["size"] == pytest.approx([0.08, 0.08, 0.06], abs=1e-4)
    assert e["collision"][0]["type"] == "cylinder"             # primitive fit
    assert e["grasp"] == pytest.approx([0, 0, 0.06], abs=1e-4)
    s, rob, pal, tab = _robot_cell()
    pid = s.stack.run("add_object", {"item": f"part_{e['key']}", "on": tab})["id"]
    m = s.engine.model
    body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pid)
    assert m.body_mass[body] == pytest.approx(2.5)
    # solid cylinder: Izz = m r^2 / 2, Ixx = m (3 r^2 + h^2) / 12
    r, h = 0.04, 0.06
    I = sorted(m.body_inertia[body])
    assert I == pytest.approx(sorted([2.5 * (3 * r * r + h * h) / 12] * 2 + [2.5 * r * r / 2]), rel=0.02)
    # it rests on the table and the robot can pick and place it
    s.stack.run("generate_pick_place", {"part": pid, "target": pal})
    assert s.plan(rob).level == "ok"
    rep = s.run_headless()
    fin = next(p for p in rep["parts"] if p["id"] == pid)
    assert [e["event"] for e in rep["events"]] == ["grip", "release"]
    assert fin["pos_mm"] == pytest.approx([0, -950, 144], abs=6)


def test_concave_part_is_decomposed_and_stands(tmp_path):
    f = _step_file(tmp_path / "bracket.stp", _bracket)
    e = cad_import.import_part(f, mass=0.8, material="aluminium", name="Bracket")
    assert e["size"] == pytest.approx([0.12, 0.04, 0.09], abs=1e-4)
    assert len(e["collision"]) >= 2 and all(c["type"] == "mesh" for c in e["collision"])
    assert "convex pieces" in e["collision_note"]
    assert e["grasp"] == pytest.approx([0, 0, 0.01], abs=1e-4)          # centre of the base: 10 mm up
    mesh, _, _ = cad_import.load_mesh(f)
    assert cad_import.grasp_at(mesh, -0.055, 0.0)[2] == pytest.approx(0.09, abs=1e-4)   # top of the upright
    # centre of mass is pulled toward the upright (left end)
    assert e["com"][0] < -0.01
    s = Session(Cell())
    pid = s.stack.run("add_object", {"item": f"part_{e['key']}"})["id"]
    s.engine.step(1.5)
    p, _ = s.engine.object_world_pose(pid)
    assert np.linalg.norm(p) < 0.01                              # stands where it was put


def test_mesh_units_up_axis_and_reimport_reuse(tmp_path):
    import trimesh
    box = trimesh.creation.box([200.0, 100.0, 50.0])             # mm, Y up below
    box.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0]))
    f = tmp_path / "block.obj"
    box.export(f)
    e = cad_import.import_part(f, up="y", material="wood")
    assert e["units"] == "mm" and e["size"] == pytest.approx([0.2, 0.1, 0.05], abs=1e-4)
    assert e["collision"][0]["type"] == "box"
    assert e["mass"] == pytest.approx(0.2 * 0.1 * 0.05 * 600, rel=0.01)    # suggested from wood density
    e2 = cad_import.import_part(f, up="y", material="wood", mass=3.0)
    assert e2["key"] == e["key"] and e2["mass"] == 3.0
    assert library.find_item(f"part_{e['key']}").params["mass"] == 3.0
    with pytest.raises(ValueError, match="check the units"):
        cad_import.import_part(f, units="m", up="y")
    (tmp_path / "x.dwg").write_bytes(b"AC1032")
    with pytest.raises(ValueError, match="Can't import"):
        cad_import.import_part(tmp_path / "x.dwg")


def test_imported_parts_reload_from_the_library_folder(tmp_path, part_library):
    f = _step_file(tmp_path / "puck.step", _cylinder)
    e = cad_import.import_part(f, mass=1.0)
    s = Session(Cell())
    s.stack.run("add_object", {"item": f"part_{e['key']}"})
    path = tmp_path / "c.cell"
    s.cell.save(path)
    cad_import._ENTRIES.clear()
    s2 = Session(Cell.load(path))                                # builds from the folder again
    assert s2.engine.model.nmesh >= 1


def test_part_kinds_materials_and_edits():
    s = Session(Cell())
    run = s.stack.run
    tray = run("add_object", {"item": "bottle_tray"})["id"]
    assert s.cell.get(tray).params["size"][:2] == pytest.approx([4 * 0.069 + 0.012, 3 * 0.069 + 0.012])
    run("set_params", {"id": tray, "params": {"rows": 2}})
    assert s.cell.get(tray).params["size"][1] == pytest.approx(2 * 0.069 + 0.012)
    with pytest.raises(CommandError, match="rows must be"):
        run("set_params", {"id": tray, "params": {"rows": 40}})
    b = run("add_object", {"item": "bottle"})["id"]
    run("set_params", {"id": b, "params": {"diameter": 0.07}})
    assert s.cell.get(b).params["size"][:2] == [0.07, 0.07]
    c = run("add_object", {"item": "carton", "params": {"material": "steel"}})["id"]
    m = s.engine.model
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{c}/geom")
    assert m.geom_friction[g][0] == pytest.approx(0.35)
    with pytest.raises(CommandError, match="Unknown material"):
        run("set_params", {"id": c, "params": {"material": "cheese"}})
    # sacks and trays can be stacked on
    sack = run("add_object", {"item": "sack"})["id"]
    on = run("add_object", {"item": "sack", "on": sack})["id"]
    assert s.cell.get(on).pose.pos[2] == pytest.approx(0.14)


def test_six_layer_carton_stack_is_stable():
    s = Session(Cell())
    run = s.stack.run
    pal = run("add_object", {"item": "eur_pallet"})["id"]
    below = {}
    for layer in range(6):
        for i, (x, y) in enumerate([(-0.2, -0.15), (0.2, -0.15), (-0.2, 0.15), (0.2, 0.15)]):
            below[i] = run("add_object", {"item": "carton", "on": pal if layer == 0 else below[i],
                                          "pos": [x, y, 0]})["id"]
    start = {o.id: np.array(o.pose.pos) for o in s.cell.objects.values() if o.kind == "box"}
    s.engine.step(4.0)
    drift = max(np.linalg.norm(s.engine.object_world_pose(k)[0] - v) for k, v in start.items())
    assert len(start) == 24 and drift < 0.003
