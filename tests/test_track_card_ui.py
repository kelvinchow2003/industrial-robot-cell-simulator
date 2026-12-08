"""The moving-parts card in the Inspector: choosing depth or colour (and the colour frames)."""
import math
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from cellsim.session import Session
from cellsim.sim import program as P
from cellsim.sim import scenes, tracking
from cellsim.sim.cell import Cell

CELL = Path(__file__).resolve().parents[1] / "demo_ai" / "rolling_ball_base_camera.cell"


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _inspector(session):
    from cellsim.ui.program_inspector import ProgramInspector
    from cellsim.ui.program_view import ProgramState
    rid, st = session.track_card()
    ps = ProgramState(session)
    ps.set_step(st["id"])
    insp = ProgramInspector(session, ps)
    insp.show()
    insp.refresh(force=True)
    return insp, st["id"]


def _choose(insp, key, value):
    c = insp._fields[key]
    c.setCurrentIndex(c.findData(value))
    c.activated.emit(c.currentIndex())
    insp.refresh()


def test_switch_a_rolling_card_to_the_d435_colour_stream(app):
    s = Session(Cell.load(str(CELL)))
    insp, sid = _inspector(s)
    f = insp._fields
    assert f["track_sensing"].currentData() == "depth" and not f["track_source"].isEnabled()
    _choose(insp, "track_sensing", "color")
    assert f["track_source"].isEnabled()
    _choose(insp, "track_source", "d435")
    st = P.find_step(s.cell, sid)[2]
    assert (st["sensing"], st["color_source"]) == ("color", "d435")
    assert "colour" in f["track_lbl"].text()
    # and that card runs from the colour picture
    live = tracking.Live(s, *s.track_card())
    assert live.ep.sensing == "color" and live.ep.color is not None
    live.tick(0.1)
    assert live.error is None
    s.stack.undo()                                            # both choices undo
    s.stack.undo()
    assert (P.find_step(s.cell, sid)[2].get("sensing") or "depth") == "depth"


def test_colour_is_greyed_out_for_parts_in_the_air(app):
    s = Session(scenes.build("moving", 0, "fall").cell)
    insp, _ = _inspector(s)
    c = insp._fields["track_sensing"]
    assert not c.model().item(c.findData("color")).isEnabled()
    assert "air" in insp._fields["track_why"].text()


def _type(insp, key, text):
    f = insp._fields[key]
    f.setText(text)
    f.editingFinished.emit()
    insp.refresh(force=True)


def test_rolling_card_speed_slowing_distance(app):
    """Speed / Slowing / Distance on a rolling card: blank = random; any two give the third; typing a third
    lets go of the one edited longest ago; the parts' launches and rolling resistance follow; undo restores."""
    s = Session(scenes.build("moving", 0, "roll").cell)
    insp, sid = _inspector(s)
    before = P.find_step(s.cell, sid)[2]["launches"]
    assert all(insp._fields[k].text() == "" and insp._fields[k].placeholderText() == "auto" for k in tracking.ROLL_KEYS)
    _type(insp, "roll_speed", "0.8")
    _type(insp, "roll_decel", "0.2")
    st = P.find_step(s.cell, sid)[2]
    assert st["roll"] == {"roll_speed": 0.8, "roll_decel": 0.2, "roll_distance": None}
    assert insp._fields["roll_distance"].text() == "" and insp._fields["roll_distance"].placeholderText() == "= 1.60 m"
    l0 = st["launches"][0]
    assert abs(math.hypot(*l0["vel"][:2]) - 0.8) < 1e-9 and l0["part"] == before[0]["part"]
    r = s.cell.get(l0["part"]).params["size"][0] / 2
    assert abs(tracking.roll_decel(s.cell.get(l0["part"]).params["rolling"], r) - 0.2) < 1e-3
    _type(insp, "roll_distance", "1.0")                       # a third: lets go of speed (edited longest ago)
    st = P.find_step(s.cell, sid)[2]
    assert st["roll"] == {"roll_speed": None, "roll_decel": 0.2, "roll_distance": 1.0}
    assert insp._fields["roll_speed"].placeholderText() == "= 0.63 m/s"
    _type(insp, "roll_decel", "9")                            # clamped to the field's range: 2 m/s²
    assert P.find_step(s.cell, sid)[2]["roll"]["roll_decel"] == 2.0
    _type(insp, "roll_decel", "")                             # blank: random again (distance stays)
    assert P.find_step(s.cell, sid)[2]["roll"] == {"roll_speed": None, "roll_decel": None, "roll_distance": 1.0}
    assert insp._fields["roll_decel"].placeholderText() == "auto"
    for _ in range(5):
        s.stack.undo()
    assert P.find_step(s.cell, sid)[2]["launches"] == before
    assert all(v is None for v in (P.find_step(s.cell, sid)[2].get("roll") or {}).values())


def test_roll_launch_refused_on_a_belt_card(app):
    s = Session(scenes.build("moving", 0, "belt").cell)
    rid, st = s.track_card()
    with pytest.raises(Exception):
        s.stack.run("set_roll_launch", {"step": st["id"], "roll_speed": 0.5})
