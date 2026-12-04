"""The moving-parts card in the Inspector: choosing depth or colour (and the colour frames)."""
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
