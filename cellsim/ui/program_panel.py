"""
Program mode's left panel: the 3-click pick & place button, the blocks you
drag onto the program strip, program-wide settings and URScript export.
"""
from __future__ import annotations

from PySide6.QtCore import QByteArray, QMimeData, QPoint, Qt, Signal
from PySide6.QtGui import QDrag
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QSlider,
                               QVBoxLayout)

from ..sim import planner
from ..sim import program as P
from ..sim.commands import CommandError
from .inspector import NumberField
from .program_strip import BLOCK_MIME
from .program_view import ProgramState

BLOCKS = [
    ("move", "Move", "go to the tool's current spot"),
    ("pick", "Pick", "grip a part — then click it"),
    ("place", "Place", "put it down — then click where"),
    ("wait", "Wait", "pause for a moment"),
    ("palletize", "Palletize", "a whole pallet from a conveyor"),
    ("ai_pick", "AI pick", "say what to pick — a vision AI decides"),
    ("depalletize", "Depalletize", "clear a pallet — keeps going if it's knocked over"),
]


class BlockTile(QFrame):
    """A draggable block; click = add it after the selected step."""
    activated = Signal(str)

    def __init__(self, kind: str, title: str, sub: str):
        super().__init__(objectName="block")
        self.kind = kind
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 8, 10, 8)
        row.setSpacing(10)
        icon, tint = P.STEP_STYLE[kind]
        ic = QLabel(icon, alignment=Qt.AlignmentFlag.AlignCenter)
        ic.setFixedSize(28, 28)
        ic.setStyleSheet(f"background:{tint}; border-radius:8px;")
        row.addWidget(ic)
        txt = QLabel(f"<b>{title}</b><br><span style='color:#6b7785; font-size:8.5pt'>{sub}</span>")
        row.addWidget(txt, 1)
        self.setToolTip("Drag onto the program strip — or click to add it after the selected step")
        self._press: QPoint | None = None

    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self._press = ev.position().toPoint()

    def mouseMoveEvent(self, ev) -> None:
        if self._press is None or (ev.position().toPoint() - self._press).manhattanLength() < 6:
            return
        self._press = None
        mime = QMimeData()
        mime.setData(BLOCK_MIME, QByteArray(self.kind.encode()))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.setPixmap(self.grab())
        drag.setHotSpot(QPoint(30, 20))
        drag.exec(Qt.DropAction.CopyAction)

    def mouseReleaseEvent(self, ev) -> None:
        if self._press is not None:
            self.activated.emit(self.kind)
        self._press = None


class ProgramPanel(QFrame):
    pick_place = Signal()
    palletize = Signal()
    ai_pick = Signal()
    block_requested = Signal(str, int)
    status = Signal(str)

    def __init__(self, session, state: ProgramState, parent=None):
        super().__init__(parent, objectName="panelLeft")
        self.session, self.state = session, state
        self.setFixedWidth(292)
        col = QVBoxLayout(self)
        col.setContentsMargins(16, 16, 16, 16)
        col.setSpacing(10)
        head = QHBoxLayout()
        head.addWidget(QLabel("Program", objectName="h1"))
        head.addStretch(1)
        self.robot = QComboBox()
        self.robot.setToolTip("Which robot you are programming")
        self.robot.activated.connect(lambda i: self.state.set_robot(self.robot.itemData(i)))
        head.addWidget(self.robot)
        col.addLayout(head)

        big = QPushButton("✨  Pick && place in 3 clicks", objectName="bigAction")
        big.setToolTip("Click a part, then click where it should go — the robot's steps are written for you")
        big.clicked.connect(self.pick_place.emit)
        col.addWidget(big)
        pal = QPushButton("📦  Palletize…", objectName="ghost")
        pal.setToolTip("Stack a whole pallet from a conveyor: pick a pattern and layers, the program is written "
                       "for you")
        pal.clicked.connect(self.palletize.emit)
        ai = QPushButton("🤖  AI pick…", objectName="ghost")
        ai.setToolTip("Say what to pick (\"the red can onto the pallet\") — a vision AI looks through a camera "
                      "and decides; the robot's moves are planned from that")
        ai.clicked.connect(self.ai_pick.emit)
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(pal)
        row.addWidget(ai)
        col.addLayout(row)

        col.addSpacing(4)
        col.addWidget(QLabel("BLOCKS · DRAG ONTO THE PROGRAM", objectName="section"))
        for kind, title, sub in BLOCKS:
            b = BlockTile(kind, title, sub)
            b.activated.connect(lambda k: self.block_requested.emit(k, -1))
            col.addWidget(b)

        col.addSpacing(4)
        col.addWidget(QLabel("SETTINGS", objectName="section"))
        sp = QHBoxLayout()
        sp.addWidget(QLabel("Speed", objectName="subtle"))
        self.speed = QSlider(Qt.Orientation.Horizontal)
        self.speed.setRange(5, 100)
        self.speed.setSingleStep(5)
        self.speed.setPageStep(10)
        self.speed.valueChanged.connect(self._speed_preview)
        self.speed.sliderReleased.connect(self._speed_commit)
        sp.addWidget(self.speed, 1)
        self.speed_lbl = QLabel("70 %")
        self.speed_lbl.setMinimumWidth(42)
        sp.addWidget(self.speed_lbl)
        col.addLayout(sp)
        ap = QHBoxLayout()
        ap.addWidget(QLabel("Approach height", objectName="subtle"))
        ap.addStretch(1)
        self.approach = NumberField(20, 1000, 0, " mm")
        self.approach.setFixedWidth(90)
        self.approach.editingFinished.connect(self._approach_commit)
        ap.addWidget(self.approach)
        col.addLayout(ap)
        self.tool = QLabel("", objectName="subtle")
        self.tool.setWordWrap(True)
        col.addWidget(self.tool)

        exp = QPushButton("⤓  Export URScript…", objectName="ghost")
        exp.setToolTip("Save the program as a .script file for a real UR controller")
        exp.clicked.connect(self._export)
        col.addWidget(exp)
        self.export_btn = exp

        tip = QFrame(objectName="tip")
        t = QVBoxLayout(tip)
        t.setContentsMargins(12, 10, 12, 10)
        lbl = QLabel("<b>Teach by dragging</b><br>Grab the <b>blue handle</b> on the tool and drag it "
                     "(Shift = up/down). The ghost turns <span style='color:#1a9e5f'>green</span>, "
                     "<span style='color:#c7811a'>amber</span> or <span style='color:#d64545'>red</span>. "
                     "Press <b>Space</b> to add a waypoint, <b>R</b> to turn the tool.")
        lbl.setWordWrap(True)
        t.addWidget(lbl)
        col.addWidget(tip)
        col.addStretch(1)
        session.on_changed(self.refresh)
        state.changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        cell = self.session.cell
        robots = cell.robots()
        self.robot.blockSignals(True)
        self.robot.clear()
        for r in robots:
            self.robot.addItem(r.name, r.id)
        rid = self.state.robot
        self.robot.setCurrentIndex(max(0, self.robot.findData(rid)))
        self.robot.setVisible(len(robots) > 1)
        self.robot.blockSignals(False)
        s = P.settings(P.program_of(cell, rid) if rid else None)
        if not self.speed.isSliderDown():
            self.speed.blockSignals(True)
            self.speed.setValue(round(s["speed"] * 100))
            self.speed.blockSignals(False)
            self.speed_lbl.setText(f"{round(s['speed'] * 100)} %")
        if not self.approach.hasFocus():
            self.approach.setValue(s["approach"] * 1000)
        if rid:
            from ..sim import grippers
            g = grippers.of_robot(cell.get(rid).params)
            self.tool.setText(f"Gripper: {g.title} · TCP {g.length * 1000:.0f} mm from the flange "
                              "(change it on the robot in Build mode)")
            from ..sim.library import ROBOTS
            e = ROBOTS.get(cell.get(rid).params.get("model"))
            ur = e is None or e.is_ur
            self.export_btn.setVisible(ur)          # URScript is a UR controller's language
        self.setEnabled(rid is not None)

    def _speed_preview(self, v: int) -> None:
        self.speed_lbl.setText(f"{v} %")
        if not self.speed.isSliderDown():
            self._speed_commit()

    def _speed_commit(self) -> None:
        rid = self.state.robot
        if rid is None:
            return
        v = self.speed.value() / 100
        if abs(P.settings(P.program_of(self.session.cell, rid))["speed"] - v) > 1e-6:
            self.session.stack.run("set_program_settings", {"robot": rid, "speed": v})
            self.status.emit(f"Program speed {v * 100:.0f} %  ·  cycle {self.session.cycle_time:.1f} s")

    def _approach_commit(self) -> None:
        rid = self.state.robot
        if rid is None:
            return
        v = self.approach.value() / 1000
        if abs(P.settings(P.program_of(self.session.cell, rid))["approach"] - v) > 1e-6:
            try:
                self.session.stack.run("set_program_settings", {"robot": rid, "approach": v})
                self.status.emit(f"New picks and places approach from {v * 1000:.0f} mm above")
            except CommandError as e:
                self.status.emit(str(e))

    def _export(self) -> None:
        rid = self.state.robot
        if rid is None:
            return
        cell = self.session.cell
        name = "".join(c for c in f"{cell.name} {cell.get(rid).name}" if c not in '<>:"/\\|?*').strip()
        path, _ = QFileDialog.getSaveFileName(self, "Export URScript", f"{name}.script", "URScript (*.script)")
        if not path:
            return
        text = planner.to_urscript(cell, rid, self.session.plan(rid))
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        self.status.emit(f"Saved {path}")
