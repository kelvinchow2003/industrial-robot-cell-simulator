"""
The program strip (PLAN §2.4): the robot's program as a row of cards along the
bottom of Program mode.

* Click a card to select it — its waypoint lights up in 3D (and the reverse).
* Drag a card to reorder; drop a block from the left panel to insert a step
  exactly where it lands.
* A card turns amber / red with a one-line reason when the robot can't do it.
"""
from __future__ import annotations

from PySide6.QtCore import QByteArray, QMimeData, QPoint, Qt, Signal
from PySide6.QtGui import QDrag
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout,
                               QWidget)

from ..sim import program as P
from ..sim.commands import CommandError
from .program_view import ProgramState

STEP_MIME = "application/x-cellsim-step"
BLOCK_MIME = "application/x-cellsim-block"
CARD_W = 168


class StepCard(QFrame):
    clicked = Signal(str)

    def __init__(self, step: dict, n: int, title: str, sub: str, level: str, reason: str, selected: bool):
        super().__init__(objectName="stepCard")
        self.sid = step["id"]
        self.setFixedWidth(CARD_W)
        self.setProperty("sel", selected)
        self.setProperty("level", level)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        col = QVBoxLayout(self)
        col.setContentsMargins(10, 8, 10, 8)
        col.setSpacing(3)
        top = QHBoxLayout()
        top.setSpacing(6)
        icon, tint = P.STEP_STYLE[step["type"]]
        ic = QLabel(icon, objectName="cardIcon", alignment=Qt.AlignmentFlag.AlignCenter)
        ic.setFixedSize(22, 22)
        ic.setStyleSheet(f"background:{tint}; border-radius:6px;")
        top.addWidget(ic)
        t = QLabel(objectName="cardTitle")
        t.setText(t.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, CARD_W - 64))
        top.addWidget(t, 1)
        top.addWidget(QLabel(str(n), objectName="cardNum"))
        col.addLayout(top)
        s = QLabel(reason or sub, objectName="cardWarn" if level == "warn" else
                   "cardBad" if level == "bad" else "cardSub")
        s.setWordWrap(True)
        s.setMaximumHeight(34)
        col.addWidget(s)
        tip = f"{title}\n{reason or sub}\n\nClick to see it in 3D · drag to reorder · Delete removes it"
        self.setToolTip(tip)
        self._press: QPoint | None = None

    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self._press = ev.position().toPoint()

    def mouseMoveEvent(self, ev) -> None:
        if self._press is None or (ev.position().toPoint() - self._press).manhattanLength() < 6:
            return
        self._press = None
        mime = QMimeData()
        mime.setData(STEP_MIME, QByteArray(self.sid.encode()))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.setPixmap(self.grab())
        drag.setHotSpot(QPoint(CARD_W // 2, 20))
        drag.exec(Qt.DropAction.MoveAction)

    def mouseReleaseEvent(self, ev) -> None:
        if self._press is not None:
            self.clicked.emit(self.sid)
        self._press = None


class _Row(QWidget):
    """The cards plus a drop indicator; accepts card moves and new blocks."""
    dropped_step = Signal(str, int)      # step id, new index
    dropped_block = Signal(str, int)     # block type, insert index

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.lay = QHBoxLayout(self)
        self.lay.setContentsMargins(2, 2, 2, 4)
        self.lay.setSpacing(10)
        self.cards: list[StepCard] = []
        self.marker = QFrame(self, objectName="dropMarker")
        self.marker.setFixedWidth(3)
        self.marker.hide()

    def _index_at(self, x: float) -> int:
        for i, c in enumerate(self.cards):
            if x < c.geometry().center().x():
                return i
        return len(self.cards)

    def _show_marker(self, i: int) -> None:
        if self.cards:
            x = (self.cards[i].geometry().left() - 6 if i < len(self.cards)
                 else self.cards[-1].geometry().right() + 4)
            h = self.cards[0].height()
        else:
            x, h = 4, 70
        self.marker.setGeometry(x, 2, 3, h)
        self.marker.show()
        self.marker.raise_()

    def dragEnterEvent(self, ev) -> None:
        if ev.mimeData().hasFormat(STEP_MIME) or ev.mimeData().hasFormat(BLOCK_MIME):
            ev.acceptProposedAction()

    def dragMoveEvent(self, ev) -> None:
        self._show_marker(self._index_at(ev.position().x()))
        ev.acceptProposedAction()

    def dragLeaveEvent(self, ev) -> None:
        self.marker.hide()

    def dropEvent(self, ev) -> None:
        self.marker.hide()
        i = self._index_at(ev.position().x())
        md = ev.mimeData()
        if md.hasFormat(STEP_MIME):
            sid = bytes(md.data(STEP_MIME)).decode()
            cur = next((k for k, c in enumerate(self.cards) if c.sid == sid), None)
            if cur is not None:
                self.dropped_step.emit(sid, i - 1 if i > cur else i)
        elif md.hasFormat(BLOCK_MIME):
            self.dropped_block.emit(bytes(md.data(BLOCK_MIME)).decode(), i)
        ev.acceptProposedAction()


class ProgramStrip(QFrame):
    block_requested = Signal(str, int)     # block type, insert index (-1 = after selection)
    status = Signal(str)

    def __init__(self, session, state: ProgramState, parent=None):
        super().__init__(parent, objectName="bottom")
        self.session, self.state = session, state
        self.setFixedHeight(146)
        col = QVBoxLayout(self)
        col.setContentsMargins(16, 10, 16, 10)
        col.setSpacing(8)
        head = QHBoxLayout()
        head.setSpacing(10)
        self.title = QLabel("Program", objectName="h1")
        head.addWidget(self.title)
        self.info = QLabel("", objectName="subtle")
        head.addWidget(self.info, 1)
        self.add_wp = QPushButton("＋  Waypoint", objectName="ghost")
        self.add_wp.setToolTip("Add a waypoint where the tool is now (Space)")
        self.add_wp.clicked.connect(lambda: self.block_requested.emit("move", -1))
        self.clear = QPushButton("Clear", objectName="ghost")
        self.clear.setToolTip("Delete every step (Ctrl+Z brings them back)")
        self.clear.clicked.connect(self._clear)
        for b in (self.add_wp, self.clear):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            head.addWidget(b)
        col.addLayout(head)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.row = _Row()
        self.row.setObjectName("stripRow")
        self.row.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.row.dropped_step.connect(self._move)
        self.row.dropped_block.connect(lambda t, i: self.block_requested.emit(t, i))
        self.scroll.setWidget(self.row)
        self.scroll.viewport().setObjectName("panel")
        col.addWidget(self.scroll, 1)
        self._sig = None
        session.on_changed(self.refresh)
        state.changed.connect(self.refresh)

    def _clear(self) -> None:
        rid = self.state.robot
        if rid and self.state.steps():
            self.state.set_step(None)
            self.session.stack.run("clear_program", {"robot": rid})
            self.status.emit("Cleared the program  ·  Ctrl+Z to undo")

    def _move(self, sid: str, index: int) -> None:
        try:
            self.session.stack.run("move_step", {"step": sid, "index": index})
            self.state.set_step(sid)
        except CommandError as e:
            self.status.emit(str(e))

    def refresh(self) -> None:
        if not self.isVisible():
            self._sig = None
            return
        self.state.validate()
        cell, rid = self.session.cell, self.state.robot
        steps = self.state.steps()
        plan = self.session.plan(rid) if rid else None
        sps = {sp.id: sp for sp in plan.steps} if plan else {}
        rows = []
        for n, s in enumerate(steps, 1):
            sp = sps.get(s["id"])
            rows.append((s["id"], s["type"], n, P.step_title(cell, s), P.step_subtitle(cell, s),
                         sp.level if sp else "ok", sp.reason if sp else "", s["id"] == self.state.step))
        sig = (rid, tuple(rows))
        if sig == self._sig:
            return
        self._sig = sig
        robot = cell.objects.get(rid or "")
        self.title.setText(f"Program · {robot.name}" if robot else "Program")
        if not rid:
            self.info.setText("Add a robot in Build mode first")
        elif not steps:
            self.info.setText("Empty — click ✨ Pick & place in 3 clicks, drag in blocks, or drag the tool and "
                              "press Space to add a waypoint")
        else:
            bad = sum(1 for r in rows if r[5] == "bad")
            warn = sum(1 for r in rows if r[5] == "warn")
            state = (f"⛔ {bad} step{'s' * (bad != 1)} can't be done" if bad else
                     f"⚠ {warn} warning{'s' * (warn != 1)}" if warn else "✓ all steps reachable")
            self.info.setText(f"{len(steps)} steps  ·  cycle {plan.duration:.1f} s  ·  {state}  ·  "
                              "drag cards to reorder · click a card to see it in 3D")
        self.clear.setEnabled(bool(steps))
        self.add_wp.setEnabled(bool(rid))
        # rebuild the cards
        lay = self.row.lay
        while lay.count():
            it = lay.takeAt(0)
            w = it.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.row.cards = []
        for sid, stype, n, title, sub, level, reason, sel in rows:
            step = next(s for s in steps if s["id"] == sid)
            card = StepCard(step, n, title, sub, level, reason, sel)
            card.clicked.connect(self._click)
            lay.addWidget(card)
            self.row.cards.append(card)
        drop = QLabel("＋  drop a block here", objectName="dropCard", alignment=Qt.AlignmentFlag.AlignCenter)
        drop.setFixedWidth(CARD_W)
        drop.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        lay.addWidget(drop)
        lay.addStretch(1)
        sel = next((c for c in self.row.cards if c.sid == self.state.step), None)
        if sel is not None:
            self.scroll.ensureWidgetVisible(sel, 40, 0)

    def _click(self, sid: str) -> None:
        self.state.set_step(None if sid == self.state.step else sid)

    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        self.refresh()
