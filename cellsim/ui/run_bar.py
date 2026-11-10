"""
Run mode's footer: play / pause / reset / next step / speed / loop, the cycle
time, and a timeline with one lane per robot (click or drag to scrub).
"""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ..sim import program as P

SEG = {"move": "#cfe0fb", "pick": "#bfe8d2", "place": "#f6c9c9", "wait": "#e5e8ec"}
SEG_EDGE = {"move": "#1f6feb", "pick": "#1a9e5f", "place": "#d64545", "wait": "#7b8794"}
LANE_LABEL_W = 84


class Timeline(QWidget):
    seek = Signal(float)

    def __init__(self, session):
        super().__init__()
        self.session = session
        self.setMinimumHeight(40)
        self.setMouseTracking(True)
        self._scrubbing = False

    def _span(self) -> float:
        return max(self.session.cycle_time, 0.1)

    def _t_at(self, x: float) -> float:
        w = max(1, self.width() - LANE_LABEL_W - 8)
        return min(max(0.0, (x - LANE_LABEL_W) / w * self._span()), self._span())

    def mousePressEvent(self, ev) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self._scrubbing = True
            self.seek.emit(self._t_at(ev.position().x()))

    def mouseMoveEvent(self, ev) -> None:
        if self._scrubbing:
            self.seek.emit(self._t_at(ev.position().x()))
            return
        t = self._t_at(ev.position().x())
        tip = ""
        cell = self.session.cell
        for rid, plan in self.session.plans().items():
            sp = next((s for s in plan.steps if s.t0 <= t < s.t1), None)
            if sp is not None:
                try:
                    _, _, st = P.find_step(cell, sp.id)
                    tip += f"{cell.get(rid).name}: {P.step_title(cell, st)} ({sp.t0:.1f}–{sp.t1:.1f} s)\n"
                except KeyError:
                    pass
        self.setToolTip(tip.strip())

    def mouseReleaseEvent(self, ev) -> None:
        self._scrubbing = False

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        cell = self.session.cell
        plans = [(rid, pl) for rid, pl in self.session.plans().items() if pl.steps]
        span = self._span()
        x0, w = LANE_LABEL_W, max(1, self.width() - LANE_LABEL_W - 8)
        if not plans:
            p.setPen(QColor("#7b8794"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "No program yet — write one in Program mode (physics still runs)")
            return
        lane_h = min(26.0, (self.height() - 4) / len(plans))
        small = QFont("Segoe UI", 8)
        for k, (rid, plan) in enumerate(plans):
            y = 2 + k * lane_h
            p.setPen(QColor("#4a5664"))
            p.setFont(small)
            p.drawText(QRectF(0, y, x0 - 8, lane_h - 3), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                       cell.objects[rid].name if rid in cell.objects else rid)
            for n, sp in enumerate(plan.steps, 1):
                if sp.t1 <= sp.t0:
                    continue
                r = QRectF(x0 + sp.t0 / span * w, y, max(2.0, (sp.t1 - sp.t0) / span * w) - 1.5, lane_h - 3)
                bad = sp.level == "bad"
                p.setPen(QPen(QColor("#d64545" if bad else SEG_EDGE[sp.type]), 1))
                p.setBrush(QColor("#fde8e8" if bad else SEG[sp.type]))
                p.drawRoundedRect(r, 4, 4)
                if r.width() > 18:
                    p.setPen(QColor("#1b2430"))
                    p.drawText(r, Qt.AlignmentFlag.AlignCenter, str(n))
        # play-head
        t = self.session.run_time
        x = x0 + min(t, span) / span * w
        p.setPen(QPen(QColor("#1b2430"), 2))
        p.drawLine(int(x), 0, int(x), self.height())


class RunBar(QFrame):
    play_toggled = Signal()

    def __init__(self, session, parent=None):
        super().__init__(parent, objectName="bottom")
        self.session = session
        self.setFixedHeight(132)
        col = QVBoxLayout(self)
        col.setContentsMargins(16, 10, 16, 10)
        col.setSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.play = QPushButton("▶  Play", objectName="primary")
        self.play.setMinimumWidth(100)
        self.play.setToolTip("Run the program with physics (Space)")
        self.play.clicked.connect(self.play_toggled.emit)
        row.addWidget(self.play)
        rst = QPushButton("⟲  Reset", objectName="ghost")
        rst.setToolTip("Back to the start")
        rst.clicked.connect(self._reset)
        row.addWidget(rst)
        nxt = QPushButton("⏭  Next step", objectName="ghost")
        nxt.setToolTip("Run to the end of the current step, then pause")
        nxt.clicked.connect(self._next)
        row.addWidget(nxt)
        self.speed = QComboBox()
        for s in (0.25, 0.5, 1.0, 2.0, 4.0):
            self.speed.addItem(f"{s:g}×", s)
        self.speed.setCurrentIndex(2)
        self.speed.setToolTip("Playback speed")
        self.speed.currentIndexChanged.connect(lambda i: setattr(self.session, "speed", self.speed.itemData(i)))
        row.addWidget(self.speed)
        self.loop = QCheckBox("Loop")
        self.loop.setToolTip("Start again when the cycle ends")
        self.loop.toggled.connect(lambda v: setattr(self.session, "loop", bool(v)))
        row.addWidget(self.loop)
        row.addSpacing(10)
        self.time = QLabel("0.00 s", objectName="hud")
        self.time.setMinimumWidth(130)
        row.addWidget(self.time)
        row.addStretch(1)
        self.stats = QLabel("", objectName="hud")
        row.addWidget(self.stats)
        for b in (self.play, rst, nxt):
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        col.addLayout(row)
        self.timeline = Timeline(session)
        self.timeline.seek.connect(self._seek)
        col.addWidget(self.timeline, 1)

    def _reset(self) -> None:
        self.session.playing = False
        self.session.reset()
        self.refresh()

    def _next(self) -> None:
        self.session.step_to_next()
        self.refresh()

    def _seek(self, t: float) -> None:
        self.session.playing = False
        self.session.seek(t)
        self.refresh()

    def refresh(self) -> None:
        s = self.session
        self.play.setText("⏸  Pause" if s.playing else "▶  Play")
        cyc = s.cycle_time
        self.time.setText(f"{s.run_time:5.2f} / {cyc:.2f} s" if cyc else f"t {s.engine.time:.2f} s")
        places = sum(1 for p in s.cell.programs.values() for st in p.get("steps", []) if st["type"] == "place")
        txt = f"Cycle {cyc:.1f} s" if cyc else ""
        if places and cyc:
            txt += f"   ·   {3600 * places / cyc:.0f} places / h"
        if s.runner is not None:
            missed = sum(1 for e in s.runner.log if e.kind == "missed")
            if missed:
                txt += f"   ·   ⚠ {missed} missed pick{'s' * (missed != 1)}"
            if s.finished:
                knocked = s.knocked()
                if knocked:
                    names = ", ".join(s.cell.objects[k].name for k in knocked[:3])
                    txt += f"   ·   ⚠ knocked {names}"
                elif not missed:
                    txt += "   ·   ✓ cycle complete"
        self.stats.setText(txt)
        self.timeline.update()
