"""
AI pick dialog (PLAN §4.9, Phase 6a) — one screen:

1. Type what the robot should do ("pick the red can and put it on the pallet").
2. Choose the camera it looks through and the planner (Claude — a VLM — or offline rules).
3. **Look & decide**: the camera image appears with numbers on the parts and letters on the
   places; the AI's choice is outlined in green, with its reason underneath.
4. **Add to program**: an AI pick card, planned like any pick & place.

It runs the same ``ai_pick`` API method Claude uses over MCP.
"""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QImage, QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QVBoxLayout)

from ..sim import ai_pick, cameras, vision
from ..sim import program as P
from ..sim.commands import CommandError

EXAMPLES = ["pick the red can and put it on the pallet", "put the nearest carton on the table",
            "move the left bottle onto table 2"]


class AiPickDialog(QDialog):
    def __init__(self, session, robot: str, step: str = "", parent=None):
        super().__init__(parent)
        self.session, self.cell, self.robot = session, session.cell, robot
        self.step = step or None
        self.decision: dict | None = None
        self.result_: dict | None = None
        old = P.find_step(self.cell, step)[2] if step else None
        self.setWindowTitle("AI pick")
        self.setMinimumSize(1000, 600)
        root = QHBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(18)

        left = QVBoxLayout()
        self.view = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.view.setMinimumSize(640, 480)
        self.view.setStyleSheet("background:#f4f6f8; border-radius:8px; color:#6b7785;")
        self.view.setText("Press “Look & decide” — the camera image appears here,\n"
                          "with numbers on the parts and letters on the places.")
        left.addWidget(self.view, 1)
        self.caption = QLabel(objectName="subtle")
        self.caption.setWordWrap(True)
        left.addWidget(self.caption)
        root.addLayout(left, 1)

        right = QVBoxLayout()
        right.setSpacing(8)
        right.addWidget(QLabel("AI pick", objectName="h1"))
        intro = QLabel("Tell the robot what to do in plain words. A vision AI looks through a camera, "
                       "chooses the part and the place, and the robot's moves are planned from that.",
                       objectName="subtle")
        intro.setWordWrap(True)
        right.addWidget(intro)
        self.text = QLineEdit(old.get("instruction", "") if old else "")
        self.text.setPlaceholderText(EXAMPLES[0])
        self.text.returnPressed.connect(self._look)
        right.addWidget(self.text)
        ex = QLabel("e.g. " + " · ".join(f"<i>{e}</i>" for e in EXAMPLES[1:]), objectName="subtle")
        ex.setWordWrap(True)
        right.addWidget(ex)
        g = QGridLayout()
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(6)
        self.camera = QComboBox()
        for name, title in cameras.names(self.cell).items():
            self.camera.addItem(title, name)
        want = (old.get("decision") or {}).get("camera") if old else None
        if not want and self.camera.count():
            want = cameras.resolve(self.cell, None)          # a cell camera first, wrist cameras after
        self.camera.setCurrentIndex(max(0, self.camera.findData(want)))
        self.camera.currentIndexChanged.connect(
            lambda _: self._show(vision.marked(self.session.engine, self.camera.currentData(), 800, 600)))
        self.planner = QComboBox()
        ready = ai_pick.claude_available()
        self.planner.addItem("Auto  ·  " + ("Claude" if ready else "offline (Claude not set up)"), "auto")
        self.planner.addItem("Claude  ·  vision AI", "claude")
        self.planner.addItem("Offline  ·  reads the words", "offline")
        from ..sim import models as M
        for m in M.list_models():                       # pick-point models trained in Train mode
            if m.get("kind") == "pickpoint":
                ev = m.get("evaluation")
                self.planner.addItem(f"Model  ·  {m['name']}" + (f" ({round(ev['success_rate'] * 100)} %)" if ev else ""),
                                     f"model:{m['name']}")
        g.addWidget(QLabel("Camera", objectName="subtle"), 0, 0)
        g.addWidget(self.camera, 0, 1)
        g.addWidget(QLabel("Planner", objectName="subtle"), 1, 0)
        g.addWidget(self.planner, 1, 1)
        right.addLayout(g)
        if not ready:
            note = QLabel("To use Claude, set <b>ANTHROPIC_API_KEY</b> on this PC (or run <code>ant auth "
                          "login</code>) and restart. The offline planner understands colours, kinds, names "
                          "and left / right / nearest / biggest.", objectName="subtle")
            note.setWordWrap(True)
            right.addWidget(note)
        self.look = QPushButton("👁  Look && decide", objectName="primary")
        self.look.clicked.connect(self._look)
        right.addWidget(self.look)
        self.answer = QLabel()
        self.answer.setWordWrap(True)
        self.answer.setTextFormat(Qt.TextFormat.RichText)
        right.addWidget(self.answer)
        right.addStretch(1)
        btns = QHBoxLayout()
        btns.addStretch(1)
        cancel = QPushButton("Cancel", objectName="ghost")
        cancel.clicked.connect(self.reject)
        self.ok = QPushButton("Update card" if old else "Add to program", objectName="primary")
        self.ok.setEnabled(False)
        self.ok.clicked.connect(self._accept)
        btns.addWidget(cancel)
        btns.addWidget(self.ok)
        right.addLayout(btns)
        root.addLayout(right)
        if self.camera.count() == 0:
            self.look.setEnabled(False)
            self.answer.setText("<span style='color:#d64545'>⚠ No camera yet — add one from the library "
                                "(Cameras) or turn on the robot's wrist camera.</span>")
        else:
            self._show(vision.marked(self.session.engine, self.camera.currentData(), 800, 600))

    def _show(self, mk: vision.Marks) -> None:
        img = mk.image
        h, w = img.shape[:2]
        q = QImage(img.copy().data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self.view.setPixmap(QPixmap.fromImage(q).scaled(self.view.width(), self.view.height(),
                                                        Qt.AspectRatioMode.KeepAspectRatio,
                                                        Qt.TransformationMode.SmoothTransformation))
        n = len(mk.parts)
        self.caption.setText(f"{self.camera.currentText()} · sees {n} part{'s' * (n != 1)} (blue numbers) and "
                             f"{len(mk.places)} place{'s' * (len(mk.places) != 1)} (orange letters)")
        self.marks = mk

    def _look(self) -> None:
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            d = ai_pick.ask(self.session.engine, self.text.text() or self.text.placeholderText(),
                            self.camera.currentData(), self.planner.currentData(), self.robot)
        except ai_pick.AIError as e:
            self.answer.setText(f"<span style='color:#d64545'>⚠ {e}</span>")
            self.ok.setEnabled(False)
            return
        finally:
            QGuiApplication.restoreOverrideCursor()
        self.decision = d
        self._show(vision.marked(self.session.engine, d["camera"], 800, 600, highlight=[d["part"], d["target"]]))
        p, t = self.session.engine.part_obj(d["part"]), self.cell.objects.get(d["target"])
        who = {"claude": "Claude", "offline": "Offline planner",
               "model": f"Model “{d.get('model')}”"}.get(d["planner"], d["planner"])
        self.answer.setText(f"<b>{p.name} → {t.name}</b><br><span style='color:#4a5664'>{who}: "
                            f"{d.get('reason', '')}</span>")
        self.ok.setEnabled(True)

    def _accept(self) -> None:
        if self.decision is None:
            return
        args = {"instruction": self.decision["instruction"], "decision": self.decision}
        args.update({"step": self.step} if self.step else {"robot": self.robot})
        try:
            self.result_ = self.session.stack.run("ai_pick", args)
        except CommandError as e:
            self.answer.setText(f"<span style='color:#d64545'>⚠ {e}</span>")
            return
        self.accept()
