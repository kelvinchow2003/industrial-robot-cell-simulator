"""
Custom gripper wizard (PLAN §4.2) — one screen:

1. A shaded preview of the CAD model as it will hang on the flange.
2. Which way the tool points in the file, units, type (vacuum / jaw / clamp),
   weight (estimated from the volume), stroke and rated part weight.
3. A side view: click where the tool centre point (TCP) is — the cup face, or
   the middle of the fingertips. Default: the tip, on the tool axis.
4. "Add to library" — it becomes a Grippers tile and, when opened from a
   robot's Inspector, is mounted on that robot right away.

The work is done by ``sim/grippers.py`` (the same code Claude's
``import_gripper`` uses); this is only the friendly face on it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import (QComboBox, QDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QVBoxLayout)

from ..sim import grippers
from .import_dialog import MeshView
from .inspector import NumberField

FILE_FILTER = "Gripper CAD (*.step *.stp *.stl *.obj *.ply)"
TYPES = [("vacuum", "Vacuum (cups / foam)"), ("jaw", "Jaw (fingers squeeze)"), ("clamp", "Clamp (sacks)")]
AXES = [("z", "+Z (CAD default)"), ("-z", "−Z"), ("y", "+Y"), ("-y", "−Y"), ("x", "+X"), ("-x", "−X")]


def _hanging(mesh):
    """The gripper as it hangs under the flange (tool pointing down) for the 3D preview."""
    if mesh is None:
        return None
    m = mesh.copy()
    m.apply_transform(np.diag([1.0, -1.0, -1.0, 1.0]))
    return m


def _hanging_pt(p):
    return None if p is None else [p[0], -p[1], -p[2]]


class SideView(MeshView):
    """The gripper from the side, flange at the top and the tool pointing down;
    a click sets the TCP (x, z) on the tool's centre plane."""

    def __init__(self, size):
        super().__init__("side", size)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def view_matrix(self) -> np.ndarray:
        return np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])     # screen x = x, screen y (down) = z

    def mousePressEvent(self, ev) -> None:
        if self._tris is None:
            return
        s, ox, oy = self._fit
        self.clicked.emit((ev.position().x() - ox) / s, (ev.position().y() - oy) / s)

    def paintEvent(self, ev) -> None:
        super().paintEvent(ev)
        if self._tris is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        a, b = self._to_screen([-1, 0, 0]), self._to_screen([1, 0, 0])
        p.setPen(QPen(QColor("#d64545"), 2, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(0, a.y()), QPointF(self.width(), b.y()))
        p.setPen(QColor("#d64545"))
        p.drawText(QPointF(6, a.y() - 5), "robot flange")


class GripperDialog(QDialog):
    def __init__(self, path: str, parent=None):
        super().__init__(parent)
        self.path = Path(path)
        self.setWindowTitle(f"Custom gripper — {self.path.name}")
        self.setMinimumWidth(840)
        self.entry: dict | None = None
        self.mesh = None
        self.tcp = None
        self._mass_edited = False
        root = QHBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(18)

        left = QVBoxLayout()
        self.iso = MeshView("iso", (360, 280))
        left.addWidget(self.iso)
        self.size_lbl = QLabel("", objectName="h1")
        left.addWidget(self.size_lbl)
        self.note = QLabel("", objectName="subtle")
        self.note.setWordWrap(True)
        left.addWidget(self.note)
        left.addStretch(1)
        root.addLayout(left)

        right = QVBoxLayout()
        right.setSpacing(8)
        g = QGridLayout()
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(4)
        self.name = QLineEdit(self.path.stem.replace("_", " "))
        self.units = QComboBox()
        for u, label in (("auto", "Auto"), ("mm", "mm"), ("cm", "cm"), ("m", "m"), ("in", "inch")):
            self.units.addItem(label, u)
        self.axis = QComboBox()
        for a, label in AXES:
            self.axis.addItem(label, a)
        self.axis.setToolTip("The direction the tool points (away from the robot) in the CAD file")
        self.type = QComboBox()
        for t, label in TYPES:
            self.type.addItem(label, t)
        self.mass = NumberField(0.05, 50, 2, " kg")
        self.mass.editingFinished.connect(lambda: setattr(self, "_mass_edited", True))
        self.stroke = NumberField(1, 2000, 0, " mm")
        self.rated = NumberField(0.1, 500, 1, " kg")
        self.rated.setValue(15.0)
        rows = [("Name", self.name), ("Units", self.units), ("Tool points", self.axis), ("Type", self.type),
                ("Weight", self.mass), ("Opens to", self.stroke), ("Holds up to", self.rated)]
        self._labels = {}
        for r, (label, w) in enumerate(rows):
            self._labels[label] = QLabel(label, objectName="subtle")
            g.addWidget(self._labels[label], r, 0)
            g.addWidget(w, r, 1)
        right.addLayout(g)
        right.addSpacing(6)
        right.addWidget(QLabel("TOOL CENTRE POINT · CLICK THE SIDE VIEW", objectName="section"))
        self.side = SideView((320, 210))
        self.side.clicked.connect(self._set_tcp)
        right.addWidget(self.side)
        self.tcp_lbl = QLabel("", objectName="subtle")
        self.tcp_lbl.setWordWrap(True)
        right.addWidget(self.tcp_lbl)
        right.addStretch(1)
        btns = QHBoxLayout()
        btns.addStretch(1)
        cancel = QPushButton("Cancel", objectName="ghost")
        cancel.clicked.connect(self.reject)
        self.ok = QPushButton("Add to library", objectName="primary")
        self.ok.clicked.connect(self._accept)
        btns.addWidget(cancel)
        btns.addWidget(self.ok)
        right.addLayout(btns)
        root.addLayout(right, 1)

        self.units.currentIndexChanged.connect(self._reload)
        self.axis.currentIndexChanged.connect(self._reload)
        self.type.currentIndexChanged.connect(self._type_changed)
        self._reload()

    # ------------------------------------------------------------------
    def _reload(self) -> None:
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.mesh, units = grippers.prepare_mesh(self.path, self.units.currentData(), self.axis.currentData())
            ext = self.mesh.extents
            self.tcp = [0.0, 0.0, float(self.mesh.bounds[1][2])]
            self.size_lbl.setText(f"{ext[0] * 1000:.0f} × {ext[1] * 1000:.0f} mm · "
                                  f"{ext[2] * 1000:.0f} mm long")
            auto = " (auto-detected)" if self.units.currentData() == "auto" else ""
            self.note.setText(f"Read as <b>{units}</b>{auto}. The back face is mounted on the flange, centred "
                              "on the tool axis — if it hangs the wrong way, change <b>Tool points</b>.")
            if not self._mass_edited:
                self.mass.setValue(grippers.suggest_mass(self.mesh))
            self.stroke.setValue(round(min(ext[0], ext[1]) * 800))
            self.ok.setEnabled(True)
        except Exception as e:  # noqa: BLE001 - show the reason, keep the dialog open
            self.mesh = None
            self.size_lbl.setText("Can't use this file")
            self.note.setText(str(e))
            self.ok.setEnabled(False)
        finally:
            QGuiApplication.restoreOverrideCursor()
        self.iso.set_mesh(_hanging(self.mesh), _hanging_pt(self.tcp))
        self.side.set_mesh(self.mesh, self.tcp)
        self._type_changed()

    def _type_changed(self) -> None:
        t = self.type.currentData()
        self.stroke.setVisible(t != "vacuum")
        self._labels["Opens to"].setVisible(t != "vacuum")
        self.rated.setValue({"vacuum": 15.0, "jaw": 8.0, "clamp": 30.0}[t])
        self._show_tcp()

    def _set_tcp(self, x: float, z: float) -> None:
        if self.mesh is None:
            return
        hi = float(self.mesh.bounds[1][2])
        self.tcp = [float(x), 0.0, float(min(max(z, 0.005), hi + 0.2))]
        self.iso.grasp, self.side.grasp = _hanging_pt(self.tcp), self.tcp
        self.iso.update()
        self.side.update()
        self._show_tcp()

    def _show_tcp(self) -> None:
        if self.tcp is None:
            return
        x, _, z = (v * 1000 for v in self.tcp)
        where = "the cup face" if self.type.currentData() == "vacuum" else "the middle of the fingertips"
        self.tcp_lbl.setText(f"TCP {z:.0f} mm out from the flange" + (f", {x:.0f} mm off-axis" if abs(x) > 0.5
                                                                         else "") +
                             f" — put it on {where}.")

    def _accept(self) -> None:
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        t = self.type.currentData()
        try:
            self.entry = grippers.import_gripper(
                self.path, type=t, mass=self.mass.value(), tcp=self.tcp, units=self.units.currentData(),
                axis=self.axis.currentData(), name=self.name.text().strip() or None,
                stroke=self.stroke.value() / 1000 if t != "vacuum" else None, max_part_kg=self.rated.value(),
                thumbnail=self.iso.png())
        except Exception as e:  # noqa: BLE001
            self.note.setText(f"⚠ {e}")
            return
        finally:
            QGuiApplication.restoreOverrideCursor()
        self.accept()
