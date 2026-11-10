"""
The CAD import dialog (PLAN §4.3) — one screen:

1. A shaded preview, with the size it will have (units auto-detected, changeable).
2. Weight and material (the weight starts from the material's density).
3. A top view: click where the vacuum cup should take hold (the grasp point).
4. "Add to library" — the collision shape is fitted and the part appears as a
   library tile; when opened by a drop on the scene it is also placed there.

The work is done by ``sim/cad_import.py`` (the same code Claude's
``import_part`` uses); this is only the friendly face on it.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QPointF, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (QComboBox, QDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QVBoxLayout, QWidget)

from ..sim import cad_import, parts
from .inspector import NumberField

FILE_FILTER = "CAD parts (*.step *.stp *.stl *.obj *.ply)"
CAD_SUFFIXES = (".step", ".stp", ".stl", ".obj", ".ply")
PREVIEW_FACES = 5000


def _shade(mesh, view: np.ndarray):
    """Triangles projected by the 3x3 ``view`` (rows: screen x, screen y, depth),
    sorted back to front, with a simple lambert shade."""
    v = mesh.vertices @ view.T
    n = mesh.face_normals @ view.T
    front = n[:, 2] > 1e-6                     # depth grows toward the viewer: drop back faces
    tris = v[mesh.faces[front]]
    n = n[front]
    depth = tris[:, :, 2].max(axis=1)
    order = np.argsort(depth)
    light = np.array([-0.3, -0.5, -0.8])
    light /= np.linalg.norm(light)
    lum = 0.35 + 0.65 * np.clip(-(n @ light), 0, 1)
    if view[2, 2] == 1.0:                       # top view: higher surfaces lighter, so steps show
        z = tris[:, :, 2].mean(axis=1)
        lum = 0.55 + 0.45 * (z - z.min()) / max(float(np.ptp(z)), 1e-9)
    return tris[order][:, :, :2], lum[order]


class MeshView(QWidget):
    """Shaded projection of the part; in 'top' mode a click sets the grasp point."""
    clicked = Signal(float, float)        # part-frame x, y (m)

    def __init__(self, mode: str, size: tuple[int, int]):
        super().__init__()
        self.mode = mode
        self.setFixedSize(*size)
        self.mesh = None
        self.grasp = None
        self._tris = None
        self._lum = None
        self._fit = (1.0, 0.0, 0.0)
        if mode == "top":
            self.setCursor(Qt.CursorShape.CrossCursor)

    def view_matrix(self) -> np.ndarray:
        if self.mode == "top":                         # looking down: x right, y up on screen
            return np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1.0]])
        az, el = math.radians(-35), math.radians(28)
        Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, math.cos(el), -math.sin(el)], [0, math.sin(el), math.cos(el)]])
        M = Rx @ Rz
        return np.array([M[0], -M[2], M[1]])            # screen x, screen y (down), depth

    def set_mesh(self, mesh, grasp) -> None:
        self.mesh, self.grasp = mesh, grasp
        if mesh is None:
            self._tris = None
            self.update()
            return
        if len(mesh.faces) > PREVIEW_FACES:
            mesh = mesh.simplify_quadric_decimation(face_count=PREVIEW_FACES)
        self._tris, self._lum = _shade(mesh, self.view_matrix())
        pts = self._tris.reshape(-1, 2)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        s = 0.82 * min(self.width() / max(hi[0] - lo[0], 1e-9), self.height() / max(hi[1] - lo[1], 1e-9))
        self._fit = (s, self.width() / 2 - s * (lo[0] + hi[0]) / 2, self.height() / 2 - s * (lo[1] + hi[1]) / 2)
        self.update()

    def _to_screen(self, p) -> QPointF:
        s, ox, oy = self._fit
        q = self.view_matrix() @ np.asarray(p, float)
        return QPointF(ox + s * q[0], oy + s * q[1])

    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#f4f6f9"))
        if self._tris is None:
            p.setPen(QColor("#7b8794"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No preview")
            return
        s, ox, oy = self._fit
        base = QColor("#7f9bbf")
        p.setPen(Qt.PenStyle.NoPen)
        for tri, lum in zip(self._tris, self._lum):
            c = QColor.fromRgbF(base.redF() * lum, base.greenF() * lum, base.blueF() * lum)
            p.setBrush(c)
            p.setPen(QPen(c, 0.6))
            p.drawPolygon(QPolygonF([QPointF(ox + s * x, oy + s * y) for x, y in tri]))
        if self.grasp is not None:
            g = self._to_screen(self.grasp)
            p.setPen(QPen(QColor("white"), 2))
            p.setBrush(QColor("#1a9e5f"))
            p.drawEllipse(g, 7, 7)
            p.setPen(QPen(QColor("#1a9e5f"), 1.5))
            p.drawLine(QPointF(g.x() - 13, g.y()), QPointF(g.x() + 13, g.y()))
            p.drawLine(QPointF(g.x(), g.y() - 13), QPointF(g.x(), g.y() + 13))

    def mousePressEvent(self, ev) -> None:
        if self.mode != "top" or self._tris is None:
            return
        s, ox, oy = self._fit
        x = (ev.position().x() - ox) / s
        y = -(ev.position().y() - oy) / s
        self.clicked.emit(x, y)

    def png(self) -> bytes:
        pm = QPixmap(self.size())
        pm.fill(Qt.GlobalColor.transparent)
        self.render(pm)
        ba = QByteArray()
        buf = QBuffer(ba)
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        pm.save(buf, "PNG")
        return bytes(ba.data())


class ImportDialog(QDialog):
    def __init__(self, path: str, parent=None):
        super().__init__(parent)
        self.path = Path(path)
        self.setWindowTitle(f"Import part — {self.path.name}")
        self.setMinimumWidth(820)
        self.entry: dict | None = None
        self.mesh = None
        self.grasp = None
        self._mass_edited = False
        root = QHBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(18)

        left = QVBoxLayout()
        self.iso = MeshView("iso", (380, 300))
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
        self.up = QComboBox()
        self.up.addItem("Z is up (CAD)", "z")
        self.up.addItem("Y is up", "y")
        self.mass = NumberField(0.001, 2000, 3, " kg")
        self.mass.editingFinished.connect(self._mass_typed)
        self.material = QComboBox()
        for m in parts.MATERIALS:
            self.material.addItem(m, m)
        self.material.setCurrentIndex(self.material.findData("steel"))
        self.collision = QComboBox()
        for c, label in (("auto", "Automatic (recommended)"), ("box", "Box"), ("cylinder", "Cylinder"),
                         ("hull", "Convex hull"), ("decompose", "Convex pieces (CoACD)")):
            self.collision.addItem(label, c)
        rows = [("Name", self.name), ("Units", self.units), ("Orientation", self.up), ("Weight", self.mass),
                ("Material", self.material), ("Collision", self.collision)]
        for r, (label, w) in enumerate(rows):
            g.addWidget(QLabel(label, objectName="subtle"), r, 0)
            g.addWidget(w, r, 1)
        right.addLayout(g)
        right.addSpacing(6)
        right.addWidget(QLabel("GRASP POINT · CLICK THE TOP VIEW", objectName="section"))
        self.top = MeshView("top", (300, 190))
        self.top.clicked.connect(self._set_grasp)
        right.addWidget(self.top)
        self.grasp_lbl = QLabel("", objectName="subtle")
        right.addWidget(self.grasp_lbl)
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
        self.up.currentIndexChanged.connect(self._reload)
        self.material.currentIndexChanged.connect(self._suggest_mass)
        self._reload()

    # ------------------------------------------------------------------
    def _reload(self) -> None:
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.mesh, units, _ = cad_import.load_mesh(self.path, self.units.currentData(), self.up.currentData())
            self.props = cad_import.mass_properties(self.mesh)
            self.grasp = cad_import.default_grasp(self.mesh)
            L, W, H = (v * 1000 for v in self.mesh.extents)
            self.size_lbl.setText(f"{L:.0f} × {W:.0f} × {H:.0f} mm")
            auto = " (auto-detected)" if self.units.currentData() == "auto" else ""
            self.note.setText(f"Read as <b>{units}</b>{auto} — if the size looks wrong, change Units.<br>"
                              f"Volume {self.props['volume'] * 1e6:.1f} cm³. {self.props['note']}")
            self.ok.setEnabled(True)
        except Exception as e:  # noqa: BLE001 - show the reason, keep the dialog open
            self.mesh = None
            self.size_lbl.setText("Can't use this file")
            self.note.setText(str(e))
            self.ok.setEnabled(False)
        finally:
            QGuiApplication.restoreOverrideCursor()
        self.iso.set_mesh(self.mesh, self.grasp)
        self.top.set_mesh(self.mesh, self.grasp)
        self._suggest_mass()
        self._show_grasp()

    def _suggest_mass(self) -> None:
        if self.mesh is not None and not self._mass_edited:
            self.mass.setValue(cad_import.suggest_mass(self.props["volume"], self.material.currentData()))

    def _mass_typed(self) -> None:
        self._mass_edited = True

    def _set_grasp(self, x: float, y: float) -> None:
        g = cad_import.grasp_at(self.mesh, x, y) if self.mesh is not None else None
        if g is None:
            self.grasp_lbl.setText("⚠ Nothing there to hold — click on the part")
            return
        self.grasp = g
        self.iso.grasp = self.top.grasp = g
        self.iso.update()
        self.top.update()
        self._show_grasp()

    def _show_grasp(self) -> None:
        if self.grasp is not None:
            g = [v * 1000 for v in self.grasp]
            self.grasp_lbl.setText(f"The cup holds it at {g[0]:.0f}, {g[1]:.0f}, {g[2]:.0f} mm (from the bottom "
                                   "centre)")

    def _accept(self) -> None:
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.entry = cad_import.import_part(
                self.path, mass=self.mass.value(), material=self.material.currentData(),
                units=self.units.currentData(), up=self.up.currentData(), name=self.name.text().strip() or None,
                grasp=self.grasp, collision=self.collision.currentData(), thumbnail=self.iso.png())
        except Exception as e:  # noqa: BLE001
            self.note.setText(f"⚠ {e}")
            return
        finally:
            QGuiApplication.restoreOverrideCursor()
        self.accept()
