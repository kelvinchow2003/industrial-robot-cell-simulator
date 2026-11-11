"""
Palletizing wizard (PLAN §4.6) — one screen:

* left: the **layer editor**, a top view of the pallet with every box of the
  layer. Drag boxes around (they snap to the pallet edges, to each other and to
  a 5 mm grid), double-click or **R** turns one 90°, **Delete** removes it,
  "+ Box" adds one in the first free spot. Odd and even layers are edited
  separately; the numbers are the order the robot places them in.
* right: where the boxes come from (a conveyor), the pattern (column /
  interlock / pinwheel, each with how many boxes it fits), layers, gap and
  overhang, and a live summary with anything that looks unstable.

"Write program" runs the one ``palletize`` command Claude uses too: a single
Palletize card that the planner expands into every pick and place.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QDialog, QGridLayout, QHBoxLayout, QLabel, QPushButton,
                               QSizePolicy, QVBoxLayout, QWidget)

from ..sim import conveyor
from ..sim import pallet_pattern as pp
from ..sim import program as P
from ..sim.commands import CommandError
from .inspector import NumberField

SNAP = 0.015          # m: edges within this snap together
GRID = 0.005


class LayerEditor(QWidget):
    """Top view of one pallet layer; boxes can be dragged, turned, added and removed."""
    changed = Signal(list)          # the new layout [(x, y, yaw), ...]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(460, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.pallet = (1.2, 0.8)
        self.box = (0.4, 0.3)
        self.layout_: list[list[float]] = []
        self.below: list[tuple] = []           # the layer underneath (drawn faintly)
        self.order: list[int] = []             # place order (index into layout_) for the numbers
        self.overhang = 0.02
        self.robot_dir = np.array([0.0, -1.0])
        self.sel: int | None = None
        self._drag: tuple | None = None        # (index, grab offset x, y)
        self._hover: int | None = None

    # ---- data ------------------------------------------------------------------------
    def set_data(self, pallet, box, layout, below, order, overhang, robot_dir) -> None:
        self.pallet, self.box = (float(pallet[0]), float(pallet[1])), (float(box[0]), float(box[1]))
        self.layout_ = [list(map(float, c)) for c in layout]
        self.below, self.order = list(below), list(order)
        self.overhang = float(overhang)
        n = float(np.linalg.norm(robot_dir))
        self.robot_dir = np.asarray(robot_dir, float) / n if n > 1e-6 else np.array([0.0, -1.0])
        if self.sel is not None and self.sel >= len(self.layout_):
            self.sel = None
        self.update()

    # ---- geometry --------------------------------------------------------------------------
    def _scale(self) -> tuple[float, float, float]:
        L, W = self.pallet
        span_x, span_y = L + 2 * self.overhang + 0.24, W + 2 * self.overhang + 0.24
        s = min(self.width() / span_x, self.height() / span_y)
        return s, self.width() / 2, self.height() / 2

    def _to_screen(self, x: float, y: float) -> QPointF:
        s, cx, cy = self._scale()
        return QPointF(cx + x * s, cy - y * s)

    def _to_pallet(self, p: QPointF) -> tuple[float, float]:
        s, cx, cy = self._scale()
        return (p.x() - cx) / s, (cy - p.y()) / s

    def _rect(self, c) -> QRectF:
        fx, fy = pp.footprint(self.box[0], self.box[1], c[2])
        a, b = self._to_screen(c[0] - fx / 2, c[1] + fy / 2), self._to_screen(c[0] + fx / 2, c[1] - fy / 2)
        return QRectF(a, b)

    def _hit(self, p: QPointF) -> int | None:
        for i in reversed(range(len(self.layout_))):
            if self._rect(self.layout_[i]).contains(p):
                return i
        return None

    def _bad(self) -> set[int]:
        """Boxes that overlap another one or hang too far over the edge."""
        out = set()
        L, W = self.pallet
        ext = []
        for c in self.layout_:
            fx, fy = pp.footprint(self.box[0], self.box[1], c[2])
            ext.append((c[0] - fx / 2, c[1] - fy / 2, c[0] + fx / 2, c[1] + fy / 2))
        for i, r in enumerate(ext):
            if r[0] < -L / 2 - self.overhang - 1e-4 or r[2] > L / 2 + self.overhang + 1e-4 or \
                    r[1] < -W / 2 - self.overhang - 1e-4 or r[3] > W / 2 + self.overhang + 1e-4:
                out.add(i)
            for j in range(i):
                s = ext[j]
                if min(r[2], s[2]) - max(r[0], s[0]) > 1e-4 and min(r[3], s[3]) - max(r[1], s[1]) > 1e-4:
                    out |= {i, j}
        return out

    # ---- paint ---------------------------------------------------------------------------------
    def paintEvent(self, ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#f4f6f8"))
        L, W = self.pallet
        # overhang limit
        o = self.overhang
        p.setPen(QPen(QColor("#b9c2cc"), 1, Qt.PenStyle.DashLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(QRectF(self._to_screen(-L / 2 - o, W / 2 + o), self._to_screen(L / 2 + o, -W / 2 - o)))
        # the pallet: deck boards
        p.setPen(QPen(QColor("#9c7a52"), 1))
        p.setBrush(QColor("#d7b98f"))
        p.drawRect(QRectF(self._to_screen(-L / 2, W / 2), self._to_screen(L / 2, -W / 2)))
        p.setPen(QPen(QColor("#c4a273"), 1))
        for k in range(1, 7):
            y = -W / 2 + k * W / 7
            p.drawLine(self._to_screen(-L / 2, y), self._to_screen(L / 2, y))
        # the robot's side
        d = self.robot_dir
        edge = np.array([d[0] * (L / 2 + o + 0.08), d[1] * (W / 2 + o + 0.08)])
        tip = self._to_screen(*(edge - d * 0.05))
        tail = self._to_screen(*(edge + d * 0.06))
        p.setPen(QPen(QColor("#2f6fde"), 3))
        p.drawLine(tail, tip)
        n = np.array([-d[1], d[0]]) * 0.025
        p.setBrush(QColor("#2f6fde"))
        p.drawPolygon(QPolygonF([tip, self._to_screen(*(edge - d * 0.015 + n)), self._to_screen(*(edge - d * 0.015 - n))]))
        p.setPen(QColor("#2f6fde"))
        f = QFont(self.font())
        f.setBold(True)
        p.setFont(f)
        p.drawText(self._to_screen(*(edge + d * 0.09)) + QPointF(-18, 4), "Robot")
        # the layer below, faintly
        p.setPen(QPen(QColor(120, 100, 70, 90), 1, Qt.PenStyle.DashLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        for c in self.below:
            p.drawRect(self._rect(c).adjusted(2, 2, -2, -2))
        # this layer
        bad = self._bad()
        num = {idx: k + 1 for k, idx in enumerate(self.order)}
        f.setPointSizeF(max(8.0, min(13.0, self._scale()[0] * min(self.box) * 0.18)))
        p.setFont(f)
        for i, c in enumerate(self.layout_):
            r = self._rect(c)
            col = QColor("#e8a5a0") if i in bad else QColor("#cfa16f") if i != self.sel else QColor("#e2b682")
            p.setBrush(col)
            p.setPen(QPen(QColor("#2f6fde") if i == self.sel else QColor("#8a6338"), 2.5 if i == self.sel else 1.2))
            p.drawRoundedRect(r, 3, 3)
            # tape stripe along the box's length
            p.setPen(QPen(QColor(150, 115, 70, 160), 2))
            if pp.footprint(self.box[0], self.box[1], c[2])[0] >= pp.footprint(self.box[0], self.box[1], c[2])[1]:
                p.drawLine(QPointF(r.left() + 4, r.center().y()), QPointF(r.right() - 4, r.center().y()))
            else:
                p.drawLine(QPointF(r.center().x(), r.top() + 4), QPointF(r.center().x(), r.bottom() - 4))
            if i in num:
                p.setPen(QColor("#3b2a17"))
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, str(num[i]))
        if not self.layout_:
            p.setPen(QColor("#6b7785"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No boxes — click “+ Box”")
        p.end()

    # ---- editing ----------------------------------------------------------------------------------
    def mousePressEvent(self, ev) -> None:
        self.setFocus()
        i = self._hit(ev.position())
        self.sel = i
        if i is not None and ev.button() == Qt.MouseButton.LeftButton:
            x, y = self._to_pallet(ev.position())
            self._drag = (i, x - self.layout_[i][0], y - self.layout_[i][1])
        self.update()

    def mouseMoveEvent(self, ev) -> None:
        if self._drag is None:
            h = self._hit(ev.position())
            self.setCursor(Qt.CursorShape.OpenHandCursor if h is not None else Qt.CursorShape.ArrowCursor)
            return
        i, ox, oy = self._drag
        x, y = self._to_pallet(ev.position())
        self.layout_[i][0], self.layout_[i][1] = self._snap(i, x - ox, y - oy,
                                                            ev.modifiers() & Qt.KeyboardModifier.AltModifier)
        self.setCursor(Qt.CursorShape.ClosedHandCursor)
        self.update()

    def mouseReleaseEvent(self, ev) -> None:
        if self._drag is not None:
            self._drag = None
            self.changed.emit([tuple(c) for c in self.layout_])

    def mouseDoubleClickEvent(self, ev) -> None:
        i = self._hit(ev.position())
        if i is not None:
            self.sel = i
            self.rotate()

    def keyPressEvent(self, ev) -> None:
        if ev.key() == Qt.Key.Key_R:
            self.rotate()
        elif ev.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.remove()
        else:
            super().keyPressEvent(ev)

    def rotate(self) -> None:
        if self.sel is None:
            return
        c = self.layout_[self.sel]
        c[2] = 0.0 if int(round(c[2] / (math.pi / 2))) % 2 else math.pi / 2
        c[0], c[1] = self._snap(self.sel, c[0], c[1], False)
        self.changed.emit([tuple(c) for c in self.layout_])

    def remove(self) -> None:
        if self.sel is None:
            return
        del self.layout_[self.sel]
        self.sel = None
        self.changed.emit([tuple(c) for c in self.layout_])

    def add(self) -> None:
        """A new box in the first free spot (scanning from the far corner), turned to fit."""
        L, W, o = *self.pallet, self.overhang
        step = 0.01
        for yaw in (0.0, math.pi / 2):
            fx, fy = pp.footprint(self.box[0], self.box[1], yaw)
            for y in np.arange(W / 2 + o - fy / 2, -W / 2 - o + fy / 2 - 1e-9, -step):
                for x in np.arange(-L / 2 - o + fx / 2, L / 2 + o - fx / 2 + 1e-9, step):
                    if not self._overlaps(x, y, yaw, None):
                        self.layout_.append([float(x), float(y), yaw])
                        self.sel = len(self.layout_) - 1
                        self.changed.emit([tuple(c) for c in self.layout_])
                        return
        self.layout_.append([0.0, 0.0, 0.0])
        self.sel = len(self.layout_) - 1
        self.changed.emit([tuple(c) for c in self.layout_])

    def _overlaps(self, x, y, yaw, skip) -> bool:
        fx, fy = pp.footprint(self.box[0], self.box[1], yaw)
        for j, c in enumerate(self.layout_):
            if j == skip:
                continue
            gx, gy = pp.footprint(self.box[0], self.box[1], c[2])
            if abs(x - c[0]) < (fx + gx) / 2 - 1e-4 and abs(y - c[1]) < (fy + gy) / 2 - 1e-4:
                return True
        return False

    def _snap(self, i: int, x: float, y: float, free) -> tuple[float, float]:
        """Snap a dragged box: its edges to the pallet's edges and its neighbours' edges, else a 5 mm grid."""
        if free:
            return x, y
        fx, fy = pp.footprint(self.box[0], self.box[1], self.layout_[i][2])
        L, W = self.pallet
        gap = getattr(self, "gap", 0.004)
        xs = [-L / 2 + fx / 2, L / 2 - fx / 2, 0.0]
        ys = [-W / 2 + fy / 2, W / 2 - fy / 2, 0.0]
        for j, c in enumerate(self.layout_):
            if j == i:
                continue
            gx, gy = pp.footprint(self.box[0], self.box[1], c[2])
            xs += [c[0] + (gx + fx) / 2 + gap, c[0] - (gx + fx) / 2 - gap, c[0] - gx / 2 + fx / 2, c[0] + gx / 2 - fx / 2]
            ys += [c[1] + (gy + fy) / 2 + gap, c[1] - (gy + fy) / 2 - gap, c[1] - gy / 2 + fy / 2, c[1] + gy / 2 - fy / 2]
        bx = min(xs, key=lambda v: abs(v - x))
        by = min(ys, key=lambda v: abs(v - y))
        x = bx if abs(bx - x) < SNAP else round(x / GRID) * GRID
        y = by if abs(by - y) < SNAP else round(y / GRID) * GRID
        return float(x), float(y)


class PalletDialog(QDialog):
    def __init__(self, session, pallet_id: str, step_id: str = "", robot_id: str | None = None, parent=None):
        super().__init__(parent)
        self.session, self.cell = session, session.cell
        self.pallet = self.cell.get(pallet_id)
        self.step_id = step_id or None
        self.result_: dict | None = None
        old = P.find_step(self.cell, step_id)[2] if step_id else None
        self.spec = {**pp.DEFAULT_SPEC, **((old or {}).get("pattern") or {})}
        self.setWindowTitle(f"Palletize — {self.pallet.name}")
        self.setMinimumSize(980, 600)
        self._layer = 0                   # 0 = odd layers, 1 = even layers

        root = QHBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(18)
        left = QVBoxLayout()
        tabs = QHBoxLayout()
        self._tabs = QButtonGroup(self)
        for k, txt in enumerate(("Odd layers  1 · 3 · 5", "Even layers  2 · 4 · 6")):
            b = QPushButton(txt, objectName="chip", checkable=True)
            b.setChecked(k == 0)
            b.clicked.connect(lambda _=False, k=k: self._show_layer(k))
            self._tabs.addButton(b, k)
            tabs.addWidget(b)
        tabs.addStretch(1)
        self.add_btn = QPushButton("+ Box", objectName="ghost")
        self.add_btn.setToolTip("Add a box in the first free spot")
        tabs.addWidget(self.add_btn)
        self.rot_btn = QPushButton("⟳ Turn", objectName="ghost")
        self.rot_btn.setToolTip("Turn the selected box 90° (or double-click it, or press R)")
        tabs.addWidget(self.rot_btn)
        self.del_btn = QPushButton("🗑", objectName="ghost")
        self.del_btn.setToolTip("Remove the selected box (Delete)")
        tabs.addWidget(self.del_btn)
        left.addLayout(tabs)
        self.editor = LayerEditor()
        self.editor.changed.connect(self._edited)
        self.add_btn.clicked.connect(self.editor.add)
        self.rot_btn.clicked.connect(self.editor.rotate)
        self.del_btn.clicked.connect(self.editor.remove)
        left.addWidget(self.editor, 1)
        self.even_row = QHBoxLayout()
        self.even_row.addWidget(QLabel("Even layers:", objectName="subtle"))
        for txt, how in (("Same as odd", "same"), ("Turned 180°", "rotate"), ("Mirrored", "mirror")):
            b = QPushButton(txt, objectName="ghost")
            b.clicked.connect(lambda _=False, h=how: self._even_from_odd(h))
            self.even_row.addWidget(b)
        self.even_row.addStretch(1)
        left.addLayout(self.even_row)
        hint = QLabel("Drag boxes to move them · double-click or <b>R</b> turns one · <b>Delete</b> removes it · "
                      "numbers = the order the robot places them (farthest first)", objectName="subtle")
        hint.setWordWrap(True)
        left.addWidget(hint)
        root.addLayout(left, 1)

        right = QVBoxLayout()
        right.setSpacing(8)
        right.addWidget(QLabel("Palletize", objectName="h1"))
        g = QGridLayout()
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(6)
        self.robot = QComboBox()
        for r in self.cell.robots():
            self.robot.addItem(r.name, r.id)
        self.source = QComboBox()
        for o in self.cell.objects.values():
            if conveyor.is_conveyor(o):
                fd = conveyor.feed(o)
                self.source.addItem(f"{o.name}  ·  {fd['title'] if fd else 'brings nothing'}", o.id)
        rid = (P.find_step(self.cell, step_id)[0] if step_id else robot_id) or \
            (self.cell.robots()[0].id if self.cell.robots() else None)
        self.robot.setCurrentIndex(max(0, self.robot.findData(rid)))
        src = (old or {}).get("source") or next(
            (o.id for o in self.cell.objects.values() if conveyor.is_conveyor(o) and conveyor.feed(o)), None)
        self.source.setCurrentIndex(max(0, self.source.findData(src)))
        self.robot.setEnabled(old is None and self.robot.count() > 1)
        g.addWidget(QLabel("Robot", objectName="subtle"), 0, 0)
        g.addWidget(self.robot, 0, 1)
        g.addWidget(QLabel("Boxes from", objectName="subtle"), 1, 0)
        g.addWidget(self.source, 1, 1)
        right.addLayout(g)
        self.part_lbl = QLabel(objectName="subtle")
        self.part_lbl.setWordWrap(True)
        right.addWidget(self.part_lbl)

        right.addWidget(QLabel("PATTERN", objectName="section"))
        prow = QHBoxLayout()
        prow.setSpacing(4)
        self._pat = QButtonGroup(self)
        self._pat_btn = {}
        for k in pp.PATTERNS:
            b = QPushButton(pp.PATTERN_TITLES[k], objectName="chip", checkable=True)
            b.clicked.connect(lambda _=False, k=k: self._set_pattern(k))
            self._pat.addButton(b)
            self._pat_btn[k] = b
            prow.addWidget(b)
        prow.addStretch(1)
        right.addLayout(prow)
        self.pat_lbl = QLabel(objectName="subtle")
        self.pat_lbl.setWordWrap(True)
        right.addWidget(self.pat_lbl)

        g2 = QGridLayout()
        g2.setHorizontalSpacing(10)
        g2.setVerticalSpacing(4)
        self.layers = NumberField(1, 40, 0, "")
        self.gap = NumberField(0, 200, 0, " mm")
        self.over = NumberField(-100, 150, 0, " mm")
        self.layers.setValue(self.spec["layers"])
        self.gap.setValue(self.spec["gap"] * 1000)
        self.over.setValue(self.spec["overhang"] * 1000)
        for c, (lbl, w, tip) in enumerate((("Layers", self.layers, ""),
                                           ("Gap", self.gap, "Space between boxes — 3–5 mm lets them go down cleanly"),
                                           ("Overhang", self.over, "How far boxes may stick out past each pallet edge"))):
            g2.addWidget(QLabel(lbl, objectName="subtle"), 0, c)
            g2.addWidget(w, 1, c)
            w.setToolTip(tip)
            w.editingFinished.connect(self._fields_changed)
        right.addLayout(g2)
        right.addSpacing(6)
        self.summary = QLabel(objectName="h1")
        right.addWidget(self.summary)
        self.warn = QLabel()
        self.warn.setWordWrap(True)
        self.warn.setTextFormat(Qt.TextFormat.RichText)
        right.addWidget(self.warn)
        right.addStretch(1)
        btns = QHBoxLayout()
        btns.addStretch(1)
        cancel = QPushButton("Cancel", objectName="ghost")
        cancel.clicked.connect(self.reject)
        self.ok = QPushButton("Update program" if old else "Write program", objectName="primary")
        self.ok.clicked.connect(self._accept)
        btns.addWidget(cancel)
        btns.addWidget(self.ok)
        right.addLayout(btns)
        wrap = QWidget()
        wrap.setLayout(right)
        wrap.setFixedWidth(360)
        root.addWidget(wrap)

        self.source.currentIndexChanged.connect(lambda _: self._refresh())
        self.robot.currentIndexChanged.connect(lambda _: self._refresh())
        self._refresh()

    # ---- state -----------------------------------------------------------------------------
    def _box(self):
        src = self.cell.objects.get(self.source.currentData() or "")
        fd = conveyor.feed(src) if src else None
        return fd

    def _robot_local(self):
        r = self.cell.objects.get(self.robot.currentData() or "")
        if r is None:
            return None
        T = np.linalg.inv(P.object_frame(self.pallet)) @ np.append(r.pose.pos, 1.0)
        return float(T[0]), float(T[1])

    def _layouts(self, fd):
        return pp.layouts(self.pallet.params["size"][:2], fd["params"]["size"], self.spec)

    def _refresh(self) -> None:
        fd = self._box()
        self.ok.setEnabled(fd is not None and self.robot.count() > 0)
        if fd is None:
            self.part_lbl.setText("⚠ No conveyor brings boxes — add one in Build mode and drop a carton on it")
            self.summary.setText("")
            self.editor.set_data(self.pallet.params["size"][:2], (0.4, 0.3), [], [], [], 0.0, (0, -1))
            return
        sx, sy, sz = (v * 1000 for v in fd["params"]["size"])
        self.part_lbl.setText(f"{fd['title']}: {sx:.0f} × {sy:.0f} × {sz:.0f} mm · {fd['params'].get('mass', 0):g} kg")
        for k, b in self._pat_btn.items():
            b.setChecked(k == self.spec["pattern"])
        counts = pp.counts(self.pallet.params["size"][:2], fd["params"]["size"], self.spec)
        for k in ("column", "interlock", "pinwheel"):
            self._pat_btn[k].setText(f"{pp.PATTERN_TITLES[k]}  {counts[k]}" if counts[k] else pp.PATTERN_TITLES[k])
            self._pat_btn[k].setEnabled(counts[k] > 0)
        about = {"column": "Every layer the same, seams line up — quick, fine for heavy cartons.",
                 "interlock": "Even layers turned so each box bridges two below — the stable classic.",
                 "pinwheel": "Four blocks turning around the centre; even layers mirrored.",
                 "custom": "Your own layout — drag the boxes on the left."}
        self.pat_lbl.setText(about[self.spec["pattern"]])
        self._show_layer(self._layer, refresh=False)
        try:
            d = pp.describe(self.pallet.params["size"][:2], fd["params"]["size"], self.spec, fd["params"].get("mass"))
        except ValueError as e:
            self.summary.setText("")
            self.warn.setText(f"<span style='color:#d64545'>⚠ {e}</span>")
            return
        self.summary.setText(f"{d['boxes']} boxes · {d['stack_height_mm'] / 1000:.2f} m tall"
                             + (f" · {d['load_kg']:g} kg" if d.get("load_kg") else ""))
        notes = [f"<span style='color:#c7811a'>⚠ {w}</span>" for w in d["warnings"]]
        why = conveyor.check_feed(self.cell.get(self.source.currentData()), fd)
        if why:
            notes.insert(0, f"<span style='color:#d64545'>⚠ {why}</span>")
        self.warn.setText("<br>".join(notes) if notes else
                          "<span style='color:#1a9e5f'>✓ Looks stable.</span> Each box slides in from its open "
                          "side; after a run the report says if any shifted or tipped.")

    def _show_layer(self, k: int, refresh: bool = True) -> None:
        self._layer = k
        self._tabs.button(k).setChecked(True)
        fd = self._box()
        for i in range(self.even_row.count()):
            w = self.even_row.itemAt(i).widget()
            if w is not None:
                w.setVisible(k == 1)
        if fd is None:
            return
        try:
            a, b = self._layouts(fd)
        except ValueError:
            a, b = [], []
        cur, below = (a, b) if k == 0 else (b, a)
        robot = self._robot_local()
        st = pp.stack(self.pallet.params["size"][:2], fd["params"]["size"],
                      {**self.spec, "layers": 2}, robot)
        layer_boxes = [bx for bx in st.boxes if bx.layer == k]
        order = []
        for bx in layer_boxes:
            j = next((i for i, c in enumerate(cur) if abs(c[0] - bx.x) < 1e-6 and abs(c[1] - bx.y) < 1e-6), None)
            if j is not None:
                order.append(j)
        self.editor.gap = float(self.spec["gap"])
        self.editor.set_data(self.pallet.params["size"][:2], fd["params"]["size"][:2], cur,
                             below if int(self.spec["layers"]) > 1 else [], order, float(self.spec["overhang"]),
                             robot if robot is not None else (0.0, -1.0))

    def _set_pattern(self, k: str) -> None:
        fd = self._box()
        if k == "custom" and fd is not None and self.spec["pattern"] != "custom":
            a, b = self._layouts(fd)
            self.spec["a"], self.spec["b"] = [list(c) for c in a], [list(c) for c in b]
        self.spec["pattern"] = k
        if k != "custom":
            self.spec.pop("a", None)
            self.spec.pop("b", None)
        self._refresh()

    def _edited(self, layout: list) -> None:
        """A box was dragged / turned / added / removed: the pattern becomes custom."""
        fd = self._box()
        if fd is None:
            return
        if self.spec["pattern"] != "custom":
            a, b = self._layouts(fd)
            self.spec["a"], self.spec["b"] = [list(c) for c in a], [list(c) for c in b]
            self.spec["pattern"] = "custom"
        self.spec["a" if self._layer == 0 else "b"] = [list(c) for c in layout]
        self._refresh()

    def _even_from_odd(self, how: str) -> None:
        fd = self._box()
        if fd is None:
            return
        a, _ = self._layouts(fd)
        b = {"same": a, "rotate": pp.rotate180(a), "mirror": pp.mirror(a, "x")}[how]
        self.spec["a"], self.spec["b"] = [list(c) for c in a], [list(c) for c in b]
        self.spec["pattern"] = "custom"
        self._refresh()

    def _fields_changed(self) -> None:
        self.spec["layers"] = int(self.layers.value())
        self.spec["gap"] = self.gap.value() / 1000
        self.spec["overhang"] = self.over.value() / 1000
        self._refresh()

    def args(self) -> dict:
        """The palletize command's arguments for what is on screen."""
        a = {"pallet": self.pallet.id, "source": self.source.currentData(), "pattern": self.spec["pattern"],
             "layers": int(self.spec["layers"]), "gap": float(self.spec["gap"]),
             "overhang": float(self.spec["overhang"])}
        if self.step_id:
            a["step"] = self.step_id
        else:
            a["robot"] = self.robot.currentData()
        if self.spec["pattern"] == "custom":
            a["layout"] = [list(c) for c in self.spec.get("a") or []]
            a["layout_even"] = [list(c) for c in self.spec.get("b") or self.spec.get("a") or []]
        return a

    def _accept(self) -> None:
        try:
            self.result_ = self.session.stack.run("palletize", self.args())
        except CommandError as e:
            self.warn.setText(f"<span style='color:#d64545'>⚠ {e}</span>")
            return
        self.accept()
