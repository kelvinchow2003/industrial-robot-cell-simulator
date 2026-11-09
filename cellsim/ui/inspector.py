"""
Inspector: a few plain fields for whatever is selected (PLAN §2.1).

Everything is edited in mm / degrees / kg and committed as ordinary commands,
so every edit is undoable and identical to what Claude can do. Exact
coordinates live under "Advanced" — never required.
"""
from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget)

from ..session import Session
from ..sim import snapping
from ..sim.commands import CommandError
from ..sim.library import ROBOTS

KIND_LABEL = {"robot": "Robot", "box": "Part", "table": "Table", "pedestal": "Pedestal", "pallet": "Pallet"}


class NumberField(QLineEdit):
    """A plain numeric field (mm / kg / deg) — QDoubleSpinBox fights the flat theme."""

    def __init__(self, lo: float, hi: float, decimals: int, suffix: str):
        super().__init__()
        self.lo, self.hi, self.decimals, self.suffix = lo, hi, decimals, suffix
        self._value = 0.0
        self.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.editingFinished.connect(self._parse)

    def _parse(self) -> None:
        txt = self.text().replace(self.suffix.strip(), "").replace(",", ".").strip() if self.suffix else self.text()
        try:
            v = float(txt)
        except ValueError:
            v = self._value
        self._value = min(self.hi, max(self.lo, v))
        self.setText(self._fmt())

    def _fmt(self) -> str:
        return f"{self._value:.{self.decimals}f}{self.suffix}"

    def value(self) -> float:
        return self._value

    def setValue(self, v: float) -> None:
        self._value = float(v)
        self.setText(self._fmt())


def _spin(lo, hi, decimals=0, suffix="", step=10.0) -> NumberField:
    return NumberField(lo, hi, decimals, suffix)


class Inspector(QFrame):
    status = Signal(str)
    selection_request = Signal(object)

    def __init__(self, session: Session, parent=None):
        super().__init__(parent, objectName="panelRight")
        self.session = session
        self.setFixedWidth(300)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)
        scroll.viewport().setObjectName("panel")
        self.body = QFrame(objectName="panel")
        scroll.setWidget(self.body)
        self.col = QVBoxLayout(self.body)
        self.col.setContentsMargins(16, 16, 16, 16)
        self.col.setSpacing(10)
        self.oid: str | None = None
        self._shape: tuple | None = None
        self._advanced_open = False
        self._fields: dict[str, QWidget] = {}
        session.on_changed(self.refresh)
        self.show_object(None)

    # ------------------------------------------------------------------ helpers
    def _clear(self) -> None:
        while self.col.count():
            item = self.col.takeAt(0)
            if item.widget():
                self._drop(item.widget())
            elif item.layout():
                self._clear_layout(item.layout())
        self._fields = {}

    @staticmethod
    def _drop(w) -> None:
        w.hide()                 # deleteLater is deferred; don't let stale widgets paint
        w.setParent(None)
        w.deleteLater()

    def _clear_layout(self, lay) -> None:
        while lay.count():
            it = lay.takeAt(0)
            if it.widget():
                self._drop(it.widget())
            elif it.layout():
                self._clear_layout(it.layout())

    def _run(self, name: str, args: dict) -> None:
        try:
            self.session.stack.run(name, args)
        except CommandError as e:
            self.status.emit(str(e))
            self.refresh()

    def _section(self, text: str) -> None:
        self.col.addSpacing(4)
        self.col.addWidget(QLabel(text.upper(), objectName="section"))

    def _row(self, *pairs) -> None:
        g = QGridLayout()
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(2)
        for i, (label, w) in enumerate(pairs):
            g.addWidget(QLabel(label, objectName="subtle"), 0, i)
            g.addWidget(w, 1, i)
            g.setColumnStretch(i, 1)
        self.col.addLayout(g)

    # ------------------------------------------------------------------ public
    def show_object(self, oid: str | None) -> None:
        self.oid = oid if oid in self.session.cell.objects else None
        self._shape = None
        self.refresh()

    def refresh(self) -> None:
        cell = self.session.cell
        if self.oid is not None and self.oid not in cell.objects:
            self.oid = None
        obj = cell.objects.get(self.oid) if self.oid else None
        shape = ("cell",) if obj is None else (obj.id, obj.kind, obj.params.get("model"), self._advanced_open)
        if shape != self._shape:
            self._shape = shape
            self._clear()
            if obj is None:
                self._build_cell()
            else:
                self._build_object(obj)
            self.col.addStretch(1)
        self._load_values()

    # ------------------------------------------------------------------ cell (nothing selected)
    def _build_cell(self) -> None:
        self.col.addWidget(QLabel("Cell", objectName="h1"))
        name = QLineEdit()
        name.editingFinished.connect(lambda: name.text().strip() and name.text().strip() != self.session.cell.name
                                     and self._run("rename_cell", {"name": name.text()}))
        self._fields["cell_name"] = name
        self._row(("Cell name", name))
        self._fields["counts"] = QLabel(objectName="subtle")
        self.col.addWidget(self._fields["counts"])
        tip = QFrame(objectName="tip")
        t = QVBoxLayout(tip)
        t.setContentsMargins(12, 10, 12, 10)
        lbl = QLabel("<b>Getting started</b><br>"
                     "1. Drag a <b>pedestal</b> onto the floor.<br>"
                     "2. Drag a <b>robot</b> onto the pedestal — it snaps to the centre.<br>"
                     "3. Add a pallet and cartons within the robot's reach ring.<br><br>"
                     "<span style='color:#6b7785'>Click anything to edit it. Drag to move, "
                     "<b>R</b> rotates, <b>Ctrl+D</b> duplicates, <b>Ctrl+Z</b> undoes. "
                     "Claude can do all of this too.</span>")
        lbl.setWordWrap(True)
        t.addWidget(lbl)
        self.col.addWidget(tip)

    # ------------------------------------------------------------------ object
    def _build_object(self, obj) -> None:
        head = QHBoxLayout()
        head.addWidget(QLabel(KIND_LABEL.get(obj.kind, obj.kind).upper(), objectName="section"))
        head.addStretch(1)
        head.addWidget(QLabel(obj.id, objectName="subtle"))
        self.col.addLayout(head)
        name = QLineEdit()
        name.editingFinished.connect(lambda: self._commit_name(name.text()))
        self._fields["name"] = name
        self.col.addWidget(name)

        if obj.kind == "robot":
            combo = QComboBox()
            for m, e in ROBOTS.items():
                combo.addItem(f"{m}   ·   {e.payload_kg:g} kg · {e.reach_m * 1000:.0f} mm", m)
            combo.activated.connect(lambda i: self._commit_params({"model": combo.itemData(i)}))
            self._fields["model"] = combo
            self._row(("Model", combo))
            self._fields["specs"] = QLabel(objectName="subtle")
            self.col.addWidget(self._fields["specs"])
        else:
            self._section("Size")
            sx, sy, sz = (_spin(10, 10000, 0, " mm") for _ in range(3))
            for i, w in enumerate((sx, sy, sz)):
                w.editingFinished.connect(lambda i=i, w=w: self._commit_size(i, w.value()))
            self._fields.update(sx=sx, sy=sy, sz=sz)
            self._row(("Length", sx), ("Width", sy), ("Height", sz))
            if obj.kind == "box":
                mass = _spin(0.01, 2000, 2, " kg", 0.5)
                mass.editingFinished.connect(lambda: self._commit_params({"mass": mass.value()}))
                self._fields["mass"] = mass
                self._row(("Weight", mass))
                dyn = QCheckBox("Physics (falls, stacks, tips)")
                dyn.toggled.connect(lambda v: self._commit_params({"dynamic": bool(v)}))
                self._fields["dynamic"] = dyn
                self.col.addWidget(dyn)

        self._section("Placement")
        px, py = _spin(-50000, 50000, 0, " mm"), _spin(-50000, 50000, 0, " mm")
        px.editingFinished.connect(lambda: self._commit_pos(0, px.value()))
        py.editingFinished.connect(lambda: self._commit_pos(1, py.value()))
        self._fields.update(px=px, py=py)
        self._row(("X", px), ("Y", py))
        self._fields["on"] = QLabel(objectName="subtle")
        self.col.addWidget(self._fields["on"])
        rot = QHBoxLayout()
        self._fields["yaw_lbl"] = QLabel()
        rot.addWidget(QLabel("Rotation", objectName="subtle"))
        rot.addWidget(self._fields["yaw_lbl"])
        rot.addStretch(1)
        for txt, deg in (("⟲ 90°", 90), ("⟳ 90°", -90)):
            b = QPushButton(txt, objectName="ghost")
            b.clicked.connect(lambda _=False, d=deg: self._run("rotate_object", {"id": self.oid, "degrees": d}))
            rot.addWidget(b)
        self.col.addLayout(rot)

        acts = QHBoxLayout()
        dup = QPushButton("⧉  Duplicate", objectName="ghost")
        dup.clicked.connect(self._duplicate)
        rem = QPushButton("🗑  Delete", objectName="danger")
        rem.clicked.connect(lambda: self._run("remove_object", {"id": self.oid}))
        acts.addWidget(dup)
        acts.addWidget(rem)
        self.col.addSpacing(4)
        self.col.addLayout(acts)

        fold = QPushButton(("▾" if self._advanced_open else "▸") + "  Advanced", objectName="fold")
        fold.clicked.connect(self._toggle_advanced)
        self.col.addSpacing(6)
        self.col.addWidget(fold)
        if self._advanced_open:
            pz = _spin(-10000, 10000, 1, " mm")
            pz.editingFinished.connect(lambda: self._commit_pos(2, pz.value()))
            yaw = _spin(-180, 180, 1, "°", 5)
            yaw.editingFinished.connect(self._commit_yaw)
            self._fields.update(pz=pz, yaw=yaw)
            self._row(("Z (height)", pz), ("Yaw", yaw))

    def _toggle_advanced(self) -> None:
        self._advanced_open = not self._advanced_open
        self.refresh()

    # ------------------------------------------------------------------ values
    def _set(self, key: str, value) -> None:
        w = self._fields.get(key)
        if w is None or w.hasFocus():
            return
        w.blockSignals(True)
        if isinstance(w, NumberField):
            w.setValue(value)
        elif isinstance(w, QLineEdit):
            w.setText(value)
        elif isinstance(w, QLabel):
            w.setText(value)
        elif isinstance(w, QCheckBox):
            w.setChecked(bool(value))
        elif isinstance(w, QComboBox):
            w.setCurrentIndex(max(0, w.findData(value)))
        w.blockSignals(False)

    def _load_values(self) -> None:
        cell = self.session.cell
        obj = cell.objects.get(self.oid) if self.oid else None
        if obj is None:
            self._set("cell_name", cell.name)
            n = len(cell.objects)
            r = len(cell.robots())
            self._set("counts", f"{n} object{'s' * (n != 1)} · {r} robot{'s' * (r != 1)}"
                      if n else "Empty — drag something in from the library")
            return
        self._set("name", obj.name)
        if obj.kind == "robot":
            e = ROBOTS[obj.params["model"]]
            self._set("model", e.model)
            self._set("specs", f"Payload {e.payload_kg:g} kg  ·  Reach {e.reach_m * 1000:.0f} mm")
        else:
            for k, v in zip(("sx", "sy", "sz"), obj.params["size"]):
                self._set(k, v * 1000)
            if obj.kind == "box":
                self._set("mass", obj.params.get("mass", 1.0))
                self._set("dynamic", obj.params.get("dynamic", True))
        self._set("px", obj.pose.pos[0] * 1000)
        self._set("py", obj.pose.pos[1] * 1000)
        self._set("pz", obj.pose.pos[2] * 1000)
        yaw = math.degrees(obj.pose.rpy[2])
        self._set("yaw", yaw)
        self._set("yaw_lbl", f"<b>{yaw:.0f}°</b>")
        sup = snapping.support_under(cell, obj.pose.pos, exclude={obj.id}, below=obj.pose.pos[2] + 0.006)
        if sup is not None and abs(snapping.top_z(sup) - obj.pose.pos[2]) < 0.006:
            self._set("on", f"Standing on <b>{sup.name}</b> · top at {snapping.top_z(sup) * 1000:.0f} mm")
        else:
            self._set("on", "On the floor" if abs(obj.pose.pos[2]) < 0.006 else
                      f"Mounted at {obj.pose.pos[2] * 1000:.0f} mm")

    # ------------------------------------------------------------------ commits
    def _commit_name(self, text: str) -> None:
        obj = self.session.cell.objects.get(self.oid)
        if obj and text.strip() and text.strip() != obj.name:
            self._run("set_params", {"id": self.oid, "name": text.strip()})

    def _commit_params(self, params: dict) -> None:
        obj = self.session.cell.objects.get(self.oid)
        if obj and any(obj.params.get(k) != v for k, v in params.items()):
            self._run("set_params", {"id": self.oid, "params": params})

    def _commit_size(self, axis: int, mm: float) -> None:
        obj = self.session.cell.objects.get(self.oid)
        if obj is None:
            return
        size = list(obj.params["size"])
        if abs(size[axis] - mm / 1000) < 1e-6:
            return
        size[axis] = mm / 1000
        self._commit_params({"size": size})

    def _commit_pos(self, axis: int, mm: float) -> None:
        obj = self.session.cell.objects.get(self.oid)
        if obj is None or abs(obj.pose.pos[axis] - mm / 1000) < 1e-7:
            return
        pos = list(obj.pose.pos)
        pos[axis] = mm / 1000
        self._run("move_object", {"id": self.oid, "pos": pos})

    def _commit_yaw(self) -> None:
        obj = self.session.cell.objects.get(self.oid)
        deg = self._fields["yaw"].value()
        if obj and abs(math.degrees(obj.pose.rpy[2]) - deg) > 1e-4:
            self._run("move_object", {"id": self.oid, "rpy": [obj.pose.rpy[0], obj.pose.rpy[1], math.radians(deg)]})

    def _duplicate(self) -> None:
        try:
            res = self.session.stack.run("duplicate_object", {"id": self.oid})
            self.selection_request.emit(res["id"])
        except CommandError as e:
            self.status.emit(str(e))
