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
from ..sim import conveyor, grippers, parts, snapping
from ..sim.commands import CommandError
from ..sim import program as P
from ..sim.library import ITEMS, ROBOTS, load_parts

KIND_LABEL = {"robot": "Robot", "box": "Carton", "bottle": "Bottle / can", "tray": "Multi-pack", "bag": "Sack",
              "mesh": "CAD part", "table": "Table", "pedestal": "Pedestal", "pallet": "Pallet",
              "conveyor": "Conveyor", "camera": "Camera"}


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
    gripper_import_requested = Signal(str)     # robot id: open the custom gripper wizard
    palletize_requested = Signal(str, str)     # (pallet id, existing Palletize step id or ""): open the wizard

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
        shape = ("cell",) if obj is None else (obj.id, obj.kind, obj.params.get("model"), self._advanced_open,
                                               len(grippers.GRIPPERS), self._pallet_steps(obj))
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
            self._build_gripper()
        elif obj.kind == "camera":
            pass
        else:
            self._section("Size")
            if obj.kind == "bottle":
                dia, sz = _spin(5, 1000, 0, " mm"), _spin(5, 3000, 0, " mm")
                dia.editingFinished.connect(lambda: self._commit_params({"diameter": dia.value() / 1000}))
                sz.editingFinished.connect(lambda: self._commit_size(2, sz.value()))
                self._fields.update(dia=dia, sz=sz)
                self._row(("Diameter", dia), ("Height", sz))
            elif obj.kind == "tray":
                rows, cols = _spin(1, 12, 0, ""), _spin(1, 12, 0, "")
                rows.editingFinished.connect(lambda: self._commit_params({"rows": int(rows.value())}))
                cols.editingFinished.connect(lambda: self._commit_params({"cols": int(cols.value())}))
                idia, ih = _spin(10, 500, 0, " mm"), _spin(10, 1000, 0, " mm")
                idia.editingFinished.connect(lambda: self._commit_params({"item_diameter": idia.value() / 1000}))
                ih.editingFinished.connect(lambda: self._commit_params({"item_height": ih.value() / 1000}))
                self._fields.update(rows=rows, cols=cols, idia=idia, ih=ih)
                self._row(("Rows", rows), ("Columns", cols))
                self._row(("Bottle Ø", idia), ("Bottle height", ih))
                wrap = QComboBox()
                wrap.addItem("In a tray", "tray")
                wrap.addItem("Shrink-wrapped", "shrink")
                wrap.activated.connect(lambda i: self._commit_params({"wrap": wrap.itemData(i)}))
                self._fields["wrap"] = wrap
                self._row(("Pack", wrap))
                self._fields["size_lbl"] = QLabel(objectName="subtle")
                self.col.addWidget(self._fields["size_lbl"])
            elif obj.kind == "mesh":
                self._fields["size_lbl"] = QLabel(objectName="subtle")
                self._fields["size_lbl"].setWordWrap(True)
                self.col.addWidget(self._fields["size_lbl"])
            else:
                sx, sy, sz = (_spin(10, 10000, 0, " mm") for _ in range(3))
                for i, w in enumerate((sx, sy, sz)):
                    w.editingFinished.connect(lambda i=i, w=w: self._commit_size(i, w.value()))
                self._fields.update(sx=sx, sy=sy, sz=sz)
                self._row(("Length", sx), ("Width", sy), ("Height", sz))
            if parts.is_part(obj):
                mass = _spin(0.01, 2000, 2, " kg", 0.5)
                mass.editingFinished.connect(lambda: self._commit_params({"mass": mass.value()}))
                self._fields["mass"] = mass
                mat = QComboBox()
                for m in parts.MATERIALS:
                    mat.addItem(m, m)
                mat.setToolTip("Sets friction and how bouncy contacts are")
                mat.activated.connect(lambda i: self._commit_params({"material": mat.itemData(i)}))
                self._fields["material"] = mat
                self._row(("Weight", mass), ("Material", mat))
                dyn = QCheckBox("Physics (falls, stacks, tips)")
                dyn.toggled.connect(lambda v: self._commit_params({"dynamic": bool(v)}))
                self._fields["dynamic"] = dyn
                self.col.addWidget(dyn)

        if obj.kind == "conveyor":
            self._build_conveyor()
        if obj.kind == "camera":
            self._build_camera()
        if obj.kind in ("pallet", "table"):
            self._build_pallet(obj)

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

    def _build_conveyor(self) -> None:
        """What the belt brings and how fast."""
        self._section("Conveyor")
        load_parts()
        feed = QComboBox()
        feed.addItem("Nothing", "")
        for it in ITEMS:
            if it.kind in parts.PART_KINDS:
                feed.addItem(f"{it.title}   ·   {it.subtitle}", it.key)
        feed.setToolTip("What the conveyor brings — or drop a part tile onto the belt")
        feed.activated.connect(lambda i: self._commit_feed(item=feed.itemData(i)))
        self._fields["feed"] = feed
        self._row(("Brings", feed))
        speed = _spin(20, 2000, 0, " mm/s", 50)
        speed.editingFinished.connect(lambda: self._commit_params({"speed": speed.value() / 1000}))
        self._fields["speed"] = speed
        turned = QCheckBox("Turned 90°")
        turned.setToolTip("The part rides on the belt turned 90° (its length across the belt)")
        turned.toggled.connect(lambda v: self._commit_feed(turned=bool(v)))
        self._fields["turned"] = turned
        row = QHBoxLayout()
        row.addWidget(QLabel("Speed", objectName="subtle"))
        row.addWidget(speed, 1)
        row.addWidget(turned)
        self.col.addLayout(row)
        self._fields["feed_lbl"] = QLabel(objectName="subtle")
        self._fields["feed_lbl"].setWordWrap(True)
        self.col.addWidget(self._fields["feed_lbl"])

    def _build_camera(self) -> None:
        """A camera: where it looks, its height and lens, and what it sees right now."""
        self._section("Camera")
        aim = QComboBox()
        aim.setToolTip("Where the camera points")
        aim.activated.connect(lambda i: self._commit_params({"aim": aim.itemData(i)}))
        self._fields["aim"] = aim
        self._row(("Looks at", aim))
        h, fov = _spin(200, 6000, 0, " mm", 50), _spin(20, 120, 0, "°", 5)
        h.editingFinished.connect(lambda: self._commit_pos(2, h.value()))
        fov.editingFinished.connect(lambda: self._commit_params({"fov": fov.value()}))
        self._fields.update(cam_h=h, fov=fov)
        self._row(("Height", h), ("Field of view", fov))
        prev = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        prev.setMinimumHeight(200)
        prev.setStyleSheet("background:#f4f6f8; border-radius:6px;")
        self._fields["cam_view"] = prev
        self.col.addWidget(prev)
        hint = QLabel("What it sees — numbers on parts, letters on places, as the AI gets it. "
                      "Use it in Program → AI pick.", objectName="subtle")
        hint.setWordWrap(True)
        self.col.addWidget(hint)

    def _camera_preview(self, obj) -> None:
        from PySide6.QtGui import QImage, QPixmap
        from ..sim import vision
        w = self._fields.get("cam_view")
        if w is None:
            return
        try:
            mk = vision.marked(self.session.engine, obj.id, 400, 300)
        except Exception as e:  # noqa: BLE001 - a preview must never break the Inspector
            w.setText(f"(no preview: {e})")
            return
        img = mk.image
        q = QImage(img.copy().data, img.shape[1], img.shape[0], 3 * img.shape[1], QImage.Format.Format_RGB888).copy()
        w.setPixmap(QPixmap.fromImage(q).scaledToWidth(262, Qt.TransformationMode.SmoothTransformation))

    def _commit_feed(self, item: str | None = None, turned: bool | None = None) -> None:
        obj = self.session.cell.objects.get(self.oid)
        if obj is None:
            return
        fd = conveyor.feed(obj)
        key = (fd or {}).get("item") if item is None else item
        tv = bool((fd or {}).get("turned")) if turned is None else turned
        if (key or None) == ((fd or {}).get("item")) and tv == bool((fd or {}).get("turned")):
            return
        self._run("set_params", {"id": self.oid, "params": {
            "feed": {"item": key, "turned": tv, "count": (fd or {}).get("count")} if key else None}})

    def _pallet_steps(self, obj) -> tuple:
        """(robot id, step id) of every Palletize card that stacks onto ``obj``."""
        if obj is None or obj.kind not in ("pallet", "table"):
            return ()
        return tuple((rid, s["id"]) for rid, prog in self.session.cell.programs.items()
                     for s in prog.get("steps", []) if s["type"] == "palletize" and s.get("pallet") == obj.id)

    def _build_pallet(self, obj) -> None:
        """Palletizing: the pattern stacked here, or a button to make one."""
        steps = self._pallet_steps(obj)
        if obj.kind == "table" and not steps:
            return
        self._section("Palletizing")
        if steps:
            rid, sid = steps[0]
            lbl = QLabel(objectName="subtle")
            lbl.setWordWrap(True)
            self._fields["pallet_lbl"] = lbl
            self.col.addWidget(lbl)
            b = QPushButton("📦  Edit pattern…", objectName="ghost")
            b.clicked.connect(lambda: self.palletize_requested.emit(obj.id, sid))
        else:
            b = QPushButton("📦  Palletize this pallet…", objectName="primary")
            b.setToolTip("Pick a pattern and layers — the robot's whole program is written for you")
            b.clicked.connect(lambda: self.palletize_requested.emit(obj.id, ""))
        self.col.addWidget(b)

    def _build_gripper(self) -> None:
        """Gripper on the robot's flange: which one, grasp mode, what it adds up to."""
        self._section("Gripper")
        grippers.load_custom()
        combo = QComboBox()
        for g in grippers.GRIPPERS.values():
            combo.addItem(f"{g.title}   ·   {g.subtitle}", g.key)
        combo.setToolTip("Or drag a gripper from the library onto the robot")
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(12)          # long custom names must not widen the panel
        combo.activated.connect(lambda i: self._mount({"gripper": combo.itemData(i)}))
        self._fields["gripper"] = combo
        self.col.addWidget(combo)
        modes = QHBoxLayout()
        modes.setSpacing(4)
        modes.addWidget(QLabel("Grasp", objectName="subtle"))
        for key, txt, tip in (("assisted", "Assisted", "Holds whatever it closes on — the demo default"),
                              ("physical", "Physical", "Lets go when the load is more than the cups / fingers "
                                                       "can hold — for engineering checks"),
                              ("contact", "Contact", "No weld: fingers hold by friction, cups by suction only "
                                                     "where they seal — what AI grasp training uses")):
            b = QPushButton(txt, objectName="chip", checkable=True, autoExclusive=True)
            b.setToolTip(tip)
            b.setMinimumWidth(b.fontMetrics().horizontalAdvance(txt) + 26)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda _=False, k=key: self._mount({"mode": k}))
            self._fields["mode_" + key] = b
            modes.addWidget(b)
        modes.addStretch(1)
        self.col.addLayout(modes)
        self._fields["grip_lbl"] = QLabel(objectName="subtle")
        self._fields["grip_lbl"].setWordWrap(True)
        self.col.addWidget(self._fields["grip_lbl"])
        wc = QCheckBox("Wrist camera (for AI picks)")
        wc.setToolTip("A camera beside the gripper, looking along the tool")
        wc.toggled.connect(lambda v: self._commit_params({"wrist_camera": bool(v)}))
        self._fields["wrist_camera"] = wc
        self.col.addWidget(wc)
        imp = QPushButton("⤓  Custom gripper from CAD…", objectName="ghost")
        imp.setToolTip("STEP, STL or OBJ: set the TCP, type and weight, then it's in the library")
        imp.clicked.connect(lambda: self.gripper_import_requested.emit(self.oid or ""))
        self.col.addWidget(imp)

    def _mount(self, args: dict) -> None:
        try:
            res = self.session.stack.run("mount_gripper", {"robot": self.oid, **args})
        except CommandError as e:
            self.status.emit(str(e))
            self.refresh()
            return
        msg = f"{res['title']} on {self.oid}"
        if res.get("steps_refitted"):
            msg += f" · {res['steps_refitted']} program steps re-fitted"
        if res.get("warnings"):
            msg += " · ⚠ " + "; ".join(res["warnings"])
        self.status.emit(msg)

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
            g, cfg = grippers.of_robot(obj.params), grippers.config(obj.params)
            self._set("gripper", g.key)
            self._set("wrist_camera", bool(obj.params.get("wrist_camera")))
            for k in grippers.MODES:
                w = self._fields.get("mode_" + k)
                if w is not None:
                    w.setChecked(cfg["mode"] == k)
            what = (f"pad {g.pad[0] * 1000:.0f}×{g.pad[1] * 1000:.0f} mm" if g.type == "vacuum" and g.look != "cup"
                    else f"cup Ø{g.pad[0] * 1000:.0f}" if g.type == "vacuum" else f"opens {g.stroke * 1000:.0f} mm")
            left = e.payload_kg - g.mass
            self._set("grip_lbl", f"{g.mass:g} kg · TCP {g.length * 1000:.0f} mm · {what} · holds up to "
                                  f"{g.max_part_kg:g} kg<br>Leaves <b>{left:g} kg</b> of the {e.model}'s payload "
                                  f"for the part")
        else:
            p = obj.params
            for k, v in zip(("sx", "sy", "sz"), p["size"]):
                self._set(k, v * 1000)
            dims = " × ".join(f"{v * 1000:.0f}" for v in p["size"])
            if obj.kind == "bottle":
                self._set("dia", p["size"][0] * 1000)
            elif obj.kind == "tray":
                self._set("rows", p["rows"])
                self._set("cols", p["cols"])
                self._set("idia", p["item_diameter"] * 1000)
                self._set("ih", p["item_height"] * 1000)
                self._set("wrap", p.get("wrap", "tray"))
                self._set("size_lbl", f"Pack {dims} mm · {p['rows'] * p['cols']} bottles")
            elif obj.kind == "mesh":
                from ..sim import cad_import
                e = cad_import.load_entry(p.get("part", ""))
                g = parts.grasp_local(obj)
                src = (f"Imported from {e['source'].replace(chr(92), '/').split('/')[-1]} · collision: "
                       f"{e['collision_note']}" if e else "⚠ Part file missing from this PC's library — shown as a box")
                self._set("size_lbl", f"{dims} mm<br>{src}<br>Grasp point {g[0] * 1000:.0f}, {g[1] * 1000:.0f}, "
                                      f"{g[2] * 1000:.0f} mm")
            if parts.is_part(obj):
                self._set("mass", p.get("mass", 1.0))
                self._set("material", p.get("material") or parts.DEFAULT_MATERIAL[obj.kind])
                self._set("dynamic", p.get("dynamic", True))
            if obj.kind == "camera":
                aim = self._fields.get("aim")
                if aim is not None and not aim.hasFocus():
                    aim.blockSignals(True)
                    aim.clear()
                    aim.addItem("Straight down", None)
                    aim.addItem("The middle of the cell", "auto")
                    for o in cell.objects.values():
                        if o.kind not in ("camera", "robot"):
                            aim.addItem(o.name, o.id)
                    i = aim.findData(p.get("aim"))
                    aim.setCurrentIndex(i if i >= 0 else 0)
                    aim.blockSignals(False)
                self._set("cam_h", obj.pose.pos[2] * 1000)
                self._set("fov", float(p.get("fov", 58)))
                self._camera_preview(obj)
            if obj.kind == "conveyor":
                fd = conveyor.feed(obj)
                self._set("feed", (fd or {}).get("item", ""))
                self._set("speed", float(p.get("speed", conveyor.DEFAULT_SPEED)) * 1000)
                self._set("turned", bool((fd or {}).get("turned")))
                d = conveyor.describe(obj)
                if fd:
                    why = conveyor.check_feed(obj, fd)
                    self._set("feed_lbl", (f"⚠ {why}" if why else
                                           f"A {fd['title'].lower()} ({fd['params'].get('mass', 0):g} kg) every "
                                           f"{d['seconds_between_parts']:g} s; the first reaches the end stop after "
                                           f"{d['first_part_arrives_s']:g} s. A photo-eye there tells the robot.")
                              + "<br><span style='color:#8a96a3'>Drop a part tile on the belt to change it.</span>")
                else:
                    self._set("feed_lbl", "Brings nothing yet — <b>drop a part tile onto the belt</b>, "
                                          "or choose one above.")
            steps = self._pallet_steps(obj)
            if steps and "pallet_lbl" in self._fields:
                rid, sid = steps[0]
                st = P.find_step(cell, sid)[2]
                rob = cell.objects.get(rid)
                plan = self.session.plan(rid)
                spl = plan.step(sid) if plan else None
                state = ""
                if spl is not None and spl.level != "ok":
                    state = f"<br><span style='color:#c7811a'>⚠ {spl.reason}</span>"
                self._set("pallet_lbl", f"Stacked by <b>{rob.name if rob else rid}</b>: "
                                        f"{P.palletize_summary(cell, st)}{state}")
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
