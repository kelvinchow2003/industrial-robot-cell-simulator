"""
Program mode's Inspector (PLAN §2.1 / §2.4): a few plain fields for the
selected step — or, with no step selected, for the robot itself (tool
position, joint sliders, "add waypoint here"). Coordinates live under
"Advanced"; nothing here is required to build a working program.
"""
from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QScrollArea, QSlider, QVBoxLayout, QWidget)

from ..sim import planner
from ..sim import program as P
from ..sim.commands import CommandError, SetRobotPose
from ..sim.library import ROBOTS
from .inspector import NumberField
from .program_view import ProgramState

NOTE_STYLE = {"warn": "background:#fdf2df; border:1px solid #f1d9ad; color:#8a5a12;",
              "bad": "background:#fde8e8; border:1px solid #f3c4c4; color:#a12d2d;",
              "ok": "background:#e7f6ee; border:1px solid #bfe6cf; color:#137a43;"}


class AutoField(NumberField):
    """A number that may be left blank: blank = "auto" (random). Shows a value worked out from the others
    greyed (as its placeholder) when it isn't set by hand."""

    def __init__(self, lo: float, hi: float, decimals: int, suffix: str):
        super().__init__(lo, hi, decimals, suffix)
        self._auto = True
        self.setText("")
        self.setPlaceholderText("auto")

    def _parse(self) -> None:
        if not self.text().strip():
            self._auto = True
            return
        self._auto = False
        super()._parse()

    def value_or_none(self) -> float | None:
        return None if self._auto else self.value()

    def show(self, value: float | None, by_hand: bool) -> None:
        """by_hand: the value as typed; else blank, with ``value`` (worked out) or "auto" greyed behind it."""
        if self.hasFocus():
            return
        self.blockSignals(True)
        self._auto = not by_hand
        if by_hand and value is not None:
            self.setValue(value)
        else:
            if value is not None:
                self._value = float(value)
            self.setText("")
            self.setPlaceholderText(f"= {value:.{self.decimals}f}{self.suffix}" if value is not None else "auto")
        self.blockSignals(False)


#: the rolling card's launch fields: (step key, label, lo, hi, decimals, suffix, tooltip)
ROLL_FIELDS = (("roll_speed", "Speed", 0.05, 3.0, 2, " m/s", "How fast each part is rolled in (m/s)."),
               ("roll_decel", "Slowing", 0.02, 2.0, 2, " m/s²",
                "How fast it slows down on a level table (m/s²) — its rolling resistance. The robot isn't told: "
                "it estimates this from the camera."),
               ("roll_distance", "Distance", 0.2, 3.0, 2, " m", "How far it rolls before it stops (m)."))


class ProgramInspector(QFrame):
    status = Signal(str)
    add_waypoint_requested = Signal()
    palletize_requested = Signal(str, str)        # (pallet id, step id): open the palletizing wizard
    ai_pick_requested = Signal(str)               # step id: open the AI pick dialog for this card

    def __init__(self, session, state: ProgramState, parent=None):
        super().__init__(parent, objectName="panelRight")
        self.session, self.state = session, state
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
        self._fields: dict[str, QWidget] = {}
        self._shape = None
        self._adv = False
        session.on_changed(self.refresh)
        state.changed.connect(self.refresh)

    # ------------------------------------------------------------------ plumbing
    def _clear(self) -> None:
        def drop(lay):
            while lay.count():
                it = lay.takeAt(0)
                w = it.widget()
                if w is not None:
                    w.hide()               # deleteLater is deferred; don't let stale widgets paint
                    w.setParent(None)
                    w.deleteLater()
                elif it.layout():
                    drop(it.layout())
        drop(self.col)
        self._fields = {}

    def _run(self, name: str, args: dict) -> bool:
        try:
            self.session.stack.run(name, args)
            return True
        except CommandError as e:
            self.status.emit(str(e))
            self.refresh(force=True)
            return False

    def _row(self, *pairs) -> None:
        g = QGridLayout()
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(2)
        for i, (label, w) in enumerate(pairs):
            g.addWidget(QLabel(label, objectName="subtle"), 0, i)
            g.addWidget(w, 1, i)
            g.setColumnStretch(i, 1)
        self.col.addLayout(g)

    def _section(self, text: str) -> None:
        self.col.addSpacing(4)
        self.col.addWidget(QLabel(text.upper(), objectName="section"))

    def _note(self, key: str) -> None:
        lbl = QLabel(objectName="note")
        lbl.setWordWrap(True)
        self._fields[key] = lbl
        self.col.addWidget(lbl)

    def _set_note(self, key: str, level: str, text: str) -> None:
        lbl = self._fields.get(key)
        if lbl is None:
            return
        lbl.setVisible(bool(text))
        lbl.setText(text)
        lbl.setStyleSheet(NOTE_STYLE[level] + "border-radius:9px; padding:8px 10px;")

    def _fold(self) -> None:
        b = QPushButton(("▾" if self._adv else "▸") + "  Advanced", objectName="fold")
        b.clicked.connect(self._toggle_adv)
        self.col.addSpacing(6)
        self.col.addWidget(b)

    def _toggle_adv(self) -> None:
        self._adv = not self._adv
        self.refresh(force=True)

    # ------------------------------------------------------------------ refresh
    def refresh(self, force: bool = False) -> None:
        if not self.isVisible():
            self._shape = None
            return
        self.state.validate()
        cell, rid, sid = self.session.cell, self.state.robot, self.state.step
        step = None
        if sid:
            try:
                step = P.find_step(cell, sid)[2]
            except KeyError:
                step = None
        shape = ("step", sid, step["type"], self._adv) if step else ("robot", rid, self._adv)
        if force or shape != self._shape:
            self._shape = None             # stays unset if building fails, so the next refresh retries
            self._clear()
            if step is not None:
                self._build_step(step)
            elif rid is not None:
                self._build_robot(rid)
            else:
                self.col.addWidget(QLabel("No robot yet — add one in Build mode.", objectName="subtle"))
            self.col.addStretch(1)
            self._shape = shape
        if step is not None:
            self._load_step(step)
        elif rid is not None:
            self._load_robot(rid)

    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        self.refresh(force=True)

    # ------------------------------------------------------------------ a step
    def _build_step(self, step: dict) -> None:
        head = QHBoxLayout()
        icon, tint = P.STEP_STYLE[step["type"]]
        ic = QLabel(icon, alignment=Qt.AlignmentFlag.AlignCenter)
        ic.setFixedSize(34, 34)
        ic.setStyleSheet(f"background:{tint}; border-radius:9px; font-size:14pt;")
        head.addWidget(ic)
        txt = QVBoxLayout()
        txt.setSpacing(0)
        self._fields["kind"] = QLabel(objectName="section")
        txt.addWidget(self._fields["kind"])
        self._fields["of"] = QLabel(objectName="subtle")
        txt.addWidget(self._fields["of"])
        head.addLayout(txt, 1)
        self.col.addLayout(head)
        title = QLineEdit()
        title.setToolTip("Card title (leave empty for an automatic one)")
        title.editingFinished.connect(lambda: self._commit_step(title=title.text().strip()))
        self._fields["title"] = title
        self.col.addWidget(title)
        self._note("note")

        if step["type"] == "palletize":
            self._build_palletize(step)
            return
        if step["type"] == "ai_pick":
            self._build_ai(step)
            return
        if step["type"] == "depalletize":
            self._build_depal(step)
            return
        if step["type"] == "track_pick":
            self._build_track(step)
            return
        if step["type"] == "wait":
            sec = NumberField(0, 600, 1, " s")
            sec.editingFinished.connect(lambda: self._commit_step(seconds=sec.value()))
            self._fields["seconds"] = sec
            self._row(("Wait for", sec))
        else:
            widgets = []
            if step["type"] == "move":
                mot = QComboBox()
                mot.addItem("Free move (fastest)", "joint")
                mot.addItem("Straight line", "linear")
                mot.activated.connect(lambda i: self._commit_step(motion=mot.itemData(i)))
                self._fields["motion"] = mot
                widgets.append(("Motion", mot))
            spd = NumberField(5, 100, 0, " %")
            spd.editingFinished.connect(lambda: self._commit_step(speed=spd.value() / 100))
            self._fields["speed"] = spd
            widgets.append(("Speed", spd))
            self._row(*widgets)
            ref = QComboBox()
            ref.setToolTip("The waypoint follows this object when it moves")
            ref.activated.connect(lambda i: self._commit_step(ref=ref.itemData(i) or "cell"))
            self._fields["ref"] = ref
            self._row(("Tied to", ref))

        acts = QHBoxLayout()
        if step["type"] != "wait":
            go = QPushButton("⤴  Move robot here", objectName="ghost")
            go.setToolTip("Put the robot in this step's pose (to teach the next one from here)")
            go.clicked.connect(self._robot_to_step)
            acts.addWidget(go)
        rem = QPushButton("🗑  Delete", objectName="danger")
        rem.clicked.connect(self._delete_step)
        acts.addWidget(rem)
        self.col.addSpacing(4)
        self.col.addLayout(acts)
        hint = QLabel("Drag its marker in 3D to move it  ·  R turns it 90°", objectName="subtle")
        hint.setWordWrap(True)
        if step["type"] != "wait":
            self.col.addWidget(hint)
            self._fold()
            if self._adv:
                xs = [NumberField(-50000, 50000, 0, " mm") for _ in range(3)]
                for i, w in enumerate(xs):
                    w.editingFinished.connect(lambda i=i, w=w: self._commit_world(i, w.value()))
                self._fields.update(wx=xs[0], wy=xs[1], wz=xs[2])
                self._row(("X", xs[0]), ("Y", xs[1]), ("Z", xs[2]))
                yaw = NumberField(-180, 180, 1, "°")
                yaw.editingFinished.connect(lambda: self._commit_yaw(yaw.value()))
                self._fields["yaw"] = yaw
                self._row(("Tool turn", yaw))
                self._fields["frame"] = QLabel(objectName="subtle")
                self._fields["frame"].setWordWrap(True)
                self.col.addWidget(self._fields["frame"])

    def _build_ai(self, step: dict) -> None:
        """An AI pick card: the instruction, what the AI chose and why, ask again."""
        lbl = QLabel()
        lbl.setWordWrap(True)
        lbl.setTextFormat(Qt.TextFormat.RichText)
        self._fields["ai_lbl"] = lbl
        self.col.addWidget(lbl)
        spd = NumberField(5, 100, 0, " %")
        spd.editingFinished.connect(lambda: self._commit_step(speed=spd.value() / 100))
        self._fields["speed"] = spd
        self._row(("Speed", spd))
        row = QHBoxLayout()
        again = QPushButton("👁  Ask again", objectName="primary")
        again.setToolTip("Look through the camera again and decide (the cell may have changed)")
        again.clicked.connect(lambda: self._ask_again(step["id"]))
        edit = QPushButton("✎  Change…", objectName="ghost")
        edit.clicked.connect(lambda: self.ai_pick_requested.emit(step["id"]))
        row.addWidget(again)
        row.addWidget(edit)
        self.col.addLayout(row)
        rem = QPushButton("🗑  Delete", objectName="danger")
        rem.clicked.connect(self._delete_step)
        self.col.addSpacing(4)
        self.col.addWidget(rem)

    def _build_depal(self, step: dict) -> None:
        """A Depalletize card: what it clears, what happens to fallen boxes, who decides each pick."""
        from ..sim import conveyor
        from ..sim import models as M
        cell, sid = self.session.cell, step["id"]
        lbl = QLabel(objectName="subtle")
        lbl.setWordWrap(True)
        self._fields["depal_lbl"] = lbl
        self.col.addWidget(lbl)

        def combo(key: str, items: list[tuple[str, str]], tip: str) -> QComboBox:
            c = QComboBox()
            c.setToolTip(tip)
            for title, data in items:
                c.addItem(title, data)
            c.activated.connect(lambda i: self._run("depalletize", {"step": sid, key: c.itemData(i)}))
            self._fields["depal_" + key] = c
            return c
        mode = combo("mode", [("Keep going (fallen boxes to the outfeed)", "continue"),
                              ("Restack fallen boxes first", "restack")],
                     "When the stack gets knocked over: send every box on, or put fallen boxes back on the stack")
        plans = [("Teacher (sees where every box is)", "teacher")]
        plans += [(f"Model · {m['name']}" + (f" ({round(m['evaluation']['success_rate'] * 100)} %)"
                                             if m.get("evaluation") else ""), f"model:{m['name']}")
                  for m in M.list_models() if m.get("kind") == "pickpoint"]
        planner = combo("planner", plans, "Who chooses the next box: the teacher, or a model trained in Train mode "
                                          "looking through the camera")
        pal = combo("pallet", [(o.name, o.id) for o in cell.objects.values() if o.kind == "pallet"], "The pallet to clear")
        out = combo("outfeed", [(o.name, o.id) for o in cell.objects.values() if conveyor.is_conveyor(o)],
                    "Where the boxes go")
        self._row(("Fallen boxes", mode))
        self._row(("Decides", planner))
        self._row(("Pallet", pal), ("Outfeed", out))
        hint = QLabel("It looks before every pick, so it carries on when the stack falls over. "
                      "In Run mode press 💥 Knock over while it runs.", objectName="subtle")
        hint.setWordWrap(True)
        self.col.addWidget(hint)
        rem = QPushButton("🗑  Delete", objectName="danger")
        rem.clicked.connect(self._delete_step)
        self.col.addSpacing(4)
        self.col.addWidget(rem)

    def _build_track(self, step: dict) -> None:
        """A moving-parts card: what it does, and how the camera finds the parts — its depth image, or its
        colour image alone (calibrated rays onto the surface the parts rest on)."""
        lbl = QLabel(objectName="subtle")
        lbl.setWordWrap(True)
        self._fields["track_lbl"] = lbl
        self.col.addWidget(lbl)
        sens = QComboBox()
        sens.setToolTip("How the tracking camera finds each part.\n"
                        "Depth image: 3-D points straight from the camera.\n"
                        "Colour image only: the part's colour in the picture; the calibrated camera's rays meet the "
                        "surface the part rests on (belt or table) — no depth at all")
        sens.addItem("Depth image", "depth")
        sens.addItem("Colour image only", "color")
        sens.activated.connect(lambda i: self._commit_step(sensing=sens.itemData(i)))
        self._fields["track_sensing"] = sens
        src = QComboBox()
        src.setToolTip("Which colour pictures it works from.\n"
                       "Sharp: each frame rendered at its instant, with sensor noise (fast).\n"
                       "D435 stream: the emulated RealSense D435 colour stream — 960×540 at 60 fps, rolling shutter, "
                       "motion blur, Bayer and YUYV (slower: the run plays a few times slower)")
        src.addItem("Sharp frames", "sharp")
        src.addItem("D435 stream", "d435")
        src.activated.connect(lambda i: self._commit_step(color_source=src.itemData(i)))
        self._fields["track_source"] = src
        self._row(("Sees parts with", sens))
        self._row(("Colour frames", src))
        if step.get("motion") == "roll":
            self._section("How they're rolled in")
            pairs = []
            for key, label, lo, hi, dec, suf, tip in ROLL_FIELDS:
                f = AutoField(lo, hi, dec, suf)
                f.setToolTip(tip + "\nLeave blank for random (each part different).")
                f.editingFinished.connect(lambda key=key, f=f: self._commit_roll(key, f))
                self._fields[key] = f
                pairs.append((label, f))
            self._row(*pairs)
            rh = QLabel("Blank = random. Set any two and the third follows (v² = 2·a·d).", objectName="subtle")
            rh.setWordWrap(True)
            self.col.addWidget(rh)
        why = QLabel(objectName="subtle")
        why.setWordWrap(True)
        self._fields["track_why"] = why
        self.col.addWidget(why)
        hint = QLabel("Press ▶ in Run mode; 👁 Tracking camera shows the camera's picture live.", objectName="subtle")
        hint.setWordWrap(True)
        self.col.addWidget(hint)
        rem = QPushButton("🗑  Delete", objectName="danger")
        rem.clicked.connect(self._delete_step)
        self.col.addSpacing(4)
        self.col.addWidget(rem)

    def _commit_roll(self, key: str, field: AutoField) -> None:
        """One of Speed / Slowing / Distance edited: at most two are set by hand — setting a third lets go of
        the one edited longest ago."""
        from ..sim import tracking
        sid = self.state.step
        try:
            _, _, st = P.find_step(self.session.cell, sid)
        except KeyError:
            return
        cur = {k: (st.get("roll") or {}).get(k) for k in tracking.ROLL_KEYS}
        new = dict(cur)
        new[key] = field.value_or_none()
        recent = [k for k in getattr(self, "_roll_recent", []) if k != key]
        if new[key] is not None:
            self._roll_recent = [key] + recent
        if sum(v is not None for v in new.values()) == 3:
            # the other two: let go of the one edited longest ago (never edited here: distance, then slowing)
            others = [k for k in reversed(tracking.ROLL_KEYS) if k != key]
            age = {k: (recent.index(k) if k in recent else len(recent) + len(others) - others.index(k)) for k in others}
            new[max(others, key=age.get)] = None
        if new == cur:
            self._load_track(st)
            return
        if self._run("set_roll_launch", {"step": sid, **new}):
            v, a, d = tracking.roll_resolved(new).values()
            parts = [f"{v:.2f} m/s" if v else None, f"slowing {a:.2f} m/s²" if a else None,
                     f"rolls {d:.2f} m" if d else None]
            self.status.emit("Rolled in at " + ", ".join(p for p in parts if p) if any(parts) else
                             "Rolled in at random again")

    def _load_track(self, step: dict) -> None:
        from ..sim import tracking
        if step.get("motion") == "roll":
            hand = step.get("roll") or {}
            shown = tracking.roll_resolved(hand)
            for key in tracking.ROLL_KEYS:
                f = self._fields.get(key)
                if isinstance(f, AutoField):
                    f.show(shown[key], hand.get(key) is not None)
        self._set("track_lbl", P.track_summary(self.session.cell, step))
        motion = step.get("motion") or "belt"
        sensing = step.get("sensing") or "depth"
        self._set("track_sensing", sensing)
        self._set("track_source", step.get("color_source") or "sharp")
        sens, src = self._fields.get("track_sensing"), self._fields.get("track_source")
        # colour only places parts resting on a known surface: grey it out for parts in the air
        no_color = tracking.sensing_problem(motion, "color")
        if sens is not None:
            item = sens.model().item(sens.findData("color"))
            if item is not None:
                item.setEnabled(no_color is None or sensing == "color")
                item.setToolTip(no_color or "")
        if src is not None:
            src.setEnabled(sensing == "color")
        why = no_color if sensing != "color" else tracking.sensing_problem(motion, sensing,
                                                                           step.get("color_source") or "sharp")
        self._set("track_why", f"{why}." if why else "")

    def _ask_again(self, sid: str) -> None:
        from ..sim import ai_pick
        cell = self.session.cell
        rid, _, st = P.find_step(cell, sid)
        old = st.get("decision") or {}
        planner = old.get("planner") if old.get("planner") in ("claude", "offline") else "auto"
        try:
            d = ai_pick.ask(self.session.engine, st.get("instruction", ""), old.get("camera") or None, planner, rid)
        except ai_pick.AIError as e:
            self.status.emit(str(e))
            return
        self._run("ai_pick", {"step": sid, "decision": d})
        self.status.emit(f"The AI chose again: {P.ai_summary(cell, P.find_step(cell, sid)[2])}")

    def _build_palletize(self, step: dict) -> None:
        """A Palletize card: what it stacks, speed, edit pattern, box problems."""
        lbl = QLabel(objectName="subtle")
        lbl.setWordWrap(True)
        self._fields["pal_lbl"] = lbl
        self.col.addWidget(lbl)
        spd = NumberField(5, 100, 0, " %")
        spd.editingFinished.connect(lambda: self._commit_step(speed=spd.value() / 100))
        self._fields["speed"] = spd
        self._row(("Speed", spd))
        edit = QPushButton("📦  Edit pattern…", objectName="primary")
        edit.setToolTip("Pattern, layers, gap — or drag boxes around in the layer editor")
        edit.clicked.connect(lambda: self.palletize_requested.emit(step.get("pallet") or "", step["id"]))
        self.col.addWidget(edit)
        self._fields["boxes"] = QLabel(objectName="subtle")
        self._fields["boxes"].setWordWrap(True)
        self._fields["boxes"].setTextFormat(Qt.TextFormat.RichText)
        self.col.addWidget(self._fields["boxes"])
        rem = QPushButton("🗑  Delete", objectName="danger")
        rem.clicked.connect(self._delete_step)
        self.col.addSpacing(4)
        self.col.addWidget(rem)

    def _set(self, key, value) -> None:
        w = self._fields.get(key)
        if w is None or w.hasFocus():
            return
        w.blockSignals(True)
        if isinstance(w, NumberField):
            w.setValue(value)
        elif isinstance(w, QLineEdit):
            w.setText(value)
            w.setPlaceholderText("")
        elif isinstance(w, QLabel):
            w.setText(value)
        elif isinstance(w, QComboBox):
            w.setCurrentIndex(max(0, w.findData(value)))
        elif isinstance(w, QSlider):
            w.setValue(int(value))
        w.blockSignals(False)

    def _load_step(self, step: dict) -> None:
        cell = self.session.cell
        rid, i, _ = P.find_step(cell, step["id"])
        n = len(P.program_of(cell, rid)["steps"])
        self._set("kind", step["type"].replace("_", " ").upper())
        self._set("of", f"Step {i + 1} of {n}  ·  {cell.get(rid).name}")
        t = self._fields["title"]
        if not t.hasFocus():
            t.setText(step.get("title", ""))
            t.setPlaceholderText(P.step_title(cell, step))
        plan = self.session.plan(rid)
        sp = plan.step(step["id"]) if plan else None
        if sp is not None and sp.level != "ok":
            self._set_note("note", sp.level, ("⚠ " if sp.level == "warn" else "⛔ ") + sp.reason)
        elif sp is not None:
            self._set_note("note", "ok", f"✓ Reachable  ·  {sp.t0:.1f}–{sp.t1:.1f} s of the cycle")
        else:
            self._set_note("note", "ok", "")
        if step["type"] == "wait":
            self._set("seconds", step.get("seconds", 1.0))
            return
        if step["type"] == "ai_pick":
            d = step.get("decision") or {}
            self._set("speed", step.get("speed", 1.0) * 100)
            if d:
                who = {"claude": "Claude (vision AI)", "offline": "offline planner",
                       "mcp": "Claude over MCP"}.get(d.get("planner"), d.get("planner"))
                self._set("ai_lbl", f"“{step.get('instruction', '')}”<br><b>{P.ai_summary(cell, step).split(' · ')[0]}"
                                    f"</b><br><span style='color:#6b7785'>{who}: {d.get('reason', '')}</span>")
            else:
                self._set("ai_lbl", f"“{step.get('instruction', '')}”<br>Not decided yet — press <b>Ask again</b>.")
            return
        if step["type"] == "depalletize":
            self._set("depal_lbl", P.depal_summary(cell, step))
            for key in ("mode", "planner", "pallet", "outfeed"):
                c = self._fields.get("depal_" + key)
                if c is not None:
                    i = c.findData(step.get(key))
                    if i >= 0:
                        c.setCurrentIndex(i)
            if sp is not None and sp.level == "ok":
                self._set_note("note", "ok", "✓ Ready  ·  runs closed loop: it looks before every pick")
            return
        if step["type"] == "track_pick":
            self._load_track(step)
            return
        if step["type"] == "palletize":
            from ..sim import conveyor
            src, pal = cell.objects.get(step.get("source") or ""), cell.objects.get(step.get("pallet") or "")
            fd = conveyor.feed(src) if src else None
            self._set("pal_lbl", f"{P.palletize_summary(cell, step)}<br>From <b>{src.name if src else '?'}</b>"
                                 f"{' (' + fd['title'].lower() + 's)' if fd else ''} onto <b>{pal.name if pal else '?'}</b>")
            self._set("speed", step.get("speed", 1.0) * 100)
            if sp is not None and sp.boxes:
                bad = [b for b in sp.boxes if b.level != "ok"]
                per = (sp.t1 - sp.t0) / len(sp.boxes)
                txt = f"{per:.1f} s per box · about {3600 / per:.0f} boxes / hour" if per > 0 else ""
                for b in bad[:6]:
                    col = "#d64545" if b.level == "bad" else "#c7811a"
                    txt += f"<br><span style='color:{col}'>{b.title}: {b.reason}</span>"
                if len(bad) > 6:
                    txt += f"<br>… and {len(bad) - 6} more"
                self._set("boxes", txt)
            return
        self._set("motion", step.get("motion", "joint"))
        self._set("speed", step.get("speed", 1.0) * 100)
        ref = self._fields.get("ref")
        if ref is not None and not ref.hasFocus():
            ref.blockSignals(True)
            ref.clear()
            ref.addItem("The cell (fixed spot)", "")
            for o in cell.objects.values():
                if o.kind != "robot":
                    ref.addItem(o.name, o.id)
            ref.setCurrentIndex(max(0, ref.findData(step.get("ref") or "")))
            ref.blockSignals(False)
        try:
            T = P.step_world(cell, step)
        except KeyError:
            return
        for k, v in zip(("wx", "wy", "wz"), T[:3, 3]):
            self._set(k, v * 1000)
        self._set("yaw", math.degrees(step["rpy"][2]))
        robj = cell.objects.get(step.get("ref") or "")
        self._set("frame", "Cell coordinates. " + (f"Stored relative to {robj.name}: "
                  f"{', '.join(f'{v * 1000:.0f}' for v in step['pos'])} mm." if robj else ""))

    def _commit_step(self, **changes) -> None:
        sid = self.state.step
        if not sid:
            return
        try:
            _, _, st = P.find_step(self.session.cell, sid)
        except KeyError:
            return
        changes = {k: v for k, v in changes.items()
                   if not (k in st and st[k] == v) and not (k == "ref" and (st.get("ref") or "cell") == v)}
        if changes:
            self._run("update_step", {"step": sid, **changes})

    def _commit_world(self, axis: int, mm: float) -> None:
        sid = self.state.step
        _, _, st = P.find_step(self.session.cell, sid)
        T = P.step_world(self.session.cell, st)
        if abs(T[axis, 3] - mm / 1000) < 1e-7:
            return
        p = [float(v) for v in T[:3, 3]]
        p[axis] = mm / 1000
        self._run("update_step", {"step": sid, "world_pos": p})

    def _commit_yaw(self, deg: float) -> None:
        sid = self.state.step
        _, _, st = P.find_step(self.session.cell, sid)
        r = list(st["rpy"])
        if abs(math.degrees(r[2]) - deg) < 1e-4:
            return
        r[2] = math.radians(deg)
        self._run("update_step", {"step": sid, "rpy": r})

    def _delete_step(self) -> None:
        sid = self.state.step
        self.state.set_step(None)
        if sid and self._run("remove_step", {"step": sid}):
            self.status.emit("Deleted the step  ·  Ctrl+Z to undo")

    def _robot_to_step(self) -> None:
        sid = self.state.step
        rid, _, _ = P.find_step(self.session.cell, sid)
        plan = self.session.plan(rid)
        sp = plan.step(sid) if plan else None
        if sp is None or sp.q is None:
            self.status.emit("The robot can't reach this step" + (f" — {sp.reason}" if sp else ""))
            return
        self._run("set_robot_pose", {"robot": rid, "q": [float(v) for v in sp.q]})

    # ------------------------------------------------------------------ the robot
    def _build_robot(self, rid: str) -> None:
        obj = self.session.cell.get(rid)
        head = QLabel(obj.name, objectName="h1")
        self._fields["rname"] = head
        self.col.addWidget(head)
        sub = QLabel("Grab the blue handle on the tool and drag it. Space adds a waypoint there.",
                     objectName="subtle")
        sub.setWordWrap(True)
        self.col.addWidget(sub)
        self._note("reach")
        self._section("Tool position")
        xs = [NumberField(-50000, 50000, 0, " mm") for _ in range(3)]
        for i, w in enumerate(xs):
            w.editingFinished.connect(lambda i=i, w=w: self._commit_tool(i, w.value()))
        self._fields.update(tx=xs[0], ty=xs[1], tz=xs[2])
        self._row(("X", xs[0]), ("Y", xs[1]), ("Z", xs[2]))
        acts = QHBoxLayout()
        add = QPushButton("＋  Add waypoint here", objectName="ghost")
        add.clicked.connect(self.add_waypoint_requested.emit)
        home = QPushButton("⌂  Home", objectName="ghost")
        home.setToolTip("Back to the robot's home pose")
        home.clicked.connect(self._home)
        acts.addWidget(add)
        acts.addWidget(home)
        self.col.addLayout(acts)
        self._section("Joints")
        kin = planner.kinematics(self.session.cell, rid)
        names = (("Base", "Shoulder", "Elbow", "Wrist 1", "Wrist 2", "Wrist 3") if kin.is_ur
                 else tuple(f"Joint {j + 1}" for j in range(kin.dof)))
        for j, name in enumerate(names):
            row = QHBoxLayout()
            lbl = QLabel(name, objectName="subtle")
            lbl.setFixedWidth(58)
            row.addWidget(lbl)
            sl = QSlider(Qt.Orientation.Horizontal)
            lo, hi = math.degrees(kin.q_min[j]), math.degrees(kin.q_max[j])
            sl.setRange(math.ceil(max(lo, -360)), math.floor(min(hi, 360)))
            sl.valueChanged.connect(lambda v, j=j: self._jog_joint(j, v))
            sl.sliderReleased.connect(self.session.stack.end_merge)
            row.addWidget(sl, 1)
            val = QLabel("", objectName="subtle")
            val.setFixedWidth(40)
            val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row.addWidget(val)
            self._fields[f"j{j}"] = sl
            self._fields[f"j{j}v"] = val
            self.col.addLayout(row)

    def _load_robot(self, rid: str) -> None:
        cell = self.session.cell
        obj = cell.get(rid)
        e = ROBOTS[obj.params["model"]]
        self._set("rname", obj.name)
        q = planner.start_q(cell, rid)
        T = planner.tcp_world(cell, rid, q)
        for k, v in zip(("tx", "ty", "tz"), T[:3, 3]):
            self._set(k, v * 1000)
        for j in range(len(q)):
            sl = self._fields.get(f"j{j}")
            if sl is not None and not sl.isSliderDown():
                self._set(f"j{j}", round(math.degrees(q[j])))
            self._set(f"j{j}v", f"{math.degrees(q[j]):.0f}°")
        r = planner.reach_check(cell, rid, T, prefer=q, quick=True)
        txt = {"ok": "✓ Comfortable pose", "warn": f"⚠ {r.reason}", "bad": f"⛔ {r.reason}"}[r.level]
        self._set_note("reach", r.level, f"{txt}  ·  {e.model}, {e.payload_kg:g} kg payload, "
                                          f"{e.reach_m * 1000:.0f} mm reach")

    def _commit_tool(self, axis: int, mm: float) -> None:
        rid = self.state.robot
        T = planner.tcp_world(self.session.cell, rid)
        if abs(T[axis, 3] - mm / 1000) < 1e-7:
            return
        T[axis, 3] = mm / 1000
        self._run("jog_tool", {"robot": rid, "pos": [float(v) for v in T[:3, 3]], "rpy": P.matrix_rpy(T[:3, :3])})

    def _jog_joint(self, j: int, deg: int) -> None:
        rid = self.state.robot
        q = planner.start_q(self.session.cell, rid)
        q[j] = math.radians(deg)
        try:
            self.session.stack.execute(SetRobotPose(robot=rid, q=[float(v) for v in q]),
                                       merge=self._fields[f"j{j}"].isSliderDown())
        except CommandError as e:
            self.status.emit(str(e))

    def _home(self) -> None:
        rid = self.state.robot
        self._run("set_robot_pose", {"robot": rid, "q": list(ROBOTS[self.session.cell.get(rid).params["model"]].home)})
