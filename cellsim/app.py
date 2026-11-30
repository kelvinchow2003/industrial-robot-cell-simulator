"""
Desktop app entry point.

    python -m cellsim.app [file.cell]       # open the app (demo cell if no file)
    python -m cellsim.app --api             # also expose the local API for Claude
    python -m cellsim.app --selftest DIR    # scripted run: drag & drop, screenshots, stats

Layout (PLAN §2.1): a top bar with the modes, the library on the left,
the 3D scene in the middle (always big, with floating view tools / HUD /
hints), the Inspector on the right.

* **Build**    library + Inspector, everything drag & drop.
* **Program**  blocks on the left, the program strip at the bottom, the step /
               robot Inspector on the right; drag the tool, click a part then
               where it goes (``ui/program_view.py``).
* **Run**      play / pause / next step / speed / loop, a timeline you can
               scrub, cycle time and throughput; editing is locked.
* **Train**    record training data for AI picking: random scenes, expert
               episodes, LeRobot datasets and an episode browser (``ui/data_panel.py``).
* **Present**  full screen, big title, cycle time, slow camera orbit, looping.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
from pathlib import Path

from PySide6.QtCore import QObject, QStandardPaths, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QKeySequence, QShortcut, QSurfaceFormat
from PySide6.QtWidgets import (QApplication, QButtonGroup, QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QLineEdit, QMainWindow, QMessageBox, QPushButton, QVBoxLayout, QWidget)

from .api.dispatch import Dispatcher
from .api.server import ApiServer
from .session import Session
from .sim.cell import Cell
from .sim.commands import CommandError
from .ui.data_panel import DataPanel
from .ui.inspector import Inspector
from .ui.library_panel import LibraryPanel
from .ui.program_inspector import ProgramInspector
from .ui.program_panel import ProgramPanel
from .ui.program_strip import ProgramStrip
from .ui.program_view import ProgramState, ProgramView
from .ui.run_bar import RunBar
from .ui.theme import STYLE
from .ui.viewport import MujocoViewport, default_format

MODES = ["Build", "Program", "Run", "Train", "Present"]


def demo_cell() -> Cell:
    from .sim.commands import CommandStack
    s = CommandStack(Cell(name="Carton palletizing — UR10e"))
    ped = s.run("add_object", {"item": "pedestal"})["id"]
    s.run("add_object", {"item": "ur10e", "on": ped})
    pal = s.run("add_object", {"item": "eur_pallet", "pos": [0.0, -0.95, 0], "rpy": [0, 0, 0]})["id"]
    for x, y in [(-0.3, -0.2), (0.15, -0.2), (-0.3, 0.15)]:
        s.run("add_object", {"item": "carton", "on": pal, "pos": [x, -0.95 + y, 0]})
    table = s.run("add_object", {"item": "table", "pos": [1.05, 0, 0], "rpy": [0, 0, 1.5708]})["id"]
    box = s.run("add_object", {"item": "carton", "on": table})["id"]
    s.run("generate_pick_place", {"part": box, "target": pal, "pos": [0.15, -0.8, 0]})
    s._undo.clear()
    return s.cell


class _MainThreadInvoker(QObject):
    """Runs callables on the Qt main thread for the API thread."""
    _call = Signal(object)

    def __init__(self):
        super().__init__()
        self._call.connect(self._run, Qt.ConnectionType.QueuedConnection)

    @Slot(object)
    def _run(self, job) -> None:
        fn, fut = job
        try:
            fut.set_result(fn())
        except Exception as e:  # noqa: BLE001
            fut.set_exception(e)

    def call(self, fn, timeout: float = 30.0):
        fut: cf.Future = cf.Future()
        self._call.emit((fn, fut))
        return fut.result(timeout=timeout)


def _btn(text: str, name: str, tip: str = "", slot=None, width: int | None = None) -> QPushButton:
    b = QPushButton(text, objectName=name)
    if tip:
        b.setToolTip(tip)
    if slot:
        b.clicked.connect(slot)
    if width:
        b.setMinimumWidth(width)
    b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    return b


class MainWindow(QMainWindow):
    def __init__(self, session: Session):
        super().__init__()
        self.session = session
        self.path: Path | None = None
        self.dirty = False
        self.mode = "Build"
        self._mode_before_present = "Build"
        self.api: ApiServer | None = None
        self._invoker = _MainThreadInvoker()
        self.last_fps = 0.0
        self.resize(1480, 900)

        central = QWidget(objectName="central")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_topbar())
        body = QHBoxLayout()
        body.setSpacing(0)
        self.pstate = ProgramState(session)
        self.library = LibraryPanel()
        self.library.add_requested.connect(self._add_from_library)
        self.library.import_requested.connect(self.import_cad)
        self.program_panel = ProgramPanel(session, self.pstate)
        self.viewport = MujocoViewport(session)
        self.program_view = ProgramView(self.viewport, self.pstate)
        self.viewport.program = self.program_view
        self.inspector = Inspector(session)
        self.program_inspector = ProgramInspector(session, self.pstate)
        self.data_panel = DataPanel()
        body.addWidget(self.library)
        body.addWidget(self.program_panel)
        body.addWidget(self.viewport, 1)
        body.addWidget(self.inspector)
        body.addWidget(self.program_inspector)
        body.addWidget(self.data_panel)
        root.addLayout(body, 1)
        self.strip = ProgramStrip(session, self.pstate)
        self.runbar = RunBar(session)
        root.addWidget(self.strip)
        root.addWidget(self.runbar)
        self._build_overlays()

        self.program_panel.pick_place.connect(lambda: self.program_view.start_flow("pickplace"))
        self.program_panel.palletize.connect(lambda: self.open_palletize())
        self.program_panel.ai_pick.connect(lambda: self.open_ai_pick())
        self.program_inspector.ai_pick_requested.connect(lambda sid: self.open_ai_pick(sid))
        self.program_inspector.palletize_requested.connect(self.open_palletize)
        self.program_panel.block_requested.connect(self._on_block)
        self.strip.block_requested.connect(self._on_block)
        self.runbar.play_toggled.connect(self._toggle_play)
        self.runbar.camera_requested.connect(self.show_tracking_camera)
        self.tracking_view = None
        self.viewport.cad_dropped.connect(self.import_cad)
        for w in (self.program_panel, self.strip, self.program_inspector):
            w.status.connect(self._hint)
        self.data_panel.status.connect(self._hint)
        self.data_panel.preview_requested.connect(self.preview_scene)
        self.program_inspector.add_waypoint_requested.connect(self.program_view.add_waypoint)
        self.pstate.changed.connect(self.viewport.update)

        self.viewport.selection_changed.connect(self.inspector.show_object)
        self.viewport.status.connect(self._hint)
        self.viewport.fps_updated.connect(self._on_fps)
        self.inspector.status.connect(self._hint)
        self.inspector.selection_request.connect(self.viewport.set_selected)
        self.inspector.gripper_import_requested.connect(self.import_gripper)
        self.inspector.palletize_requested.connect(self.open_palletize)
        self.viewport.gripper_mounted.connect(self.inspector.show_object)
        session.on_changed(self._on_session_changed)

        self._t_last = time.perf_counter()
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._tick)
        self.timer.start(8)

        for seq, fn in [(QKeySequence.StandardKey.Undo, self._undo), (QKeySequence.StandardKey.Redo, self._redo),
                        ("Ctrl+Y", self._redo), (QKeySequence.StandardKey.Save, self.save),
                        (QKeySequence.StandardKey.SaveAs, self.save_as), (QKeySequence.StandardKey.Open, self.open),
                        (QKeySequence.StandardKey.New, self.new), (Qt.Key.Key_Space, self._space),
                        (Qt.Key.Key_F5, lambda: self.set_mode("Present")), (Qt.Key.Key_Escape, self._escape)]:
            QShortcut(QKeySequence(seq), self, activated=fn)
        self.set_mode("Build")
        self._on_session_changed()
        self.dirty = False
        self._update_title()
        QTimer.singleShot(0, lambda: self.viewport.frame())

    # ------------------------------------------------------------------ top bar
    def _build_topbar(self) -> QFrame:
        bar = QFrame(objectName="topbar")
        bar.setFixedHeight(56)
        row = QHBoxLayout(bar)
        row.setContentsMargins(14, 8, 14, 8)
        row.setSpacing(8)
        mark = QLabel("◆", objectName="logoMark", alignment=Qt.AlignmentFlag.AlignCenter)
        mark.setFixedSize(26, 26)
        row.addWidget(mark)
        row.addWidget(QLabel("CellSim", objectName="logo"))
        row.addSpacing(10)
        modes = QFrame(objectName="modes")
        ml = QHBoxLayout(modes)
        ml.setContentsMargins(3, 3, 3, 3)
        ml.setSpacing(2)
        self.mode_group = QButtonGroup(self)
        self.mode_buttons: dict[str, QPushButton] = {}
        for m in MODES:
            b = _btn(m, "mode", {"Build": "Place robots, stands, pallets and parts",
                                 "Program": "Teach the robot: drag the tool, or click a part then where it goes",
                                 "Run": "Play the cell; editing is locked",
                                 "Train": "Record training data for AI picking: random scenes, the robot as teacher",
                                 "Present": "Full-screen demo view (F5, Esc to leave)"}[m])
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, m=m: self.set_mode(m))
            self.mode_group.addButton(b)
            self.mode_buttons[m] = b
            ml.addWidget(b)
        row.addWidget(modes)
        row.addSpacing(12)
        self.cell_name = QLineEdit(objectName="cellName")
        self.cell_name.setMinimumWidth(240)
        self.cell_name.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.cell_name.setToolTip("Cell name — click to rename")
        self.cell_name.editingFinished.connect(self._rename_cell)
        row.addWidget(self.cell_name)
        self.saved_lbl = QLabel("", objectName="subtle")
        self.saved_lbl.setMinimumWidth(140)
        row.addWidget(self.saved_lbl)
        row.addStretch(1)
        self.undo_btn = _btn("↶", "icon", "Undo (Ctrl+Z)", self._undo)
        self.redo_btn = _btn("↷", "icon", "Redo (Ctrl+Y)", self._redo)
        row.addWidget(self.undo_btn)
        row.addWidget(self.redo_btn)
        row.addSpacing(4)
        row.addWidget(_btn("New", "icon", "New cell (Ctrl+N)", self.new))
        row.addWidget(_btn("Open", "icon", "Open a .cell file (Ctrl+O)", self.open))
        row.addWidget(_btn("Save", "icon", "Save (Ctrl+S)", self.save))
        row.addSpacing(6)
        self.claude_btn = _btn("● Claude off", "pill", "Let Claude (MCP) build and run this cell live", self.toggle_api)
        self.claude_btn.setProperty("on", False)
        row.addWidget(self.claude_btn)
        row.addSpacing(4)
        self.play_btn = _btn("▶  Play", "primary", "Run the program with physics (Space)", self._toggle_play, 96)
        row.addWidget(self.play_btn)
        return bar

    # ------------------------------------------------------------------ overlays on the 3D view
    def _build_overlays(self) -> None:
        vp = self.viewport
        self.view_tools = QFrame(vp, objectName="float")
        vt = QHBoxLayout(self.view_tools)
        vt.setContentsMargins(4, 4, 4, 4)
        vt.setSpacing(2)
        vt.addWidget(_btn("Fit", "icon", "Frame the selection or the whole cell (F)",
                          lambda: vp.frame(vp.selected)))
        for name, label in (("iso", "3D"), ("top", "Top"), ("front", "Front")):
            vt.addWidget(_btn(label, "icon", f"{label} view", lambda _=False, n=name: vp.set_view(n)))

        self.hud = QFrame(vp, objectName="float")
        hl = QHBoxLayout(self.hud)
        hl.setContentsMargins(12, 6, 12, 6)
        self.hud_lbl = QLabel("t 0.00 s", objectName="hud")
        self.hud_lbl.setMinimumWidth(150)
        hl.addWidget(self.hud_lbl)

        self.hint = QFrame(vp, objectName="float")
        hb = QHBoxLayout(self.hint)
        hb.setContentsMargins(12, 7, 12, 7)
        self.hint_lbl = QLabel("")
        hb.addWidget(self.hint_lbl)

        self.empty = QFrame(vp, objectName="empty")
        el = QVBoxLayout(self.empty)
        el.setContentsMargins(28, 22, 28, 22)
        el.addWidget(QLabel("Start by dragging a robot onto the floor", objectName="emptyTitle",
                            alignment=Qt.AlignmentFlag.AlignCenter))
        sub = QLabel("Pick one from the library on the left — or a pedestal first, then drop the robot on it.",
                     objectName="subtle", alignment=Qt.AlignmentFlag.AlignCenter)
        el.addWidget(sub)

        self.present = QFrame(vp, objectName="present")
        pl = QVBoxLayout(self.present)
        pl.setContentsMargins(22, 16, 22, 16)
        self.present_logo = QLabel("◆  CellSim", objectName="presentLogo")
        self.present_title = QLabel("", objectName="presentBig")
        self.present_sub = QLabel("", objectName="presentSmall")
        for w in (self.present_logo, self.present_title, self.present_sub):
            pl.addWidget(w)
        self.present_esc = QLabel("Esc to leave", vp, objectName="presentSmall")

    def _place_overlays(self) -> None:
        vp = self.viewport
        for w in (self.view_tools, self.hud, self.hint, self.empty, self.present, self.present_esc):
            w.adjustSize()
        self.view_tools.move(vp.width() - self.view_tools.width() - 14, 14)
        self.hud.move(14, 14)
        self.hint.move(14, vp.height() - self.hint.height() - 14)
        self.empty.move((vp.width() - self.empty.width()) // 2, int(vp.height() * 0.38))
        self.present.move(28, 28)
        self.present_esc.move(vp.width() - self.present_esc.width() - 24, vp.height() - 34)

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        QTimer.singleShot(0, self._place_overlays)

    # ------------------------------------------------------------------ modes
    def set_mode(self, mode: str) -> None:
        prev = self.mode
        if mode == "Present" and prev != "Present":
            self._mode_before_present = prev
        self.mode = mode
        self.mode_buttons.get(mode, self.mode_buttons["Build"]).setChecked(True)
        build, program, run, train, present = (mode == m for m in MODES)
        if (build or program) and prev in ("Run", "Present"):
            self.session.pause()            # editing starts from t = 0 again
            self.session.reset()
        self.session.loop = present or self.runbar.loop.isChecked()
        self.library.setVisible(build)
        self.program_panel.setVisible(program)
        self.inspector.setVisible(build)
        self.program_inspector.setVisible(program)
        self.strip.setVisible(program)
        self.runbar.setVisible(run or train)
        self.data_panel.setVisible(train)
        if train:
            self.data_panel.refresh()
        self.centralWidget().layout().itemAt(0).widget().setVisible(not present)
        self.viewport.editable = build
        self.program_view.set_active(program)
        if not build:
            self.viewport.cancel_drop()
        if program and self.viewport.selected:
            obj = self.session.cell.objects.get(self.viewport.selected)
            if obj is not None and obj.kind == "robot":
                self.pstate.set_robot(obj.id)
        self.view_tools.setVisible(not present)
        self.hud.setVisible(not present)
        self.hint.setVisible(build or program or train)
        self.present.setVisible(present)
        self.present_esc.setVisible(present)
        if present:
            self.viewport.set_selected(None)
            self.present_title.setText(self.session.cell.name)
            self.showFullScreen()
            self.session.start_run()
        elif self.isFullScreen():
            self.showNormal()
        self._sync_play()
        self._hint({"Build": "Drag from the library into the scene  ·  drag objects to move  ·  "
                             "R rotate  ·  Ctrl+D duplicate  ·  Delete  ·  Ctrl+Z undo",
                    "Program": "Click a part, then where it should go  ·  or grab the blue handle on the tool "
                               "and drag  ·  Space adds a waypoint  ·  ▶ Play runs it",
                    "Run": "", "Present": "",
                    "Train": "Preview scene shows one random scene here (▶ to watch the robot)  ·  "
                             "Record makes many of them into training data"}[mode])
        self._update_empty()
        QTimer.singleShot(0, self._place_overlays)
        QTimer.singleShot(50, self._place_overlays)

    def _escape(self) -> None:
        if self.mode == "Present":
            self.set_mode(self._mode_before_present)
        elif self.mode == "Program" and (self.program_view.flow or self.program_view.drag):
            self.program_view.cancel()
            self._hint("Cancelled")
        elif self.mode == "Program" and self.pstate.step:
            self.pstate.set_step(None)
        elif self.viewport.selected:
            self.viewport.set_selected(None)

    # ------------------------------------------------------------------ actions
    def _hint(self, text: str) -> None:
        self.hint_lbl.setText(text)
        self.hint.setVisible(bool(text) and self.mode in ("Build", "Program", "Train"))
        self.hint.adjustSize()
        self.hint.move(14, self.viewport.height() - self.hint.height() - 14)

    def _toggle_play(self) -> None:
        """Play runs the program with physics — in Run mode (switching to it if needed)."""
        if self.mode in ("Build", "Program"):
            self.set_mode("Run")
            self.session.start_run()
        elif self.mode == "Train" and (self.session.runner is None or self.session.finished):
            self.session.start_run()                # Train mode plays in place (the Data panel stays)
        elif self.session.playing:
            self.session.pause()
        else:
            self.session.play()
        self._sync_play()

    def _sync_play(self) -> None:
        self.play_btn.setText("⏸  Pause" if self.session.playing else "▶  Play")
        self.runbar.refresh()

    def _space(self) -> None:
        if self.mode == "Program":
            self.program_view.add_waypoint()
        else:
            self._toggle_play()

    def _on_block(self, kind: str, index: int) -> None:
        """A block was dropped on the strip (or clicked in the panel)."""
        if index < 0:
            index = self.pstate.insert_index()
        rid = self.pstate.robot
        if rid is None:
            self._hint("Add a robot in Build mode first")
            return
        if kind == "move":
            self.program_view.add_waypoint(index)
        elif kind in ("pick", "place"):
            self.program_view.start_flow(kind, index)
        elif kind == "palletize":
            self.open_palletize()
        elif kind == "ai_pick":
            self.open_ai_pick(index=index)
        elif kind == "depalletize":
            try:
                res = self.session.stack.run("depalletize", {"robot": rid, "index": index})
                self.pstate.set_step(res["step"])
                self._hint("Depalletize: press ▶ in Run mode  ·  💥 Knock over the stack while it runs")
            except CommandError as e:
                self._hint(str(e))
        elif kind == "wait":
            try:
                res = self.session.stack.run("add_step", {"robot": rid, "type": "wait", "seconds": 1.0,
                                                          "index": index})
                self.pstate.set_step(res["step"])
                self._hint("Added a 1 s wait  ·  change the time in the Inspector")
            except CommandError as e:
                self._hint(str(e))

    def _undo(self) -> None:
        label = self.session.stack.undo()
        self._hint(f"Undid: {label}" if label else "Nothing to undo")

    def _redo(self) -> None:
        label = self.session.stack.redo()
        self._hint(f"Redid: {label}" if label else "Nothing to redo")

    def _rename_cell(self) -> None:
        name = self.cell_name.text().strip()
        if name and name != self.session.cell.name:
            self.session.stack.run("rename_cell", {"name": name})
        self.cell_name.clearFocus()

    def import_cad(self, path: str | None = None, x: float | None = None, y: float | None = None) -> str | None:
        """CAD import dialog; the new part becomes a library tile and, when the file
        was dropped on the scene, is placed where it was dropped. Returns the item key."""
        from .ui.import_dialog import FILE_FILTER, ImportDialog
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Import a CAD part", self._default_dir(), FILE_FILTER)
            if not path:
                return None
        dlg = ImportDialog(path, self)
        if dlg.exec() != ImportDialog.DialogCode.Accepted or dlg.entry is None:
            return None
        key = f"part_{dlg.entry['key']}"
        self.library.reload()
        if x is not None and self.viewport.preview_drop(key, x, y) is not None:
            self.viewport.commit_drop()
        else:
            self._add_from_library(key)
        self._hint(f"Imported {dlg.entry['name']} ({dlg.entry['mass']:g} kg, collision: "
                   f"{dlg.entry['collision_note'].split(' (')[0]}) — it's in the library too")
        return key

    def open_palletize(self, pallet: str = "", step: str = "") -> str | None:
        """The palletizing wizard for a pallet (default: the selected one, else the only one), or to
        change an existing Palletize card. Returns the card's step id when it was written."""
        from .ui.pallet_dialog import PalletDialog
        cell = self.session.cell
        if not pallet:
            sel = cell.objects.get(self.viewport.selected or "")
            pals = [o for o in cell.objects.values() if o.kind == "pallet"]
            pallet = sel.id if sel is not None and sel.kind == "pallet" else pals[0].id if len(pals) == 1 else ""
            if not pallet:
                self._hint("Select the pallet to stack on first" if pals else
                           "Add a pallet (and a conveyor with cartons) in Build mode first")
                return None
        if not cell.robots():
            self._hint("Add a robot first")
            return None
        dlg = PalletDialog(self.session, pallet, step, self.pstate.robot, self)
        if dlg.exec() != PalletDialog.DialogCode.Accepted or dlg.result_ is None:
            return None
        res = dlg.result_
        self.pstate.set_robot(res["robot"])
        self.pstate.set_step(res["step"])
        if self.mode != "Program":
            self.set_mode("Program")
        plan = self.session.plan(res["robot"])
        sp = plan.step(res["step"]) if plan else None
        msg = (f"{'Updated' if step else 'Wrote'} the Palletize card: {res['boxes']} boxes in {res['layers']} layers"
               + (f" · cycle {plan.duration:.0f} s" if plan else ""))
        if sp is not None and sp.level != "ok":
            msg += f"  ·  ⚠ {sp.reason}"
        else:
            msg += "  ·  press ▶ in Run mode to watch it"
        self._hint(msg)
        return res["step"]

    def open_ai_pick(self, step: str = "", index: int | None = None) -> str | None:
        """The AI pick dialog: say what to pick, the vision AI decides, the card is added (or updated)."""
        from .ui.ai_pick_dialog import AiPickDialog
        rid = self.pstate.robot or (self.session.cell.robots()[0].id if self.session.cell.robots() else None)
        if rid is None:
            self._hint("Add a robot first")
            return None
        dlg = AiPickDialog(self.session, rid, step, self)
        if dlg.exec() != AiPickDialog.DialogCode.Accepted or dlg.result_ is None:
            return None
        res = dlg.result_
        if index is not None and not step:
            try:
                self.session.stack.run("move_step", {"step": res["step"], "index": index})
            except CommandError:
                pass
        self.pstate.set_step(res["step"])
        if self.mode != "Program":
            self.set_mode("Program")
        plan = self.session.plan(rid)
        sp = plan.step(res["step"]) if plan else None
        self._hint(f"AI pick: {res['summary']}" + (f"  ·  ⚠ {sp.reason}" if sp is not None and sp.level != "ok"
                                                    else "  ·  press ▶ in Run mode to watch it"))
        return res["step"]

    def show_tracking_camera(self) -> None:
        """The moving-parts card's tracking camera, live, in a small window of its own."""
        from .ui.tracking_view import TrackingView
        if self.tracking_view is None:
            self.tracking_view = TrackingView(self.session, self)
        self.tracking_view.show()
        self.tracking_view.raise_()

    def preview_scene(self, template: str, seed: int, family: str = "mixed") -> dict | None:
        """Load one random training scene into the 3D view (undoable)."""
        try:
            res = self.session.stack.run("random_scene", {"template": template, "seed": seed, "family": family})
        except CommandError as e:
            self._hint(str(e))
            return None
        self.viewport.set_selected(None)
        self.viewport.frame()
        t = res["task"]
        self._hint(f"Seed {seed}: “{t['instruction']}”  ·  ▶ to watch the robot do it  ·  Ctrl+Z brings your "
                   "cell back")
        return res

    def import_gripper(self, robot: str | None = None, path: str | None = None) -> str | None:
        """Custom gripper wizard; the gripper becomes a library tile and is mounted on
        ``robot`` (the one whose Inspector opened it). Returns the gripper key."""
        from .ui.gripper_dialog import FILE_FILTER, GripperDialog
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Custom gripper from CAD", self._default_dir(), FILE_FILTER)
            if not path:
                return None
        dlg = GripperDialog(path, self)
        if dlg.exec() != GripperDialog.DialogCode.Accepted or dlg.entry is None:
            return None
        key = "custom_" + dlg.entry["key"]
        self.library.reload()
        if robot and robot in self.session.cell.objects:
            self.session.stack.run("mount_gripper", {"robot": robot, "gripper": key})
            self.inspector.show_object(robot)
        self._hint(f"{dlg.entry['name']} ({dlg.entry['mass']:g} kg, TCP {dlg.entry['tcp'][2] * 1000:.0f} mm) "
                   "is in the library — drag it onto any robot")
        return key

    def _add_from_library(self, key: str) -> None:
        """Double-click on a tile: put it somewhere sensible without dragging."""
        from .sim import snapping
        from .sim.library import ITEMS_BY_KEY
        cell, item = self.session.cell, ITEMS_BY_KEY[key]
        sel = cell.objects.get(self.viewport.selected or "")
        if item.kind == "gripper":       # onto the selected robot, or the only one
            robots = cell.robots()
            rid = sel.id if sel is not None and sel.kind == "robot" else robots[0].id if len(robots) == 1 else None
            if rid is None:
                self._hint("Select a robot first (or drag the gripper onto it)" if robots else "Add a robot first")
                return
            try:
                res = self.session.stack.run("mount_gripper", {"robot": rid, "gripper": item.params["gripper"]})
            except CommandError as e:
                self._hint(str(e))
                return
            self.viewport.set_selected(rid)
            self.inspector.show_object(rid)
            self._hint(f"Mounted {res['title']} on {cell.get(rid).name}  ·  Ctrl+Z to undo"
                       + ("  ·  ⚠ " + "; ".join(res["warnings"]) if res.get("warnings") else ""))
            return
        from .sim import parts
        if sel is not None and sel.kind == "conveyor" and item.kind in parts.PART_KINDS:
            self._set_feed(sel.id, key)
            return
        args: dict = {"item": key}
        if sel is not None and sel.kind in snapping.SUPPORT_KINDS and (item.kind != "robot" or sel.kind == "pedestal"):
            args["on"] = sel.id
        else:   # free floor spot to the right of everything
            xs = [o.pose.pos[0] + snapping.half_extents(o.kind, o.params)[0] for o in cell.objects.values()]
            hx, _ = snapping.half_extents(item.kind, item.params)
            args["pos"] = [round((max(xs) + 0.3 + hx) if xs else 0.0, 2), 0.0, 0.0]
        try:
            res = self.session.stack.run("add_object", args)
        except CommandError as e:
            self._hint(str(e))
            return
        self.viewport.set_selected(res["id"])
        self._hint(f"Added {res['name']}" + (f" on {sel.name}" if "on" in args else "") + "  ·  Ctrl+Z to undo")

    def _set_feed(self, conv: str, key: str) -> None:
        """A part tile dropped on (or double-clicked onto) a conveyor: it now brings that part."""
        from .sim.library import ITEMS_BY_KEY
        try:
            self.session.stack.run("set_params", {"id": conv, "params": {"feed": key}})
        except CommandError as e:
            self._hint(str(e))
            return
        self.viewport.set_selected(conv)
        self.inspector.show_object(conv)
        self._hint(f"{self.session.cell.get(conv).name} now brings {ITEMS_BY_KEY[key].title.lower()}s  ·  "
                   "a photo-eye at its end tells the robot when one is there")

    # ------------------------------------------------------------------ files
    def _confirm_discard(self) -> bool:
        if not self.dirty:
            return True
        r = QMessageBox.question(self, "Unsaved changes", f"Save changes to “{self.session.cell.name}”?",
                                 QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard |
                                 QMessageBox.StandardButton.Cancel)
        if r == QMessageBox.StandardButton.Save:
            return self.save()
        return r == QMessageBox.StandardButton.Discard

    def _default_dir(self) -> str:
        docs = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)) / "CellSim"
        docs.mkdir(parents=True, exist_ok=True)
        return str(docs)

    def new(self) -> None:
        if self._confirm_discard():
            self.session.stack.run("new_cell", {"name": "Untitled cell"})
            self.path, self.dirty = None, False
            self._update_title()

    def open(self, path: str | None = None) -> None:
        if not path:
            if not self._confirm_discard():
                return
            path, _ = QFileDialog.getOpenFileName(self, "Open cell", self._default_dir(), "Robot cell (*.cell)")
            if not path:
                return
        try:
            self.session.load(path)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Couldn't open", f"{path}\n\n{e}")
            return
        self.path, self.dirty = Path(path), False
        self.viewport.set_selected(None)
        self.viewport.frame()
        self._update_title()

    def save(self) -> bool:
        if self.path is None:
            return self.save_as()
        self.session.cell.save(self.path)
        self.dirty = False
        self._update_title()
        self._hint(f"Saved {self.path.name}")
        return True

    def save_as(self) -> bool:
        name = "".join(c for c in self.session.cell.name if c not in '<>:"/\\|?*').strip() or "cell"
        path, _ = QFileDialog.getSaveFileName(self, "Save cell", str(Path(self._default_dir()) / f"{name}.cell"),
                                              "Robot cell (*.cell)")
        if not path:
            return False
        self.path = Path(path)
        return self.save()

    def closeEvent(self, ev) -> None:
        if self._confirm_discard():
            self.stop_api()
            ev.accept()
        else:
            ev.ignore()

    # ------------------------------------------------------------------ Claude / API
    def toggle_api(self) -> None:
        if self.api:
            self.stop_api()
        else:
            self.start_api()

    def start_api(self) -> None:
        if self.api:
            return
        dispatcher = Dispatcher(self.session, lambda w, h, cam: self.viewport.render_png(w, h, cam), "desktop")
        dispatcher.on_library_changed = self.library.reload
        self.api = ApiServer(lambda m, p: self._invoker.call(lambda: dispatcher.handle(m, p)))
        self.api.start()
        self.claude_btn.setText("● Claude connected")
        self.claude_btn.setProperty("on", True)
        self.claude_btn.setToolTip(f"Claude's MCP tools are acting on this cell (127.0.0.1:{self.api.port}). "
                                   "Click to disconnect.")
        self.claude_btn.style().polish(self.claude_btn)

    def stop_api(self) -> None:
        if self.api:
            self.api.stop()
            self.api = None
        self.claude_btn.setText("● Claude off")
        self.claude_btn.setProperty("on", False)
        self.claude_btn.style().polish(self.claude_btn)

    # ------------------------------------------------------------------ refresh
    def _on_session_changed(self) -> None:
        self.pstate.validate()
        if self.mode == "Run" and not self.session.playing:
            self.runbar.refresh()
        self.play_btn.setText("⏸  Pause" if self.session.playing else "▶  Play")
        self.dirty = True
        self._update_title()
        self._update_empty()
        if not (self.cell_name.hasFocus() and self.cell_name.isModified()):
            self.cell_name.setText(self.session.cell.name)
            self.cell_name.setModified(False)
        self.undo_btn.setEnabled(self.session.stack.can_undo)
        self.redo_btn.setEnabled(self.session.stack.can_redo)

    def _update_title(self) -> None:
        file = self.path.name if self.path else "not saved"
        self.setWindowTitle(f"{self.session.cell.name}{' •' if self.dirty else ''} — CellSim")
        self.saved_lbl.setText(("● " if self.dirty else "") + file)

    def _update_empty(self) -> None:
        self.empty.setVisible(not self.session.cell.objects and self.mode == "Build")

    def _on_fps(self, fps: float) -> None:
        self.last_fps = fps

    def _tick(self) -> None:
        now = time.perf_counter()
        dt, self._t_last = now - self._t_last, now
        s = self.session
        was_playing = s.playing
        s.tick(dt)
        if was_playing != s.playing:
            self._sync_play()
        if self.mode == "Build":
            self.hud_lbl.setText(f"{len(s.cell.objects)} objects   ·   {self.last_fps:.0f} fps")
        elif self.mode == "Program":
            n = len(self.pstate.steps())
            self.hud_lbl.setText(f"{n} step{'s' * (n != 1)}   ·   cycle {s.cycle_time:.1f} s" if n else
                                 "No steps yet")
        elif self.mode in ("Run", "Train") and s.depal_card() is not None:
            st = s.live.status() if s.live is not None else None
            self.hud_lbl.setText(f"t {s.run_time:.1f} s   ·   " +
                                 (f"{st['cleared']} / {st['boxes']} boxes cleared" if st else "depalletize") +
                                 f"   ·   {self.last_fps:.0f} fps")
            if s.playing or was_playing:
                self.runbar.refresh()
        elif self.mode in ("Run", "Train") and s.track_card() is not None:
            st = s.live.status() if s.live is not None else None
            self.hud_lbl.setText(f"t {s.run_time:.1f} s   ·   " +
                                 (f"{st['placed']} / {st['parts']} parts placed" if st else "moving parts") +
                                 f"   ·   {self.last_fps:.0f} fps")
            if s.playing or was_playing:
                self.runbar.refresh()
        elif self.mode in ("Run", "Train"):
            self.hud_lbl.setText(f"t {s.run_time:.2f} s   ·   cycle {s.cycle_time:.1f} s   ·   "
                                 f"{self.last_fps:.0f} fps")
            if s.playing or was_playing:
                self.runbar.refresh()
        if self.mode == "Present":
            self.viewport.cam.azimuth += 5.0 * dt          # slow showroom orbit
            self.present.adjustSize()
            places = sum(1 for p in s.cell.programs.values() for st in p.get("steps", []) if st["type"] == "place")
            cyc = s.cycle_time
            n = len(s.cell.robots())
            sub = f"{n} robot{'s' * (n != 1)}"
            if cyc:
                sub += f"   ·   cycle {cyc:.1f} s"
                if places:
                    sub += f"   ·   {3600 * places / cyc:.0f} places / hour"
            self.present_sub.setText(sub)
        self.hud.adjustSize()
        self.viewport.update()


# ---------------------------------------------------------------------- self-test
def _selftest(win: MainWindow, app: QApplication, out: Path) -> None:
    """Scripted acceptance run with real mouse events: build a cell by drag & drop
    (Phase 1), then program it — 3-click pick & place, drag the tool with the
    ghost, add a waypoint — and run it with physics (Phase 2)."""
    out.mkdir(parents=True, exist_ok=True)
    s, vp = win.session, win.viewport
    stats: dict = {}
    fps: list[float] = []
    vp.fps_updated.connect(fps.append)

    def mouse(kind, x, y, held=True):
        from PySide6.QtCore import QEvent, QPointF
        from PySide6.QtGui import QMouseEvent
        t = {"press": QEvent.Type.MouseButtonPress, "move": QEvent.Type.MouseMove,
             "release": QEvent.Type.MouseButtonRelease}[kind]
        b = Qt.MouseButton.LeftButton
        ev = QMouseEvent(t, QPointF(x, y), vp.mapToGlobal(QPointF(x, y)),
                         Qt.MouseButton.NoButton if kind == "move" else b,
                         Qt.MouseButton.NoButton if kind == "release" or not held else b,
                         Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(vp, ev)

    def click(x, y):
        mouse("press", x, y)
        mouse("release", x, y)

    def shot(name):
        QApplication.processEvents()      # let queued widget shows/layouts happen first
        vp.repaint()
        win.grab().save(str(out / name))

    def step_build():
        s.stack.run("new_cell", {"name": "Selftest cell"})
        vp.cam.lookat[:] = [0.6, -0.2, 0.3]
        vp.cam.distance, vp.cam.azimuth, vp.cam.elevation = 5.0, 135, -28
        vp.repaint()
        shot("01_empty.png")
        t0 = time.perf_counter()
        # 1) drag a pedestal from the library to the middle of the view
        cx, cy = vp.width() / 2, vp.height() / 2
        vp.preview_drop("pedestal", cx, cy)
        ped = vp.commit_drop()
        vp.repaint()
        # 2) drag a UR10e onto the pedestal (aim a bit off-centre on purpose)
        top = s.cell.get(ped).pose.pos
        x, y = vp.world_to_widget([top[0] + 0.08, top[1] - 0.05, 0.6])
        snap = vp.preview_drop("ur10e", x, y)
        vp.repaint()
        shot("02_drop_preview.png")
        rob = vp.commit_drop()
        stats["place_ur10e_on_pedestal"] = {
            "seconds_scripted": round(time.perf_counter() - t0, 3),
            "pedestal": [round(v * 1000) for v in top],
            "robot": [round(v * 1000) for v in s.cell.get(rob).pose.pos],
            "snapped_to": snap.support if snap else None,
            "centred_on_top": s.cell.get(rob).pose.pos == [top[0], top[1], 0.6]}
        # 3) a pallet on the floor and two cartons on it
        px, py = vp.world_to_widget([0.2, -1.1, 0.0])
        vp.preview_drop("eur_pallet", px, py)
        pal = vp.commit_drop()
        vp.repaint()
        p = s.cell.get(pal).pose.pos
        for dx in (-0.25, 0.25):
            x, y = vp.world_to_widget([p[0] + dx, p[1], 0.144])
            vp.preview_drop("carton", x, y)
            vp.commit_drop()
            vp.repaint()
        stats["pallet"] = {"pos_mm": [round(v * 1000) for v in p],
                           "cartons_on_pallet": [round(o.pose.pos[2] * 1000) for o in s.cell.objects.values()
                                                 if o.kind == "box"]}
        vp.set_selected(rob)
        vp.repaint()
        shot("03_build.png")
        stats["ids"] = {"pedestal": ped, "robot": rob, "pallet": pal}

    def step_drag():
        ids = stats["ids"]
        ped, rob = ids["pedestal"], ids["robot"]
        vp.repaint()
        x, y = vp.world_to_widget([s.cell.get(ped).pose.pos[0], s.cell.get(ped).pose.pos[1] + 0.2, 0.3])
        undo0 = len(s.stack._undo)
        r0 = list(s.cell.get(rob).pose.pos)
        mouse("press", x, y)
        for k in range(1, 16):
            mouse("move", x - 6 * k, y + 2 * k)
        vp.repaint()
        shot("04_dragging.png")
        mouse("release", x - 90, y + 30)
        r1 = s.cell.get(rob).pose.pos
        stats["mouse_drag_pedestal"] = {
            "picked": vp.selected, "undo_steps_added": len(s.stack._undo) - undo0,
            "robot_from_mm": [round(v * 1000) for v in r0], "robot_to_mm": [round(v * 1000) for v in r1],
            "robot_still_on_top": abs(r1[2] - 0.6) < 1e-9 and r1[:2] == s.cell.get(ped).pose.pos[:2]}
        s.stack.undo()
        stats["mouse_drag_pedestal"]["after_undo_robot_mm"] = [round(v * 1000) for v in s.cell.get(rob).pose.pos]
        # inspector edits: taller pedestal lifts the robot; model swap to UR20
        s.stack.run("set_params", {"id": ped, "params": {"size": [0.4, 0.4, 0.8]}})
        stats["taller_pedestal_robot_z_mm"] = round(s.cell.get(rob).pose.pos[2] * 1000)
        vp.set_selected(rob)
        combo = win.inspector._fields["model"]
        combo.activated.emit(combo.findData("UR20"))
        stats["model_after_swap"] = s.cell.get(rob).params["model"]
        stats["robot_name_after_swap"] = s.cell.get(rob).name
        vp.repaint()
        shot("05_inspector_ur20.png")

    def step_program():
        """3-click pick & place with the mouse: carton on a table -> on top of a pallet carton."""
        ids = stats["ids"]
        tab = s.stack.run("add_object", {"item": "table", "pos": [1.25, -0.1, 0]})["id"]
        box = s.stack.run("add_object", {"item": "carton", "on": tab})["id"]
        under = next(o.id for o in s.cell.objects.values() if o.kind == "box" and o.id != box
                     and abs(o.pose.pos[2] - 0.144) < 1e-6)
        win.set_mode("Program")
        vp.cam.lookat[:] = [0.6, -0.4, 0.5]
        vp.cam.distance, vp.cam.azimuth, vp.cam.elevation = 4.6, 140, -32
        vp.repaint()
        shot("06_program_empty.png")
        t0 = time.perf_counter()
        b = s.cell.get(box)
        click(*vp.world_to_widget([b.pose.pos[0], b.pose.pos[1], 1.0]))           # click 1: the part
        u = s.cell.get(under)
        tx, ty = vp.world_to_widget([u.pose.pos[0], u.pose.pos[1], 0.394])
        mouse("move", tx + 30, ty + 10, held=False)                                  # hover: preview
        mouse("move", tx, ty, held=False)
        vp.repaint()
        shot("07_pick_place_preview.png")
        click(tx, ty)                                                               # click 2: where it goes
        prog = s.cell.programs.get(ids["robot"], {}).get("steps", [])
        plan = s.plan(ids["robot"])
        stats["pick_place_3_clicks"] = {
            "seconds_scripted": round(time.perf_counter() - t0, 3), "steps": [st["title"] for st in prog],
            "tied_to": [st.get("ref") for st in prog], "status": [sp.level for sp in plan.steps],
            "problems": [sp.reason for sp in plan.steps if sp.reason], "cycle_s": round(plan.duration, 2)}
        stats["ids"].update(table=tab, part=box, under=under)
        vp.repaint()
        shot("08_program_cards.png")

    import numpy as np

    def step_tool_drag():
        rid = stats["ids"]["robot"]
        q0 = list(planner_start(rid))
        p, _ = s.engine.tcp_pose(rid)
        x, y = vp.world_to_widget(p)
        mouse("press", x, y)
        for k in range(1, 13):
            mouse("move", x + 7 * k, y + 3 * k)
        vp.repaint()
        ghost = win.program_view.ghost
        shot("09_tool_drag_ghost.png")
        mouse("release", x + 84, y + 36)
        q1 = list(planner_start(rid))
        p1, _ = s.engine.tcp_pose(rid)
        stats["tool_drag"] = {"ghost_level": ghost and ghost["level"], "ghost_reason": ghost and ghost["reason"],
                              "robot_moved": q0 != q1, "tcp_from_mm": [round(v * 1000) for v in p],
                              "tcp_to_mm": [round(v * 1000) for v in p1],
                              "kept_height": abs(p1[2] - p[2]) < 0.002}
        n0 = len(win.pstate.steps())
        win.pstate.set_step(None)
        win._space()                                     # Space = add waypoint here
        stats["tool_drag"]["waypoint_added"] = len(win.pstate.steps()) == n0 + 1
        # a too-far drag stays red and changes nothing
        p, _ = s.engine.tcp_pose(rid)
        x, y = vp.world_to_widget(p)
        mouse("press", x, y)
        for k in range(1, 30):
            mouse("move", x - 40 * k, y - 4 * k)
        far = win.program_view.ghost
        vp.repaint()
        shot("10_tool_drag_red.png")
        mouse("release", x - 1160, y - 116)
        stats["tool_drag"]["far_ghost"] = far and [far["level"], far["reason"]]
        stats["tool_drag"]["far_left_robot_alone"] = list(planner_start(rid)) == q1
        # drag the 'Lift' waypoint marker sideways: it moves, stays tied to what it is over; undo restores
        from .sim import program as P
        lift = win.pstate.steps()[2]
        w0 = P.step_world(s.cell, lift)[:3, 3].copy()
        x, y = vp.world_to_widget(w0)
        mouse("press", x, y)
        for k in range(1, 9):
            mouse("move", x + 5 * k, y)
        mouse("release", x + 40, y)
        moved = P.find_step(s.cell, lift["id"])[2]
        w1 = P.step_world(s.cell, moved)[:3, 3]
        stats["marker_drag"] = {"selected": win.pstate.step == lift["id"],
                                "moved_mm": [round(float(v) * 1000) for v in w1 - w0],
                                "same_height": abs(w1[2] - w0[2]) < 1e-6, "tied_to": moved.get("ref")}
        s.stack.undo()
        stats["marker_drag"]["undo_restores"] = bool(
            np.allclose(P.step_world(s.cell, P.find_step(s.cell, lift["id"])[2])[:3, 3], w0))
        # blocks onto the strip, then reorder a card (what the drag & drop handlers call)
        win._on_block("wait", 2)
        wait = win.pstate.steps()[2]
        win.strip._move(wait["id"], 0)
        stats["blocks"] = {"wait_inserted_at_2": wait["type"] == "wait",
                           "reordered_to_0": win.pstate.steps()[0]["id"] == wait["id"]}
        s.stack.undo()
        s.stack.undo()
        stats["blocks"]["undone"] = all(st["type"] != "wait" for st in win.pstate.steps())
        # select the 'Place' card to show the step Inspector
        place = next(st["id"] for st in win.pstate.steps() if st["type"] == "place")
        win.pstate.set_step(place)
        vp.repaint()
        shot("11_step_inspector.png")

    def step_run():
        win.pstate.set_step(None)
        win._toggle_play()                                # Program -> Run, plays the program
        stats["run_started_mode"] = win.mode

    def step_run_mid():
        shot("12_run_mid.png")

    def step_run_end():
        rep = s.report()
        part = stats["ids"]["part"]
        p = next(x for x in rep["parts"] if x["id"] == part)
        under = s.cell.get(stats["ids"]["under"])
        stats["run"] = {"cycle_s": rep["cycle_time_s"], "events": [e["event"] for e in rep.get("events", [])],
                        "finished": s.finished, "part_final_mm": p["pos_mm"],
                        "expected_on_top_of_mm": [round(under.pose.pos[0] * 1000), round(under.pose.pos[1] * 1000),
                                                  394]}
        shot("13_run_end.png")

    def step_parts():
        """Phase 3: import a STEP part through the dialog (grasp point clicked on the top
        view), place it, add a bottle tray, look at them in the Inspector."""
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
        from OCP.gp import gp_Pnt
        from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

        from .ui.import_dialog import ImportDialog
        win.set_mode("Build")
        shape = BRepAlgoAPI_Fuse(BRepPrimAPI_MakeBox(gp_Pnt(-80, -50, 0), 160.0, 100.0, 20.0).Shape(),
                                 BRepPrimAPI_MakeCylinder(30.0, 70.0).Shape()).Shape()   # a flanged hub
        step = out / "hub.step"
        w = STEPControl_Writer()
        w.Transfer(shape, STEPControl_AsIs)
        w.Write(str(step))
        dlg = ImportDialog(str(step), win)
        dlg.show()
        dlg.mass.setValue(3.2)
        dlg._mass_typed()
        QApplication.processEvents()
        # click the top view on the flange, left of the hub
        tv = dlg.top
        sc, ox, oy = tv._fit
        mouse_on = (ox + sc * -0.06, oy - sc * 0.0)
        from PySide6.QtCore import QEvent, QPointF
        from PySide6.QtGui import QMouseEvent
        ev = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(*mouse_on), tv.mapToGlobal(QPointF(*mouse_on)),
                         Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(tv, ev)
        QApplication.processEvents()
        dlg.grab().save(str(out / "15_import_dialog.png"))
        t0 = time.perf_counter()
        dlg._accept()
        e = dlg.entry
        stats["cad_import"] = {"seconds": round(time.perf_counter() - t0, 2), "size_mm":
                               [round(v * 1000) for v in e["size"]], "mass_kg": e["mass"],
                               "collision": e["collision_note"], "grasp_mm": [round(v * 1000) for v in e["grasp"]]}
        win.library.reload()
        key = f"part_{e['key']}"
        stats["cad_import"]["tile_in_library"] = any(
            win.library.list.item(i).data(Qt.ItemDataRole.UserRole) == key for i in range(win.library.list.count()))
        res = s.stack.run("add_object", {"item": key, "pos": [0.9, -1.2, 0]})
        tray = s.stack.run("add_object", {"item": "bottle_tray", "pos": [1.3, -1.2, 0]})["id"]
        import mujoco
        m = s.engine.model
        stats["cad_import"]["mujoco_mass_kg"] = round(float(
            m.body_mass[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, res["id"])]), 4)
        s.engine.step(1.0)
        p, _ = s.engine.object_world_pose(res["id"])
        stats["cad_import"]["settled_drift_mm"] = round(float(np.linalg.norm(p - [0.9, -1.2, 0])) * 1000, 2)
        s.reset()
        vp.cam.lookat[:] = [1.1, -1.2, 0.1]
        vp.cam.distance, vp.cam.azimuth, vp.cam.elevation = 1.6, 120, -30
        vp.set_selected(res["id"])
        vp.repaint()
        shot("16_cad_part_inspector.png")
        vp.set_selected(tray)
        vp.repaint()
        shot("17_tray_inspector.png")

    def step_grippers():
        """Phase 4: drop the Robotiq 2F-85 tile on the robot (the program is re-fitted), the
        Inspector's gripper section, a custom gripper through the wizard (TCP clicked on
        the side view), then run the cell with it in physical grasp mode."""
        import trimesh

        from .ui.gripper_dialog import GripperDialog
        win.set_mode("Build")
        rid = s.cell.robots()[0].id
        stats["grippers"] = {}
        p, R = s.engine.tcp_pose(rid)
        vp.cam.lookat[:] = p
        vp.cam.distance, vp.cam.azimuth, vp.cam.elevation = 2.2, 150, -18
        vp.repaint()
        x, y = vp.world_to_widget(p - R[:, 2] * 0.1)
        vp.preview_drop("robotiq_2f85", x, y)
        vp.repaint()
        shot("18_gripper_drop_preview.png")
        mounted = vp.commit_drop()
        stats["grippers"]["drop_mounted_on"] = mounted
        stats["grippers"]["after_drop"] = s.cell.get(rid).params.get("gripper")
        stats["grippers"]["hint_after_drop"] = win.hint_lbl.text()
        vp.cam.lookat[:] = p
        vp.cam.distance, vp.cam.azimuth, vp.cam.elevation = 1.1, 150, -18
        vp.set_selected(rid)
        vp.repaint()
        shot("19_robotiq_inspector.png")
        # custom gripper: a plate + 4 cups, made in trimesh
        plate = trimesh.creation.box([0.30, 0.20, 0.02])
        plate.apply_translation([0, 0, 0.06])
        col = trimesh.creation.cylinder(0.03, 0.05)
        col.apply_translation([0, 0, 0.025])
        cups = [trimesh.creation.cylinder(0.022, 0.04) for _ in range(4)]
        for c, (cx, cy) in zip(cups, [(-0.12, -0.07), (0.12, -0.07), (-0.12, 0.07), (0.12, 0.07)]):
            c.apply_translation([cx, cy, 0.09])
        stl = out / "my_vacuum_gripper.stl"
        trimesh.util.concatenate([plate, col, *cups]).export(stl)
        dlg = GripperDialog(str(stl), win)
        dlg.show()
        QApplication.processEvents()
        sv = dlg.side
        sc, ox, oy = sv._fit
        tip = (ox + sc * 0.0, oy + sc * 0.11)              # click the cup faces on the side view
        from PySide6.QtCore import QEvent, QPointF
        from PySide6.QtGui import QMouseEvent
        ev = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(*tip), sv.mapToGlobal(QPointF(*tip)),
                         Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(sv, ev)
        dlg.mass.setValue(2.2)
        QApplication.processEvents()
        dlg.grab().save(str(out / "20_gripper_wizard.png"))
        dlg._accept()
        e = dlg.entry
        key = "custom_" + e["key"]
        win.library.reload()
        stats["grippers"]["custom"] = {"key": key, "tcp_mm": [round(v * 1000, 1) for v in e["tcp"]],
                                       "size_mm": [round(v * 1000) for v in e["size"]], "mass_kg": e["mass"],
                                       "tile_in_library": any(win.library.list.item(i).data(Qt.ItemDataRole.UserRole)
                                                              == key for i in range(win.library.list.count()))}
        win._add_from_library(key)                        # double-click the tile: mounts on the selected robot
        s.stack.run("mount_gripper", {"robot": rid, "mode": "physical"})
        win.inspector.show_object(rid)
        vp.repaint()
        shot("21_custom_gripper.png")
        rep = s.run_headless()
        stats["grippers"]["custom_run"] = {"events": [(ev["event"], ev.get("grip_load_pct")) for ev in rep["events"]],
                                           "peak_grip_load_pct": rep["robots"][0].get("peak_grip_load_pct"),
                                           "dropped": rep["dropped_parts"]}
        s.reset()

    def step_palletizing():
        """Phase 5: a new cell — conveyor tile dropped on the floor, a small-box tile dropped on
        the belt (it now brings those), the palletizing wizard (interlock, a box turned in the
        layer editor, then back to interlock, 2 layers), the card + ghost stack in Program mode,
        the belt and the stack mid-run, and the finished pallet with the report."""
        from .ui.pallet_dialog import PalletDialog
        st5: dict = {}
        stats["palletizing"] = st5
        win.set_mode("Build")
        run = s.stack.run
        run("new_cell", {"name": "Palletizing demo"})
        ped = run("add_object", {"item": "pedestal"})["id"]
        rid = run("add_object", {"item": "ur20", "on": ped})["id"]
        run("mount_gripper", {"robot": rid, "gripper": "vacuum_quad"})
        pal = run("add_object", {"item": "eur_pallet", "pos": [0.0, -0.85, 0.0]})["id"]
        vp.cam.lookat[:] = [-0.6, 0.85, 0.0]                       # look down on the spot (nothing in between)
        vp.cam.distance, vp.cam.azimuth, vp.cam.elevation = 4.5, 120, -70
        vp.repaint()
        x, y = vp.world_to_widget([-0.6, 0.85, 0.0])               # drag the conveyor tile onto the floor
        vp.preview_drop("conveyor_empty", x, y)
        conv = vp.commit_drop()
        st5["conveyor_dropped"] = conv
        c = s.cell.get(conv)
        st5["conveyor_at_mm"] = [round(v * 1000) for v in c.pose.pos]
        vp.repaint()                                               # the model was rebuilt: fresh camera
        x, y = vp.world_to_widget([c.pose.pos[0], c.pose.pos[1], c.params["size"][2]])
        vp.preview_drop("carton", x, y)                           # a carton tile onto the belt
        vp.repaint()
        shot("22_feed_drop_preview.png")
        vp.commit_drop()
        st5["feed"] = (s.cell.get(conv).params.get("feed") or {}).get("item")
        st5["hint_after_feed"] = win.hint_lbl.text()
        vp.set_selected(conv)
        vp.repaint()
        shot("23_conveyor_inspector.png")
        # the wizard
        dlg = PalletDialog(s, pal, "", rid, win)
        dlg.resize(1080, 640)
        dlg.show()
        QApplication.processEvents()
        st5["pattern_counts"] = {k: b.text() for k, b in dlg._pat_btn.items()}
        dlg.editor.sel = 3
        dlg.editor.rotate()                                        # turn a box: the pattern becomes custom
        QApplication.processEvents()
        st5["after_turn"] = {"pattern": dlg.spec["pattern"], "warning": dlg.warn.text()[:160]}
        dlg.grab().save(str(out / "24_pallet_wizard_custom.png"))
        dlg._set_pattern("interlock")
        dlg.layers.setValue(2)
        dlg._fields_changed()
        QApplication.processEvents()
        dlg.grab().save(str(out / "25_pallet_wizard.png"))
        st5["summary"] = dlg.summary.text()
        dlg._accept()
        res = dlg.result_
        st5["card"] = {k: res[k] for k in ("step", "boxes", "boxes_per_layer", "stack_height_mm")}
        win.pstate.set_robot(rid)
        win.pstate.set_step(res["step"])
        win.set_mode("Program")
        vp.frame()
        vp.repaint()
        shot("26_palletize_program.png")
        plan = s.plan(rid)
        st5["plan"] = {"level": plan.level, "cycle_s": round(plan.duration, 1),
                       "boxes": len(plan.steps[0].boxes)}
        # run: watch it mid-way (also: how fast the physics runs with the stack building up)
        win.set_mode("Run")
        s.start_run()
        t0 = time.perf_counter()
        s.engine.step(40.0, control=s.runner)
        st5["realtime_factor"] = round(40.0 / (time.perf_counter() - t0), 2)
        s.playing = False
        win.runbar.refresh()
        vp.repaint()
        shot("27_palletize_running.png")
        while not s.runner.done and s.runner.t < 400:
            s.engine.step(5.0, control=s.runner)
        s.engine.step(1.0, control=s.runner)
        rep = s.report()
        p0 = rep["pallets"][0]
        st5["run"] = {k: p0.get(k) for k in ("boxes_planned", "boxes_placed", "boxes_per_hour", "stable",
                                               "problems")}
        st5["run"]["missed"] = rep["missed_picks"]
        st5["run"]["waited_s"] = rep["robots"][0].get("waited_for_parts_s")
        win.runbar.refresh()
        st5["runbar"] = win.runbar.stats.text()
        vp.repaint()
        shot("28_palletize_done.png")

    def step_ai_pick():
        """Phase 6a: an overhead camera tile dropped over the table, its live view in the
        Inspector, the robot's wrist camera, the AI pick dialog (offline planner: the red can
        onto table 2), the card in Program mode, and the run."""
        from .ui.ai_pick_dialog import AiPickDialog
        st6: dict = {}
        stats["ai_pick"] = st6
        win.set_mode("Build")
        run = s.stack.run
        run("new_cell", {"name": "AI pick demo"})
        ped = run("add_object", {"item": "pedestal"})["id"]
        rid = run("add_object", {"item": "ur10e", "on": ped})["id"]
        run("mount_gripper", {"robot": rid, "gripper": "robotiq_2f85"})
        t1 = run("add_object", {"item": "table", "pos": [0.75, 0, 0]})["id"]
        for x, y, col in [(0.6, 0.2, None), (0.85, -0.2, [0.85, 0.15, 0.15, 1]), (0.95, 0.2, [0.2, 0.4, 0.85, 1])]:
            run("add_object", {"item": "can", "on": t1, "pos": [x, y, 0], **({"params": {"color": col}} if col else {})})
        run("add_object", {"item": "small_box", "on": t1, "pos": [0.75, -0.05, 0]})
        run("add_object", {"item": "table", "pos": [0, 0.95, 0], "rpy": [0, 0, 1.5708]})
        vp.cam.lookat[:] = [0.6, 0.3, 0.0]
        vp.cam.distance, vp.cam.azimuth, vp.cam.elevation = 4.5, 120, -70
        vp.repaint()
        x, y = vp.world_to_widget([0.6, 0.3, 0.0])
        vp.preview_drop("overhead_camera", x, y)
        cam = vp.commit_drop()
        c = s.cell.get(cam)
        st6["camera"] = {"id": cam, "pos_mm": [round(v * 1000) for v in c.pose.pos]}
        run("set_params", {"id": cam, "params": {"fov": 64}})
        run("set_params", {"id": rid, "params": {"wrist_camera": True}})
        vp.set_selected(cam)
        vp.frame()
        vp.repaint()
        shot("29_camera_inspector.png")
        st6["inspector_preview"] = bool(win.inspector._fields.get("cam_view") is not None
                                        and win.inspector._fields["cam_view"].pixmap() is not None
                                        and not win.inspector._fields["cam_view"].pixmap().isNull())
        dlg = AiPickDialog(s, rid, "", win)
        dlg.resize(1180, 640)
        dlg.show()
        QApplication.processEvents()
        dlg.text.setText("pick the red can and put it on table 2")
        dlg.planner.setCurrentIndex(dlg.planner.findData("offline"))
        dlg._look()
        QApplication.processEvents()
        st6["answer"] = dlg.answer.text()
        dlg.grab().save(str(out / "30_ai_pick_dialog.png"))
        dlg._accept()
        res = dlg.result_
        st6["card"] = res
        win.pstate.set_robot(rid)
        win.pstate.set_step(res["step"])
        win.set_mode("Program")
        vp.repaint()
        shot("31_ai_pick_program.png")
        plan = s.plan(rid)
        st6["plan"] = {"level": plan.level, "cycle_s": round(plan.duration, 1)}
        rep = s.run_headless()
        st6["run"] = {"events": [e["event"] for e in rep["events"]], "knocked": rep["knocked_parts"],
                      "red_at_mm": next(p["pos_mm"] for p in rep["parts"] if p["name"] == "Can 2")}
        win.set_mode("Run")
        vp.repaint()
        shot("32_ai_pick_done.png")

    def step_train():
        st = stats.setdefault("train", {})
        win.set_mode("Train")
        shot("33_train_mode.png")
        dp = win.data_panel
        dp.template.setCurrentIndex(dp.template.findData("pick_colour"))
        dp.family.setCurrentIndex(dp.family.findData("can"))
        dp.preview_btn.click()
        QApplication.processEvents()
        st["preview_cell"] = s.cell.name
        st["preview_task"] = s.stack._undo[-1]._task["instruction"] if s.stack._undo else None
        vp.frame()
        shot("34_train_preview.png")
        s.stack.undo()                                     # the cell comes back
        st["undo_restores_cell"] = s.cell.name != st["preview_cell"]
        dp.episodes.setValue(2)
        dp.more_btn.setChecked(True)
        dp.fps.setCurrentIndex(dp.fps.findData(5))
        dp.workers.setValue(2)
        dp.name.setEditText("selftest-cans")
        dp.record_btn.click()
        QApplication.processEvents()
        shot("35_train_recording.png")
        st["t0"] = time.perf_counter()

    def step_train_wait():
        from .sim import datasets
        st = stats["train"]
        j = datasets.job()
        if j is not None and j.running and time.perf_counter() - st["t0"] < 240:
            plan.insert(0, (1000, guard(step_train_wait)))  # check again in a second
            return
        st["job"] = j.status() if j else None
        st["record_s"] = round(time.perf_counter() - st["t0"], 1)
        dp = win.data_panel
        dp._poll()
        dp.more_btn.setChecked(False)
        dp.show_tab(1)
        dp.refresh(select="selftest-cans")
        dp.ep_list.setCurrentRow(0)
        dp.slider.setValue(dp.slider.maximum() * 2 // 5)
        st["episodes_listed"] = dp.ep_list.count()
        st["frames"] = len(dp._frames)
        shot("36_train_episode.png")
        dp._set_camera("wrist")
        dp.slider.setValue(dp.slider.maximum() * 2 // 5)
        shot("37_train_episode_wrist.png")
        # Phase 6c: train a (tiny) pick-point model from the Train tab, then evaluate it
        from .sim import models
        st["training_ready"] = models.available()[0]
        dp.show_tab(2)
        tp = dp.train_page
        tp.refresh()
        tp.dataset.setCurrentText("selftest-cans")
        tp.kind.setCurrentIndex(tp.kind.findData("pickpoint"))
        tp.more_btn.setChecked(True)
        tp.steps.setValue(60)
        tp.batch.setValue(8)
        tp.name.setText("selftest-pp")
        if st["training_ready"]:
            tp.train_btn.click()
        st["t1"] = time.perf_counter()
        QApplication.processEvents()
        shot("38_train_training.png")

    def step_train_model_wait():
        from .sim import models
        st = stats["train"]
        j = models.job()
        if j is not None and j.running and time.perf_counter() - st["t1"] < 400:
            plan.insert(0, (1000, guard(step_train_model_wait)))
            return
        dp = win.data_panel
        dp.train_page.poll()
        st["train_job"] = j.status() if j else None
        shot("39_train_done.png")
        dp.show_tab(3)
        ep = dp.eval_page
        ep.refresh()
        ep.model.setCurrentText("selftest-pp")
        ep.scenes.setValue(2)
        if st["training_ready"] and st["train_job"] and st["train_job"]["status"] == "done":
            ep.eval_btn.click()
        st["t2"] = time.perf_counter()

    def step_eval_wait():
        from .sim import models
        st = stats["train"]
        j = models.job()
        if j is not None and j.running and time.perf_counter() - st["t2"] < 400:
            plan.insert(0, (1000, guard(step_eval_wait)))
            return
        ep = win.data_panel.eval_page
        ep.poll()
        st["eval_job"] = j.status() if j else None
        st["eval_rows"] = ep.list.count()
        shot("40_evaluate.png")

    def step_present():
        vp.frame()
        win.set_mode("Present")

    def step_finish():
        try:
            vp.repaint()
            shot("14_present.png")
            win.set_mode("Build")
            path = out / "selftest.cell"
            win.path = path
            win.save()
            before = s.cell.to_dict()
            win.open(str(path))
            stats["save_reopen_identical"] = s.cell.to_dict() == before
            (out / "api_render.png").write_bytes(vp.render_png(960, 600, {"azimuth": 60}))
            stats["fps_mean"] = round(sum(fps[2:]) / max(1, len(fps[2:])), 1)
            stats["fps_min"] = round(min(fps[2:] or [0]), 1)
            stats["state"] = s.engine.state_summary()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            stats["error"] = repr(e)
        finally:
            (out / "selftest.json").write_text(json.dumps(stats, indent=2, default=str))
            win.dirty = False
            app.quit()

    def guard(fn):
        def run():
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                stats["error"] = f"{fn.__name__}: {e!r}"
                (out / "selftest.json").write_text(json.dumps(stats, indent=2, default=str))
                win.dirty = False
                app.quit()
                plan.clear()
        return run

    # strictly sequential: each step schedules the next after a pause
    def planner_start(rid):
        from .sim import planner
        return planner.start_q(s.cell, rid)

    plan = [(600, guard(step_build)), (1000, guard(step_drag)), (800, guard(step_program)),
            (800, guard(step_tool_drag)), (800, guard(step_run)), (2500, guard(step_run_mid)),
            (9000, guard(step_run_end)),
            (800, guard(step_parts)), (800, guard(step_grippers)), (800, guard(step_palletizing)),
            (800, guard(step_ai_pick)), (800, guard(step_train)), (1500, guard(step_train_wait)),
            (800, guard(step_train_model_wait)), (1000, guard(step_eval_wait)),
            (800, guard(step_present)), (2500, step_finish)]

    def chain():
        if plan:
            delay, fn = plan.pop(0)
            QTimer.singleShot(delay, lambda: (fn(), chain()))
    chain()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cell", nargs="?", help=".cell file to open")
    ap.add_argument("--api", action="store_true", help="expose the local API for Claude/MCP at start")
    ap.add_argument("--selftest", metavar="DIR")
    args = ap.parse_args(argv)

    QSurfaceFormat.setDefaultFormat(default_format())
    if sys.platform == "win32":                 # taskbar: CellSim's own icon and group, not Python's
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("CellSim.App")
    app = QApplication(sys.argv[:1])
    app.setApplicationName("CellSim")
    icon = Path(__file__).resolve().parents[1] / "assets" / "ui" / "cellsim.ico"
    if icon.exists():
        from PySide6.QtGui import QIcon
        app.setWindowIcon(QIcon(str(icon)))
    app.setStyleSheet(STYLE)
    session = Session(Cell.load(args.cell) if args.cell else demo_cell())
    win = MainWindow(session)
    if args.cell:
        win.path = Path(args.cell)
    win.dirty = False
    win._update_title()
    win.show()
    if args.api:
        win.start_api()
    if args.selftest:
        _selftest(win, app, Path(args.selftest))
    rc = app.exec()
    win.stop_api()
    return rc


if __name__ == "__main__":
    sys.exit(main())
