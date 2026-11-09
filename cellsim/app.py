"""
Desktop app entry point.

    python -m cellsim.app [file.cell]       # open the app (demo cell if no file)
    python -m cellsim.app --api             # also expose the local API for Claude
    python -m cellsim.app --selftest DIR    # scripted run: drag & drop, screenshots, stats

Layout (PLAN §2.1): a top bar with the four modes, the library on the left,
the 3D scene in the middle (always big, with floating view tools / HUD /
hints), the Inspector on the right.

* **Build**    library + Inspector, everything drag & drop.
* **Program**  arrives in Phase 2 (the panel says so); the scene is read-only.
* **Run**      panels hidden, play / reset / speed, editing locked.
* **Present**  full screen, big title + clock, slow camera orbit. Esc leaves.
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
from PySide6.QtWidgets import (QApplication, QButtonGroup, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
                               QLineEdit, QMainWindow, QMessageBox, QPushButton, QVBoxLayout, QWidget)

from .api.dispatch import Dispatcher
from .api.server import ApiServer
from .session import Session
from .sim.cell import Cell
from .sim.commands import CommandError
from .ui.inspector import Inspector
from .ui.library_panel import LibraryPanel
from .ui.theme import STYLE
from .ui.viewport import MujocoViewport, default_format

MODES = ["Build", "Program", "Run", "Present"]


def demo_cell() -> Cell:
    from .sim.commands import CommandStack
    s = CommandStack(Cell(name="Carton palletizing — UR10e"))
    ped = s.run("add_object", {"item": "pedestal"})["id"]
    s.run("add_object", {"item": "ur10e", "on": ped})
    pal = s.run("add_object", {"item": "eur_pallet", "pos": [0.0, -0.95, 0], "rpy": [0, 0, 0]})["id"]
    for x, y in [(-0.3, -0.2), (0.15, -0.2), (-0.3, 0.15)]:
        s.run("add_object", {"item": "carton", "on": pal, "pos": [x, -0.95 + y, 0]})
    table = s.run("add_object", {"item": "table", "pos": [1.05, 0, 0], "rpy": [0, 0, 1.5708]})["id"]
    s.run("add_object", {"item": "carton", "on": table})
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
        self.library = LibraryPanel()
        self.library.add_requested.connect(self._add_from_library)
        self.program_panel = self._build_program_placeholder()
        self.viewport = MujocoViewport(session)
        self.inspector = Inspector(session)
        body.addWidget(self.library)
        body.addWidget(self.program_panel)
        body.addWidget(self.viewport, 1)
        body.addWidget(self.inspector)
        root.addLayout(body, 1)
        self._build_overlays()

        self.viewport.selection_changed.connect(self.inspector.show_object)
        self.viewport.status.connect(self._hint)
        self.viewport.fps_updated.connect(self._on_fps)
        self.inspector.status.connect(self._hint)
        self.inspector.selection_request.connect(self.viewport.set_selected)
        session.on_changed(self._on_session_changed)

        self._t_last = time.perf_counter()
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._tick)
        self.timer.start(8)

        for seq, fn in [(QKeySequence.StandardKey.Undo, self._undo), (QKeySequence.StandardKey.Redo, self._redo),
                        ("Ctrl+Y", self._redo), (QKeySequence.StandardKey.Save, self.save),
                        (QKeySequence.StandardKey.SaveAs, self.save_as), (QKeySequence.StandardKey.Open, self.open),
                        (QKeySequence.StandardKey.New, self.new), (Qt.Key.Key_Space, self._toggle_play),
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
                                 "Program": "Teach the robot (Phase 2)",
                                 "Run": "Play the cell; editing is locked",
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
        self.play_btn = _btn("▶  Play", "primary", "Play / pause physics (Space)", self._toggle_play, 96)
        row.addWidget(self.play_btn)
        return bar

    def _build_program_placeholder(self) -> QFrame:
        f = QFrame(objectName="panelLeft")
        f.setFixedWidth(292)
        col = QVBoxLayout(f)
        col.setContentsMargins(16, 16, 16, 16)
        col.addWidget(QLabel("Program", objectName="h1"))
        card = QFrame(objectName="tip")
        c = QVBoxLayout(card)
        lbl = QLabel("<b>Coming in Phase 2</b><br><br>Grab the robot's tool and drag it, "
                     "with a green / amber / red ghost showing reach.<br><br>"
                     "<b>Pick &amp; place in 3 clicks</b>: click a part, click where it goes, done.<br><br>"
                     "Program blocks and a strip of step cards you can drag to reorder.")
        lbl.setWordWrap(True)
        c.addWidget(lbl)
        col.addWidget(card)
        col.addStretch(1)
        return f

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

        self.runbar = QFrame(vp, objectName="float")
        rb = QHBoxLayout(self.runbar)
        rb.setContentsMargins(8, 6, 8, 6)
        self.run_play = _btn("▶  Play", "primary", "Space", self._toggle_play, 96)
        rb.addWidget(self.run_play)
        rb.addWidget(_btn("⟲  Reset", "icon", "Back to the start", self._reset))
        self.speed = QComboBox()
        for s in (0.25, 0.5, 1.0, 2.0):
            self.speed.addItem(f"{s:g}×", s)
        self.speed.setCurrentIndex(2)
        self.speed.currentIndexChanged.connect(lambda i: setattr(self.session, "speed", self.speed.itemData(i)))
        rb.addWidget(self.speed)
        self.run_time = QLabel("0.00 s", objectName="hud")
        self.run_time.setMinimumWidth(80)
        rb.addWidget(self.run_time)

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
        for w in (self.view_tools, self.hud, self.hint, self.empty, self.runbar, self.present, self.present_esc):
            w.adjustSize()
        self.view_tools.move(vp.width() - self.view_tools.width() - 14, 14)
        self.hud.move(14, 14)
        self.hint.move(14, vp.height() - self.hint.height() - 14)
        self.empty.move((vp.width() - self.empty.width()) // 2, int(vp.height() * 0.38))
        self.runbar.move((vp.width() - self.runbar.width()) // 2, vp.height() - self.runbar.height() - 18)
        self.present.move(28, 28)
        self.present_esc.move(vp.width() - self.present_esc.width() - 24, vp.height() - 34)

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        QTimer.singleShot(0, self._place_overlays)

    # ------------------------------------------------------------------ modes
    def set_mode(self, mode: str) -> None:
        if mode == "Present" and self.mode != "Present":
            self._mode_before_present = self.mode
        self.mode = mode
        self.mode_buttons.get(mode, self.mode_buttons["Build"]).setChecked(True)
        build, program, run, present = (mode == m for m in MODES)
        self.library.setVisible(build)
        self.program_panel.setVisible(program)
        self.inspector.setVisible(build or program)
        self.centralWidget().layout().itemAt(0).widget().setVisible(not present)
        self.viewport.editable = build
        if not build:
            self.viewport.cancel_drop()
        self.view_tools.setVisible(not present)
        self.hud.setVisible(build or program)
        self.hint.setVisible(build or program)
        self.runbar.setVisible(run)
        self.present.setVisible(present)
        self.present_esc.setVisible(present)
        if present:
            self.viewport.set_selected(None)
            self.present_title.setText(self.session.cell.name)
            self.showFullScreen()
            if not self.session.playing:
                self._toggle_play()
        elif self.isFullScreen():
            self.showNormal()
        self._hint({"Build": "Drag from the library into the scene  ·  drag objects to move  ·  "
                             "R rotate  ·  Ctrl+D duplicate  ·  Delete  ·  Ctrl+Z undo",
                    "Program": "Programming arrives in Phase 2 — the scene is read-only here",
                    "Run": "", "Present": ""}[mode])
        self._update_empty()
        QTimer.singleShot(0, self._place_overlays)
        QTimer.singleShot(50, self._place_overlays)

    def _escape(self) -> None:
        if self.mode == "Present":
            self.set_mode(self._mode_before_present)
        elif self.viewport.selected:
            self.viewport.set_selected(None)

    # ------------------------------------------------------------------ actions
    def _hint(self, text: str) -> None:
        self.hint_lbl.setText(text)
        self.hint.setVisible(bool(text) and self.mode in ("Build", "Program"))
        self.hint.adjustSize()
        self.hint.move(14, self.viewport.height() - self.hint.height() - 14)

    def _toggle_play(self) -> None:
        self.session.playing = not self.session.playing
        txt = "⏸  Pause" if self.session.playing else "▶  Play"
        self.play_btn.setText(txt)
        self.run_play.setText(txt)

    def _reset(self) -> None:
        self.session.reset()
        self.viewport.update()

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

    def _add_from_library(self, key: str) -> None:
        """Double-click on a tile: put it somewhere sensible without dragging."""
        from .sim import snapping
        from .sim.library import ITEMS_BY_KEY
        cell, item = self.session.cell, ITEMS_BY_KEY[key]
        sel = cell.objects.get(self.viewport.selected or "")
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
        self.session.tick(dt)
        eng = self.session.engine
        t = f"{eng.time:.2f} s"
        self.hud_lbl.setText(f"t {t}   ·   {self.last_fps:.0f} fps")
        self.run_time.setText(t)
        if self.mode == "Present":
            self.viewport.cam.azimuth += 5.0 * dt          # slow showroom orbit
            n = len(self.session.cell.robots())
            self.present_sub.setText(f"{n} robot{'s' * (n != 1)}   ·   simulated {t}")
        self.viewport.update()


# ---------------------------------------------------------------------- self-test
def _selftest(win: MainWindow, app: QApplication, out: Path) -> None:
    """Scripted Phase 1 acceptance run: build a cell by drag & drop on screen."""
    out.mkdir(parents=True, exist_ok=True)
    s, vp = win.session, win.viewport
    stats: dict = {}
    fps: list[float] = []
    vp.fps_updated.connect(fps.append)

    def mouse(kind, x, y):
        from PySide6.QtCore import QEvent, QPointF
        from PySide6.QtGui import QMouseEvent
        t = {"press": QEvent.Type.MouseButtonPress, "move": QEvent.Type.MouseMove,
             "release": QEvent.Type.MouseButtonRelease}[kind]
        b = Qt.MouseButton.LeftButton
        ev = QMouseEvent(t, QPointF(x, y), vp.mapToGlobal(QPointF(x, y)),
                         Qt.MouseButton.NoButton if kind == "move" else b,
                         Qt.MouseButton.NoButton if kind == "release" else b, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(vp, ev)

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

    def step_modes():
        win.set_mode("Program")
        vp.repaint()
        shot("06_program.png")
        win.set_mode("Run")
        if not s.playing:
            win._toggle_play()

    def step_present():
        shot("07_run.png")
        win.set_mode("Present")

    def step_finish():
        try:
            vp.repaint()
            shot("08_present.png")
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
    plan = [(600, guard(step_build)), (1000, guard(step_drag)), (1000, guard(step_modes)),
            (2400, guard(step_present)), (2000, step_finish)]

    def chain(i=0):
        if i < len(plan):
            delay, fn = plan[i]
            QTimer.singleShot(delay, lambda: (fn(), chain(i + 1)))
    chain()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cell", nargs="?", help=".cell file to open")
    ap.add_argument("--api", action="store_true", help="expose the local API for Claude/MCP at start")
    ap.add_argument("--selftest", metavar="DIR")
    args = ap.parse_args(argv)

    QSurfaceFormat.setDefaultFormat(default_format())
    app = QApplication(sys.argv[:1])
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
