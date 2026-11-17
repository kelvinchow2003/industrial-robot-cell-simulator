"""
Train mode's **Train** and **Evaluate** tabs (PLAN §4.9, Phase 6c). They sit in the Data panel
next to Record / Datasets.

* **Train** — choose a dataset, the kind of model (pick point: says *which* part, the planner
  moves; policy: drives the arm itself) and how long, then Train. A live loss chart, the
  validation error, GPU memory and time left; Stop keeps what's learnt so far. Below: the
  trained models.
* **Evaluate** — run a model in random scenes it has never seen (physics decides), with the
  success rate, what went wrong where, and videos of the policy's attempts.

Training and evaluation run in the training environment (``.venv-train``) through the same
worker job Claude uses over MCP (``train_model`` / ``evaluate_model``).
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMessageBox, QProgressBar, QPushButton, QSlider,
                               QSpinBox, QVBoxLayout, QWidget)

from ..sim import datasets, models

LENGTHS = {"pickpoint": [("Quick · about 3 min", 1200), ("Standard · about 10 min", 4000), ("Long · about 30 min", 12000)],
           "act": [("Quick · about 15 min", 3000), ("Standard · about 1 h", 12000), ("Long · about 3 h", 36000)]}
KIND_TITLES = {"pickpoint": "Pick point", "act": "Policy (ACT)"}
MARK = {"success": ("✓", "#1f9d55")}


def _label(text: str = "", obj: str = "subtle") -> QLabel:
    lb = QLabel(text, objectName=obj)
    lb.setWordWrap(True)
    return lb


class LossChart(QWidget):
    """Training loss (blue) and validation loss (orange dots) against step, log scale."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(110)
        self.points: list[tuple[int, float, float | None]] = []
        self.steps = 1

    def set_data(self, points, steps: int) -> None:
        self.points, self.steps = list(points), max(int(steps), 1)
        self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self.rect().adjusted(1, 1, -1, -1)
        p.setPen(QPen(QColor("#e3e6ea")))
        p.setBrush(QColor("#fbfcfd"))
        p.drawRoundedRect(r, 8, 8)
        pts = [(s, l, v) for s, l, v in self.points if l and l > 0]
        if len(pts) < 2:
            p.setPen(QColor("#6b7785"))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "The loss curve appears here while training")
            return
        vals = [l for _, l, _ in pts] + [v for *_, v in pts if v]
        lo, hi = np.log10(min(vals)), np.log10(max(vals))
        hi = hi if hi > lo + 1e-6 else lo + 1
        m = 10

        def xy(s, val):
            x = r.left() + m + (r.width() - 2 * m) * s / self.steps
            y = r.bottom() - m - (r.height() - 2 * m) * (np.log10(val) - lo) / (hi - lo)
            return QPointF(x, y)
        path = QPainterPath(xy(pts[0][0], pts[0][1]))
        for s, l, _ in pts[1:]:
            path.lineTo(xy(s, l))
        p.setPen(QPen(QColor("#1f6feb"), 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#e8590c"))
        for s, _, v in pts:
            if v:
                p.drawEllipse(xy(s, v), 3, 3)
        p.setPen(QColor("#6b7785"))
        p.drawText(r.adjusted(m, 2, -m, 0), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop,
                   f"loss {pts[-1][1]:.3g}")


class VideoPlayer(QWidget):
    """A small mp4 player: picture, play / pause and a scrubber."""

    def __init__(self, w: int = 360, h: int = 270, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.view = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.view.setFixedSize(w, h)
        self.view.setStyleSheet("background:#f4f6f8; border-radius:8px; color:#6b7785;")
        lay.addWidget(self.view, 0, Qt.AlignmentFlag.AlignHCenter)
        row = QHBoxLayout()
        self.play = QPushButton("▶", objectName="icon")
        self.play.setFixedWidth(36)
        self.play.clicked.connect(self.toggle)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self.show_frame)
        row.addWidget(self.play)
        row.addWidget(self.slider, 1)
        lay.addLayout(row)
        self.frames: list[np.ndarray] = []
        self.fps = 10
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._next)

    def load(self, frames: list[np.ndarray], fps: int = 10, text: str = "") -> None:
        self.timer.stop()
        self.play.setText("▶")
        self.frames, self.fps = frames, fps
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(len(frames) - 1, 0))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        if frames:
            self.show_frame(0)
        else:
            self.view.setPixmap(QPixmap())
            self.view.setText(text)

    def show_frame(self, i: int) -> None:
        if not self.frames:
            return
        f = np.ascontiguousarray(self.frames[max(0, min(int(i), len(self.frames) - 1))])
        img = QImage(f.data, f.shape[1], f.shape[0], f.strides[0], QImage.Format.Format_RGB888).copy()
        self.view.setPixmap(QPixmap.fromImage(img).scaled(self.view.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                                          Qt.TransformationMode.SmoothTransformation))

    def toggle(self) -> None:
        if self.timer.isActive():
            self.timer.stop()
            self.play.setText("▶")
            return
        if self.slider.value() >= self.slider.maximum():
            self.slider.setValue(0)
        self.timer.start(int(1000 / max(self.fps, 1)))
        self.play.setText("❚❚")

    def _next(self) -> None:
        if self.slider.value() >= self.slider.maximum():
            self.timer.stop()
            self.play.setText("▶")
            return
        self.slider.setValue(self.slider.value() + 1)


def _setup_note(lay: QVBoxLayout) -> QLabel | None:
    ok, why = models.available()
    if ok:
        return None
    lb = _label(f"<b>Training isn't set up on this PC.</b> {why}.<br>In a terminal in the project folder:<br>"
                "<code>.venv\\Scripts\\python.exe scripts\\setup_training.py</code>", "")
    lb.setStyleSheet("background:#fff8e6; border:1px solid #f3dfb0; border-radius:8px; padding:8px; color:#5c4a14;")
    lb.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    lay.addWidget(lb)
    return lb


# --------------------------------------------------------------------------- Train
class TrainPage(QFrame):
    status = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent, objectName="panel")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(8)
        self.note = _setup_note(lay)
        g = QGridLayout()
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(6)
        self.dataset = QComboBox()
        self.kind = QComboBox()
        for k, t in KIND_TITLES.items():
            self.kind.addItem(t, k)
            self.kind.setItemData(self.kind.count() - 1, models.KINDS[k], Qt.ItemDataRole.ToolTipRole)
        self.kind.currentIndexChanged.connect(self._on_kind)
        self.length = QComboBox()
        self.name = QLineEdit()
        self.name.setPlaceholderText("model name")
        for r, (lbl, w) in enumerate([("Dataset", self.dataset), ("Model", self.kind), ("Length", self.length),
                                      ("Name", self.name)]):
            g.addWidget(QLabel(lbl), r, 0)
            g.addWidget(w, r, 1)
        g.setColumnStretch(1, 1)
        lay.addLayout(g)
        self.kind_about = _label("")
        lay.addWidget(self.kind_about)
        self.more_btn = QPushButton("More settings  ▸", objectName="fold")
        self.more_btn.setCheckable(True)
        self.more_btn.toggled.connect(lambda on: (self.more.setVisible(on),
                                                  self.more_btn.setText("More settings  ▾" if on else "More settings  ▸")))
        lay.addWidget(self.more_btn, 0, Qt.AlignmentFlag.AlignLeft)
        self.more = QFrame()
        mg = QGridLayout(self.more)
        mg.setContentsMargins(0, 0, 0, 0)
        self.batch = QSpinBox()
        self.batch.setRange(2, 256)
        self.batch.setValue(32)
        self.steps = QSpinBox()
        self.steps.setRange(0, 1_000_000)
        self.steps.setSingleStep(500)
        self.steps.setSpecialValueText("as Length")
        self.scratch = QCheckBox("Start from scratch (no ImageNet weights)")
        mg.addWidget(QLabel("Batch"), 0, 0)
        mg.addWidget(self.batch, 0, 1)
        mg.addWidget(QLabel("Steps"), 1, 0)
        mg.addWidget(self.steps, 1, 1)
        mg.addWidget(self.scratch, 2, 0, 1, 2)
        mg.setColumnStretch(1, 1)
        self.more.setVisible(False)
        lay.addWidget(self.more)
        self.train_btn = QPushButton("▶  Train", objectName="primary")
        self.train_btn.clicked.connect(self._train_or_stop)
        lay.addWidget(self.train_btn)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        lay.addWidget(self.bar)
        self.job_lbl = _label("")
        lay.addWidget(self.job_lbl)
        self.chart = LossChart()
        lay.addWidget(self.chart)
        lay.addSpacing(4)
        lay.addWidget(QLabel("MODELS", objectName="section"))
        self.list = QListWidget(objectName="dataList")
        self.list.setFixedHeight(110)
        self.list.currentRowChanged.connect(self._on_model)
        lay.addWidget(self.list)
        self.info = _label("")
        lay.addWidget(self.info)
        row = QHBoxLayout()
        self.del_btn = QPushButton("Delete model", objectName="danger")
        self.del_btn.clicked.connect(self._delete)
        row.addWidget(self.del_btn)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addStretch(1)
        self._was_running = False
        self._on_kind()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(700)
        self.refresh()

    def _on_kind(self) -> None:
        k = self.kind.currentData()
        cur = self.length.currentIndex()
        self.length.clear()
        for title, steps in LENGTHS[k]:
            self.length.addItem(title, steps)
        self.length.setCurrentIndex(cur if 0 <= cur < self.length.count() else 1)
        self.kind_about.setText(models.KINDS[k])
        self._suggest_name()

    def _suggest_name(self) -> None:
        ds = self.dataset.currentText()
        if ds and (not self.name.text() or self.name.property("auto")):
            base = f"{ds}-{self.kind.currentData()}"
            names = {m["name"] for m in models.list_models()}
            n, k = base, 2
            while n in names:
                n, k = f"{base}-{k}", k + 1
            self.name.setText(n)
            self.name.setProperty("auto", True)

    def refresh(self, select: str | None = None) -> None:
        cur = self.dataset.currentText()
        self.dataset.blockSignals(True)
        self.dataset.clear()
        for d in datasets.list_datasets():
            self.dataset.addItem(d["name"])
            self.dataset.setItemData(self.dataset.count() - 1,
                                     f"{d['episodes']} episodes · {round(d['success_rate'] * 100)} % ok",
                                     Qt.ItemDataRole.ToolTipRole)
        if cur:
            self.dataset.setCurrentText(cur)
        self.dataset.blockSignals(False)
        if not getattr(self, "_ds_hooked", False):
            self.dataset.currentIndexChanged.connect(self._suggest_name)
            self._ds_hooked = True
        self._suggest_name()
        sel = select or (self.list.currentItem().data(Qt.ItemDataRole.UserRole) if self.list.currentItem() else None)
        self.list.blockSignals(True)
        self.list.clear()
        ms = models.list_models()
        for m in ms:
            ev = m.get("evaluation")
            score = f" · {round(ev['success_rate'] * 100)} % in {ev['judged']} scenes" if ev else ""
            it = QListWidgetItem(f"{m['name']}   ·   {KIND_TITLES.get(m['kind'], m['kind'])}{score}")
            it.setData(Qt.ItemDataRole.UserRole, m["name"])
            self.list.addItem(it)
        self.list.blockSignals(False)
        names = [m["name"] for m in ms]
        if sel in names:
            self.list.setCurrentRow(names.index(sel))
        elif ms:
            self.list.setCurrentRow(len(ms) - 1)
        else:
            self.info.setText("No models yet — record a dataset, then train one here.")
        self.del_btn.setVisible(bool(ms))

    def _on_model(self, _row: int) -> None:
        it = self.list.currentItem()
        if it is None:
            return
        m = models.model_info(it.data(Qt.ItemDataRole.UserRole))
        bits = [f"<b>{m['name']}</b> — {KIND_TITLES.get(m['kind'], m['kind'])}, trained on “{m['dataset']}” "
                f"({m['train_episodes']} episodes) for {m['steps']} steps · {m['train_minutes']} min"]
        if m.get("val_px_error") is not None:
            bits.append(f"On unseen episodes: points within {m['val_px_error']} px (median), "
                        f"{round(m.get('val_within_8px', 0) * 100)} % within 8 px")
        elif m.get("val_loss") is not None:
            bits.append(f"Validation loss {m['val_loss']}")
        ev = m.get("evaluation")
        if ev:
            bits.append(f"Evaluated in {ev['judged']} new scenes: <b>{round(ev['success_rate'] * 100)} % success</b>")
        self.info.setText("<br>".join(bits))

    def _train_or_stop(self) -> None:
        j = models.job()
        if j is not None and j.running:
            j.stop()
            self.status.emit("Stopping — the model learnt so far is kept")
            return
        if not self.dataset.currentText():
            self.status.emit("Record a dataset first (Record tab)")
            return
        try:
            models.start_training(self.dataset.currentText(), self.name.text().strip(), self.kind.currentData(),
                                  self.steps.value() or self.length.currentData(), self.batch.value(),
                                  pretrained=not self.scratch.isChecked())
        except ValueError as e:
            self.status.emit(str(e))
            return
        self.name.setProperty("auto", False)
        self.status.emit(f"Training “{self.name.text()}” on the GPU — keep working, it runs in the background")
        self.poll()

    def poll(self) -> None:
        j = models.job()
        running = j is not None and j.running and j.kind == "train"
        self.train_btn.setText("■  Stop" if running else "▶  Train")
        self.train_btn.setObjectName("danger" if running else "primary")
        self.train_btn.style().unpolish(self.train_btn)
        self.train_btn.style().polish(self.train_btn)
        if self.note is not None:
            self.train_btn.setEnabled(False)
        if j is None or j.kind != "train":
            self.bar.setVisible(False)
            self.job_lbl.setVisible(False)
            self.chart.setVisible(False)
            return
        st = j.status()
        self.bar.setVisible(running)
        self.job_lbl.setVisible(True)
        self.chart.setVisible(True)
        steps = st.get("steps") or 1
        if st.get("phase", "").startswith("preparing"):
            self.bar.setMaximum(max(st.get("total", 1), 1))
            self.bar.setValue(st.get("done", 0))
            text = f"<b>{j.model}</b>: {st['phase']}… {st.get('done', 0)} / {st.get('total', '?')} episodes"
        else:
            self.bar.setMaximum(steps)
            self.bar.setValue(st.get("step", 0))
            eta = st.get("eta_s")
            text = (f"<b>{j.model}</b>: step {st.get('step', 0)} / {steps}"
                    + (f" · loss {st['loss']:.3g}" if st.get("loss") is not None else "")
                    + (f" · {st['val_px_error']} px off on unseen episodes" if st.get("val_px_error") is not None
                       else f" · val {st['val_loss']:.3g}" if st.get("val_loss") is not None else "")
                    + (f" · {eta // 60} min {eta % 60} s left" if eta else "")
                    + (f" · {st['gpu_mem_mb']} MB GPU" if st.get("gpu_mem_mb") else ""))
        if st["status"] == "failed":
            text = f"<span style='color:#d64545'>Training stopped: {st.get('error')}</span>"
        elif st["status"] in ("done", "stopped"):
            text = ("Done — " if st["status"] == "done" else "Stopped — ") + text
        self.job_lbl.setText(text)
        self.chart.set_data(j.history, steps)
        if self._was_running and not running:
            self.refresh(select=j.model)
            self.status.emit(f"“{j.model}” is trained — evaluate it in the Evaluate tab")
        self._was_running = running

    def _delete(self) -> None:
        it = self.list.currentItem()
        if it is None:
            return
        name = it.data(Qt.ItemDataRole.UserRole)
        if QMessageBox.question(self, "Delete model", f"Delete the model “{name}”? Its files are removed "
                                                     "(this can't be undone).") != QMessageBox.StandardButton.Yes:
            return
        try:
            models.delete_model(name)
        except ValueError as e:
            self.status.emit(str(e))
            return
        self.refresh()


# --------------------------------------------------------------------------- Evaluate
class EvalPage(QFrame):
    status = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent, objectName="panel")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(8)
        self.note = _setup_note(lay)
        lay.addWidget(_label("Run a model in random scenes it has never seen. Physics decides whether each "
                             "pick worked."))
        g = QGridLayout()
        g.setHorizontalSpacing(10)
        self.model = QComboBox()
        self.model.currentIndexChanged.connect(self._show_result)
        self.scenes = QSpinBox()
        self.scenes.setRange(1, 2000)
        self.scenes.setValue(20)
        g.addWidget(QLabel("Model"), 0, 0)
        g.addWidget(self.model, 0, 1)
        g.addWidget(QLabel("Scenes"), 1, 0)
        g.addWidget(self.scenes, 1, 1)
        g.setColumnStretch(1, 1)
        lay.addLayout(g)
        self.eval_btn = QPushButton("▶  Evaluate", objectName="primary")
        self.eval_btn.clicked.connect(self._eval_or_stop)
        lay.addWidget(self.eval_btn)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar.setVisible(False)
        lay.addWidget(self.bar)
        self.big = QLabel("", objectName="h1")
        lay.addWidget(self.big)
        self.summary = _label("")
        lay.addWidget(self.summary)
        self.list = QListWidget(objectName="dataList")
        self.list.setFixedHeight(130)
        self.list.currentRowChanged.connect(self._on_scene)
        lay.addWidget(self.list)
        self.player = VideoPlayer()
        lay.addWidget(self.player)
        self.scene_info = _label("")
        lay.addWidget(self.scene_info)
        lay.addStretch(1)
        self._detail: list[dict] = []
        self._was_running = False
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(700)
        self.refresh()

    def refresh(self) -> None:
        cur = self.model.currentText()
        self.model.blockSignals(True)
        self.model.clear()
        for m in models.list_models():
            self.model.addItem(m["name"])
        if cur:
            self.model.setCurrentText(cur)
        self.model.blockSignals(False)
        self._show_result()

    def _eval_or_stop(self) -> None:
        j = models.job()
        if j is not None and j.running:
            j.stop()
            return
        if not self.model.currentText():
            self.status.emit("Train a model first (Train tab)")
            return
        try:
            models.start_evaluation(self.model.currentText(), self.scenes.value())
        except ValueError as e:
            self.status.emit(str(e))
            return
        self.list.clear()
        self.status.emit(f"Evaluating “{self.model.currentText()}” in {self.scenes.value()} new scenes…")
        self.poll()

    def poll(self) -> None:
        j = models.job()
        running = j is not None and j.running and j.kind == "evaluate"
        self.eval_btn.setText("■  Stop" if running else "▶  Evaluate")
        self.eval_btn.setObjectName("danger" if running else "primary")
        self.eval_btn.style().unpolish(self.eval_btn)
        self.eval_btn.style().polish(self.eval_btn)
        if self.note is not None:
            self.eval_btn.setEnabled(False)
        if not running:
            if self._was_running:
                self._show_result()
                st = j.status()
                if st["status"] == "failed":
                    self.summary.setText(f"<span style='color:#d64545'>Evaluation stopped: {st.get('error')}</span>")
            self._was_running = False
            self.bar.setVisible(False)
            return
        self._was_running = True
        st = j.status()
        self.bar.setVisible(True)
        self.bar.setMaximum(st.get("scenes", 1))
        self.bar.setValue(st.get("scenes_done", 0))
        so = st.get("so_far")
        if so:
            self.big.setText(f"{round(so['success_rate'] * 100)} % so far")
            self.summary.setText(self._outcomes(so) + f" · {st['scenes_done']} / {st['of']} scenes")
            self._fill(j.scenes, live=True)

    @staticmethod
    def _outcomes(res: dict) -> str:
        o = res.get("outcomes", {})
        parts = [f"<span style='color:#1f9d55'>✓ {o.get('success', 0)}</span>"]
        parts += [f"{k.replace('_', ' ')} {v}" for k, v in o.items() if k != "success"]
        return " · ".join(parts)

    def _fill(self, rows: list[dict], live: bool = False) -> None:
        if live and self.list.count() == len(rows):
            return
        self._detail = rows
        self.list.blockSignals(True)
        self.list.clear()
        for r in rows:
            ok = r.get("outcome") == "success"
            mark = "✓" if ok else "✗"
            it = QListWidgetItem(f"{mark}  seed {r['seed']}   {r.get('instruction', '')}")
            it.setToolTip(r.get("why") or r.get("outcome", ""))
            self.list.addItem(it)
        self.list.blockSignals(False)

    def _show_result(self) -> None:
        name = self.model.currentText()
        self.player.load([])
        self.player.setVisible(False)
        self.scene_info.setText("")
        if not name:
            self.big.setText("")
            self.summary.setText("No models yet — train one in the Train tab.")
            self.list.clear()
            return
        try:
            m = models.model_info(name)
        except ValueError:
            return
        ev = m.get("evaluation")
        if not ev:
            self.big.setText("")
            self.summary.setText("Not evaluated yet — press Evaluate.")
            self.list.clear()
            return
        self.big.setText(f"{round(ev['success_rate'] * 100)} % success")
        extra = ""
        if ev.get("picks"):                         # depalletizing: every pick and every box count too
            extra = (f" · {round(ev['pick_success_rate'] * 100)} % of picks held · "
                     f"{ev.get('boxes_cleared', 0)} / {ev.get('boxes', 0)} boxes cleared")
        self.summary.setText(self._outcomes(ev) + extra + f" · {ev['judged']} new scenes (seeds {ev['first_seed']}…) · "
                             f"{ev.get('seconds_per_scene', '?')} s each · {ev.get('evaluated', '')}")
        self._fill(models.evaluation_detail(name))
        if self.list.count():
            self.list.setCurrentRow(0)

    def _on_scene(self, row: int) -> None:
        if not 0 <= row < len(self._detail):
            return
        r = self._detail[row]
        bits = [f"<b>{r.get('outcome', '').replace('_', ' ')}</b>" + (f" — {r['why']}" if r.get("why") else ""),
                f"seed {r['seed']} · {r.get('sim_s', 0)} s simulated"]
        if r.get("point_uv"):
            bits.append(f"pointed at {r['point_uv']}" + (f" → {r['chose']}" if r.get("chose") else ""))
        if r.get("picks"):                          # depalletizing
            pk = ", ".join(f"{v} {k}" for k, v in r["picks"].items())
            bits.append(f"{r.get('cleared', 0)} / {r.get('boxes', 0)} boxes cleared · {r.get('mode', '')}"
                        + (f" · knocked before pick {r['knocked_at_pick'] + 1}" if r.get("knocked_at_pick") is not None
                           else "") + f" · picks: {pk}")
        self.scene_info.setText("<br>".join(bits))
        v = r.get("video")
        self.player.setVisible(bool(v))               # pick-point scenes have no video; policies' failures do
        if v:
            try:
                import av
                with av.open(v) as c:
                    frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
                self.player.load(frames, 10)
                return
            except (OSError, ValueError):
                self.player.setVisible(False)
