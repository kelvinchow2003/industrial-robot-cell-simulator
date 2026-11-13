"""
Train mode's Data panel (PLAN §4.9, Phase 6b): record training data and look through it.

* **Record** — choose a scene template, the parts and how many episodes, then
  *Record*. The robot does that many random scenes (the planner is the teacher,
  contact grasping decides success) while the cameras, joints and gripper are
  recorded into a LeRobot dataset. *Preview scene* loads one of the random
  scenes into the 3D view (Ctrl+Z brings the cell back) — press ▶ to watch the
  teacher do it.
* **Datasets / episodes** — every dataset with its success rate; click an
  episode to play its camera video, see what happened, or delete it.

Generation runs in the background (worker processes) through the same job
Claude uses over MCP (``generate_dataset``), so either can watch or stop it.
"""
from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QImage, QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSlider,
                               QSpinBox, QStackedWidget, QVBoxLayout)

from ..sim import datasets, scenes

OUTCOME_MARK = {"success": ("✓", "#1f9d55"), "missed": ("✗", "#d64545"), "dropped": ("✗", "#d64545"),
                "misplaced": ("~", "#c98a04")}
SIZES = [("320 × 240", (320, 240)), ("224 × 224", (224, 224)), ("640 × 480", (640, 480))]
FAMILY_TITLES = {"mixed": "Mixed (one kind per scene)", "can": "Cans · Robotiq 2F-85",
                 "bottle": "Bottles · parallel jaw", "box": "Boxes · vacuum cup"}


def _label(text: str, obj: str = "subtle", wrap: bool = True) -> QLabel:
    lb = QLabel(text, objectName=obj)
    lb.setWordWrap(wrap)
    return lb


class DataPanel(QFrame):
    status = Signal(str)
    #: (template, seed, family) — load this random scene into the 3D view
    preview_requested = Signal(str, int, str)

    def __init__(self, parent=None):
        super().__init__(parent, objectName="panelRight")
        self.setFixedWidth(392)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.viewport().setObjectName("panel")
        outer.addWidget(scroll)
        body = QFrame(objectName="panel")
        scroll.setWidget(body)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(16, 14, 16, 16)
        lay.setSpacing(8)

        lay.addWidget(QLabel("AI training", objectName="h1"))
        lay.addWidget(_label("Record the robot doing random pick & place scenes, train an AI on them on this "
                             "PC's GPU, and test it in scenes it has never seen."))
        tabs = QFrame(objectName="modes")
        tl = QHBoxLayout(tabs)
        tl.setContentsMargins(3, 3, 3, 3)
        tl.setSpacing(2)
        self.tab_btns: dict[str, QPushButton] = {}
        for i, title in enumerate(("Record", "Datasets", "Train", "Evaluate")):
            b = QPushButton(title, objectName="mode")
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, i=i: self.show_tab(i))
            tl.addWidget(b, 1)
            self.tab_btns[title] = b
        lay.addWidget(tabs)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar.setVisible(False)
        lay.addWidget(self.bar)
        self.job_lbl = _label("")
        self.job_lbl.setVisible(False)
        lay.addWidget(self.job_lbl)
        self.pages = QStackedWidget()
        lay.addWidget(self.pages)

        # ---- record ------------------------------------------------------------------
        rec = QFrame(objectName="panel")
        lay = QVBoxLayout(rec)                 # the record page's layout from here on
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(8)
        self.pages.addWidget(rec)
        g = QGridLayout()
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(6)
        self.template = QComboBox()
        for t in scenes.TEMPLATES.values():
            self.template.addItem(t.title, t.key)
            self.template.setItemData(self.template.count() - 1, t.about, Qt.ItemDataRole.ToolTipRole)
        self.family = QComboBox()
        for k, title in FAMILY_TITLES.items():
            self.family.addItem(title, k)
        self.episodes = QSpinBox()
        self.episodes.setRange(1, 10000)
        self.episodes.setValue(50)
        self.episodes.setSingleStep(10)
        self.name = QComboBox()
        self.name.setEditable(True)
        self.name.setToolTip("A new name starts a dataset; an existing one gets more episodes")
        for r, (lbl, w) in enumerate([("Scene", self.template), ("Parts", self.family),
                                      ("Episodes", self.episodes), ("Save to", self.name)]):
            g.addWidget(QLabel(lbl), r, 0)
            g.addWidget(w, r, 1)
        g.setColumnStretch(1, 1)
        lay.addLayout(g)

        self.more_btn = QPushButton("More settings  ▸", objectName="fold")
        self.more_btn.setCheckable(True)
        self.more_btn.toggled.connect(self._toggle_more)
        lay.addWidget(self.more_btn, 0, Qt.AlignmentFlag.AlignLeft)
        self.more = QFrame()
        mg = QGridLayout(self.more)
        mg.setContentsMargins(0, 0, 0, 0)
        mg.setHorizontalSpacing(10)
        mg.setVerticalSpacing(6)
        self.seed = QSpinBox()
        self.seed.setRange(0, 10_000_000)
        self.seed.setToolTip("Scenes use seeds from here up — the same seed is always the same scene")
        self.noise = QSpinBox()
        self.noise.setRange(0, 40)
        self.noise.setSuffix(" mm")
        self.noise.setToolTip("Grip off-centre by about this much: more varied grasps, and some that fail")
        self.fps = QComboBox()
        for f in (5, 10, 15, 20, 30):
            self.fps.addItem(f"{f} frames/s", f)
        self.fps.setCurrentIndex(1)
        self.size = QComboBox()
        for title, wh in SIZES:
            self.size.addItem(title, wh)
        self.workers = QSpinBox()
        self.workers.setRange(1, max(1, os.cpu_count() or 4))
        self.workers.setValue(datasets.default_workers())
        self.workers.setToolTip("Episodes are recorded side by side in this many processes")
        self.keep = QCheckBox("Keep failed episodes (an AI learns from them too)")
        self.keep.setChecked(True)
        self.cam_top = QCheckBox("Table camera")
        self.cam_wrist = QCheckBox("Wrist camera")
        self.cam_top.setChecked(True)
        self.cam_wrist.setChecked(True)
        cams = QHBoxLayout()
        cams.setSpacing(18)
        cams.addWidget(self.cam_top)
        cams.addWidget(self.cam_wrist)
        cams.addStretch(1)
        for r, (lbl, w) in enumerate([("First seed", self.seed), ("Grasp noise", self.noise),
                                      ("Frame rate", self.fps), ("Image size", self.size),
                                      ("Processes", self.workers)]):
            mg.addWidget(QLabel(lbl), r, 0)
            mg.addWidget(w, r, 1)
        mg.addLayout(cams, 5, 0, 1, 2)
        mg.addWidget(self.keep, 6, 0, 1, 2)
        mg.setColumnStretch(1, 1)
        self.more.setVisible(False)
        lay.addWidget(self.more)

        row = QHBoxLayout()
        self.preview_btn = QPushButton("Preview scene", objectName="ghost")
        self.preview_btn.setToolTip("Load one of these random scenes into the 3D view (replaces the cell — "
                                    "Ctrl+Z brings it back). Press ▶ to watch the robot do it. "
                                    "Each press shows the next seed.")
        self.preview_btn.clicked.connect(self._preview)
        self.record_btn = QPushButton("●  Record", objectName="primary")
        self.record_btn.setToolTip("Record the episodes in the background")
        self.record_btn.clicked.connect(self._record_or_stop)
        row.addWidget(self.preview_btn)
        row.addWidget(self.record_btn, 1)
        lay.addLayout(row)
        lay.addStretch(1)

        # ---- datasets & episodes -----------------------------------------------------
        brw = QFrame(objectName="panel")
        lay = QVBoxLayout(brw)                 # the datasets page's layout from here on
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(6)
        self.pages.addWidget(brw)
        head = QHBoxLayout()
        head.addWidget(QLabel("DATASETS", objectName="section"))
        head.addStretch(1)
        self.folder_btn = QPushButton("Open folder", objectName="icon")
        self.folder_btn.setToolTip("Show the dataset files (to copy them to a training PC)")
        self.folder_btn.clicked.connect(self._open_folder)
        head.addWidget(self.folder_btn)
        lay.addLayout(head)
        self.ds_list = QListWidget(objectName="dataList")
        self.ds_list.setFixedHeight(84)
        self.ds_list.currentRowChanged.connect(self._on_dataset)
        lay.addWidget(self.ds_list)
        self.ds_empty = _label("No datasets yet — choose a scene and press Record.")
        lay.addWidget(self.ds_empty)

        self.ep_box = QFrame()
        el = QVBoxLayout(self.ep_box)
        el.setContentsMargins(0, 4, 0, 0)
        el.setSpacing(6)
        el.addWidget(QLabel("EPISODES", objectName="section"))
        self.ep_list = QListWidget(objectName="dataList")
        self.ep_list.setFixedHeight(112)
        self.ep_list.currentRowChanged.connect(self._on_episode)
        el.addWidget(self.ep_list)
        self.video = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.video.setFixedSize(360, 270)
        self.video.setStyleSheet("background:#f4f6f8; border-radius:8px; color:#6b7785;")
        el.addWidget(self.video, 0, Qt.AlignmentFlag.AlignHCenter)
        vr = QHBoxLayout()
        self.play_btn = QPushButton("▶", objectName="icon")
        self.play_btn.setFixedWidth(36)
        self.play_btn.clicked.connect(self._toggle_video)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self._show_frame)
        self.cam_btns: dict[str, QPushButton] = {}
        vr.addWidget(self.play_btn)
        vr.addWidget(self.slider, 1)
        for key, title in (("top", "Table"), ("wrist", "Wrist")):
            b = QPushButton(title, objectName="chip")
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, k=key: self._set_camera(k))
            self.cam_btns[key] = b
            vr.addWidget(b)
        el.addLayout(vr)
        self.ep_info = _label("")
        el.addWidget(self.ep_info)
        self.del_btn = QPushButton("Delete episode", objectName="danger")
        self.del_btn.clicked.connect(self._delete_episode)
        el.addWidget(self.del_btn, 0, Qt.AlignmentFlag.AlignLeft)
        self.ep_box.setVisible(False)
        lay.addWidget(self.ep_box)
        lay.addStretch(1)

        # ---- train & evaluate (ui/train_panel.py) -------------------------------------
        from .train_panel import EvalPage, TrainPage
        self.train_page, self.eval_page = TrainPage(), EvalPage()
        for pg in (self.train_page, self.eval_page):
            pg.status.connect(self.status)
            self.pages.addWidget(pg)
        self.show_tab(0)

        self._frames: list[np.ndarray] = []
        self._camera = "top"
        self._fps = 10
        self._preview_seed: dict[str, int] = {}
        self._was_running = False
        self.video_timer = QTimer(self)
        self.video_timer.timeout.connect(self._next_frame)
        self.job_timer = QTimer(self)
        self.job_timer.timeout.connect(self._poll)
        self.job_timer.start(400)
        self.refresh()

    def show_tab(self, i: int) -> None:
        self.pages.setCurrentIndex(i)
        for k, (title, b) in enumerate(self.tab_btns.items()):
            b.setChecked(k == i)
        if i == 1:
            self.refresh()
        elif i == 2:
            self.train_page.refresh()
        elif i == 3:
            self.eval_page.refresh()

    # ------------------------------------------------------------------ record
    def _toggle_more(self, on: bool) -> None:
        self.more.setVisible(on)
        self.more_btn.setText("More settings  ▾" if on else "More settings  ▸")

    def _preview(self) -> None:
        key = (self.template.currentData(), self.family.currentData())
        k = f"{key[0]}/{key[1]}"
        seed = self._preview_seed.get(k, self.seed.value() - 1) + 1
        self._preview_seed[k] = seed
        self.preview_requested.emit(key[0], seed, key[1])

    def _cameras(self) -> list[str]:
        return [c for c, b in (("top", self.cam_top), ("wrist", self.cam_wrist)) if b.isChecked()]

    def _record_or_stop(self) -> None:
        j = datasets.job()
        if j is not None and j.running:
            j.stop()
            self.status.emit("Stopping after the episodes being recorded now…")
            return
        name = self.name.currentText().strip() or self._default_name()
        cams = self._cameras()
        if not cams:
            self.status.emit("Choose at least one camera (More settings)")
            return
        try:
            datasets.start_job(name=name, episodes=self.episodes.value(), template=self.template.currentData(),
                               family=self.family.currentData(), seed=self.seed.value(),
                               grasp_noise_mm=float(self.noise.value()), keep_failures=self.keep.isChecked(),
                               fps=self.fps.currentData(), size=self.size.currentData(), cameras=tuple(cams),
                               workers=self.workers.value())
        except ValueError as e:
            self.status.emit(str(e))
            return
        self.status.emit(f"Recording {self.episodes.value()} episodes into “{name}” — keep working, it runs "
                         "in the background")
        self._poll()

    def _default_name(self) -> str:
        base = self.template.currentData().replace("_", "-")
        names = {d["name"] for d in datasets.list_datasets()}
        k = 1
        while f"{base}-{k}" in names:
            k += 1
        return f"{base}-{k}"

    def _poll(self) -> None:
        j = datasets.job()
        running = j is not None and j.running
        self.record_btn.setText("■  Stop" if running else "●  Record")
        self.record_btn.setObjectName("danger" if running else "primary")
        self.record_btn.style().unpolish(self.record_btn)
        self.record_btn.style().polish(self.record_btn)
        for w in (self.template, self.family, self.episodes, self.name, self.more):
            w.setEnabled(not running)
        if j is None:
            return
        st = j.status()
        self.bar.setVisible(running)
        self.job_lbl.setVisible(True)
        self.bar.setMaximum(max(st["wanted"], 1))
        self.bar.setValue(st["episodes"])
        o = st["outcomes"]
        fails = sum(v for k, v in o.items() if k != "success")
        per = st["seconds"] / max(st["scenes_tried"], 1)
        text = (f"<b>{st['dataset']}</b>: {st['episodes']} / {st['wanted']} episodes · "
                f"<span style='color:#1f9d55'>✓ {o['success']}</span>"
                + (f" · <span style='color:#d64545'>✗ {fails}</span>" if fails else "")
                + (f" · {st['skipped_unreachable']} scenes out of reach, skipped" if st["skipped_unreachable"] else "")
                + (f" · {per:.1f} s each" if st["scenes_tried"] else ""))
        if st["status"] == "failed":
            text = f"<span style='color:#d64545'>Recording stopped: {st.get('error')}</span>"
        elif not running:
            text = ("Done — " if st["status"] == "done" else "Stopped — ") + text
        self.job_lbl.setText(text)
        if self._was_running and not running:
            self.refresh(select=st["dataset"])
            if st["episodes"]:
                self.show_tab(1)
            self.status.emit(f"“{st['dataset']}” has {st.get('total_episodes', st['episodes'])} episodes")
        elif running and st["episodes"] and self.ds_list.count() == 0:
            self.refresh(select=st["dataset"])
        self._was_running = running

    # ------------------------------------------------------------------ browse
    def refresh(self, select: str | None = None) -> None:
        cur = select or (self.ds_list.currentItem().data(Qt.ItemDataRole.UserRole)
                         if self.ds_list.currentItem() else None)
        rows = datasets.list_datasets()
        self.ds_list.blockSignals(True)
        self.ds_list.clear()
        for d in rows:
            it = QListWidgetItem(f"{d['name']}   ·   {d['episodes']} episodes · {round(d['success_rate'] * 100)} % ok")
            it.setData(Qt.ItemDataRole.UserRole, d["name"])
            it.setToolTip(f"{d['format']} · {d['frames']} frames at {d['fps']} fps · cameras: "
                          f"{', '.join(d['cameras'])} · {d['path']}")
            self.ds_list.addItem(it)
        self.ds_list.blockSignals(False)
        names = [d["name"] for d in rows]
        text = self.name.currentText()
        self.name.blockSignals(True)
        self.name.clear()
        self.name.addItems(names)
        self.name.setEditText(text or (names[-1] if names else self._default_name()))
        self.name.blockSignals(False)
        self.ds_empty.setVisible(not rows)
        self.ds_list.setVisible(bool(rows))
        if cur in names:
            self.ds_list.setCurrentRow(names.index(cur))
        elif not rows:
            self.ep_box.setVisible(False)

    def _dataset(self) -> str | None:
        it = self.ds_list.currentItem()
        return it.data(Qt.ItemDataRole.UserRole) if it else None

    def _on_dataset(self, _row: int) -> None:
        name = self._dataset()
        self.ep_list.clear()
        self.ep_box.setVisible(name is not None)
        if name is None:
            return
        info, eps = datasets.load(name)
        self._fps = info["fps"]
        cams = [k.split(".")[-1] for k, f in info["features"].items() if f["dtype"] == "video"]
        for k, b in self.cam_btns.items():
            b.setVisible(k in cams)
        if self._camera not in cams and cams:
            self._camera = cams[0]
        for e in eps:
            mark, col = OUTCOME_MARK.get(e.get("outcome", "success"), ("?", "#6b7785"))
            it = QListWidgetItem(f"{mark}  #{e['episode_index']}   {e['tasks'][0]}")
            it.setForeground(Qt.GlobalColor.black)
            it.setToolTip(e.get("why") or e.get("outcome", ""))
            self.ep_list.addItem(it)
        self.name.setEditText(name)
        if eps:
            self.ep_list.setCurrentRow(0)

    def _on_episode(self, row: int) -> None:
        self.video_timer.stop()
        self.play_btn.setText("▶")
        name = self._dataset()
        if name is None or row < 0:
            self._frames = []
            self.video.clear()
            self.ep_info.setText("")
            return
        try:
            ep = datasets.episode(name, row)
            self._frames = datasets.episode_frames(name, row, self._camera)
        except (ValueError, OSError) as e:
            self._frames = []
            self.ep_info.setText(str(e))
            return
        for k, b in self.cam_btns.items():
            b.setChecked(k == self._camera)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(len(self._frames) - 1, 0))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._show_frame(0)
        mark, col = OUTCOME_MARK.get(ep.get("outcome", "success"), ("?", "#6b7785"))
        bits = [f"<span style='color:{col}'><b>{mark} {ep.get('outcome', 'success')}</b></span>"
                + (f" — {ep['why']}" if ep.get("why") else ""),
                f"“{ep['tasks'][0]}”",
                f"{ep['length']} frames · {ep['length'] / self._fps:.1f} s · seed {ep.get('seed')} · "
                f"{ep.get('gripper', '')}"]
        if ep.get("peak_grip_load_pct") is not None:
            bits.append(f"peak grip load {ep['peak_grip_load_pct']} %")
        if any(ep.get("grasp_offset_mm", [0, 0])):
            bits.append(f"grasp {ep['grasp_offset_mm'][0]:+.0f} / {ep['grasp_offset_mm'][1]:+.0f} mm off centre")
        self.ep_info.setText("<br>".join(bits))

    def _set_camera(self, key: str) -> None:
        self._camera = key
        t = self.slider.value()
        self._on_episode(self.ep_list.currentRow())
        self.slider.setValue(min(t, self.slider.maximum()))

    def _show_frame(self, i: int) -> None:
        if not self._frames:
            return
        f = np.ascontiguousarray(self._frames[max(0, min(i, len(self._frames) - 1))])
        img = QImage(f.data, f.shape[1], f.shape[0], f.strides[0], QImage.Format.Format_RGB888).copy()
        self.video.setPixmap(QPixmap.fromImage(img).scaled(self.video.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                                           Qt.TransformationMode.SmoothTransformation))

    def _toggle_video(self) -> None:
        if self.video_timer.isActive():
            self.video_timer.stop()
            self.play_btn.setText("▶")
            return
        if self.slider.value() >= self.slider.maximum():
            self.slider.setValue(0)
        self.video_timer.start(int(1000 / max(self._fps, 1)))
        self.play_btn.setText("❚❚")

    def _next_frame(self) -> None:
        if self.slider.value() >= self.slider.maximum():
            self.video_timer.stop()
            self.play_btn.setText("▶")
            return
        self.slider.setValue(self.slider.value() + 1)

    def _delete_episode(self) -> None:
        name, row = self._dataset(), self.ep_list.currentRow()
        if name is None or row < 0:
            return
        j = datasets.job()
        if j is not None and j.running and j.kwargs.get("name") == name:
            self.status.emit(f"“{name}” is being recorded — stop that first")
            return
        if QMessageBox.question(self, "Delete episode",
                                f"Delete episode #{row} from “{name}”? Its files are removed (this can't be "
                                "undone); later episodes move up.") != QMessageBox.StandardButton.Yes:
            return
        datasets.delete_episode(name, row)
        self.refresh(select=name)
        self.ep_list.setCurrentRow(min(row, self.ep_list.count() - 1))
        self.status.emit(f"Deleted episode #{row} from “{name}”")

    def _open_folder(self) -> None:
        name = self._dataset()
        path = datasets.path_of(name) if name else datasets.root()
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
