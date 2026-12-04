"""
Live view of a moving-parts card's tracking camera (PLAN §19): the picture an Intel RealSense D435 on that
mount would hand over — its colour stream, 960 × 540 at 60 fps, rolling shutter, motion blur, sensor noise
and YUYV chroma included (sim/d435.py).

While the window is open, every frame of the 60 fps stream is made as the run plays (closing it stops
that; the run itself is the same either way). Before ▶ it shows a still of the cell from the camera.
"Show tracking" draws what the robot believes on top: each track, its predicted path, where it will stop,
and the part it is going for.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

STILL_EVERY = 0.5                           # s (wall) between stills while nothing runs


class _Canvas(QWidget):
    def __init__(self, view: "TrackingView"):
        super().__init__(view)
        self.view = view
        self.setMinimumSize(480, 270)

    def paintEvent(self, _ev) -> None:  # noqa: N802 - Qt
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(18, 20, 24))
        v = self.view
        if v.qimage is None:
            p.setPen(QColor(200, 205, 212))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, v.message or "No tracking camera")
            return
        w, h = v.qimage.width(), v.qimage.height()
        s = min(self.width() / w, self.height() / h)
        ox, oy = (self.width() - w * s) / 2, (self.height() - h * s) / 2
        p.drawImage(QRectF(ox, oy, w * s, h * s), v.qimage)
        ep = v.episode()
        if v.overlay.isChecked() and ep is not None and v.eye is not None:
            self._tracks(p, ep, ox, oy, s)

    def _tracks(self, p: QPainter, ep, ox: float, oy: float, s: float) -> None:
        from ..sim.tracking import RollTrack
        now = ep.eng.time
        f = QFont()
        f.setPointSize(8)
        p.setFont(f)
        going_for = self.view.target_track(ep)
        for tr in ep.tracker.tracks:
            pos, vel = tr.state_at(now)
            pts = [pos]
            # the predicted path: a rolling part to where it stops (at most 3 s ahead), others 0.5 s ahead
            horizon = min(tr.stop_time(), 3.0) if isinstance(tr, RollTrack) else 0.5
            if not math.isfinite(horizon):
                horizon = 3.0
            for k in range(1, 13):
                pts.append(tr.state_at(now + horizon * k / 12)[0])
            px, ok = self.view.eye.project(pts)
            if not ok[0]:
                continue
            col = QColor(255, 200, 40) if tr.converged else QColor(190, 195, 200)
            p.setPen(QPen(col, 1.4, Qt.PenStyle.DashLine))
            for a in range(len(pts) - 1):
                if ok[a] and ok[a + 1]:
                    p.drawLine(QPointF(ox + px[a, 0] * s, oy + px[a, 1] * s),
                               QPointF(ox + px[a + 1, 0] * s, oy + px[a + 1, 1] * s))
            c = QPointF(ox + px[0, 0] * s, oy + px[0, 1] * s)
            p.setPen(QPen(col, 2.0))
            p.drawEllipse(c, 5, 5)
            if tr.id == going_for:
                p.setPen(QPen(QColor(255, 90, 70), 2.0))
                p.drawEllipse(c, 11, 11)
            if ok[-1]:                                 # where it is predicted to stop
                e = QPointF(ox + px[-1, 0] * s, oy + px[-1, 1] * s)
                p.setPen(QPen(col, 1.4))
                p.drawLine(e + QPointF(-4, -4), e + QPointF(4, 4))
                p.drawLine(e + QPointF(-4, 4), e + QPointF(4, -4))
            sp = float(np.linalg.norm(vel[:2]))
            p.setPen(QColor(235, 238, 242))
            p.drawText(c + QPointF(9, -7), f"{tr.product.key} · {sp * 1000:.0f} mm/s"
                       + ("" if tr.converged else f" · {tr.n} frames"))


class TrackingView(QWidget):
    """A floating window with the tracking camera's live D435 colour picture."""

    def __init__(self, session, parent=None):
        super().__init__(parent, Qt.WindowType.Tool)
        self.session = session
        self.setWindowTitle("Tracking camera — RealSense D435")
        self.resize(820, 540)
        self.qimage: QImage | None = None
        self.message = ""
        self.eye = None                       # sim/d435._Eye of what is shown (for the overlay)
        self._shown = None                    # (episode id, frame index) on screen
        self._still_at = -1e9
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.canvas = _Canvas(self)
        lay.addWidget(self.canvas, 1)
        bar = QWidget()
        bar.setStyleSheet("background:#121418; color:#aab2bc; font-size:11px;")
        row = QHBoxLayout(bar)
        row.setContentsMargins(8, 3, 8, 3)
        self.info = QLabel("")
        row.addWidget(self.info, 1)
        self.overlay = QCheckBox("Show tracking")
        self.overlay.setToolTip("Draw what the robot believes on the picture: each part it tracks (yellow = locked on), "
                                "its predicted path (dashed), where it stops (✕) and the part it is going for (red ring)")
        self.overlay.setStyleSheet("color:#aab2bc;")
        self.overlay.toggled.connect(self.canvas.update)
        row.addWidget(self.overlay)
        lay.addWidget(bar)
        self.timer = QTimer(self)
        self.timer.setInterval(66)
        self.timer.timeout.connect(self._tick)

    # ---- what is running
    def episode(self):
        live = getattr(self.session, "live", None)
        return getattr(live, "ep", None) if live is not None and hasattr(live, "ep") and \
            hasattr(live.ep, "tracker") else None

    @staticmethod
    def target_track(ep) -> int | None:
        """The track the robot committed to last (if it is still going for it)."""
        if not ep.commit_log or ep.status.startswith(("Watching", "Placing", "Missed", "Done")):
            return None
        return ep.commit_log[-1].get("track")

    def _camera(self) -> str | None:
        card = self.session.track_card()
        return card[1].get("camera") if card else None

    # ---- refresh
    def _tick(self) -> None:
        import time
        from ..sim import d435
        ep = self.episode()
        try:
            if ep is not None:
                if ep.color is None:              # start the stream on this run (from its next frame)
                    ep.color = d435.D435Color(ep.eng, ep.task["camera"])
                cs = ep.color
                self.eye = cs.eye
                fr = cs.latest
                if fr is not None and self._shown != (id(ep), fr.index):
                    self._set(fr.rgb())
                    self._shown = (id(ep), fr.index)
                sp = cs.spec
                per = cs.renders / max(cs.count, 1)
                self.info.setText(
                    f"D435 colour · {sp.width}×{sp.height} @ {sp.fps} fps · exposure {sp.exposure * 1000:.0f} ms · "
                    f"rolling shutter {sp.readout * 1000:.0f} ms   ·   frame {fr.index if fr else '–'} · "
                    f"t {fr.timestamp if fr else ep.eng.time:.3f} s · {per:.1f} renders/frame   ·   {ep.status}")
            else:
                cam = self._camera()
                if cam is None:
                    self.qimage, self.eye, self.message = None, None, "This cell has no moving-parts card"
                elif time.monotonic() - self._still_at > STILL_EVERY:
                    self._still_at = time.monotonic()
                    fr = d435.still(self.session.engine, cam)
                    self.eye = d435._Eye(self.session.engine, cam, d435.Spec())
                    self._set(fr.rgb())
                    self._shown = None
                    sp = d435.Spec()
                    self.info.setText(f"D435 colour · {sp.width}×{sp.height} @ {sp.fps} fps   ·   still — press ▶ "
                                      "to watch the 60 fps stream")
        except ValueError as e:                     # camera not built into the simulation yet
            self.qimage, self.eye, self.message = None, None, str(e)
        self.canvas.update()

    def _set(self, rgb: np.ndarray) -> None:
        rgb = np.ascontiguousarray(rgb)
        h, w, _ = rgb.shape
        self.qimage = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()

    def showEvent(self, ev) -> None:  # noqa: N802 - Qt
        self._still_at = -1e9
        self.timer.start()
        self._tick()
        super().showEvent(ev)

    def hideEvent(self, ev) -> None:  # noqa: N802 - Qt
        self.timer.stop()
        ep = self.episode()
        if ep is not None:                          # nobody watching: stop making frames
            ep.color = None
        super().hideEvent(ev)
