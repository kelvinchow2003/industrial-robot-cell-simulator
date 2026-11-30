"""
Live view of a moving-parts card's tracking camera (PLAN §19): what the robot decides from.

A small window, open while a moving-parts card runs: the depth image (shaded by distance), what it
segments as parts (green), the robot it masks out of every frame (blue), and every track the robot
keeps — where it is now, which product, its speed, and where it is predicted to go (for a rolling
part, to where it comes to rest). Yellow = locked on, grey = still converging, a ring = the part the
robot is going for.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


class _Canvas(QWidget):
    def __init__(self, view: "TrackingView"):
        super().__init__(view)
        self.view = view
        self.setMinimumSize(480, 360)

    def paintEvent(self, _ev) -> None:  # noqa: N802 - Qt
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(18, 20, 24))
        ep = self.view.episode()
        if ep is None or ep.percep.last_depth is None:
            p.setPen(QColor(200, 205, 212))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "Press ▶ — this shows what the tracking camera sees\nand what the robot believes about each part")
            return
        pc = ep.percep
        dep, fg = pc.last_depth, pc.last_fg
        rob = getattr(pc, "last_robot", None)
        h, w = dep.shape
        fin = np.isfinite(dep)
        lo, hi = (float(np.min(dep[fin])), float(np.max(dep[fin]))) if fin.any() else (0.0, 1.0)
        shade = (60 + 150 * (1 - np.clip((dep - lo) / max(hi - lo, 1e-6), 0, 1)))
        img = np.repeat(np.nan_to_num(shade, nan=0.0)[..., None], 3, axis=2).astype(np.uint8)
        if rob is not None:
            img[rob] = (img[rob] * 0.45 + np.array([40, 90, 200]) * 0.55).astype(np.uint8)
        img[fg] = [70, 215, 120]
        img = np.ascontiguousarray(img)
        q = QImage(img.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        # fit the image in the widget
        s = min(self.width() / w, self.height() / h)
        ox, oy = (self.width() - w * s) / 2, (self.height() - h * s) / 2
        p.drawImage(QRectF(ox, oy, w * s, h * s), q)

        from ..sim import vision
        from ..sim.tracking import RollTrack
        eng = ep.eng
        now = eng.time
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
            px, ok = vision.project(eng, pc.cam, pts, w, h)
            if not ok[0]:
                continue
            col = QColor(255, 200, 40) if tr.converged else QColor(190, 195, 200)
            pen = QPen(col, 1.4, Qt.PenStyle.DashLine)
            p.setPen(pen)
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
        # status line
        p.fillRect(QRectF(0, 0, self.width(), 20), QColor(18, 20, 24, 210))
        p.setPen(QColor(235, 238, 242))
        n_lock = sum(1 for t in ep.tracker.tracks if t.converged)
        p.drawText(QRectF(8, 2, self.width() - 16, 18), Qt.AlignmentFlag.AlignVCenter,
                   f"t {now:5.2f} s   ·   {ep.status}   ·   {len(ep.tracker.tracks)} tracks, {n_lock} locked on")


class TrackingView(QWidget):
    """A floating window with the tracking camera's live view."""

    def __init__(self, session, parent=None):
        super().__init__(parent, Qt.WindowType.Tool)
        self.session = session
        self.setWindowTitle("Tracking camera")
        self.resize(640, 520)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.canvas = _Canvas(self)
        lay.addWidget(self.canvas, 1)
        key = QLabel("  depth (nearer = lighter)   ·   green: seen as a part   ·   blue: the robot, masked out   ·   "
                     "yellow: locked on, dashed: predicted path, ✕: where it stops   ·   red ring: going for it")
        key.setStyleSheet("background:#121418; color:#aab2bc; padding:4px; font-size:11px;")
        key.setWordWrap(True)
        lay.addWidget(key)
        self.timer = QTimer(self)
        self.timer.setInterval(66)                  # ~15 fps
        self.timer.timeout.connect(self.canvas.update)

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

    def showEvent(self, ev) -> None:  # noqa: N802 - Qt
        self.timer.start()
        super().showEvent(ev)

    def hideEvent(self, ev) -> None:  # noqa: N802 - Qt
        self.timer.stop()
        super().hideEvent(ev)
