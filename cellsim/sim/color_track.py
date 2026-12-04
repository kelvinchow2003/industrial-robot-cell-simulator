"""
Tracking moving parts from the tracking camera's **colour** image alone — no depth (PLAN §19).

The camera is calibrated: its intrinsics (the D435 colour stream's focal length and image centre) and its
pose in the cell are known, so every pixel is a known ray in the cell. One colour image has no range, so a
part's position comes from what the cell knows besides the picture: the surface it rests on (the table, the
belt — a known plane) and the size of each product (the line knows its SKUs).

* **Segmentation.** The empty cell, recorded once with the arm out of the way, is the background. A pixel
  belongs to a part when its colour differs from the background — unless it is only a shadow (darker, with
  the background's hue). The robot is masked out from its own known pose (a segmentation render from the
  camera: self-filtering, as with depth). Each blob's hue says which product it is: every SKU on this line
  has its own colour.
* **Ball.** A sphere's outline is the set of rays that pass at exactly r from its centre. The centre lies on
  the plane one radius above what it rolls on, so Gauss–Newton on the outline's rays (sub-pixel: halfway
  between an inside and an outside pixel) gives (x, y). Outline next to the robot or the image border is
  left out: that is where the ball is cut off, not its own edge.
* **Bottle on its side.** Cast onto the horizontal plane through its axis, the blob is a strip: its long
  direction is the axis, the middle of its full-width part is the axis line. The base end (the full-width
  end; the other end narrows to the neck) reaches past the real base by r·|d_a / d_z| (d: the ray there,
  a: the axis) — corrected for — and the centre of mass is 0.34 L in from the base.
* **Box / can on the belt.** An upright prism of known height H standing on a known plane: a ground cell
  (x, y) is in its footprint when both its bottom and its top project inside the silhouette — one view's
  visual hull cut at two heights. The smear towards the camera (at the top) and away from it (at the
  bottom) cancel for a convex footprint. A minimum-area rectangle of the footprint gives centre and yaw.
* **How sure.** A pixel's error on the ground is stretched along the line of sight (a ray grazing the table
  moves far for a small change in angle). Each detection carries its own measurement covariance: σ in pixels
  through the Jacobian of pixel → point on the plane. The Kalman filter (sim/tracking.Track) uses it.

Parts in the air (falling, thrown) can't be located from one colour image — nothing says how far away they
are — so those motions need the depth camera.

The frames are either rendered at each frame time through the D435's colour optics (``source="sharp"``:
global shutter plus sensor noise; fast) or the full emulated D435 colour stream (``"d435"``, sim/d435.py:
rolling shutter, motion blur, Bayer, ISP, YUYV; several times slower). With the stream each detection is
stamped with the time its rows were exposed.

Plain NumPy/SciPy + MuJoCo; no Qt.
"""
from __future__ import annotations

import math
from typing import Callable

import mujoco
import numpy as np

from . import d435

SOURCES = ("sharp", "d435")
DIFF = 0.09                     # colour change from the background that makes a pixel "part" (0–1, any channel)
SHADOW = (0.12, 0.97)           # a shadow: this much darker than the background ...
SHADOW_CHROMA = 0.04            # ... and (nearly) its hue (L1 distance of chromaticities)
HUE_MATCH = 0.10                # a pixel votes for the product whose chromaticity is this close (L1)
MIN_BLOB = 40                   # pixels
NOISE = 0.008                   # "sharp": sensor noise per channel (0–1, ≈ 2 of 255)
ROBOT_GROW = {"sharp": 3, "d435": 6}     # px the robot mask is grown (the stream's frame is older than the mask)
SIGMA_PX = {"sphere": 0.35, "bottle": 0.8, "box": 0.6, "cylinder": 0.6}   # centre error in pixels (fit, edges)
SIGMA_Z = 0.0015                # on its plane: the height is known to within the part's tolerance (m)


def chroma(rgb: np.ndarray) -> np.ndarray:
    """r, g, b over their sum: the hue and saturation, not the brightness (a shadow keeps it)."""
    return rgb / np.maximum(rgb.sum(-1, keepdims=True), 1e-3)


def robot_geoms(eng) -> np.ndarray:
    """Mask over geom ids (+1): which geoms belong to a robot (arm + gripper)."""
    m = eng.model
    robots = {r.id for r in eng.cell.robots()}
    out = np.zeros(m.ngeom + 1, bool)
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        while b > 0 and m.body_parentid[b] > 0:
            b = int(m.body_parentid[b])
        # a robot's bodies are "<robot id>/<link>" (its root is "<robot id>/base")
        if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").split("/")[0] in robots:
            out[g] = True
    return out


def fit_ball_on_plane(o: np.ndarray, D: np.ndarray, r: float, z0: float, xy0, iters: int = 12):
    """Centre (x, y, z0) of a sphere of radius r whose outline rays (origin o, unit directions D, N×3) are
    tangent to it: Gauss–Newton on the distance of each ray from the centre, minus r. The distance's gradient
    with respect to the centre is w/|w|, w the centre's offset from the ray (perpendicular to it).
    Returns (centre, RMS residual in m)."""
    c = np.array([float(xy0[0]), float(xy0[1]), float(z0)])
    for _ in range(iters):
        dc = c - o
        w = dc[None, :] - (D @ dc)[:, None] * D
        n = np.maximum(np.linalg.norm(w, axis=1), 1e-9)
        J = w[:, :2] / n[:, None]
        step, *_ = np.linalg.lstsq(J, -(n - r), rcond=None)
        c[:2] += step
        if np.linalg.norm(step) < 1e-6:
            break
    res = ray_residuals(o, D, r, c)
    return c, float(np.sqrt(np.mean(res ** 2)))


def ray_residuals(o: np.ndarray, D: np.ndarray, r: float, c: np.ndarray) -> np.ndarray:
    """How far each ray (origin o, unit directions D) passes from a sphere's surface (centre c, radius r):
    its distance from the centre minus r. Zero for a ray that grazes it."""
    dc = c - o
    w = dc[None, :] - (D @ dc)[:, None] * D
    return np.linalg.norm(w, axis=1) - r


class ColorPerception:
    """The tracking camera's colour image and what it makes of each frame (same detections as the depth
    camera's :class:`sim.tracking.Perception`)."""

    def __init__(self, eng, camera: str, products: list, source: str = "sharp",
                 rng: np.random.Generator | None = None, spec: d435.Spec | None = None):
        if source not in SOURCES:
            raise ValueError(f"color_source must be one of {', '.join(SOURCES)}")
        self.eng = eng
        self.products = products
        self.source = source
        self.spec = spec or d435.Spec()
        self.eye = d435._Eye(eng, camera, self.spec)
        self.cam = self.eye.cam
        self.w, self.h, self.fx = self.eye.w, self.eye.h, self.spec.fx
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.robot_geom = robot_geoms(eng)
        self.hue = {p.key: chroma(np.asarray(p.colour, float)) for p in products}
        self.background: np.ndarray | None = None
        self.supports: list[tuple] = []          # (top z, object): set by the episode
        self.last_image: np.ndarray | None = None
        self.last_fg: np.ndarray | None = None
        self.last_robot: np.ndarray | None = None
        self.last_depth = None                   # (no depth here: for code that shows one when there is)
        #: why blobs were left out, counted (for tuning, and to show what the camera struggles with)
        self.rejects: dict[str, int] = {}
        #: parts are in the air (falling): no known surface under them — each is located by fitting its own
        #: shape to its outline (set by the episode)
        self.in_air = False

    # ---- the camera
    def project(self, pts) -> tuple[np.ndarray, np.ndarray]:
        return self.eye.project(pts)

    def _rays(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World origin and unit directions of the rays through image points uv (continuous pixel coords:
        pixel i spans [i, i+1))."""
        o, R = self.eye.pose()
        d = np.column_stack([(uv[:, 0] - self.w / 2) / self.fx, -(uv[:, 1] - self.h / 2) / self.fx,
                             -np.ones(len(uv))]) @ R.T
        return o, d / np.linalg.norm(d, axis=1, keepdims=True)

    def _on_plane(self, uv: np.ndarray, z: float) -> np.ndarray:
        o, d = self._rays(np.atleast_2d(uv))
        lam = (z - o[2]) / np.where(np.abs(d[:, 2]) > 1e-9, d[:, 2], -1e-9)
        return o + lam[:, None] * d

    def _robot(self) -> np.ndarray:
        from scipy import ndimage
        seg = self.eye.render(segmentation=True)
        m = self.eng.model
        gid = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
        robot = self.robot_geom[np.clip(gid, 0, m.ngeom)] & (gid >= 0)
        return ndimage.binary_dilation(robot, iterations=ROBOT_GROW[self.source])

    def _sensor(self, img8: np.ndarray, index: int) -> np.ndarray:
        if self.source == "d435":
            return d435.isp(d435._LIN[img8], index).astype(np.float32) / 255.0
        return img8.astype(np.float32) / 255.0

    def record_background(self, hide: list[str] | None = None) -> None:
        """The empty cell from the camera, with the arm out of view (as a cell is taught its background)."""
        m = self.eng.model
        gs = np.flatnonzero(self.robot_geom[:m.ngeom])
        for pid in hide or []:
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pid)
            gs = np.r_[gs, np.flatnonzero(m.geom_bodyid == b)]
        alpha = m.geom_rgba[gs, 3].copy()
        m.geom_rgba[gs, 3] = 0.0
        try:
            img8 = self.eye.render()
        finally:
            m.geom_rgba[gs, 3] = alpha
        if self.source == "d435":                # through the same sensor and ISP, averaged (noise off)
            self.background = np.mean([self._sensor(img8, -1 - i) for i in range(4)], axis=0)
        else:
            self.background = self._sensor(img8, 0)

    # ---- frames
    def frame(self) -> list:
        """"sharp": render a frame now (global shutter) and detect the parts in it."""
        t = self.eng.time
        img = self._sensor(self.eye.render(), 0)
        img = img + self.rng.normal(0.0, NOISE, img.shape).astype(np.float32)
        return self.detect(img, self._robot(), lambda v: t)

    def detect_frame(self, fr: "d435.ColorFrame") -> list:
        """"d435": detect the parts in a frame of the colour stream. Each row was exposed at its own time
        (rolling shutter): a part is stamped with the middle of its rows' exposure."""
        sp = self.spec
        img = fr.rgb().astype(np.float32) / 255.0
        return self.detect(img, self._robot(),
                           lambda v: fr.t_start + float(v) / self.h * sp.readout + sp.exposure / 2)

    # ---- one image
    def detect(self, img: np.ndarray, robot: np.ndarray, t_of_row: Callable[[float], float]) -> list:
        from scipy import ndimage
        bg = self.background
        diff = np.abs(img - bg).max(2) > DIFF
        ratio = img.sum(2) / np.maximum(bg.sum(2), 1e-3)
        dhue = np.abs(chroma(img) - chroma(bg)).sum(2)
        shadow = (ratio > SHADOW[0]) & (ratio < SHADOW[1]) & (dhue < SHADOW_CHROMA)
        fg = ndimage.binary_opening(diff & ~shadow & ~robot, iterations=1)
        cut = robot.copy()
        cut[:2, :] = cut[-2:, :] = True
        cut[:, :2] = cut[:, -2:] = True
        self.last_image, self.last_fg, self.last_robot = img, fg, robot
        lab, n = ndimage.label(fg)
        out = []
        if n == 0:
            return out
        hue = chroma(img)
        for k, sl in enumerate(ndimage.find_objects(lab), start=1):
            if sl is None:
                continue
            # a slice with a 2-pixel margin (for the outline's outside neighbours)
            v0, v1 = max(sl[0].start - 2, 0), min(sl[0].stop + 2, self.h)
            u0, u1 = max(sl[1].start - 2, 0), min(sl[1].stop + 2, self.w)
            # holes filled: a part's own markings (a ball's white stripe, a bottle's label) can match the
            # background's colour; they are inside the part, and their edges aren't its outline
            mask = ndimage.binary_fill_holes(lab[v0:v1, u0:u1] == k)
            if mask.sum() < MIN_BLOB:
                continue
            pr = self._which(hue[v0:v1, u0:u1][mask])
            if pr is None:
                self._reject("no product's colour")
                continue
            edge, cut_share, cut_pts = self._outline(mask, cut[v0:v1, u0:u1], u0, v0)
            vs, us = np.nonzero(mask)
            px = np.column_stack([us + u0 + 0.5, vs + v0 + 0.5])
            t = t_of_row(float(px[:, 1].mean()))
            if self.in_air and pr.shape in ("box", "cylinder"):
                det = self._in_air(pr, t, edge, cut_share, px, cut_pts)
            elif pr.shape == "sphere":
                det = self._ball(pr, t, edge, cut_share, px)
            elif pr.shape == "bottle":
                det = self._bottle(pr, t, edge, cut_pts, px)
            else:
                det = self._prism(pr, t, cut_share, px, lab == k)
            if det is not None:
                out.append(det)
        return out

    def _which(self, hues: np.ndarray):
        """The product most of the blob's pixels have the hue of (None: no product's colour)."""
        keys = list(self.hue)
        H = np.stack([self.hue[k] for k in keys])                          # (P, 3)
        dist = np.abs(hues[:, None, :] - H[None, :, :]).sum(2)              # (N, P)
        near = dist.argmin(1)
        ok = dist[np.arange(len(hues)), near] < HUE_MATCH
        if not ok.any():
            return None
        votes = np.bincount(near[ok], minlength=len(keys))
        best = int(votes.argmax())
        if votes[best] < max(15, 0.25 * len(hues)):
            return None
        return next(p for p in self.products if p.key == keys[best])

    @staticmethod
    def _outline(mask: np.ndarray, cut: np.ndarray, u0: int, v0: int):
        """The blob's outline at sub-pixel: halfway between each inside pixel and an outside 4-neighbour.
        Outline points whose outside neighbour is the robot or the image border are "cut" (not the part's own
        edge). Returns (good outline points (N×2, continuous pixel coords), share cut, cut points)."""
        H, W = mask.shape
        mp = np.pad(mask, 1)
        cp = np.pad(cut, 1, constant_values=True)
        good, bad = [], []
        for du, dv in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb_in = mp[1 + dv:H + 1 + dv, 1 + du:W + 1 + du]
            nb_cut = cp[1 + dv:H + 1 + dv, 1 + du:W + 1 + du]
            e = mask & ~nb_in
            vs, us = np.nonzero(e & ~nb_cut)
            good.append(np.column_stack([us + u0 + 0.5 + du / 2, vs + v0 + 0.5 + dv / 2]))
            vs, us = np.nonzero(e & nb_cut)
            bad.append(np.column_stack([us + u0 + 0.5 + du / 2, vs + v0 + 0.5 + dv / 2]))
        good, bad = np.concatenate(good), np.concatenate(bad)
        return good, len(bad) / max(1, len(good) + len(bad)), bad

    def _support(self, uv: np.ndarray, rise: float) -> float | None:
        """The height of what the part under image point uv rests on: the highest known surface whose
        footprint the ray meets, ``rise`` above it (the part's centre)."""
        from . import snapping
        for z, obj in sorted(self.supports, key=lambda s: -s[0]):
            p = self._on_plane(uv, z + rise)[0]
            if obj is None or snapping.contains(obj, p[:2]):
                return float(z)
        return None

    def _cov(self, uv: np.ndarray, z: float, sigma_px: float) -> np.ndarray:
        """Measurement covariance of a point found at image point uv on the plane at height z: σ (pixels)
        through the Jacobian of pixel → point on the plane (stretched along the line of sight)."""
        p0 = self._on_plane(uv, z)[0]
        J = np.column_stack([(self._on_plane(uv + [0.5, 0.0], z)[0] - p0)[:2] / 0.5,
                             (self._on_plane(uv + [0.0, 0.5], z)[0] - p0)[:2] / 0.5])
        C = np.zeros((3, 3))
        C[:2, :2] = sigma_px ** 2 * J @ J.T
        C[2, 2] = SIGMA_Z ** 2
        return C

    def _reject(self, why: str):
        self.rejects[why] = self.rejects.get(why, 0) + 1
        return None

    # ---- each kind of part
    def _ball(self, pr, t, edge, cut_share, px):
        from .tracking import Detection
        r = pr.size[0] / 2
        if len(edge) < 12 or cut_share > 0.5:
            return self._reject("ball mostly hidden")     # the tracker coasts on
        uvc = px.mean(0)
        zs = self._support(uvc, r)
        if zs is None:
            return self._reject("not over a known surface")
        o, D = self._rays(edge)
        c0 = self._on_plane(uvc, zs + r)[0]
        c, _ = fit_ball_on_plane(o, D, r, zs + r, c0[:2])
        # once more without the outline points that don't fit (a notch where the stripe meets the edge in
        # the background's colour, a fleck of shadow): each is more than ~1.5 px off the fitted outline
        foot = float(np.linalg.norm(c - o)) / self.fx       # one pixel there (m)
        res = ray_residuals(o, D, r, c)
        keep = np.abs(res) < max(1.5 * foot, 3 * float(np.median(np.abs(res))))
        if keep.sum() < max(12, 0.7 * len(res)):
            return self._reject("outline isn't that ball on that surface")
        c, rms = fit_ball_on_plane(o, D[keep], r, zs + r, c[:2])
        # the outline must fit this ball, on this surface (a ball in the jaw, held higher up, doesn't)
        if rms > max(0.003, 1.2 * foot):
            return self._reject("outline isn't that ball on that surface")
        uv_c, _ = self.eye.project(c[None])
        return Detection(t, c, None, pr.key, float(c[2] + r), len(px), 0.0,
                         cov=self._cov(uv_c[0], zs + r, SIGMA_PX["sphere"]))

    def _bottle(self, pr, t, edge, cut_pts, px):
        from .tracking import Detection, _wrap
        r, L = pr.size[0] / 2, pr.size[2]
        if len(edge) < 20:
            return None
        zs = self._support(px.mean(0), r)
        if zs is None:
            return None
        z0 = zs + r
        o, _ = self.eye.pose()
        P = self._on_plane(px, z0)[:, :2]                    # the blob on the plane through the axis
        m = P.mean(0)
        _, V = np.linalg.eigh(np.cov((P - m).T))
        a = V[:, 1]
        n = np.array([-a[1], a[0]])
        E = self._on_plane(edge, z0)[:, :2] - m
        s, q = E @ a, E @ n
        lo, hi = float(np.percentile(s, 0.5)), float(np.percentile(s, 99.5))
        if hi - lo < 0.6 * L:
            return None                                   # too little of it in view
        # which end is the base: the body (full width) runs for 68 % of the length from it; the other 32 % is
        # the shoulder and neck, narrower. Over the outer 30 % at each end, the outline's mean width says which
        # (the last centimetre at an end is no use: there the outline rounds off, seen at an angle, either way)
        def width(sel):
            if sel.sum() < 8:
                return 0.0
            ss = s[sel]
            ws = [float(np.ptp(q[sel][(ss >= b) & (ss < b + 0.008)])) for b in np.arange(ss.min(), ss.max(), 0.008)
                  if ((ss >= b) & (ss < b + 0.008)).sum() >= 2]
            return float(np.mean(ws)) if ws else 0.0
        span = hi - lo
        w_lo, w_hi = width(s < lo + 0.3 * span), width(s > hi - 0.3 * span)
        # an end the robot or the image border reaches into isn't the bottle's own end, and its width says
        # nothing (the arm passing over it leaves a sliver)
        if len(cut_pts):
            C = self._on_plane(cut_pts, z0)[:, :2] - m
            cs = C @ a
            cut_lo, cut_hi = bool((cs < lo + 0.25 * span).any()), bool((cs > hi - 0.25 * span).any())
        else:
            cut_lo = cut_hi = False
        if cut_lo and cut_hi:
            return self._reject("bottle: both ends hidden")        # the tracker coasts on
        full = width(np.ones(len(s), bool)) and float(np.percentile(
            [np.ptp(q[(s >= b) & (s < b + 0.008)]) for b in np.arange(lo, hi, 0.008)
             if ((s >= b) & (s < b + 0.008)).sum() >= 2], 90))
        if not cut_lo and not cut_hi:
            base_lo = w_lo >= w_hi                         # the wider end
        elif not cut_lo:
            base_lo = w_lo > 0.75 * full                   # only one end to go by: is it as wide as the body?
        else:
            base_lo = not (w_hi > 0.75 * full)
        # the axis line: the middle of the full-width part, slice by slice
        bins = np.arange(lo, hi + 0.006, 0.006)
        mids, wmax = [], float(np.ptp(q))
        for b0 in bins:
            sel = (s >= b0) & (s < b0 + 0.006)
            if sel.sum() >= 2 and np.ptp(q[sel]) > 0.75 * wmax:
                mids.append(0.5 * (q[sel].max() + q[sel].min()))
        if len(mids) < 3:
            return None
        q0 = float(np.median(mids))
        a3 = np.r_[a, 0.0]

        def tan_along(s_end: float) -> float:              # |d·a / d_z| of the ray to the end of the axis
            d = np.r_[m + a * s_end + n * q0, z0] - o
            return abs(float(d @ a3)) / max(abs(float(d[2])), 1e-6)
        com = 0.5 * 0.68 * L                                 # the body's middle, from the base (tracking.BOTTLE_BODY)
        neck_r = max(r * 0.32, 0.012)                        # (parts.py's bottle)
        if base_lo and not cut_lo:
            mid = lo + r * tan_along(lo) + com
        elif not base_lo and not cut_hi:
            mid = hi - r * tan_along(hi) - com
        elif base_lo and not cut_hi:                         # base hidden: from the cap end
            mid = hi - neck_r * tan_along(hi) - L + com
        elif not base_lo and not cut_lo:
            mid = lo + neck_r * tan_along(lo) + L - com
        else:
            return None                                       # both ends hidden: the tracker coasts on
        c = np.r_[m + a * mid + n * q0, z0]
        uv_c, _ = self.eye.project(c[None])
        return Detection(t, c, _wrap(math.atan2(a[1], a[0]), math.pi), pr.key, float(zs + 2 * r), len(px), 0.0,
                         cov=self._cov(uv_c[0], z0, SIGMA_PX["bottle"]))

    def _prism(self, pr, t, cut_share, px, blob):
        from .tracking import Detection, _min_rect, _wrap
        L, W, H = pr.size
        if cut_share > 0.15:
            return None                                   # partly hidden: its footprint would come out short
        zs = self._support(px.mean(0), H / 2)
        if zs is None:
            return None
        c0 = self._on_plane(px.mean(0), zs + H / 2)[0]
        half = 0.6 * max(L, W) + 0.03
        g = np.arange(-half, half + 1e-9, 0.002)
        gx, gy = np.meshgrid(c0[0] + g, c0[1] + g)
        xy = np.column_stack([gx.ravel(), gy.ravel()])
        inside = np.ones(len(xy), bool)
        for z in (zs + 0.003, zs + H - 0.003):               # the visual hull at the bottom and the top
            uv, ok = self.eye.project(np.column_stack([xy, np.full(len(xy), z)]))
            ui, vi = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
            ok &= (ui >= 0) & (ui < self.w) & (vi >= 0) & (vi < self.h)
            hit = np.zeros(len(xy), bool)
            hit[ok] = blob[vi[ok], ui[ok]]
            inside &= hit
        foot = xy[inside]
        if len(foot) < 30:
            return None
        ang, (ext_a, ext_b), ctr, _ = _min_rect(foot)
        want = (pr.size[0], pr.size[0]) if pr.shape == "cylinder" else (L, W)
        if abs(ext_a - want[0]) > 0.03 or abs(ext_b - want[1]) > 0.03:
            return None                                   # not one whole part (two touching, or cut off)
        if pr.shape == "cylinder":
            ctr = foot.mean(0)
        c = np.r_[ctr, zs + H / 2]
        yaw = None if pr.shape == "cylinder" else _wrap(ang, math.pi)
        uv_c, _ = self.eye.project(np.r_[ctr, zs + H][None])
        return Detection(t, c, yaw, pr.key, float(zs + H), len(px), 0.0,
                         cov=self._cov(uv_c[0], zs + H, SIGMA_PX[pr.shape]))

    def _in_air(self, pr, t, edge, cut_share, px, cut_pts=None):
        """A part anywhere — in the air, or on something whose height isn't known. Nothing gives the range
        but the part itself: its known shape, posed (x, y, z, yaw, and a tilt) so that its silhouette — the
        convex hull of its projected corners / end circles — runs along the blob's outline. How big it looks
        says how far away it is; the fit's Jacobian says how sure that is (mostly along the line of sight).
        The tracker's ballistic model (known g) then pins the range down over the frames."""
        from .tracking import Detection, _min_rect, _wrap
        if len(edge) < 24 or cut_share > AIR_MAX_CUT:
            return self._reject("in the air: outline mostly hidden")
        # a part's silhouette is convex: outline points inside the blob's hull are inner edges — a face the
        # colour of the background (a can's lid against a grey floor) leaves only a ring or a crescent
        allp = edge if cut_pts is None or not len(cut_pts) else np.r_[edge, cut_pts]
        edge = edge[np.abs(hull_distance(allp, edge)) < 1.0]
        if len(edge) < 24:
            return self._reject("in the air: outline mostly hidden")
        L, W, H = pr.size
        pts = shape_points(pr)
        o, R = self.eye.pose()

        def project(th):
            Rb = rot(th[3], th[4], th[5])
            pc = (th[:3] + pts @ Rb.T - o) @ R
            z = np.maximum(-pc[:, 2], 1e-3)
            return np.column_stack([self.w / 2 + self.fx * pc[:, 0] / z, self.h / 2 - self.fx * pc[:, 1] / z])

        # each outline point's signed distance from the silhouette (the hull of the projected shape). The hull
        # and which of its edges each point is nearest ("topo") are found once per step; the Jacobian moves the
        # same edges (cheap, and smooth)
        def resid(th, q, topo=None):
            uv = project(th)
            if topo is None:
                topo = hull_edges(uv, q)
            i, j = topo
            a, e = uv[i], uv[j] - uv[i]
            ln = np.maximum(np.linalg.norm(e, axis=1), 1e-9)
            return ((q[:, 0] - a[:, 0]) * e[:, 1] - (q[:, 1] - a[:, 1]) * e[:, 0]) / ln, topo

        # start: the blob's centroid ray, at the range its area says (seen roughly from above or the side)
        uvc = px.mean(0)
        o_, D = self._rays(uvc[None])
        area_w = (math.pi * L * L / 4 if pr.shape == "cylinder" else L * W) + 0.5 * H * (L + W) * 0.5
        rng0 = self.fx * math.sqrt(area_w / len(px))
        c0 = o_ + D[0] * rng0
        ang, *_ = _min_rect(self._on_plane(px, float(c0[2]))[:, :2])     # the blob laid on that height's plane
        best = None
        q = edge
        for yaw0 in ((0.0,) if pr.shape == "cylinder" else (ang, ang + math.pi / 2)):
            th = np.r_[c0, yaw0, 0.0, 0.0]
            th, rms = self._gauss_newton(resid, th, q)
            if best is None or rms < best[1]:
                best = (th, rms)
        th, rms = best
        # once more without the outline points that are well off (a fleck of shadow, a highlight)
        r, _ = resid(th, q)
        keep = np.abs(r) < max(1.5, 3 * float(np.median(np.abs(r))))
        if keep.sum() < 0.7 * len(r):
            return self._reject("in the air: outline isn't that part")
        q = q[keep]
        th, rms = self._gauss_newton(resid, th, q)
        if rms > AIR_MAX_RMS:
            return self._reject("in the air: outline isn't that part")
        J = self._jac(resid, th, q)
        s = max(SIGMA_OUTLINE, rms)
        try:
            C = np.linalg.inv(J.T @ J + np.diag([0, 0, 0, 1e-2, TILT_PRIOR ** 2, TILT_PRIOR ** 2])) * s * s
        except np.linalg.LinAlgError:
            return self._reject("in the air: fit is degenerate")
        # neighbouring outline points aren't independent (the pixel grid, the same edge): a margin
        C = C * 2.0
        c = th[:3].copy()
        Rb = rot(th[3], th[4], th[5])
        top = c + Rb[:, 2] * H / 2
        yaw = None if pr.shape == "cylinder" else _wrap(th[3], math.pi)
        tilt = float(math.acos(min(1.0, abs(Rb[2, 2]))))
        return Detection(t, c, yaw, pr.key, float(top[2]), len(px), tilt, cov=C[:3, :3])

    @staticmethod
    def _jac(resid, th, q, eps=(1e-4, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3)):
        r0, topo = resid(th, q)
        J = np.empty((len(r0), len(th)))
        for i, e in enumerate(eps):
            d = np.zeros(len(th))
            d[i] = e
            J[:, i] = (resid(th + d, q, topo)[0] - r0) / e
        return J

    def _gauss_newton(self, resid, th, q, iters: int = 14):
        """Levenberg–Marquardt on (x, y, z, yaw, roll, pitch); the tilt is held near upright (a weak prior:
        a small tilt barely changes a silhouette seen from far, so the outline alone can't fix it)."""
        lam = 1e-3
        prior = np.array([0, 0, 0, 0, 1.0, 1.0]) * TILT_PRIOR            # px per rad of tilt
        r, _ = resid(th, q)
        cost = float(r @ r + ((prior * th) ** 2).sum())
        for _ in range(iters):
            J = self._jac(resid, th, q)
            A = J.T @ J + np.diag(prior ** 2)
            g = J.T @ r + prior ** 2 * th
            step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
            th2 = th + step
            r2, _ = resid(th2, q)
            c2 = float(r2 @ r2 + ((prior * th2) ** 2).sum())
            if c2 < cost:
                th, r, cost, lam = th2, r2, c2, lam * 0.3
                if np.abs(step[:3]).max() < 2e-5 and np.abs(step[3:]).max() < 1e-4:
                    break
            else:
                lam *= 10
        return th, float(np.sqrt(np.mean(r ** 2)))


# --------------------------------------------------------------------------- parts in the air
#: in the air: σ of an outline point off the fitted silhouette (px) — pixel steps, noise and a part's
#: rounded edges; the fit's own residual is used when it is larger
SIGMA_OUTLINE = 0.45
AIR_MAX_RMS = 1.6               # px: an outline that fits worse isn't that product (two touching, a part in the jaw)
AIR_MAX_CUT = 0.25              # share of the outline hidden (robot, image edge) above which the fit is skipped
TILT_PRIOR = 3.0              # px per rad: how strongly the fit holds the part upright


def shape_points(pr, n_circle: int = 48) -> np.ndarray:
    """The points whose projections' convex hull is the part's outline (in its own frame, centred):
    a box's 8 corners, a cylinder's two end circles."""
    L, W, H = pr.size
    if pr.shape == "cylinder":
        a = np.linspace(0.0, 2 * math.pi, n_circle, endpoint=False)
        ring = np.column_stack([np.cos(a), np.sin(a)]) * (L / 2)
        return np.r_[np.c_[ring, np.full(n_circle, -H / 2)], np.c_[ring, np.full(n_circle, H / 2)]]
    sx, sy, sz = np.meshgrid([-1, 1], [-1, 1], [-1, 1], indexing="ij")
    return np.column_stack([sx.ravel() * L / 2, sy.ravel() * W / 2, sz.ravel() * H / 2])


def rot(yaw: float, roll: float = 0.0, pitch: float = 0.0) -> np.ndarray:
    """Rz(yaw) · Ry(pitch) · Rx(roll)."""
    cy, sy, cp, sp, cr, sr = (math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch),
                              math.cos(roll), math.sin(roll))
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def hull_distance(pts2: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Distance (px) of each point q from the boundary of the convex hull of pts2 (signed: + outside)."""
    from scipy.spatial import ConvexHull
    hv = pts2[ConvexHull(pts2).vertices]                 # counter-clockwise
    a, b = hv, np.roll(hv, -1, axis=0)
    e = b - a
    el2 = np.maximum((e ** 2).sum(1), 1e-12)
    w = q[:, None, :] - a[None, :, :]                     # (N, E, 2)
    s = np.clip((w * e[None]).sum(2) / el2[None], 0.0, 1.0)
    d = np.linalg.norm(w - s[..., None] * e[None], axis=2).min(1)
    # outside when on the right of any edge (counter-clockwise hull)
    cross = e[None, :, 0] * w[..., 1] - e[None, :, 1] * w[..., 0]
    return np.where((cross < 0).any(1), d, -d)



def hull_edges(pts2: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The convex hull of pts2 (counter-clockwise) and, for each point q, the hull edge nearest it, as the
    indices (into pts2) of the edge's two ends: (i, j) with the hull's outside on the right of i → j."""
    from scipy.spatial import ConvexHull
    hv = ConvexHull(pts2).vertices
    i, j = hv, np.roll(hv, -1)
    a, e = pts2[i], pts2[j] - pts2[i]
    el2 = np.maximum((e ** 2).sum(1), 1e-12)
    w = q[:, None, :] - a[None, :, :]
    s = np.clip((w * e[None]).sum(2) / el2[None], 0.0, 1.0)
    k = np.linalg.norm(w - s[..., None] * e[None], axis=2).argmin(1)
    return i[k], j[k]
