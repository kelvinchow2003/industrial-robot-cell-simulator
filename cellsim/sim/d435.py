"""
An Intel RealSense D435's colour stream, emulated (PLAN §19): the picture the camera really hands over.

The tracking camera object is where the D435's depth origin (its left IR imager) sits; depth is taken as
calibrated (sim/tracking.Perception). This module makes the **colour** stream at the D435's fastest
colour mode at 60 fps, as close to the real thing as a render allows:

* **Optics** — the RGB imager sits 15 mm from the depth origin, on the far side from the right IR imager
  (camera -x); 960 × 540 at fx = fy ≈ 692 px (69.4° × 42.6°, the datasheet's 69° × 42°), centred.
* **Rolling shutter** — the OV2740 reads rows top to bottom: row r starts its exposure at
  t₀ + r / H · readout. A part moving sideways comes out sheared, as on the real camera.
* **Motion blur** — each row integrates light over its exposure. Both come from renders of the scene at
  the physics times they belong to, each standing for the time from halfway since the previous render to
  halfway to the next, weighted by how much of that falls inside each row's exposure window — no
  extrapolation, what the camera would really have seen. Renders come as often as image motion needs:
  nothing in view moves more than ``PX_STEP`` px between two (at most one per 2 ms physics step); a still
  scene gets one per frame, which is exact.
* **Sensor + ISP** — shading fall-off to the corners, photon (shot) and read noise in linear light, an
  RGGB Bayer mosaic demosaiced bilinearly, mild sharpening, gamma, then the YUYV (4:2:2) the camera sends
  over USB: two pixels share one chroma sample.

Not modelled: lens distortion (the D435 reports ~zero colour distortion), auto white balance / auto
exposure hunting (the render's lighting is fixed; the exposure time is set, as with AE locked), the
small principal-point offset of a real unit, and frame drops on the USB link.

Estimates, not datasheet: ``exposure`` (10 ms — what AE settles to in a lit cell at 60 fps; at most
16.7 ms) and ``readout`` (14 ms, the OV2740's row-to-row sweep at 60 fps). Both are parameters.

Rendering only reads the model (mj_kinematics + mj_camlight, never mj_forward), so a run with the camera
watched is identical to one without.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

#: D435 colour stream at 60 fps (largest 60 fps colour mode)
WIDTH, HEIGHT, FPS = 960, 540, 60
FX = 692.5                      # px at 960 × 540 (a typical unit: ~1385 px at 1920 × 1080)
VFOV = math.degrees(2 * math.atan((HEIGHT / 2) / FX))       # 42.6°
HFOV = math.degrees(2 * math.atan((WIDTH / 2) / FX))        # 69.4°
RGB_OFFSET = (-0.015, 0.0, 0.0)  # RGB imager from the depth origin, camera frame (m)
EXPOSURE = 0.010                # s (estimate; see above)
READOUT = 0.014                 # s (estimate; see above)
SAMPLE_DT = 0.002               # render the scene at most this often (s): one physics step
PX_STEP = 1.5                   # ... and often enough that nothing moves more than this between renders (px)
# sensor, in linear light (1.0 = full scale): σ² = SHOT·x + READ²
SHOT = 6e-4
READ = 0.0025
SHADING = 0.14                  # residual brightness fall-off at the corners after lens-shading correction
SHARPEN = 0.35                  # ISP unsharp-mask amount

_LIN = ((np.arange(256) / 255.0) ** 2.2).astype(np.float32)    # 8-bit render -> linear light


@dataclass
class Spec:
    width: int = WIDTH
    height: int = HEIGHT
    fps: int = FPS
    fx: float = FX
    exposure: float = EXPOSURE
    readout: float = READOUT
    sample_dt: float = SAMPLE_DT

    @property
    def vfov(self) -> float:
        return math.degrees(2 * math.atan((self.height / 2) / self.fx))

    def to_dict(self) -> dict:
        return {"model": "Intel RealSense D435 (colour stream)", "resolution": [self.width, self.height],
                "fps": self.fps, "fx_px": self.fx, "fy_px": self.fx,
                "fov_deg": [round(2 * math.degrees(math.atan(self.width / 2 / self.fx)), 1), round(self.vfov, 1)],
                "exposure_ms": round(self.exposure * 1000, 2), "rolling_shutter_readout_ms": round(self.readout * 1000, 2),
                "rgb_offset_from_depth_mm": [v * 1000 for v in RGB_OFFSET], "format": "YUYV 4:2:2"}


# --------------------------------------------------------------------------- rendering
class _Eye:
    """Renders the scene from the RGB imager (the camera object's pose, moved to the RGB lens, its FOV)."""

    def __init__(self, eng, camera: str, spec: Spec):
        from . import cameras, vision
        self.eng, self.spec = eng, spec
        m = eng.model
        self.cam = cameras.resolve(eng.cell, camera)
        self.cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, self.cam)
        if self.cid < 0:
            raise ValueError(f"Camera '{self.cam}' isn't in the simulation yet")
        self.w, self.h = min(spec.width, m.vis.global_.offwidth), min(spec.height, m.vis.global_.offheight)
        self.r = vision._renderer(m, self.w, self.h)

    def pose(self) -> tuple[np.ndarray, np.ndarray]:
        """World position and rotation (columns: image right, image up, backwards) of the RGB lens."""
        d = self.eng.data
        R = d.cam_xmat[self.cid].reshape(3, 3).copy()
        return d.cam_xpos[self.cid] + R @ np.asarray(RGB_OFFSET), R

    def render(self, segmentation: bool = False) -> np.ndarray:
        """The scene now, as 8-bit RGB (H, W, 3) from the RGB lens — or, with ``segmentation``, which object
        each pixel shows (H, W, 2: object id, object type), as MuJoCo's segmentation render gives it."""
        m, d = self.eng.model, self.eng.data
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        # move the camera to the RGB lens for this render: its WORLD position, which is what the renderer
        # reads (MuJoCo computes a fixed camera's world pose in mj_kinematics, so editing m.cam_pos after it
        # has no effect — that drew from the depth origin while pose() said the RGB lens: 15 mm apart)
        xpos0, fov0 = d.cam_xpos[self.cid].copy(), float(m.cam_fovy[self.cid])
        try:
            d.cam_xpos[self.cid] = xpos0 + d.cam_xmat[self.cid].reshape(3, 3) @ np.asarray(RGB_OFFSET)
            m.cam_fovy[self.cid] = self.spec.vfov
            if segmentation:
                self.r.enable_segmentation_rendering()
            try:
                self.r.update_scene(d, camera=self.cid)
                img = self.r.render().copy()
            finally:
                if segmentation:
                    self.r.disable_segmentation_rendering()
        finally:
            d.cam_xpos[self.cid] = xpos0
            m.cam_fovy[self.cid] = fov0
        return img

    def project(self, pts) -> tuple[np.ndarray, np.ndarray]:
        """Pixel (u, v) of world points in the colour image, and which are in front of the lens."""
        p0, R = self.pose()
        pc = (np.asarray(pts, float).reshape(-1, 3) - p0) @ R          # camera frame (looks along -z)
        z = -pc[:, 2]
        ok = z > 1e-3
        zs = np.where(ok, z, 1.0)
        u = self.w / 2 + self.spec.fx * pc[:, 0] / zs
        v = self.h / 2 - self.spec.fx * pc[:, 1] / zs
        return np.column_stack([u, v]), ok


# --------------------------------------------------------------------------- the sensor's frames
@dataclass
class _Exposing:
    index: int
    t0: float
    acc: np.ndarray
    wsum: np.ndarray


@dataclass
class ColorFrame:
    """One frame as it left the sensor (linear light, before the ISP)."""
    index: int
    t_start: float               # first row starts exposing (sim s)
    t_end: float                 # last row stops exposing
    raw: np.ndarray              # (H, W, 3) float32 linear
    _rgb: np.ndarray | None = field(default=None, repr=False)

    @property
    def timestamp(self) -> float:
        """The middle of the middle row's exposure (what RealSense reports as the frame's time)."""
        return 0.5 * (self.t_start + self.t_end)

    def rgb(self) -> np.ndarray:
        """The picture as the host receives it (8-bit RGB, decoded from YUYV)."""
        if self._rgb is None:
            self._rgb = isp(self.raw, self.index)
        return self._rgb


class D435Color:
    """The D435's colour stream while a run plays: call :meth:`on_step` before every physics step."""

    def __init__(self, eng, camera: str, spec: Spec | None = None, keep: int = 2):
        self.spec = spec or Spec()
        self.eye = _Eye(eng, camera, self.spec)
        self.eng = eng
        self.camera = camera
        self._period = 1.0 / self.spec.fps
        t = eng.time
        self._next_start = math.ceil(t / self._period - 1e-9) * self._period
        self._next_sample = t
        self._held: tuple[float, np.ndarray, float] | None = None    # last render: (its time, image, valid from)
        self._exposing: list[_Exposing] = []
        self._k = int(round(self._next_start / self._period))
        self.frames: list[ColorFrame] = []
        self.keep = keep
        self.count = 0
        self.renders = 0
        H = self.eye.h
        self._row_t = np.arange(H) / H * self.spec.readout              # row start offsets (s)
        # how fast things move across the picture decides how often the scene is rendered
        # (the 8 corners of every visible geom's bounding box, in the geom's frame: their real motion is it)
        m = eng.model
        self._geoms = np.flatnonzero((m.geom_rgba[:, 3] > 0) & (m.geom_bodyid > 0))
        a = m.geom_aabb[self._geoms]                                     # centre (3), half-size (3)
        sg = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
        self._corners = a[:, None, :3] + a[:, None, 3:] * sg[None]       # (g, 8, 3)
        self._prev: tuple[float, np.ndarray] | None = None
        self.px_speed = 0.0

    @property
    def latest(self) -> ColorFrame | None:
        return self.frames[-1] if self.frames else None

    def _motion(self, t: float) -> None:
        """The fastest image motion of anything in view (px/s): how far the corners of every geom's box moved
        across the picture since the last physics step."""
        d = self.eng.data
        g = self._geoms
        Rg = d.geom_xmat[g].reshape(-1, 3, 3)
        x = d.geom_xpos[g][:, None, :] + np.einsum("gij,gkj->gki", Rg, self._corners)    # (g, 8, 3) world
        p0, R = self.eye.pose()
        pc = (x.reshape(-1, 3) - p0) @ R
        z = -pc[:, 2]
        fx, W, H = self.spec.fx, self.eye.w, self.eye.h
        zz = np.maximum(z, 0.05)
        uv = np.column_stack([pc[:, 0] * fx / zz, pc[:, 1] * fx / zz])
        prev, self._prev = self._prev, (t, uv)
        if prev is None or t - prev[0] <= 1e-9:
            return
        seen = (z > 0.05) & (np.abs(uv[:, 0]) < W / 2 + 20) & (np.abs(uv[:, 1]) < H / 2 + 20)
        sp = np.linalg.norm(uv - prev[1], axis=1) / (t - prev[0])
        self.px_speed = float(sp[seen].max()) if seen.any() else 0.0

    def _credit(self, img: np.ndarray, a: float, b: float) -> None:
        """Light from ``img`` (linear), held over sim time [a, b), into every row exposing then."""
        E = self.spec.exposure
        for f in self._exposing:
            s = f.t0 + self._row_t                             # row r exposes over [s_r, s_r + exposure]
            w = np.clip(np.minimum(b, s + E) - np.maximum(a, s), 0.0, None).astype(np.float32)
            rows = np.flatnonzero(w > 0)
            if not len(rows):
                continue
            r0, r1 = rows[0], rows[-1] + 1
            f.acc[r0:r1] += img[r0:r1] * w[r0:r1, None, None]
            f.wsum[r0:r1] += w[r0:r1]

    def on_step(self, t: float) -> None:
        sp = self.spec
        while t >= self._next_start - 1e-9:                   # a new frame starts exposing
            H, W = self.eye.h, self.eye.w
            self._exposing.append(_Exposing(self._k, self._next_start, np.zeros((H, W, 3), np.float32),
                                            np.zeros(H, np.float32)))
            self._k += 1
            self._next_start += self._period
        self._motion(t)
        if t < self._next_sample - 1e-9:
            return
        # a render now: each render stands for the scene from halfway since the last one to halfway to the next
        img = _LIN[self.eye.render()]
        self.renders += 1
        if self._held is None:
            b = t
        else:
            tp, imgp, a = self._held
            b = 0.5 * (tp + t)
            self._credit(imgp, a, b)
        self._held = (t, img, b)
        # next render: soon enough that nothing in view moves more than PX_STEP pixels in between (a still
        # scene: once a frame — exact, since nothing changes during the exposure)
        dt = PX_STEP / self.px_speed if self.px_speed > 1e-6 else self._period
        self._next_sample = t + float(np.clip(dt, sp.sample_dt, self._period)) - 1e-9
        # frames whose last row has stopped exposing (as far as light has been credited) are done
        end = sp.readout + sp.exposure
        while self._exposing and b >= self._exposing[0].t0 + end - 1e-9:
            f = self._exposing.pop(0)
            good = np.flatnonzero(f.wsum > 0)
            if not len(good):
                continue
            # every row takes its own exposure; a row no sample reached (rare) takes its nearest neighbour's
            rows = np.arange(len(f.wsum))
            near = good[np.abs(rows[:, None] - good[None, :]).argmin(1)] if len(good) < len(rows) else rows
            raw = f.acc[near] / f.wsum[near][:, None, None]
            self.frames.append(ColorFrame(f.index, f.t0, f.t0 + end, raw))
            self.count += 1
            del self.frames[:-self.keep]


def still(eng, camera: str, spec: Spec | None = None, index: int = 0) -> ColorFrame:
    """One D435 colour frame of the scene as it stands (nothing moving: no shutter or blur effects)."""
    spec = spec or Spec()
    eye = _Eye(eng, camera, spec)
    raw = _LIN[eye.render()]
    t = eng.time
    return ColorFrame(index, t, t + spec.readout + spec.exposure, raw)


# --------------------------------------------------------------------------- image pipeline
_CONSTS: dict = {}
_GAMMA = (np.linspace(0.0, 1.0, 4096) ** (1 / 2.2)).astype(np.float32)     # linear (12 bit) -> encoded


def _consts(H: int, W: int) -> dict:
    c = _CONSTS.get((H, W))
    if c is None:
        yy, xx = np.mgrid[0:H, 0:W]
        ch = np.where((yy % 2 == 0) & (xx % 2 == 0), 0, np.where((yy % 2 == 1) & (xx % 2 == 1), 2, 1))
        r2 = ((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / ((W / 2) ** 2 + (H / 2) ** 2)
        c = _CONSTS[(H, W)] = {"ch": ch[..., None], "masks": [(ch == k).astype(np.float32) for k in range(3)],
                               "shade": (1.0 - SHADING * r2).astype(np.float32)}
    return c


def _nb(P: np.ndarray, H: int, W: int):
    """Neighbour views of a plane padded by one pixel: (4 edge neighbours sum, 4 diagonal neighbours sum)."""
    edge = P[0:H, 1:W + 1] + P[2:H + 2, 1:W + 1] + P[1:H + 1, 0:W] + P[1:H + 1, 2:W + 2]
    diag = P[0:H, 0:W] + P[0:H, 2:W + 2] + P[2:H + 2, 0:W] + P[2:H + 2, 2:W + 2]
    return edge, diag


def _demosaic(mosaic: np.ndarray) -> np.ndarray:
    """Bilinear demosaic of an RGGB Bayer mosaic (H, W) -> (H, W, 3)."""
    H, W = mosaic.shape
    c = _consts(H, W)
    out = np.empty((H, W, 3), np.float32)
    for k in range(3):
        plane = mosaic * c["masks"][k]
        P = np.pad(plane, 1, mode="reflect")          # reflect keeps the 2 × 2 pattern's parity at the edges
        edge, diag = _nb(P, H, W)
        out[..., k] = plane + 0.25 * edge if k == 1 else plane + 0.5 * edge + 0.25 * diag
    return out


def isp(raw: np.ndarray, index: int = 0) -> np.ndarray:
    """Linear sensor image -> the 8-bit RGB the host gets (after YUYV)."""
    H, W, _ = raw.shape
    c = _consts(H, W)
    rng = np.random.default_rng([435, int(index) % 2 ** 32])     # any int (negative: frames outside the stream)
    # each photosite sees one colour through the Bayer filter ...
    m = np.take_along_axis(raw, c["ch"], axis=2)[..., 0] * c["shade"]     # ... dimmer towards the corners
    # photon (shot) and read noise, per photosite
    m += rng.standard_normal((H, W), dtype=np.float32) * np.sqrt(SHOT * np.clip(m, 0.0, None) + READ ** 2)
    x = _demosaic(np.clip(m, 0.0, 1.0))
    # gamma, then sharpening of the luma on the encoded image (as an ISP does)
    g = _GAMMA[(np.clip(x, 0.0, 1.0) * 4095).astype(np.int16)]
    y = g @ np.array([0.299, 0.587, 0.114], np.float32)
    edge, diag = _nb(np.pad(y, 1, mode="edge"), H, W)
    blur = 0.25 * y + 0.125 * edge + 0.0625 * diag                    # 3 × 3 binomial
    g += (SHARPEN * (y - blur))[..., None]
    return _yuyv_roundtrip(np.clip(g * 255.0 + 0.5, 0, 255).astype(np.uint8))


def _yuyv_roundtrip(rgb: np.ndarray) -> np.ndarray:
    """RGB -> YUYV 4:2:2 (BT.601, studio range, as the camera sends it) -> RGB, as the host decodes it."""
    H, W = rgb.shape[:2]
    W2 = W - W % 2
    ycc = (rgb.reshape(-1, 3).astype(np.float32) @ _TO_YCC.T).reshape(H, W, 3)
    ycc += _YCC_OFF
    # two neighbouring pixels share one Cb and one Cr sample (Y0 Cb Y1 Cr)
    pair = 0.5 * (ycc[:, 0:W2:2, 1:] + ycc[:, 1:W2:2, 1:])
    ycc[:, 0:W2:2, 1:] = pair
    ycc[:, 1:W2:2, 1:] = pair
    np.rint(ycc, out=ycc)
    np.clip(ycc, 0, 255, out=ycc)
    ycc -= _YCC_OFF
    out = (ycc.reshape(-1, 3) @ _FROM_YCC.T).reshape(H, W, 3)
    out += 0.5
    return np.clip(out, 0, 255).astype(np.uint8)


_TO_YCC = np.array([[65.481, 128.553, 24.966], [-37.797, -74.203, 112.0], [112.0, -93.786, -18.214]],
                   np.float32) / 255
_FROM_YCC = np.linalg.inv(_TO_YCC).astype(np.float32)
_YCC_OFF = np.array([16.0, 128.0, 128.0], np.float32)
