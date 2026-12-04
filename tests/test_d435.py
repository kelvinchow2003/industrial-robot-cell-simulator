"""The D435 colour-stream emulation (sim/d435.py)."""
import math
from pathlib import Path

import numpy as np
import pytest

from cellsim.session import Session
from cellsim.sim import d435, tracking
from cellsim.sim.cell import Cell

# (rolling balls, base camera: a moving-parts run that sets up in about a second)
CELL = Path(__file__).resolve().parents[1] / "demo_ai" / "rolling_ball_base_camera.cell"


def _live():
    s = Session(Cell.load(str(CELL)))
    return s, tracking.Live(s, *s.track_card())


def test_spec_matches_the_datasheet():
    sp = d435.Spec()
    assert (sp.width, sp.height, sp.fps) == (960, 540, 60)
    h, v = sp.to_dict()["fov_deg"]
    assert abs(h - 69) < 1.5 and abs(v - 42) < 1.0          # D435 colour FOV: 69° × 42° (± 1°)


def test_yuyv_shares_chroma_between_pixel_pairs_and_keeps_grey():
    rng = np.random.default_rng(0)
    rgb = rng.integers(90, 166, (4, 8, 3), dtype=np.uint8)     # (in gamut after sharing: no clipping)
    out = d435._yuyv_roundtrip(rgb).astype(float)
    # two pixels of a pair differ only in brightness: their colour-difference signals match
    cb = -0.1687 * out[..., 0] - 0.3313 * out[..., 1] + 0.5 * out[..., 2]
    assert np.abs(cb[:, 0::2] - cb[:, 1::2]).max() < 2.5
    grey = np.full((2, 4, 3), 128, np.uint8)
    assert np.abs(d435._yuyv_roundtrip(grey).astype(int) - 128).max() <= 1


def test_demosaic_of_a_flat_colour_is_flat():
    raw = np.empty((8, 10, 3), np.float32)
    raw[...] = [0.2, 0.5, 0.7]
    c = d435._consts(8, 10)
    mosaic = np.take_along_axis(raw, c["ch"], axis=2)[..., 0]
    assert np.allclose(d435._demosaic(mosaic), raw, atol=1e-6)


def test_still_is_the_colour_stream_size():
    s, live = _live()
    fr = d435.still(live.ep.eng, live.ep.task["camera"])
    img = fr.rgb()
    assert img.shape == (540, 960, 3) and img.dtype == np.uint8
    assert 30 < img.mean() < 240                              # a real picture, not black or blown out


def test_render_is_taken_from_where_pose_and_project_say():
    """The picture comes from the RGB lens (15 mm from the depth origin) — the same pose project() uses to
    turn pixels into rays. (It once rendered from the depth origin: every colour fix was 15 mm off.)"""
    s, live = _live()
    eye = d435._Eye(live.ep.eng, live.ep.task["camera"], d435.Spec())
    eye.render()
    gl = eye.r.scene.camera
    used = 0.5 * (np.asarray(gl[0].pos) + np.asarray(gl[1].pos))
    p0, R = eye.pose()
    assert np.linalg.norm(used - p0) < 1e-5
    assert np.allclose(np.asarray(gl[0].forward), -R[:, 2], atol=1e-5)
    d = live.ep.eng.data
    assert abs(np.linalg.norm(p0 - d.cam_xpos[eye.cid]) - 0.015) < 1e-9      # and the camera is put back


def test_rolling_shutter_and_motion_blur_of_a_moving_bar():
    """A bright bar moving right at v px/s: the bottom row (read out last) sees it v·readout further on,
    and each row smears it over v·exposure."""
    s, live = _live()
    cs = d435.D435Color(live.ep.eng, live.ep.task["camera"])
    H, W = cs.eye.h, cs.eye.w
    v = 2000.0                                                 # px/s
    clock = {"t": 0.0}

    def render():
        img = np.zeros((H, W, 3), np.uint8)
        x = int(round(100 + v * clock["t"]))
        img[:, x:x + 4] = 255
        return img

    cs.eye.render = render
    cs._motion = lambda t: setattr(cs, "px_speed", v)          # → a render every 2 ms (one physics step)
    t = 0.0
    while cs.count < 3:
        clock["t"] = t
        cs.on_step(t)
        t = round(t + 0.002, 6)
    fr = cs.frames[-1]
    lum = fr.raw[..., 0]

    def centre(row):
        w = lum[row]
        return float((w * np.arange(W)).sum() / w.sum())

    top, bottom = centre(0), centre(H - 1)
    # row r starts exposing at t0 + r/H·readout and integrates for the exposure: its centre is the bar's
    # position at the middle of that window
    exp_top = 100 + v * (fr.t_start + cs.spec.exposure / 2) + 2
    exp_bot = 100 + v * (fr.t_start + (H - 1) / H * cs.spec.readout + cs.spec.exposure / 2) + 2
    assert abs(top - exp_top) < 3 and abs(bottom - exp_bot) < 3
    assert abs((bottom - top) - v * cs.spec.readout) < 3      # the shear: 28 px at 2000 px/s
    smear = int((lum[H // 2] > 0.01).sum())
    assert abs(smear - (v * cs.spec.exposure + 4)) <= 6       # the blur: 20 px + the bar's 4 px


def test_stream_runs_at_60_fps_and_never_changes_the_run():
    def run(with_cam):
        s, live = _live()
        if with_cam:
            live.ep.color = d435.D435Color(live.ep.eng, live.ep.task["camera"])
        while live.t < 0.5:
            live.tick(0.1)
        return live
    a, b = run(False), run(True)
    assert np.array_equal(a.ep.eng.data.qpos, b.ep.eng.data.qpos)
    cs = b.ep.color
    assert abs(cs.count - 0.5 * 60) <= 2
    f1, f2 = cs.frames[-2], cs.frames[-1]
    assert f2.index == f1.index + 1 and math.isclose(f2.t_start - f1.t_start, 1 / 60, abs_tol=1e-6)
    assert cs.latest.rgb().shape == (540, 960, 3)


def test_d435_image_over_the_api():
    from cellsim.api.backends import HeadlessBackend
    b = HeadlessBackend()
    b.call("execute", {"command": "random_scene", "args": {"template": "moving", "seed": 3, "family": "roll",
                                                           "rolling": "bottle"}})
    res = b.call("get_d435_image", {})
    assert res["png_base64"] and res["mode"] == "still" and res["sensor"]["fps"] == 60
    with pytest.raises(Exception):
        HeadlessBackend().call("get_d435_image", {})              # an empty cell has no tracking camera
