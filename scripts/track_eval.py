"""
Run moving-part scenes headless and report how they went (PLAN §19).

    .venv/Scripts/python.exe scripts/track_eval.py --motion fall --seeds 0-4 [--count 4] [--video] [--out DIR]

For every seed it writes ``<out>/<motion>_<seed>.json`` (the result: what happened to every
part, estimate errors at commit / grasp, tracking error statistics) and, with ``--video``, an
mp4 from a side view with the robot's status and the tracking camera's detections inset,
plus a few PNG stills. A summary of all seeds goes to ``<out>/summary_<motion>.json`` and stdout.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from cellsim.sim import tracking as TR  # noqa: E402


def _seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


class Recorder:
    """Side-view video with the status line and the depth camera's view inset."""

    def __init__(self, path: str, fps: int = 30, size=(800, 600)):
        import av
        self.path, self.fps, self.size = path, fps, size
        self.c = av.open(path, "w")
        self.s = self.c.add_stream("libx264", rate=fps)
        self.s.width, self.s.height, self.s.pix_fmt = size[0], size[1], "yuv420p"
        self.next_t = 0.0
        self.r = None
        self.stills: list[Image.Image] = []

    def __call__(self, ep: TR.Episode) -> None:
        eng = ep.eng
        if eng.time < self.next_t - 1e-9:
            return
        self.next_t += 1.0 / self.fps
        m, d = eng.model, eng.data
        if self.r is None:
            self.r = mujoco.Renderer(m, self.size[1], self.size[0])
            self.cam = mujoco.MjvCamera()
            c = np.array(ep.task["zone"]["centre"])
            self.cam.lookat[:] = [c[0] * 0.6, c[1] * 0.5 - 0.2, 0.8]
            self.cam.distance, self.cam.azimuth, self.cam.elevation = 3.4, -140.0, -18.0
        self.r.update_scene(d, camera=self.cam)
        img = Image.fromarray(self.r.render())
        dr = ImageDraw.Draw(img)
        dr.rectangle([0, 0, self.size[0], 26], fill=(20, 22, 26))
        n_ok = sum(p.outcome == "placed" for p in ep.result.parts)
        dr.text((8, 7), f"t={eng.time:5.2f}s  {ep.status}  placed {n_ok}/{len(ep.result.parts)}", fill=(240, 240, 240))
        # depth camera's foreground + tracks inset
        if ep.percep.last_fg is not None:
            fg = ep.percep.last_fg
            inset = np.zeros((*fg.shape, 3), np.uint8)
            dep = ep.percep.last_depth
            if dep is None:                            # colour sensing: the colour image, dimmed
                inset[...] = (np.clip(ep.percep.last_image, 0, 1) * 160).astype(np.uint8)
            else:
                fin = np.isfinite(dep)
                dn = np.clip((dep - np.nanmin(dep[fin])) / max(1e-6, np.ptp(dep[fin])), 0, 1)
                inset[...] = (255 * (1 - dn))[..., None].astype(np.uint8) // 2
            inset[fg] = [60, 220, 120]
            ii = Image.fromarray(inset).resize((240, 180))
            di = ImageDraw.Draw(ii)
            sx, sy = 240 / fg.shape[1], 180 / fg.shape[0]
            from cellsim.sim import vision
            for tr in ep.tracker.tracks:
                p, v = tr.state_at(eng.time)
                if hasattr(ep.percep, "eye"):          # colour: the D435 colour lens
                    px, ok = ep.percep.project([p, p + v * 0.2])
                else:
                    px, ok = vision.project(eng, ep.percep.cam, [p, p + v * 0.2], fg.shape[1], fg.shape[0])
                if ok[0]:
                    u, w = px[0, 0] * sx, px[0, 1] * sy
                    col = (255, 200, 40) if tr.converged else (200, 200, 200)
                    di.ellipse([u - 4, w - 4, u + 4, w + 4], outline=col)
                    if ok[1]:
                        di.line([u, w, px[1, 0] * sx, px[1, 1] * sy], fill=col)
            img.paste(ii, (self.size[0] - 248, 34))
        fr = __import__("av").VideoFrame.from_image(img)
        for pk in self.s.encode(fr):
            self.c.mux(pk)
        if int(eng.time * self.fps) % (self.fps * 3) == 0:
            self.stills.append(img.copy())

    def close(self):
        for pk in self.s.encode():
            self.c.mux(pk)
        self.c.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", default="belt", choices=TR.MOTIONS)
    ap.add_argument("--seeds", default="0-2")
    ap.add_argument("--count", type=int, default=None)
    ap.add_argument("--noise", type=float, default=1.5, help="depth noise (mm)")
    ap.add_argument("--camera", default="overhead", choices=("overhead", "base"),
                    help="tracking camera: on a gantry overhead, or on a mast fixed to the robot base")
    ap.add_argument("--rolling", default="ball", choices=("ball", "bottle"),
                    help="roll: what is rolled along the table")
    ap.add_argument("--sensing", default="depth", choices=TR.SENSING,
                    help="locate the parts from the camera's depth image, or its colour image alone")
    ap.add_argument("--color-source", default="sharp", choices=TR.COLOR_SOURCES,
                    help="colour sensing: sharp frames, or the full emulated D435 colour stream (slower)")
    ap.add_argument("--tilt", type=float, default=0.0,
                    help="roll: the rolling table slopes across by this much (deg, max 0.9; + = down away from the "
                         "robot): the balls curve")
    ap.add_argument("--rail", action="store_true", help="roll: a rail on the far edge; balls bounce off it")
    ap.add_argument("--roll-speed", type=float, default=None, help="roll: launch speed (m/s; default random)")
    ap.add_argument("--roll-decel", type=float, default=None,
                    help="roll: deceleration on a level table (m/s²; default random)")
    ap.add_argument("--roll-distance", type=float, default=None,
                    help="roll: how far each part rolls before stopping (m; default random). At most two of the three")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.environ.get("TEMP", "."), "cellsim_track_eval"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for seed in _seeds(a.seeds):
        t0 = time.perf_counter()
        sc = TR.build(seed, a.motion, a.count, a.camera, a.rolling, a.sensing, a.color_source, a.tilt, a.rail,
                      roll_speed=a.roll_speed, roll_decel=a.roll_decel, roll_distance=a.roll_distance)
        tag = (f"{a.motion}_{a.rolling + '_' if a.motion == 'roll' else ''}{a.camera}"
               f"{'_color_' + a.color_source if a.sensing == 'color' else ''}"
               f"{f'_tilt{a.tilt:g}' if a.tilt else ''}{'_rail' if a.rail else ''}"
               f"{f'_v{a.roll_speed:g}' if a.roll_speed is not None else ''}"
               f"{f'_a{a.roll_decel:g}' if a.roll_decel is not None else ''}"
               f"{f'_d{a.roll_distance:g}' if a.roll_distance is not None else ''}")
        rec = Recorder(os.path.join(a.out, f"{tag}_{seed}.mp4")) if a.video else None
        ep = TR.Episode(sc, noise_mm=a.noise, on_frame=None)
        if rec is not None:
            orig = ep._control

            def ctl(eng, orig=orig, rec=rec, ep=ep):
                orig(eng)
                rec(ep)
            ep._control = ctl
        try:
            res = ep.run()
            d = res.to_dict()
        except Exception as e:                         # report, don't stop the batch
            import traceback
            d = {"seed": seed, "motion": a.motion, "error": f"{type(e).__name__}: {e}",
                 "trace": traceback.format_exc()[-2000:]}
        finally:
            if rec is not None:
                rec.close()
                for i, im in enumerate(rec.stills[:8]):
                    im.save(os.path.join(a.out, f"{tag}_{seed}_still{i}.png"))
        d["wall_total_s"] = round(time.perf_counter() - t0, 1)
        with open(os.path.join(a.out, f"{tag}_{seed}.json"), "w") as f:
            json.dump(d, f, indent=1)
        rows.append(d)
        print(json.dumps({k: d.get(k) for k in ("seed", "placed", "parts", "outcomes", "error", "wall_total_s")}),
              flush=True)
    ok = [r for r in rows if "error" not in r]
    summ = {"motion": a.motion, "tilt": a.tilt, "rail": a.rail, "roll_speed": a.roll_speed,
            "roll_decel": a.roll_decel, "roll_distance": a.roll_distance, "sensing": a.sensing, "color_source": a.color_source, "camera": a.camera,
            "seeds": len(rows), "errors": len(rows) - len(ok),
            "placed": sum(r["placed"] for r in ok), "parts": sum(r["parts"] for r in ok)}
    outc: dict[str, int] = {}
    for r in ok:
        for k, v in r["outcomes"].items():
            outc[k] = outc.get(k, 0) + v
    summ["outcomes"] = outc
    for key in ("pos_mm", "vel_mm_s", "yaw_deg", "spin_deg_s"):
        meds = [r["tracking"][key]["median"] for r in ok if key in r.get("tracking", {})]
        if meds:
            summ[f"tracking_{key}_median"] = round(float(np.median(meds)), 2)
    with open(os.path.join(a.out, f"summary_{tag}.json"), "w") as f:
        json.dump(summ, f, indent=1)
    print("SUMMARY", json.dumps(summ))


if __name__ == "__main__":
    main()
