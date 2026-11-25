"""
Expert demonstrations and LeRobot datasets (PLAN §4.9, Phase 6b).

* :func:`record` plays one random scene (``scenes.build``) with the normal planner
  as the **teacher**, in contact grasp mode, and records it at a fixed rate:
  every camera's colour image, the arm's joints + gripper (``observation.state``)
  and what the teacher commands next (``action``). Physics decides whether the
  grasp held: the episode's **outcome** is ``success``, ``missed`` (the grip never
  took hold), ``dropped`` (it slipped on the way) or ``misplaced`` (it landed off
  the target). Failures are kept as negative examples unless asked not to.
* :func:`generate` records many episodes — in several worker processes — and
  writes a dataset in the **LeRobot v2.1** format, so open-source trainers (ACT,
  Diffusion Policy, SmolVLA…) read it directly::

      <name>/meta/info.json · episodes.jsonl · episodes_stats.jsonl · tasks.jsonl
      <name>/data/chunk-000/episode_000000.parquet
      <name>/videos/chunk-000/observation.images.top/episode_000000.mp4   (AV1, like LeRobot)

  (LeRobot's own converter upgrades it to v3.0 if a trainer wants that.)
* :func:`list_datasets`, :func:`load`, :func:`episode_frames` and
  :func:`delete_episode` serve the Data browser and MCP.

Datasets live in ``%APPDATA%/CellSim/datasets``. No Qt here.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import scenes

FORMAT = "v2.1"
CHUNK = 1000
DEFAULT_FPS = 10
DEFAULT_SIZE = (320, 240)
SETTLE_S = 0.6                       # keep recording this long after the program ends
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
STATE_NAMES = [*JOINTS, "gripper"]   # gripper: 0 = open, 1 = closed / vacuum on
CAMERAS = ("top", "wrist")
OUTCOMES = ("success", "missed", "dropped", "misplaced", "incomplete")


def root() -> Path:
    return Path(os.environ.get("APPDATA") or Path.home() / ".config") / "CellSim" / "datasets"


def check_name(name: str) -> str:
    name = (name or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _.\-]{0,63}", name):
        raise ValueError("Name a dataset with letters, digits, spaces, '-', '_' or '.' (up to 64 characters)")
    return name


def path_of(name: str) -> Path:
    return root() / check_name(name)


# --------------------------------------------------------------------------- one episode
@dataclass
class Episode:
    task: dict
    outcome: str = "success"
    why: str = ""
    fps: int = DEFAULT_FPS
    state: np.ndarray = field(default_factory=lambda: np.zeros((0, 7), np.float32))
    action: np.ndarray = field(default_factory=lambda: np.zeros((0, 7), np.float32))
    videos: dict[str, str] = field(default_factory=dict)        # camera -> mp4 path (temporary)
    image_stats: dict[str, dict] = field(default_factory=dict)
    peak_load_pct: int | None = None
    seconds: float = 0.0
    #: where things are in each camera's first frame, as fractions of the image (u right, v down):
    #: {"top": {"pick": [u, v], "pick_visible": bool, "place": …, "parts": {id: [u, v]}}}
    labels: dict = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.state)

    @property
    def success(self) -> bool:
        return self.outcome == "success"


class Skip(Exception):
    """This scene can't make an episode (the planner can't reach it)."""


def gripper_closed(engine, rid: str) -> float:
    """How closed the gripper is: 0 open … 1 closed (vacuum: 1 while sucking)."""
    import mujoco
    gr = engine._grip.get(rid)
    if gr is None:
        return 0.0
    g = gr["build"].spec
    if g.type == "vacuum":
        return 1.0 if rid in engine._suck else 0.0
    if len(gr["finger_q"]):
        return float(np.clip(1.0 - 2.0 * np.mean(engine.data.qpos[gr["finger_q"]]) / g.stroke, 0.0, 1.0))
    if gr["robotiq"] is not None:
        m = engine.model
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{rid}/2f85/right_driver_joint")
        if j >= 0:
            lo, hi = m.jnt_range[j]
            return float(np.clip((engine.data.qpos[m.jnt_qposadr[j]] - lo) / max(hi - lo, 1e-6), 0.0, 1.0))
        return float(engine.data.ctrl[gr["robotiq"]] / 255.0)
    return 0.0


def _grip_command(plan, clock: float) -> float:
    on = 0.0
    for te, kind, *_ in plan.events:
        if te > clock + 1e-9:
            break
        if kind == "grip":
            on = 1.0
        elif kind == "release":
            on = 0.0
    return on


class _VideoOut:
    """AV1 (SVT-AV1) mp4, yuv420p — what LeRobot writes and decodes."""

    def __init__(self, path: str, w: int, h: int, fps: int):
        import av
        self.c = av.open(path, "w")
        try:
            self.s = self.c.add_stream("libsvtav1", rate=fps, options={"preset": "10", "crf": "32", "g": "2"})
            self.codec = "av1"
        except Exception:                                   # no AV1 encoder in this build: H.264
            self.s = self.c.add_stream("libx264", rate=fps, options={"crf": "23", "g": "2"})
            self.codec = "h264"
        self.s.width, self.s.height, self.s.pix_fmt = w, h, "yuv420p"
        self.sums = np.zeros(3)
        self.sq = np.zeros(3)
        self.lo = np.full(3, 255.0)
        self.hi = np.zeros(3)
        self.n = 0

    def write(self, rgb: np.ndarray) -> None:
        import av
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
        for pkt in self.s.encode(frame):
            self.c.mux(pkt)
        if self.n % 5 == 0:                                 # image stats from every 5th frame
            px = rgb.reshape(-1, 3)[::7].astype(np.float64)
            self.sums += px.mean(0)
            self.sq += (px ** 2).mean(0)
            self.lo = np.minimum(self.lo, px.min(0))
            self.hi = np.maximum(self.hi, px.max(0))
        self.n += 1

    def close(self) -> dict:
        for pkt in self.s.encode():
            self.c.mux(pkt)
        self.c.close()
        k = max(1, math.ceil(self.n / 5))
        mean = self.sums / k
        std = np.sqrt(np.maximum(self.sq / k - mean ** 2, 0.0))
        col = lambda v: [[[float(x) / 255.0]] for x in v]      # noqa: E731  (3, 1, 1) like LeRobot
        return {"min": col(self.lo), "max": col(self.hi), "mean": col(mean), "std": col(std), "count": [self.n],
                "codec": self.codec}


def record(template: str = "pick_place", seed: int = 0, family: str = "mixed", grasp_noise_mm: float = 0.0,
           fps: int = DEFAULT_FPS, size: tuple[int, int] = DEFAULT_SIZE, cameras: tuple[str, ...] = CAMERAS,
           out_dir: str | None = None) -> Episode:
    """Build the scene for ``seed``, let the teacher (planner) do it in contact mode and record it.
    Raises :class:`Skip` when the planner can't do this scene at all."""
    import mujoco

    from ..session import Session
    from . import snapping
    if template == "moving":
        raise ValueError("Moving-part scenes aren't recorded as datasets yet — run them with run_program, or "
                         "scripts/track_eval.py for many seeds")
    if template == "depalletize":                       # a closed-loop episode of its own (sim/depal.py)
        from . import depal
        return depal.record(seed, fps, size, cameras, out_dir)
    t_wall = time.perf_counter()
    sc = scenes.build(template, seed, family, grasp_noise_mm)
    task, rid = sc.task, sc.task["robot"]
    s = Session(sc.cell)
    plan = s.plan(rid)
    if plan is None or plan.level == "bad":
        bad = next((sp for sp in (plan.steps if plan else []) if sp.level == "bad"), None)
        raise Skip(bad.reason if bad else "no plan")
    eng = s.engine
    w, h = int(size[0]) // 2 * 2, int(size[1]) // 2 * 2
    names = {"top": f"{task['camera']}/cam", "wrist": f"{rid}/wrist_cam"}
    cams = [c for c in cameras if c in names]
    out_dir = out_dir or tempfile.mkdtemp(prefix="cellsim_ep_")
    vids = {c: _VideoOut(os.path.join(out_dir, f"{template}_{seed}_{c}.mp4"), w, h, fps) for c in cams}
    renderer = mujoco.Renderer(eng.model, h, w)
    s.start_run()
    run = s.runner
    dt = 1.0 / fps
    mujoco.mj_forward(eng.model, eng.data)
    labels = _labels(eng, sc, {c: names[c] for c in cams if c == "top"}, w, h)
    states, cmds = [], []
    try:
        while True:
            mujoco.mj_forward(eng.model, eng.data)
            for c in cams:
                renderer.update_scene(eng.data, camera=names[c])
                vids[c].write(renderer.render())
            states.append([*eng.robot_joints(rid), gripper_closed(eng, rid)])
            cmds.append(_grip_command(plan, run.clock(rid)))
            if run.t >= run.duration + SETTLE_S:
                break
            eng.step(dt, control=run)
    finally:
        renderer.close()
        stats = {c: v.close() for c, v in vids.items()}
    state = np.asarray(states, np.float32)
    # the teacher's action at frame i = where it puts the arm at frame i+1, and its gripper command then
    action = np.concatenate([state[1:, :6], np.asarray(cmds[1:], np.float32)[:, None]], axis=1)
    action = np.concatenate([action, action[-1:]], axis=0)
    # what physics made of it
    rep = s.report()
    ev = rep["events"]
    part, tgt = task["part"], s.cell.get(task["target"])
    pos, _ = eng.object_world_pose(part)
    on_target = snapping.contains(tgt, pos, margin=0.0) and abs(pos[2] - snapping.top_z(tgt)) < 0.03
    kinds = [e["event"] for e in ev]
    outcome, why = "success", ""
    if "missed" in kinds:
        outcome, why = "missed", next(e.get("why", "") for e in ev if e["event"] == "missed")
    elif "dropped" in kinds:
        outcome, why = "dropped", next(e.get("why", "") for e in ev if e["event"] == "dropped")
    elif not on_target:
        outcome, why = "misplaced", "The part didn't end up on the target"
    loads = [e["grip_load_pct"] for e in ev if e.get("grip_load_pct") is not None]
    return Episode(task, outcome, why, fps, state, action,
                   {c: os.path.join(out_dir, f"{template}_{seed}_{c}.mp4") for c in cams},
                   stats,
                   max(loads) if loads else None, time.perf_counter() - t_wall, labels)


def _labels(eng, sc, cams: dict[str, str], w: int, h: int) -> dict:
    """Where the part to pick, the place spot and every part are in each camera's first frame."""
    import mujoco

    from . import grippers as G
    from . import program as P
    from . import vision
    cell, task = sc.cell, sc.task
    g = G.of_robot(cell.get(task["robot"]).params)

    def grasp_world(pid: str) -> np.ndarray:
        pos, quat = eng.object_world_pose(pid)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, quat)
        return pos + R.reshape(3, 3) @ np.asarray(G.grasp_point(g, cell.get(pid)), float)

    place = P.step_world(cell, cell.programs[task["robot"]]["steps"][4])[:3, 3]
    pts = [grasp_world(task["part"]), place] + [grasp_world(p) for p in task["parts"]]
    out = {}
    for key, cam in cams.items():
        px, ok = vision.project(eng, cam, pts, w, h)
        uv = [[round(float(x) / w, 4), round(float(y) / h, 4)] for x, y in px]
        out[key] = {"pick": uv[0], "pick_visible": bool(ok[0]), "place": uv[1], "place_visible": bool(ok[1]),
                    "parts": {p: uv[2 + i] for i, p in enumerate(task["parts"]) if ok[2 + i]}}
    return out


def _record_job(args: dict) -> dict:
    """Worker-process entry point: an episode as plain data (or why it was skipped)."""
    try:
        ep = record(**args)
    except Skip as e:
        return {"skipped": str(e), "seed": args["seed"]}
    return {"episode": ep}


# --------------------------------------------------------------------------- the dataset writer
def _features(fps: int, w: int, h: int, cams, codec: str) -> dict:
    vid = {"dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channels"],
           "info": {"video.height": h, "video.width": w, "video.codec": codec, "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False, "video.fps": fps, "video.channels": 3, "has_audio": False}}
    f = {f"observation.images.{c}": dict(vid) for c in cams}
    f.update({
        "observation.state": {"dtype": "float32", "shape": [7], "names": STATE_NAMES},
        "action": {"dtype": "float32", "shape": [7], "names": STATE_NAMES},
        "next.reward": {"dtype": "float32", "shape": [1], "names": None},
        "next.done": {"dtype": "bool", "shape": [1], "names": None},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    })
    return f


def _stats(a: np.ndarray) -> dict:
    a = np.asarray(a, np.float64).reshape(len(a), -1)
    return {"min": a.min(0).tolist(), "max": a.max(0).tolist(), "mean": a.mean(0).tolist(),
            "std": a.std(0).tolist(), "count": [len(a)]}


def _jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _table(ep: Episode, index0: int, ep_index: int, task_index: int):
    import pyarrow as pa
    n = ep.length
    ts = np.arange(n, dtype=np.float32) / ep.fps
    reward = np.zeros(n, np.float32)
    done = np.zeros(n, bool)
    done[-1] = True
    if ep.success:
        reward[-1] = 1.0
    vec = pa.list_(pa.float32(), 7)
    return pa.table({
        "observation.state": pa.array(list(ep.state), type=vec),
        "action": pa.array(list(ep.action), type=vec),
        "next.reward": pa.array(reward), "next.done": pa.array(done),
        "timestamp": pa.array(ts),
        "frame_index": pa.array(np.arange(n, dtype=np.int64)),
        "episode_index": pa.array(np.full(n, ep_index, np.int64)),
        "index": pa.array(np.arange(index0, index0 + n, dtype=np.int64)),
        "task_index": pa.array(np.full(n, task_index, np.int64)),
    })


def _data_file(ds: Path, i: int) -> Path:
    return ds / "data" / f"chunk-{i // CHUNK:03d}" / f"episode_{i:06d}.parquet"


def _video_file(ds: Path, i: int, cam: str) -> Path:
    return ds / "videos" / f"chunk-{i // CHUNK:03d}" / f"observation.images.{cam}" / f"episode_{i:06d}.mp4"


class Writer:
    """Appends episodes to a LeRobot v2.1 dataset folder (new or existing)."""

    def __init__(self, ds: Path, fps: int, size: tuple[int, int], cams, meta: dict | None = None):
        self.ds, self.fps, self.size, self.cams = ds, fps, size, list(cams)
        (ds / "meta").mkdir(parents=True, exist_ok=True)
        info = self._info()
        if info:
            if info["fps"] != fps:
                raise ValueError(f"This dataset records at {info['fps']} fps")
            self.cams = [k.split(".")[-1] for k, f in info["features"].items() if f["dtype"] == "video"]
        self.episodes = _read_jsonl(ds / "meta" / "episodes.jsonl")
        self.stats = _read_jsonl(ds / "meta" / "episodes_stats.jsonl")
        self.tasks = {r["task"]: r["task_index"] for r in _read_jsonl(ds / "meta" / "tasks.jsonl")}
        self.frames = sum(e["length"] for e in self.episodes)
        self.meta = {**(info or {}).get("cellsim", {}), **(meta or {})}
        self.codec = "av1"

    def _info(self) -> dict | None:
        p = self.ds / "meta" / "info.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def add(self, ep: Episode) -> int:
        import pyarrow.parquet as pq
        i = len(self.episodes)
        task = ep.task["instruction"]
        if task not in self.tasks:
            self.tasks[task] = len(self.tasks)
        f = _data_file(self.ds, i)
        f.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(_table(ep, self.frames, i, self.tasks[task]), f)
        for c in self.cams:
            v = _video_file(self.ds, i, c)
            v.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(ep.videos[c], v)
            self.codec = ep.image_stats[c].get("codec", self.codec)
        n = ep.length
        self.episodes.append({
            "episode_index": i, "tasks": [task], "length": n, "success": ep.success, "outcome": ep.outcome,
            **({"why": ep.why} if ep.why else {}), "seed": ep.task["seed"], "template": ep.task["template"],
            "family": ep.task["family"], "gripper": ep.task["gripper"],
            "grasp_offset_mm": ep.task["grasp_offset_mm"],
            **({"peak_grip_load_pct": ep.peak_load_pct} if ep.peak_load_pct is not None else {}),
            **({"labels": ep.labels} if ep.labels else {})})
        ts = np.arange(n, dtype=np.float32) / ep.fps
        st = {"observation.state": _stats(ep.state), "action": _stats(ep.action),
              "timestamp": _stats(ts), "frame_index": _stats(np.arange(n)),
              "episode_index": _stats(np.full(n, i)), "index": _stats(np.arange(self.frames, self.frames + n)),
              "task_index": _stats(np.full(n, self.tasks[task])),
              "next.reward": _stats(np.r_[np.zeros(n - 1), float(ep.success)]),
              "next.done": _stats(np.r_[np.zeros(n - 1), 1.0])}
        for c in self.cams:
            st[f"observation.images.{c}"] = {k: v for k, v in ep.image_stats[c].items() if k != "codec"}
        self.stats.append({"episode_index": i, "stats": st})
        self.frames += n
        self.flush()
        return i

    def flush(self) -> None:
        m = self.ds / "meta"
        n = len(self.episodes)
        w, h = self.size
        info = self._info()
        features = info["features"] if info else _features(self.fps, w, h, self.cams, self.codec)
        info = {
            "codebase_version": FORMAT, "robot_type": "ur10e", "total_episodes": n, "total_frames": self.frames,
            "total_tasks": len(self.tasks), "total_videos": n * len(self.cams),
            "total_chunks": max(1, math.ceil(n / CHUNK)), "chunks_size": CHUNK, "fps": self.fps,
            "splits": {"train": f"0:{n}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": features,
            "cellsim": self.meta,
        }
        (m / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        _jsonl(m / "episodes.jsonl", self.episodes)
        _jsonl(m / "episodes_stats.jsonl", self.stats)
        _jsonl(m / "tasks.jsonl", [{"task_index": k, "task": t} for t, k in sorted(self.tasks.items(), key=lambda x: x[1])])


# --------------------------------------------------------------------------- generating
@dataclass
class Progress:
    done: int = 0                # episodes written
    wanted: int = 0
    tried: int = 0               # scenes tried (incl. skipped)
    skipped: int = 0
    outcomes: dict = field(default_factory=lambda: {k: 0 for k in OUTCOMES})
    last: str = ""
    elapsed: float = 0.0

    def to_dict(self) -> dict:
        return {"episodes": self.done, "wanted": self.wanted, "scenes_tried": self.tried,
                "skipped_unreachable": self.skipped, "outcomes": dict(self.outcomes), "last": self.last,
                "seconds": round(self.elapsed, 1)}


def generate(name: str, episodes: int = 20, template: str = "pick_place", family: str = "mixed", seed: int = 0,
             grasp_noise_mm: float = 0.0, keep_failures: bool = True, fps: int = DEFAULT_FPS,
             size: tuple[int, int] = DEFAULT_SIZE, cameras: tuple[str, ...] = CAMERAS, workers: int = 0,
             progress: Callable[[Progress], None] | None = None,
             stop: Callable[[], bool] | None = None) -> dict:
    """Record ``episodes`` episodes of ``template`` (seeds ``seed``, ``seed+1``…; scenes the planner
    can't do are skipped) into dataset ``name`` — a new one, or more episodes for an existing one.
    ``workers`` = 0 records here, in this thread; ``workers`` ≥ 1 in that many processes (each with
    its own renderer — use that from a background thread). ``progress(p)`` is called after every scene;
    ``stop()`` returning True ends early (what's written stays)."""
    ds = path_of(name)
    scenes.check(template, family)
    if not 1 <= int(episodes) <= 100000:
        raise ValueError("episodes must be 1-100000")
    if not 1 <= int(fps) <= 60:
        raise ValueError("fps must be 1-60")
    cams = tuple(c for c in cameras if c in CAMERAS)
    if not cams:
        raise ValueError(f"cameras must include {' or '.join(CAMERAS)}")
    w, h = (int(v) // 2 * 2 for v in size)
    if not (64 <= w <= 1280 and 64 <= h <= 960):
        raise ValueError("image size must be 64-1280 × 64-960")
    wr = Writer(ds, int(fps), (w, h), cams, {"template": template, "family": family})
    used = {e["seed"] for e in wr.episodes if e.get("template") == template}
    p = Progress(wanted=int(episodes))
    t0 = time.perf_counter()
    tmp = tempfile.mkdtemp(prefix="cellsim_ds_")
    base = dict(template=template, family=family, grasp_noise_mm=float(grasp_noise_mm), fps=int(fps),
                size=(w, h), cameras=tuple(wr.cams), out_dir=tmp)

    def seeds():
        k = int(seed)
        while True:
            if k not in used:
                yield k
            k += 1

    def take(res: dict) -> None:
        p.tried += 1
        if "skipped" in res:
            p.skipped += 1
            p.last = f"seed {res['seed']}: skipped — {res['skipped']}"
        else:
            ep: Episode = res["episode"]
            p.outcomes[ep.outcome] += 1
            if ep.success or keep_failures:
                wr.add(ep)
                p.done += 1
            else:
                for v in ep.videos.values():
                    Path(v).unlink(missing_ok=True)
            p.last = f"seed {ep.task['seed']}: {ep.outcome}" + (f" — {ep.why}" if ep.why else "")
        p.elapsed = time.perf_counter() - t0
        if progress:
            progress(p)

    max_tries = int(episodes) * 4 + 20
    gen = seeds()
    try:
        if int(workers) <= 0:
            while p.done < p.wanted and p.tried < max_tries and not (stop and stop()):
                take(_record_job({**base, "seed": next(gen)}))
        else:
            import multiprocessing as mp
            with ProcessPoolExecutor(max_workers=int(workers), mp_context=mp.get_context("spawn")) as pool:
                pending = []
                while p.done < p.wanted and p.tried < max_tries and not (stop and stop()):
                    while len(pending) < int(workers) * 2:
                        pending.append(pool.submit(_record_job, {**base, "seed": next(gen)}))
                    take(pending.pop(0).result())            # in seed order: reproducible episode order
                for f in pending:
                    f.cancel()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    p.elapsed = time.perf_counter() - t0
    return {"dataset": name, "path": str(ds), **p.to_dict(), "total_episodes": len(wr.episodes),
            "stopped": bool(stop and stop())}


# --------------------------------------------------------------------------- reading
def list_datasets() -> list[dict]:
    out = []
    if not root().exists():
        return out
    for d in sorted(root().iterdir()):
        info = d / "meta" / "info.json"
        if not info.exists():
            continue
        try:
            out.append(summary(d.name))
        except (ValueError, KeyError, OSError):
            continue
    return out


def load(name: str) -> tuple[dict, list[dict]]:
    ds = path_of(name)
    p = ds / "meta" / "info.json"
    if not p.exists():
        raise ValueError(f"No dataset '{name}'. Datasets: {', '.join(d['name'] for d in list_datasets()) or 'none'}")
    return json.loads(p.read_text(encoding="utf-8")), _read_jsonl(ds / "meta" / "episodes.jsonl")


def summary(name: str) -> dict:
    info, eps = load(name)
    outc = {k: 0 for k in OUTCOMES}
    for e in eps:
        outc[e.get("outcome", "success")] = outc.get(e.get("outcome", "success"), 0) + 1
    cams = [k.split(".")[-1] for k, f in info["features"].items() if f["dtype"] == "video"]
    w = next((f["shape"] for f in info["features"].values() if f["dtype"] == "video"), [0, 0])
    return {"name": name, "path": str(path_of(name)), "format": f"LeRobot {info['codebase_version']}",
            "episodes": info["total_episodes"], "frames": info["total_frames"], "fps": info["fps"],
            "seconds": round(info["total_frames"] / max(info["fps"], 1), 1), "cameras": cams,
            "image_size": [w[1], w[0]], "tasks": info["total_tasks"], "outcomes": outc,
            "success_rate": round(outc.get("success", 0) / max(len(eps), 1), 3),
            **{k: v for k, v in info.get("cellsim", {}).items()}}


def episode(name: str, index: int) -> dict:
    """One episode: its metadata and its state / action arrays."""
    import pyarrow.parquet as pq
    info, eps = load(name)
    if not 0 <= int(index) < len(eps):
        raise ValueError(f"Episode {index} isn't in '{name}' (it has {len(eps)})")
    t = pq.read_table(_data_file(path_of(name), int(index)))
    return {**eps[int(index)], "state": np.asarray(t.column("observation.state").to_pylist(), np.float32),
            "action": np.asarray(t.column("action").to_pylist(), np.float32)}


def episode_frames(name: str, index: int, camera: str = "top") -> list[np.ndarray]:
    """Every frame of one episode's camera video (RGB arrays)."""
    import av
    info, eps = load(name)
    if not 0 <= int(index) < len(eps):
        raise ValueError(f"Episode {index} isn't in '{name}' (it has {len(eps)})")
    f = _video_file(path_of(name), int(index), camera)
    if not f.exists():
        raise ValueError(f"'{name}' has no {camera} camera")
    with av.open(str(f)) as c:
        return [fr.to_ndarray(format="rgb24") for fr in c.decode(video=0)]


def delete_episode(name: str, index: int) -> dict:
    """Remove one episode; later ones move up (files, indices and stats are rewritten)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    ds = path_of(name)
    info, eps = load(name)
    i = int(index)
    if not 0 <= i < len(eps):
        raise ValueError(f"Episode {index} isn't in '{name}' (it has {len(eps)})")
    cams = [k.split(".")[-1] for k, f in info["features"].items() if f["dtype"] == "video"]
    _data_file(ds, i).unlink()
    for c in cams:
        _video_file(ds, i, c).unlink(missing_ok=True)
    stats = _read_jsonl(ds / "meta" / "episodes_stats.jsonl")
    del eps[i]
    stats = [s for s in stats if s["episode_index"] != i]
    index0 = 0
    for k, e in enumerate(eps):
        old = e["episode_index"]
        if old != k:
            src, dst = _data_file(ds, old), _data_file(ds, k)
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.replace(dst)
            for c in cams:
                v = _video_file(ds, old, c)
                if v.exists():
                    _video_file(ds, k, c).parent.mkdir(parents=True, exist_ok=True)
                    v.replace(_video_file(ds, k, c))
        t = pq.read_table(_data_file(ds, k))
        n = t.num_rows
        t = t.set_column(t.schema.get_field_index("episode_index"), "episode_index",
                         pa.array(np.full(n, k, np.int64)))
        t = t.set_column(t.schema.get_field_index("index"), "index",
                         pa.array(np.arange(index0, index0 + n, dtype=np.int64)))
        pq.write_table(t, _data_file(ds, k))
        e["episode_index"] = k
        for s in stats:
            if s["episode_index"] == old:
                s["episode_index"] = k
                s["stats"]["episode_index"] = _stats(np.full(n, k))
                s["stats"]["index"] = _stats(np.arange(index0, index0 + n))
        index0 += n
    wr = Writer(ds, info["fps"], (info["features"][f"observation.images.{cams[0]}"]["shape"][1],
                                  info["features"][f"observation.images.{cams[0]}"]["shape"][0]) if cams
                else DEFAULT_SIZE, cams)
    wr.episodes, wr.stats, wr.frames = eps, sorted(stats, key=lambda s: s["episode_index"]), index0
    wr.flush()
    return summary(name)


def delete_dataset(name: str) -> None:
    ds = path_of(name)
    if not (ds / "meta" / "info.json").exists():
        raise ValueError(f"No dataset '{name}'")
    shutil.rmtree(ds)


# --------------------------------------------------------------------------- the background job
class Job:
    """One dataset generation running in a background thread (episodes are recorded in worker
    processes). The app's Data panel and Claude (MCP) watch the same job."""

    def __init__(self, kwargs: dict):
        import threading
        self.kwargs = kwargs
        self.progress = Progress(wanted=int(kwargs.get("episodes", 0)))
        self.result: dict | None = None
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="cellsim-dataset", daemon=True)

    def _run(self) -> None:
        try:
            self.result = generate(**self.kwargs, progress=self._on_progress, stop=self._stop.is_set)
        except Exception as e:                             # reported to the UI / caller, never raised
            self.error = str(e) or type(e).__name__

    def _on_progress(self, p: Progress) -> None:
        self.progress = Progress(p.done, p.wanted, p.tried, p.skipped, dict(p.outcomes), p.last, p.elapsed)

    @property
    def running(self) -> bool:
        return self._thread.is_alive()

    def stop(self) -> None:
        self._stop.set()

    def wait(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)

    def status(self) -> dict:
        st = "running" if self.running else ("failed" if self.error else
                                             "stopped" if self._stop.is_set() else "done")
        out = {"status": st, "dataset": self.kwargs.get("name"), **self.progress.to_dict()}
        if self.error:
            out["error"] = self.error
        if self.result and not self.running:
            out["total_episodes"] = self.result["total_episodes"]
            out["path"] = self.result["path"]
        return out


_JOB: Job | None = None


def default_workers() -> int:
    """Worker processes for recording: leave the app (and two cores) room to breathe."""
    return max(1, min(4, (os.cpu_count() or 4) - 2))


def start_job(**kwargs) -> Job:
    """Start generating in the background (one job at a time). Arguments as :func:`generate`;
    they are checked here so mistakes come back at once."""
    global _JOB
    if _JOB is not None and _JOB.running:
        raise ValueError(f"Already generating '{_JOB.kwargs.get('name')}' — stop it first")
    check_name(kwargs.get("name", ""))
    scenes.check(kwargs.get("template", "pick_place"), kwargs.get("family", "mixed"))
    kwargs.setdefault("workers", default_workers())
    _JOB = Job(kwargs)
    _JOB._thread.start()
    return _JOB


def job() -> Job | None:
    return _JOB
