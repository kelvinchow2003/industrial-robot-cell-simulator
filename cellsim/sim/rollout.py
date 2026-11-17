"""
Closed-loop rollouts (PLAN §4.9, Phase 6c): let a trained model act in a random scene and see
what physics makes of it.

Two kinds of model are run here (no PyTorch in this module — the model is a plain callable):

* a **pick-point** model looks once at the table camera with the instruction and says *where*
  to pick (a pixel). The point is deprojected with the camera's depth, the part under it is
  chosen, and the normal planner picks it and puts it on the target — contact grasping
  decides if it holds. :func:`run_pickpoint`.
* a **policy** (ACT-style visuomotor model) drives the arm itself: every frame it sees the
  cameras, the joints and the gripper and returns a chunk of future actions (joint targets +
  gripper command). Chunks are blended with ACT's temporal ensembling, joint motion is speed-
  limited, and the gripper closes / opens when the command crosses ½. :func:`run_policy`.

Both return an :class:`Outcome` judged exactly like recorded episodes (success / missed /
dropped / misplaced, plus wrong_part and timeout), and can record the top camera as video.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Callable

import mujoco
import numpy as np

from . import scenes

#: fastest a policy may move any arm joint (rad/s) — UR joint speed limits are ~2-3 rad/s
MAX_JOINT_SPEED = 2.5
#: ACT temporal ensembling weight: w_i = exp(-K * i), i = 0 for the oldest prediction
ENSEMBLE_K = 0.01


@dataclass
class Outcome:
    seed: int
    instruction: str
    outcome: str = "success"         # success | missed | dropped | misplaced | wrong_part | timeout | unreachable
    why: str = ""
    seconds: float = 0.0             # simulated time
    wall: float = 0.0
    chose: str | None = None         # pick-point: the part the model pointed at
    video: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return self.outcome == "success"

    def to_dict(self) -> dict:
        return {"seed": self.seed, "instruction": self.instruction, "outcome": self.outcome,
                **({"why": self.why} if self.why else {}), "sim_s": round(self.seconds, 2),
                "wall_s": round(self.wall, 2), **({"chose": self.chose} if self.chose else {}),
                **({"video": self.video} if self.video else {}), **self.extra}


def _judge(session, task: dict) -> tuple[str, str]:
    """Where did the instructed part end up — the same verdict as a recorded episode."""
    from . import snapping
    eng, cell = session.engine, session.cell
    tgt = cell.get(task["target"])
    pos, _ = eng.object_world_pose(task["part"])
    if snapping.contains(tgt, pos, margin=0.0) and abs(pos[2] - snapping.top_z(tgt)) < 0.03:
        return "success", ""
    for pid in task["parts"]:
        if pid == task["part"]:
            continue
        p, _ = eng.object_world_pose(pid)
        if snapping.contains(tgt, p, margin=0.0) and abs(p[2] - snapping.top_z(tgt)) < 0.03:
            other = cell.get(pid)
            return "wrong_part", f"Put the {other.name.lower()} there instead of the one asked for"
    return "", ""


# --------------------------------------------------------------------------- pick-point models
def run_pickpoint(template: str, seed: int, point_fn: Callable[[np.ndarray, str], tuple[float, float]],
                  family: str = "mixed", size: tuple[int, int] = (320, 240), video_dir: str | None = None) -> Outcome:
    """``point_fn(rgb, instruction) -> (u, v)`` (fractions of the image) on the table camera's first
    frame; the robot then picks whatever is there and places it like the teacher would."""
    from ..session import Session
    from . import vision
    t0 = time.perf_counter()
    sc = scenes.build(template, seed, family)
    task = sc.task
    out = Outcome(seed, task["instruction"])
    s = Session(sc.cell)
    if s.plan(task["robot"]).level == "bad":
        out.outcome, out.why = "unreachable", "The teacher can't reach this scene either"
        return out
    w, h = size
    fr = vision.capture(s.engine, task["camera"], w, h)
    u, v = point_fn(fr.rgb, task["instruction"])
    px, py = float(np.clip(u, 0, 1) * (w - 1)), float(np.clip(v, 0, 1) * (h - 1))
    out.extra["point_uv"] = [round(float(u), 4), round(float(v), 4)]
    # the part under that pixel (segmentation), else the visible part nearest it in the picture
    # (within 4 % of the image width — a point just past a can's rim lands on the table behind it)
    idx = int(fr.objects[int(round(py)), int(round(px))])
    chose = fr.ids[idx] if idx >= 0 and fr.ids[idx] in task["parts"] else None
    if chose is None:
        best = None
        for p in task["parts"]:
            pix = fr.pixels_of(p)
            if len(pix):
                d = float(np.min(np.hypot(pix[:, 0] - px, pix[:, 1] - py)))
                if d < 0.04 * w and (best is None or d < best[0]):
                    best = (d, p)
        chose = best[1] if best else None
    out.chose = chose
    if chose is None:
        out.outcome, out.why = "missed", "The model pointed at nothing it could pick"
        out.wall = time.perf_counter() - t0
        return out
    if chose != task["part"]:                    # re-plan the pick for the part it chose (same place spot)
        steps = sc.cell.programs[task["robot"]]["steps"]
        place = [float(v) for v in steps[4].get("pos", [0, 0, 0])]
        sc.cell.programs[task["robot"]]["steps"] = []
        s.stack.run("generate_pick_place", {"part": chose, "target": task["target"], "robot": task["robot"],
                                            "pos": _place_world(sc.cell, steps[4], place)})
    rep = s.run_headless()
    out.seconds = s.runner.t if s.runner else 0.0
    kinds = [e["event"] for e in rep["events"]]
    verdict, why = _judge(s, task)
    if verdict:
        out.outcome, out.why = verdict, why
    elif "missed" in kinds:
        out.outcome, out.why = "missed", next(e.get("why", "") for e in rep["events"] if e["event"] == "missed")
    elif "dropped" in kinds:
        out.outcome, out.why = "dropped", next(e.get("why", "") for e in rep["events"] if e["event"] == "dropped")
    else:
        out.outcome, out.why = "misplaced", "The part didn't end up on the target"
    out.wall = time.perf_counter() - t0
    return out


def _place_world(cell, place_step: dict, _pos) -> list[float]:
    from . import program as P
    T = P.step_world(cell, place_step)
    return [float(T[0, 3]), float(T[1, 3]), float(T[2, 3])]


# --------------------------------------------------------------------------- visuomotor policies
@dataclass
class Observation:
    images: dict[str, np.ndarray]      # camera -> H x W x 3 uint8
    state: np.ndarray                  # 6 joints + gripper closure (0 open … 1 closed)
    instruction: str
    t: float


def run_policy(template: str, seed: int, policy: Callable[[Observation], np.ndarray], family: str = "mixed",
               fps: int = 10, size: tuple[int, int] = (320, 240), cameras: tuple[str, ...] = ("top", "wrist"),
               max_seconds: float | None = None, video_dir: str | None = None, ensemble: bool = True) -> Outcome:
    """Let ``policy(obs) -> (K, 7)`` actions (absolute joint targets + gripper command for the next
    K frames) drive the robot in the random scene for ``seed``."""
    from ..session import Session
    from .datasets import _VideoOut, gripper_closed
    from .runner import ProgramRunner
    t0 = time.perf_counter()
    sc = scenes.build(template, seed, family)
    task, rid = sc.task, sc.task["robot"]
    out = Outcome(seed, task["instruction"])
    s = Session(sc.cell)
    plan = s.plan(rid)
    if plan.level == "bad":
        out.outcome, out.why = "unreachable", "The teacher can't reach this scene either"
        return out
    limit = max_seconds or plan.duration * 1.6 + 3.0
    eng = s.engine
    eng.reset()
    w, h = (int(v) // 2 * 2 for v in size)
    names = {"top": f"{task['camera']}/cam", "wrist": f"{rid}/wrist_cam"}
    cams = [c for c in cameras if c in names]
    renderer = mujoco.Renderer(eng.model, h, w)
    helper = ProgramRunner(eng, {})                 # for "which part is between the fingers"
    vid = None
    if video_dir:
        out.video = os.path.join(video_dir, f"rollout_{template}_{seed}.mp4")
        vid = _VideoOut(out.video, w, h, fps)
    dt = 1.0 / fps
    n_phys = max(1, int(round(dt / eng.model.opt.timestep)))
    preds: list[tuple[int, np.ndarray]] = []        # (frame it was predicted at, chunk)
    q = eng.robot_joints(rid)
    gripping = False
    frame = 0
    max_step = MAX_JOINT_SPEED * eng.model.opt.timestep
    try:
        while frame * dt < limit:
            mujoco.mj_forward(eng.model, eng.data)
            imgs = {}
            for c in cams:
                renderer.update_scene(eng.data, camera=names[c])
                imgs[c] = renderer.render().copy()
            if vid is not None:
                vid.write(imgs.get("top", next(iter(imgs.values()))))
            obs = Observation(imgs, np.array([*eng.robot_joints(rid), gripper_closed(eng, rid)], np.float32),
                              task["instruction"], frame * dt)
            chunk = np.asarray(policy(obs), np.float64).reshape(-1, 7)
            preds.append((frame, chunk))
            preds = [(f, c) for f, c in preds if frame - f < len(c)]
            if ensemble:
                acts = np.array([c[frame - f] for f, c in preds])
                wts = np.exp(-ENSEMBLE_K * np.arange(len(acts)))      # oldest first
                a = (acts * wts[:, None]).sum(0) / wts.sum()
            else:
                a = chunk[0]
            target = a[:6]
            want_grip = a[6] > 0.5

            def gripper() -> bool:
                if want_grip and not gripping:
                    part, width, _ = helper._part_at_gripper(rid)
                    eng.grip(rid, part, width)
                elif not want_grip and gripping:
                    eng.release(rid)
                return want_grip
            # The gripper acts when the arm is still: at once if it holds this frame (the teacher's
            # dwell), else once it arrives (an action is the state wanted at the next frame).
            still = float(np.abs(target - q).max()) < 2e-3
            if still:
                gripping = gripper()
            # reach the target evenly over the frame (no move-and-stop jerks), never faster than allowed
            per_step = np.clip((target - q) / n_phys, -max_step, max_step)
            for _ in range(n_phys):
                dq = per_step
                q = q + dq
                eng.set_robot_joints(rid, q, dq / eng.model.opt.timestep)
                eng.step(eng.model.opt.timestep)
            if not still:
                gripping = gripper()
            eng.drops.clear()
            frame += 1
            if frame * dt > plan.duration * 0.5 and not gripping and _settled_on_target(s, task):
                eng.step(0.5)                                     # let it settle, then judge
                break
    finally:
        renderer.close()
        if vid is not None:
            vid.close()
    out.seconds = frame * dt
    verdict, why = _judge(s, task)
    if verdict:
        out.outcome, out.why = verdict, why
    else:
        pos, _ = eng.object_world_pose(task["part"])
        moved = np.linalg.norm(pos[:2] - np.array(sc.cell.get(task["part"]).pose.pos[:2])) > 0.05
        if frame * dt >= limit and not moved:
            out.outcome, out.why = "timeout", "Ran out of time without moving the part"
        elif moved:
            out.outcome, out.why = "dropped" if pos[2] < 0.7 or not gripping else "misplaced", \
                "The part moved but didn't end up on the target"
        else:
            out.outcome, out.why = "missed", "The part was never picked up"
    out.wall = time.perf_counter() - t0
    return out


def _settled_on_target(s, task) -> bool:
    from . import snapping
    eng = s.engine
    tgt = s.cell.get(task["target"])
    pos, _ = eng.object_world_pose(task["part"])
    return snapping.contains(tgt, pos, margin=0.0) and abs(pos[2] - snapping.top_z(tgt)) < 0.03


def replay_policy(actions: np.ndarray, chunk: int = 20, fps: int = 10) -> Callable[[Observation], np.ndarray]:
    """A 'model' that plays back recorded actions (the teacher) — for checking the rollout loop."""
    actions = np.asarray(actions, np.float64)

    def policy(obs: Observation) -> np.ndarray:
        i = min(int(round(obs.t * fps)), len(actions) - 1)
        c = actions[i:i + chunk]
        if len(c) < chunk:
            c = np.concatenate([c, np.repeat(actions[-1:], chunk - len(c), 0)])
        return c
    return policy


# --------------------------------------------------------------------------- depalletizing
def run_depal(seed: int, point_fn: Callable[[np.ndarray, str], tuple[float, float]], size: tuple[int, int] = (320, 240),
              video_dir: str | None = None, fps: int = 5, mode: str | None = None) -> Outcome:
    """A pick-point model clears a depalletizing scene closed loop: before every pick it looks at the
    pallet camera and points at the next box; depth gives the spot and the face, the planner moves.
    Success = every box the arm can reach went to the outfeed (or back onto the stack)."""
    from . import depal
    from .datasets import _VideoOut
    t0 = time.perf_counter()
    sc = depal.build(seed, mode)
    out = Outcome(seed, sc.task["instruction"])
    vid, holder = None, {}
    w, h = (int(v) // 2 * 2 for v in size)

    def on_frame(ep) -> None:
        r = holder.get("r")
        if r is None:
            r = holder["r"] = mujoco.Renderer(ep.eng.model, h, w)
        r.update_scene(ep.eng.data, camera=ep.cams["top"])
        vid.write(r.render())
    if video_dir:
        out.video = os.path.join(video_dir, f"rollout_depalletize_{seed}.mp4")
        vid = _VideoOut(out.video, w, h, fps)
    try:
        ep = depal.Episode(sc, fps=fps, size=(w, h), on_frame=on_frame if vid is not None else None)
        res = ep.run(chooser=depal.model_chooser(point_fn), max_fails=4)
    finally:
        if holder.get("r") is not None:
            holder["r"].close()
        if vid is not None:
            vid.close()
    out.outcome, out.why = res.outcome, res.why
    out.seconds = res.seconds
    out.extra.update({k: v for k, v in res.to_dict().items() if k in ("mode", "boxes", "cleared", "restacked",
                                                                          "out_of_reach", "picks", "knocked_at_pick")})
    out.wall = time.perf_counter() - t0
    return out


def summarize(outcomes: list[Outcome]) -> dict:
    n = len([o for o in outcomes if o.outcome != "unreachable"])
    kinds: dict[str, int] = {}
    for o in outcomes:
        kinds[o.outcome] = kinds.get(o.outcome, 0) + 1
    ok = kinds.get("success", 0)
    picks: dict[str, int] = {}
    for o in outcomes:                              # depalletizing: every pick counts too
        for k, v in (o.extra.get("picks") or {}).items():
            picks[k] = picks.get(k, 0) + v
    more = {}
    if picks:
        total = sum(picks.values())
        more = {"picks": picks, "pick_success_rate": round(picks.get("success", 0) / total, 3) if total else 0.0,
                "boxes_cleared": sum(o.extra.get("cleared", 0) for o in outcomes),
                "boxes": sum(o.extra.get("boxes", 0) for o in outcomes)}
    return {"scenes": len(outcomes), "judged": n, "success": ok, **more,
            "success_rate": round(ok / n, 3) if n else 0.0, "outcomes": kinds,
            "mean_sim_s": round(float(np.mean([o.seconds for o in outcomes if o.success])), 2) if ok else None,
            "seconds_per_scene": round(float(np.mean([o.wall for o in outcomes])), 2) if outcomes else None}


__all__ = ["Outcome", "Observation", "run_pickpoint", "run_policy", "run_depal", "replay_policy", "summarize", "math"]
