"""
One method table for every remote caller.

The desktop app's local API and the MCP server's headless backend both route
requests through :class:`Dispatcher`, so Claude sees exactly the same
behaviour whether or not the app is open.

Methods (all params/results are JSON):
    ping, list_commands, list_library, execute{command, args}, undo, redo, get_cell,
    get_state, sim{action: play|pause|reset|step, seconds}, render_view{width,
    height, azimuth, elevation, distance, lookat}, save_cell{path},
    load_cell{path}, export_mjcf{path}, get_program{robot}, check_reach{robot, pos, rpy},
    run_program{seconds}, get_report, export_urscript{robot, path},
    preview_pallet{pallet, source | item, pattern, layers, gap, overhang, layout, layout_even},
    list_cameras, get_camera_image{camera, width, height, marks}, get_d435_image{camera}, ai_pick{instruction, robot, camera, planner,
    part, target, reason, step, index},
    list_scene_templates, generate_dataset{name, episodes, template, family, seed, grasp_noise_mm,
    keep_failures, fps, width, height, cameras, workers, wait}, dataset_job, stop_dataset_job,
    list_datasets, get_dataset{name, first, count}, get_episode{name, episode, camera, frames},
    delete_episode{name, episode}
"""
from __future__ import annotations

import base64
from typing import Any, Callable

import numpy as np

from ..session import Session
from ..sim import planner
from ..sim import program as P
from ..sim.commands import CommandError, command_catalog
from ..sim.runner import ProgramRunner

#: (width, height, camera dict) -> PNG bytes
RenderFn = Callable[[int, int, dict], bytes]


class ApiError(Exception):
    pass


def _gripper_row(g) -> dict:
    row = {"gripper": g.key, "title": g.title, "type": g.type, "about": g.subtitle, "mass_kg": g.mass,
           "tcp_mm": round(g.length * 1000, 1), "rated_part_kg": g.max_part_kg}
    if g.type == "vacuum":
        row["pad_mm"] = [round(v * 1000) for v in g.pad]
    else:
        row["stroke_mm"] = round(g.stroke * 1000)
    if g.accepts:
        row["only_for"] = list(g.accepts)
    return row


def _runs(on) -> list[list[int]]:
    """[first, last] frame of every run of True."""
    out, start = [], None
    for i, v in enumerate(list(on) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append([start, i - 1])
            start = None
    return out


class Dispatcher:
    def __init__(self, session: Session, render_fn: RenderFn, frontend: str):
        self.session = session
        self.render_fn = render_fn
        self.frontend = frontend
        self.on_library_changed = None      # the app refreshes its library panel

    def handle(self, method: str, params: dict | None) -> Any:
        fn = getattr(self, f"m_{method}", None)
        if fn is None:
            raise ApiError(f"Unknown method '{method}'")
        try:
            return fn(**(params or {}))
        except (CommandError, KeyError, ValueError, TypeError) as e:
            raise ApiError(str(e)) from e

    # ---- methods ------------------------------------------------------------
    def m_ping(self) -> dict:
        return {"ok": True, "frontend": self.frontend}

    def m_list_commands(self) -> list:
        return command_catalog()

    def m_execute(self, command: str, args: dict | None = None) -> Any:
        return self.session.stack.run(command, args or {})

    def m_list_library(self) -> dict:
        from ..sim.grippers import GRIPPERS
        from ..sim.library import ITEMS, ROBOTS, load_parts
        from ..sim.parts import MATERIALS
        load_parts()
        return {"items": [{"item": i.key, "title": i.title, "category": i.category, "kind": i.kind,
                           "about": i.subtitle} for i in ITEMS if i.kind != "gripper"],
                "robots": [{"model": m, "maker": e.maker, "payload_kg": e.payload_kg,
                            "reach_mm": round(e.reach_m * 1000), "joints": e.dof} for m, e in ROBOTS.items()],
                "grippers": [_gripper_row(g) for g in GRIPPERS.values()],
                "materials": list(MATERIALS)}

    def m_import_gripper(self, path: str, type: str = "vacuum", mass: float | None = None,
                         tcp: list | None = None, units: str = "auto", axis: str = "z", name: str | None = None,
                         stroke: float | None = None, max_part_kg: float | None = None) -> dict:
        """Import a gripper from CAD into the gripper library (no change to the cell)."""
        from ..sim import grippers
        e = grippers.import_gripper(path, type, mass, tcp, units, axis, name, stroke, max_part_kg)
        if self.on_library_changed:
            self.on_library_changed()
        return {"gripper": "custom_" + e["key"], "name": e["name"], "type": e["type"], "units": e["units"],
                "size_mm": [round(v * 1000, 1) for v in e["size"]], "mass_kg": e["mass"],
                "tcp_mm": [round(v * 1000, 1) for v in e["tcp"]]}

    def m_import_part(self, path: str, mass: float | None = None, material: str = "steel", units: str = "auto",
                      up: str = "z", name: str | None = None, grasp: list | None = None,
                      collision: str = "auto") -> dict:
        """Import a CAD file into the part library (no change to the cell)."""
        from ..sim import cad_import
        e = cad_import.import_part(path, mass, material, units, up, name, grasp, collision)
        if self.on_library_changed:
            self.on_library_changed()
        return {"item": f"part_{e['key']}", "name": e["name"], "units": e["units"],
                "size_mm": [round(v * 1000, 1) for v in e["size"]], "mass_kg": e["mass"],
                "material": e["material"], "volume_cm3": round(e["volume"] * 1e6, 1),
                "collision": e["collision_note"], "grasp_mm": [round(v * 1000, 1) for v in e["grasp"]],
                **({"note": e["note"]} if e.get("note") else {})}

    def m_undo(self) -> dict:
        return {"undone": self.session.stack.undo()}

    def m_redo(self) -> dict:
        return {"redone": self.session.stack.redo()}

    def m_get_cell(self) -> dict:
        return self.session.cell.to_dict()

    def m_get_state(self) -> dict:
        st = self.session.engine.state_summary()
        st["playing"] = self.session.playing
        return st

    def m_sim(self, action: str, seconds: float = 1.0) -> dict:
        s = self.session
        if action == "play":
            s.play()
        elif action == "pause":
            s.pause()
        elif action == "reset":
            s.reset()
        elif action == "step":
            if not 0 < seconds <= 120:
                raise ApiError("seconds must be in (0, 120]")
            if s.runner is None:
                s.runner = ProgramRunner(s.engine, s.plans())
            s.engine.step(seconds, control=s.runner)
        elif action == "next_step":
            s.step_to_next()
        elif action == "seek":
            s.seek(float(seconds))
        else:
            raise ApiError("action must be play, pause, reset, step, next_step or seek")
        return {"sim_time_s": round(s.engine.time, 3), "program_time_s": round(s.run_time, 3),
                "playing": s.playing}

    # ---- programs -----------------------------------------------------------
    def m_get_program(self, robot: str | None = None) -> dict:
        s = self.session
        robots = [robot] if robot else [r.id for r in s.cell.robots()]
        out = []
        for rid in robots:
            obj = s.cell.get(rid)
            plan = s.plan(rid)
            steps = P.describe_program(s.cell, rid)
            for d, sp in zip(steps, plan.steps if plan else []):
                d["status"] = sp.level
                if sp.reason:
                    d["problem"] = sp.reason
                d["t_s"] = [round(sp.t0, 2), round(sp.t1, 2)]
                if sp.type == "palletize" and sp.boxes:
                    d["boxes"] = len(sp.boxes)
                    d["seconds_per_box"] = round((sp.t1 - sp.t0) / len(sp.boxes), 2)
                    bad = [b for b in sp.boxes if b.level != "ok"]
                    if bad:
                        d["box_problems"] = [{"box": b.index + 1, "layer": b.layer + 1, "status": b.level,
                                              "problem": b.reason} for b in bad[:12]]
            tcp = planner.tcp_world(s.cell, rid)
            out.append({"robot": rid, "model": obj.params["model"], **P.settings(P.program_of(s.cell, rid)),
                        "tool_mm": [round(float(v) * 1000, 1) for v in tcp[:3, 3]],
                        "cycle_time_s": round(plan.duration, 2) if plan else 0.0, "steps": steps})
        return {"programs": out}

    def m_preview_pallet(self, pallet: str | None = None, source: str | None = None, item: str | None = None,
                         box: list | None = None, pattern: str = "interlock", layers: int = 5, gap: float = 0.004,
                         overhang: float = 0.02, layout: list | None = None, layout_even: list | None = None) -> dict:
        """What a pallet pattern would look like (boxes per layer, layouts, warnings) — changes nothing.
        The box size comes from `source` (a conveyor's part), a part library `item`, or `box` [l, w, h] (m)."""
        from ..sim import conveyor
        from ..sim import pallet_pattern as pp
        from ..sim.library import find_item
        cell = self.session.cell
        size, mass, what = [1.2, 0.8, 0.144], None, None
        if pallet:
            size = cell.get(pallet).params["size"]
        if source:
            fd = conveyor.feed(cell.get(source))
            if fd is None:
                raise ApiError(f"{cell.get(source).name} brings nothing")
            box, mass, what = fd["params"]["size"], fd["params"].get("mass"), fd["title"]
        elif item:
            it = find_item(item)
            if it is None or "size" not in it.params:
                raise ApiError(f"Unknown part '{item}'")
            box, mass, what = it.params["size"], it.params.get("mass"), it.title
        if box is None:
            raise ApiError("Give source (a conveyor), item (a part) or box [l, w, h]")
        spec = {"pattern": "custom" if layout else pattern, "layers": layers, "gap": gap, "overhang": overhang}
        if layout:
            spec["a"] = layout
            spec["b"] = layout_even
        out = pp.describe(size[:2], box, spec, mass)
        return {**({"part": what} if what else {}), "box_mm": [round(v * 1000) for v in box[:3]], **out}

    # ---- cameras + AI pick (Phase 6a) -------------------------------------------
    def m_list_cameras(self) -> dict:
        from ..sim import ai_pick, cameras
        cell = self.session.cell
        out = []
        for name, title in cameras.names(cell).items():
            row = {"camera": name, "name": title}
            o = cell.objects.get(name.split("/")[0])
            if cameras.is_camera(o):
                row.update(id=o.id, pos_mm=[round(v * 1000) for v in o.pose.pos], **cameras.describe(cell, o))
            out.append(row)
        return {"cameras": out, "claude_vision_ready": ai_pick.claude_available()}

    def m_get_camera_image(self, camera: str | None = None, width: int = 800, height: int = 600,
                           marks: bool = True) -> dict:
        """What a camera sees — with set-of-marks (numbers on parts, letters on places) and the legend."""
        from ..sim import ai_pick, cameras, vision
        width, height = max(64, min(int(width), 1600)), max(64, min(int(height), 1200))
        eng = self.session.engine
        if marks:
            mk = vision.marked(eng, camera, width, height)
            legend = mk.legend(eng)
            cant = ai_pick.cant_hold(eng, None, mk.parts.values())
            for row in legend:
                if row["id"] in cant:
                    row["gripper_cant_hold"] = cant[row["id"]]
            return {"camera": mk.frame.camera, "png_base64": base64.b64encode(mk.png()).decode("ascii"),
                    "marks": legend}
        fr = vision.capture(eng, cameras.resolve(self.session.cell, camera), width, height)
        return {"camera": fr.camera, "png_base64": base64.b64encode(fr.png()).decode("ascii")}

    def m_get_d435_image(self, camera: str | None = None) -> dict:
        """The picture a RealSense D435 would give from a camera (default: the moving-parts card's tracking
        camera): its colour stream, 960 × 540. While a moving-parts run plays, the stream runs at 60 fps with
        rolling shutter and motion blur and this returns its latest frame; otherwise a still of the cell."""
        from ..sim import d435
        s = self.session
        live = s.live
        ep = getattr(live, "ep", None) if live is not None else None
        ep = ep if ep is not None and hasattr(ep, "tracker") else None
        if camera is None:
            card = s.track_card()
            camera = card[1].get("camera") if card else None
        if camera is None:
            raise ValueError("Which camera? This cell has no moving-parts card (pass camera=<camera id>)")
        if ep is not None and camera == ep.task["camera"] and not live.done:
            if ep.color is None:                         # stream from the next frame on
                ep.color = d435.D435Color(ep.eng, camera)
            fr, mode = ep.color.latest, "stream"
            if fr is None:
                fr, mode = d435.still(ep.eng, camera), "still (the stream's first frame is on its way)"
        else:
            fr, mode = d435.still(s.engine, camera), "still"
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(fr.rgb()).save(buf, "PNG")
        return {"camera": camera, "png_base64": base64.b64encode(buf.getvalue()).decode("ascii"), "mode": mode,
                "frame": fr.index, "timestamp_s": round(fr.timestamp, 4), "sensor": d435.Spec().to_dict()}

    def m_ai_pick(self, instruction: str = "", robot: str | None = None, camera: str | None = None,
                  planner: str = "auto", part: str | None = None, target: str | None = None, reason: str = "",
                  step: str | None = None, index: int | None = None) -> dict:
        """Look and decide (or take the caller's own decision: part + target), then add / update the
        AI pick card."""
        from ..sim import ai_pick
        from ..sim.commands import _robot
        eng, cell = self.session.engine, self.session.cell
        if step is not None:
            from ..sim import program as P
            rid, _, st = P.find_step(cell, step)
            instruction = instruction or st.get("instruction", "")
        else:
            rid = _robot(cell, robot).id
        try:
            if part is not None or target is not None:
                if part is None or target is None:
                    raise ApiError("give both part and target (or neither, to let the AI decide)")
                d = ai_pick.manual(eng, instruction, part, target, reason, camera)
            else:
                d = ai_pick.ask(eng, instruction, camera, planner, rid)
        except ai_pick.AIError as e:
            raise ApiError(str(e)) from None
        args = {"instruction": d["instruction"], "decision": d}
        if step is not None:
            args["step"] = step
        else:
            args.update(robot=rid, **({"index": index} if index is not None else {}))
        res = self.session.stack.run("ai_pick", args)
        plan = self.session.plan(rid)
        sp = plan.step(res["step"]) if plan else None
        return {**res, "decision": {k: d[k] for k in ("part", "target", "reason", "planner", "model")
                                    if k in d},
                "status": sp.level if sp else None, **({"problem": sp.reason} if sp and sp.reason else {})}

    def m_get_gripper(self, robot: str | None = None) -> dict:
        from ..sim import grippers
        from ..sim.commands import _robot
        rob = _robot(self.session.cell, robot)
        return {"robot": rob.id, **grippers.describe(rob.params)}

    def m_check_reach(self, robot: str | None, pos: list, rpy: list | None = None) -> dict:
        from ..sim.commands import _robot
        rid = _robot(self.session.cell, robot).id
        r = planner.reach_check(self.session.cell, rid, P.pose_matrix(pos, rpy if rpy is not None else P.DOWN))
        return {"robot": rid, "reach": r.level, "reason": r.reason,
                **({"joints_deg": [round(float(np.degrees(v)), 2) for v in r.q]} if r.q is not None else {})}

    def m_run_program(self, seconds: float | None = None) -> dict:
        s = self.session
        if seconds is None:
            return s.run_headless()
        if not 0 < seconds <= 600:
            raise ApiError("seconds must be in (0, 600]")
        s.start_run()
        if s.live is not None:                    # a Depalletize card: the closed loop for that long
            while s.live.t < seconds and not s.live.done:
                s.live.tick(min(1.0, seconds - s.live.t))
        else:
            s.engine.step(seconds, control=s.runner)
        s.playing = False
        return s.report()

    def m_depalletize(self, robot: str | None = None, pallet: str | None = None, outfeed: str | None = None,
                      mode: str | None = None, planner: str | None = None, step: str | None = None,
                      index: int | None = None) -> dict:
        """Add / change the Depalletize card; returns what it will do and whether it can run."""
        from ..sim import depal
        from ..sim import program as P
        args = {k: v for k, v in (("robot", robot), ("pallet", pallet), ("outfeed", outfeed), ("mode", mode),
                                  ("planner", planner), ("step", step), ("index", index)) if v is not None}
        res = self.m_execute("depalletize", args)
        rid, _, st = P.find_step(self.session.cell, res["step"])
        why = depal.check(self.session.cell, rid, st)
        return {**res, "ready": why is None, **({"problem": why} if why else {})}

    def m_knock_stack(self, speed_mps: float | None = None, direction_deg: float | None = None,
                      from_layer: int | None = None) -> dict:
        """Shove the Depalletize card's stack (while it runs, the loop sees it at its next look)."""
        import math
        if speed_mps is not None and not 0.1 <= speed_mps <= 4.0:
            raise ApiError("speed_mps must be 0.1-4")
        return self.session.knock(speed_mps, None if direction_deg is None else math.radians(direction_deg),
                                  from_layer)

    def m_depal_status(self) -> dict:
        """How the running Depalletize card is doing (None when nothing runs)."""
        live = self.session.live
        return live.status() if live is not None else {"running": False}

    def m_moving_status(self) -> dict:
        """How a running moving-parts card is doing, and what the robot believes about each part it
        tracks right now (from the depth camera only): position, velocity, yaw, spin, in flight or not."""
        s = self.session
        if s.track_card() is None:
            raise ApiError("No moving-parts card — load_random_scene(template='moving', family='belt'|'fall'|'throw')")
        live = s.live
        if live is None or s.depal_card() is not None:
            return {"running": False, "hint": "run_program (or Run mode) starts it"}
        return live.status()

    def m_get_report(self) -> dict:
        return self.session.report()

    def m_export_urscript(self, robot: str | None = None, path: str | None = None) -> dict:
        from ..sim.commands import _robot
        rid = _robot(self.session.cell, robot).id
        text = planner.to_urscript(self.session.cell, rid, self.session.plan(rid))
        if path:
            if not path.lower().endswith(".script"):
                path += ".script"
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(text)
        return {"robot": rid, "script": text, **({"written": path} if path else {})}

    def m_render_view(self, width: int = 960, height: int = 600, **camera) -> dict:
        width, height = max(64, min(int(width), 2560)), max(64, min(int(height), 1600))
        png = self.render_fn(width, height, camera)
        return {"png_base64": base64.b64encode(png).decode("ascii"), "width": width, "height": height}

    def m_save_cell(self, path: str) -> dict:
        self.session.cell.save(path)
        return {"saved": path}

    def m_load_cell(self, path: str) -> dict:
        self.session.load(path)
        return {"loaded": path, "objects": len(self.session.cell.objects)}

    def m_export_mjcf(self, path: str) -> dict:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.session.engine.to_xml())
        return {"written": path}

    # ---- training data (Phase 6b) -------------------------------------------------
    def m_list_scene_templates(self) -> dict:
        from ..sim import datasets, scenes
        return {**scenes.describe(), "default_workers": datasets.default_workers()}

    def m_generate_dataset(self, name: str, episodes: int = 20, template: str = "pick_place", family: str = "mixed",
                           seed: int = 0, grasp_noise_mm: float = 0.0, keep_failures: bool = True, fps: int = 10,
                           width: int = 320, height: int = 240, cameras: list | None = None,
                           workers: int | None = None, wait: bool = False) -> dict:
        """Start recording expert episodes into a LeRobot dataset in the background
        (``wait`` = block until done). Watch it with dataset_job."""
        from ..sim import datasets
        kw = dict(name=name, episodes=int(episodes), template=template, family=family, seed=int(seed),
                  grasp_noise_mm=float(grasp_noise_mm), keep_failures=bool(keep_failures), fps=int(fps),
                  size=(int(width), int(height)), cameras=tuple(cameras or datasets.CAMERAS))
        if workers is not None:
            kw["workers"] = int(workers)
        j = datasets.start_job(**kw)
        if wait:
            j.wait()
        return j.status()

    def m_dataset_job(self) -> dict:
        from ..sim import datasets
        j = datasets.job()
        return j.status() if j else {"status": "idle"}

    def m_stop_dataset_job(self) -> dict:
        from ..sim import datasets
        j = datasets.job()
        if j is None or not j.running:
            return {"status": "idle"}
        j.stop()
        return j.status()

    def m_list_datasets(self) -> dict:
        from ..sim import datasets
        return {"folder": str(datasets.root()), "datasets": datasets.list_datasets()}

    def m_get_dataset(self, name: str, first: int = 0, count: int = 50) -> dict:
        from ..sim import datasets
        _, eps = datasets.load(name)
        first, count = max(0, int(first)), max(1, min(int(count), 500))
        return {**datasets.summary(name), "episode_list": eps[first:first + count]}

    def m_get_episode(self, name: str, episode: int, camera: str = "top", frames: int = 4) -> dict:
        """One episode's metadata and a strip of evenly spaced frames from one camera (PNG)."""
        import io

        from PIL import Image

        from ..sim import datasets
        ep = datasets.episode(name, int(episode))
        imgs = datasets.episode_frames(name, int(episode), camera)
        k = max(1, min(int(frames), 12))
        idx = [round(i * (len(imgs) - 1) / max(k - 1, 1)) for i in range(k)]
        strip = np.concatenate([imgs[i] for i in idx], axis=1)
        buf = io.BytesIO()
        Image.fromarray(strip).save(buf, "PNG")
        return {**{k_: v for k_, v in ep.items() if k_ not in ("state", "action")},
                "frames_shown": idx, "camera": camera,
                "grip_command_frames": _runs(ep["action"][:, 6] > 0.5),
                "png_base64": base64.b64encode(buf.getvalue()).decode("ascii")}

    def m_delete_episode(self, name: str, episode: int) -> dict:
        from ..sim import datasets
        j = datasets.job()
        if j is not None and j.running and j.kwargs.get("name") == name:
            raise ApiError(f"'{name}' is being generated — stop that first")
        return datasets.delete_episode(name, int(episode))

    # ---- training models (Phase 6c) -------------------------------------------------
    def m_train_model(self, dataset: str, name: str, kind: str = "pickpoint", steps: int | None = None,
                      batch: int = 32, pretrained: bool = True, wait: bool = False) -> dict:
        """Train a model on a recorded dataset in the training environment (background job)."""
        from ..sim import models
        j = models.start_training(dataset, name, kind, steps, batch, pretrained=pretrained)
        if wait:
            j.wait()
        return j.status()

    def m_evaluate_model(self, name: str, scenes: int = 20, first_seed: int = 100000, wait: bool = False) -> dict:
        """Run a model in random scenes it has never seen (background job)."""
        from ..sim import models
        j = models.start_evaluation(name, scenes, first_seed)
        if wait:
            j.wait()
        return j.status()

    def m_model_job(self, stop: bool = False) -> dict:
        from ..sim import models
        j = models.job()
        if j is None:
            return {"status": "idle"}
        if stop and j.running:
            j.stop()
        st = j.status()
        if j.kind == "train":
            st["loss_history"] = [[s, round(l, 4)] for s, l, _ in j.history[-60:]]
        return st

    def m_list_models(self) -> dict:
        from ..sim import models
        ok, why = models.available()
        return {"training_ready": ok, **({"setup": why} if not ok else {}), "folder": str(models.root()),
                "models": [{k: v for k, v in m.items() if k not in ("path",)} for m in models.list_models()]}

    def m_get_model(self, name: str) -> dict:
        from ..sim import models
        return {**models.model_info(name), "scenes": models.evaluation_detail(name)}

    def m_delete_model(self, name: str) -> dict:
        from ..sim import models
        models.delete_model(name)
        return {"deleted": name}
