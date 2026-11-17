"""
Trained pick models, from the app's side (PLAN §4.9, Phase 6c). No PyTorch here: training,
evaluation and inference run in the **training environment** (``.venv-train``: Python + PyTorch
+ CUDA) as worker processes (``cellsim/train/worker.py``) that talk JSON lines.

* :func:`start_training` / :func:`start_evaluation` — one background :class:`WorkerJob` at a
  time (they share the GPU); the Train panel and Claude (MCP) watch the same job.
* :func:`list_models` — every model with its card (what, how trained, validation) and its last
  evaluation.
* :class:`Predictor` — a model kept loaded in a worker for the AI pick card ("where is the red
  can?").

Models live in ``%APPDATA%/CellSim/models/<name>/``.
"""
from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from . import datasets as D

ROOT = Path(__file__).resolve().parents[2]
KINDS = {"pickpoint": "Pick point — looks once, says which part (the planner moves the arm)",
         "act": "Visuomotor policy (ACT) — drives the arm itself from the cameras"}


def root() -> Path:
    return Path(os.environ.get("APPDATA") or Path.home() / ".config") / "CellSim" / "models"


def train_python() -> Path | None:
    """The training environment's Python (``CELLSIM_TRAIN_PYTHON`` overrides)."""
    p = os.environ.get("CELLSIM_TRAIN_PYTHON")
    cands = [Path(p)] if p else [ROOT / ".venv-train" / "Scripts" / "python.exe", ROOT / ".venv-train" / "bin" / "python"]
    return next((c for c in cands if c.exists()), None)


def available() -> tuple[bool, str]:
    py = train_python()
    if py is None:
        return False, ("The training environment isn't installed — run scripts/setup_training.py "
                       "(PyTorch with CUDA, about 3 GB)")
    return True, str(py)


def _env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def _flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def check_name(name: str) -> str:
    return D.check_name(name)


# --------------------------------------------------------------------------- the background job
class WorkerJob:
    """A training or evaluation worker running in the background; its JSON lines become status."""

    def __init__(self, kind: str, model: str, args: list[str], meta: dict):
        ok, why = available()
        if not ok:
            raise ValueError(why)
        self.kind, self.model, self.meta = kind, model, meta
        self.events: list[dict] = []
        self.last: dict = {}
        self.history: list[tuple[int, float, float | None]] = []      # (step, loss, val_loss)
        self.scenes: list[dict] = []
        self.result: dict | None = None
        self.error: str | None = None
        self.started = time.time()
        self._stopped = False
        self.proc = subprocess.Popen([why, "-m", "cellsim.train.worker", kind, "--model", model, *args], cwd=ROOT,
                                     env=_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                     encoding="utf-8", errors="replace", creationflags=_flags())
        self._err: list[str] = []
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._read_err, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            self.events.append(ev)
            self.events = self.events[-200:]
            e = ev.get("event")
            if e == "progress":
                self.last = ev
                if "loss" in ev:
                    self.history.append((ev["step"], ev["loss"], ev.get("val_loss")))
            elif e == "scene":
                self.scenes.append(ev)
                self.last = ev
            elif e == "done":
                self.result = ev.get("card") or ev.get("result")
            elif e == "error":
                self.error = ev.get("message")
            elif e == "start":
                self.meta.update({k: v for k, v in ev.items() if k != "event"})

    def _read_err(self) -> None:
        for line in self.proc.stderr:
            self._err.append(line.rstrip())
            self._err = self._err[-60:]

    @property
    def running(self) -> bool:
        return self.proc.poll() is None

    def stop(self) -> None:
        """Training stops gracefully after the current step (the model so far is saved);
        an evaluation is ended."""
        self._stopped = True
        if self.kind == "train":
            d = root() / self.model
            d.mkdir(parents=True, exist_ok=True)
            (d / "STOP").write_text("stop")
        else:
            self.proc.terminate()

    def wait(self, timeout: float | None = None) -> None:
        try:
            self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            pass
        time.sleep(0.2)                                 # let the reader thread take the last lines

    def status(self) -> dict:
        st = "running" if self.running else ("failed" if (self.error or (self.proc.returncode and not self._stopped))
                                              else "stopped" if self._stopped and self.result is None else "done")
        out = {"status": st, "job": self.kind, "model": self.model, **self.meta,
               "elapsed_s": round(time.time() - self.started)}
        L = self.last
        if self.kind == "train":
            for k in ("phase", "step", "steps", "loss", "val_loss", "val_px_error", "val_within_8px", "l1",
                      "grip_bce", "it_s", "eta_s", "gpu", "gpu_mem_mb", "done", "total", "params", "pretrained"):
                if k in L:
                    out[k] = L[k]
        else:
            if self.scenes:
                out["scenes_done"] = self.scenes[-1]["n"]
                out["of"] = self.scenes[-1]["of"]
                out["so_far"] = self.scenes[-1]["so_far"]
                out["last_scene"] = {k: v for k, v in self.scenes[-1].items() if k not in ("event", "so_far")}
        if self.result is not None:
            out["result"] = self.result
        if st == "failed":
            out["error"] = self.error or ("\n".join(self._err[-8:]) or f"exit code {self.proc.returncode}")
        return out


_JOB: WorkerJob | None = None


def job() -> WorkerJob | None:
    return _JOB


def _start(kind: str, model: str, args: list[str], meta: dict) -> WorkerJob:
    global _JOB
    if _JOB is not None and _JOB.running:
        raise ValueError(f"Already {'training' if _JOB.kind == 'train' else 'evaluating'} '{_JOB.model}' — "
                         "stop it first (they share the GPU)")
    _JOB = WorkerJob(kind, model, args, meta)
    return _JOB


def start_training(dataset: str, name: str, kind: str = "pickpoint", steps: int | None = None, batch: int = 32,
                   lr: float | None = None, pretrained: bool = True, chunk: int = 20,
                   size: tuple[int, int] | None = None, state_noise: float | None = None,
                   state_dropout: float | None = None) -> WorkerJob:
    """Train model ``name`` (a new one, or replace it) on dataset ``dataset``. ACT only:
    ``state_noise`` (rad) and ``state_dropout`` (0-1) keep it from just copying the arm's joints."""
    check_name(name)
    D.load(dataset)                                   # it exists
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    steps = int(steps or (3000 if kind == "pickpoint" else 20000))
    if not 10 <= steps <= 1_000_000:
        raise ValueError("steps must be 10-1000000")
    args = ["--dataset", dataset, "--kind", kind, "--steps", str(steps), "--batch", str(int(batch)),
            "--lr", str(float(lr or (3e-4 if kind == "pickpoint" else 1e-4))), "--chunk", str(int(chunk))]
    if size:
        args += ["--width", str(int(size[0])), "--height", str(int(size[1]))]
    if not pretrained:
        args.append("--no-pretrained")
    if state_noise is not None:
        args += ["--state-noise", str(float(state_noise))]
    if state_dropout is not None:
        if not 0 <= float(state_dropout) < 1:
            raise ValueError("state_dropout must be 0-1")
        args += ["--state-dropout", str(float(state_dropout))]
    return _start("train", name, args, {"dataset": dataset, "kind": kind, "steps": steps})


def start_evaluation(name: str, scenes: int = 20, first_seed: int = 100000, videos: int = 4,
                     template: str | None = None, family: str | None = None) -> WorkerJob:
    """Run model ``name`` in ``scenes`` random scenes it has never seen (seeds from ``first_seed``)."""
    info = model_info(name)
    if not 1 <= int(scenes) <= 2000:
        raise ValueError("scenes must be 1-2000")
    args = ["--scenes", str(int(scenes)), "--first-seed", str(int(first_seed)), "--videos", str(int(videos))]
    if template:
        args += ["--template", template]
    if family:
        args += ["--family", family]
    return _start("evaluate", name, args, {"kind": info.get("kind"), "scenes": int(scenes),
                                           "first_seed": int(first_seed)})


# --------------------------------------------------------------------------- the models on disk
def model_info(name: str) -> dict:
    d = root() / check_name(name)
    card = d / "card.json"
    if not card.exists():
        names = [m["name"] for m in list_models()]
        raise ValueError(f"No trained model '{name}'. Models: {', '.join(names) or 'none yet'}")
    out = json.loads(card.read_text(encoding="utf-8"))
    ev = d / "eval.json"
    if ev.exists():
        e = json.loads(ev.read_text(encoding="utf-8"))
        out["evaluation"] = {k: v for k, v in e.items() if k != "scenes_detail"}
        out["evaluation"]["videos"] = sorted(str(p) for p in (d / "eval_videos").glob("*.mp4"))
    out["path"] = str(d)
    return out


def evaluation_detail(name: str) -> list[dict]:
    ev = root() / check_name(name) / "eval.json"
    return json.loads(ev.read_text(encoding="utf-8")).get("scenes_detail", []) if ev.exists() else []


def list_models() -> list[dict]:
    if not root().exists():
        return []
    out = []
    for d in sorted(root().iterdir()):
        if (d / "card.json").exists():
            try:
                out.append(model_info(d.name))
            except (ValueError, OSError):
                continue
    return out


def delete_model(name: str) -> None:
    d = root() / check_name(name)
    j = job()
    if j is not None and j.running and j.model == name:
        raise ValueError(f"'{name}' is being trained or evaluated — stop that first")
    if not d.exists():
        raise ValueError(f"No model '{name}'")
    _PRED.pop(name, None)
    shutil.rmtree(d)


# --------------------------------------------------------------------------- using a model
class Predictor:
    """A model loaded in a ``serve`` worker; ask it where to pick."""

    def __init__(self, name: str):
        ok, py = available()
        if not ok:
            raise ValueError(py)
        self.name = name
        self.card = model_info(name)
        self.proc = subprocess.Popen([py, "-m", "cellsim.train.worker", "serve", "--model", name], cwd=ROOT, env=_env(),
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, encoding="utf-8", creationflags=_flags())
        self._lock = threading.Lock()
        first = self._line(120)
        if first.get("event") != "ready":
            raise ValueError(f"The model '{name}' didn't start: {first.get('message', first)}")

    def _line(self, timeout: float) -> dict:
        box: list[str] = []
        t = threading.Thread(target=lambda: box.append(self.proc.stdout.readline()), daemon=True)
        t.start()
        t.join(timeout)
        if not box or not box[0]:
            raise ValueError(f"The model '{self.name}' stopped answering")
        return json.loads(box[0])

    def ask(self, q: dict, timeout: float = 60) -> dict:
        with self._lock:
            self.proc.stdin.write(json.dumps(q) + "\n")
            self.proc.stdin.flush()
            r = self._line(timeout)
        if "error" in r:
            raise ValueError(r["error"])
        return r

    def point(self, rgb: np.ndarray, instruction: str) -> tuple[float, float]:
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, "PNG")
        uv = self.ask({"op": "point", "png": base64.b64encode(buf.getvalue()).decode("ascii"),
                       "instruction": instruction})["uv"]
        return float(uv[0]), float(uv[1])

    def close(self) -> None:
        try:
            self.proc.stdin.write(json.dumps({"op": "quit"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(5)
        except Exception:
            self.proc.kill()


_PRED: dict[str, Predictor] = {}


def predictor(name: str) -> Predictor:
    """The model kept loaded (started on first use; restarted if it died)."""
    p = _PRED.get(name)
    if p is None or p.proc.poll() is not None:
        p = _PRED[name] = Predictor(name)
    return p
