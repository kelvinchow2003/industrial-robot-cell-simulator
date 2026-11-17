"""
The training worker (PLAN §4.9, Phase 6c). It runs in ``.venv-train`` (PyTorch + CUDA), started
by the app or by Claude through ``sim/models.py``; it talks JSON lines on stdout.

    python -m cellsim.train.worker train    --dataset D --model M --kind pickpoint|act [--steps N ...]
    python -m cellsim.train.worker evaluate --model M [--scenes 20 --first-seed 100000 --videos 4]
    python -m cellsim.train.worker serve    --model M        # stdin requests -> stdout answers

Every stdout line is one JSON object with an ``event``: ``start``, ``progress``, ``checkpoint``,
``scene``, ``done`` or ``error``. Models live in ``%APPDATA%/CellSim/models/<name>/``:
``model.pt`` (weights + everything needed to rebuild), ``card.json`` (what it is, how it was
trained, validation results), ``eval.json`` and failure videos after an evaluation.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np


def emit(event: str, **kw) -> None:
    print(json.dumps({"event": event, **kw}, default=float), flush=True)


def models_root() -> Path:
    return Path(os.environ.get("APPDATA") or Path.home() / ".config") / "CellSim" / "models"


def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _gpu() -> dict:
    import torch
    if not torch.cuda.is_available():
        return {"gpu": None}
    return {"gpu": torch.cuda.get_device_name(0), "gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20)}


# --------------------------------------------------------------------------- training
def train(a) -> None:
    import torch

    from ..sim import datasets as D
    from . import data, models
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True            # fixed image sizes: let cuDNN pick its fastest kernels
    rng = np.random.default_rng(a.seed)
    dev = _device()
    out = models_root() / a.model
    out.mkdir(parents=True, exist_ok=True)
    info, _ = D.load(a.dataset)
    eps, S, A, _E = data.episodes_table(a.dataset)
    train_eps, val_eps = data.split(eps, 0.1, a.seed)
    vocab = data.vocabulary(eps)
    stop_file = out / "STOP"
    stop_file.unlink(missing_ok=True)
    emit("start", model=a.model, kind=a.kind, dataset=a.dataset, episodes=len(eps), device=str(dev), **_gpu())

    def cache_progress(cam):
        return lambda k, n: emit("progress", phase=f"preparing {cam} frames", done=k, total=n)

    if a.kind == "pickpoint":
        size = (a.width or 320, a.height or 240)
        imgs = data.frames(a.dataset, "top", size, cache_progress("table camera"))
        tr = data.PickPointSamples.build(a.dataset, eps, A, _E, train_eps)
        va = data.PickPointSamples.build(a.dataset, eps, A, _E, val_eps)
        if not len(tr):
            raise SystemExit("No usable frames: the dataset needs a table camera and episodes recorded with labels")
        model = models.PickPointNet(vocab, size, pretrained=not a.no_pretrained).to(dev)
    else:
        size = (a.width or 160, a.height or 120)
        cams = [k.split(".")[-1] for k, f in info["features"].items() if f["dtype"] == "video"]
        imgs = {c: data.frames(a.dataset, c, size, cache_progress(c)) for c in cams}
        tr = data.PolicySamples.build(eps, train_eps)
        va = data.PolicySamples.build(eps, val_eps)
        if not len(tr):
            raise SystemExit("No successful episodes to learn from")
        stats = {"mean": S.mean(0).tolist(), "std": S.std(0).tolist()}
        model = models.ActPolicy(vocab, cams, size, a.chunk, pretrained=not a.no_pretrained, stats=stats).to(dev)
    emit("progress", phase="training", step=0, steps=a.steps, params=models.count_params(model),
         pretrained=model.pretrained, train_samples=len(tr), val_samples=len(va))

    trunk = [p for n, p in model.named_parameters() if n.startswith("trunk.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("trunk.")]
    opt = torch.optim.AdamW([{"params": trunk, "lr": a.lr * 0.1}, {"params": rest, "lr": a.lr}], weight_decay=1e-4)
    warm = min(500, a.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(warm, 1)) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    def batch(samples, n, augment):
        pick = rng.integers(0, len(samples), n)
        if a.kind == "pickpoint":
            im = np.stack([imgs[samples.frame[i]] for i in pick])
            uv = samples.uv[pick].copy()
            if augment:                              # shift the picture (and the answer) a little
                im, uv = _shift(im, uv, rng, 12)
            x = torch.from_numpy(im).to(dev)
            if augment:
                x = _jitter(x)
            return x, [samples.task[i] for i in pick], torch.from_numpy(uv).to(dev)
        fr = samples.frame[pick]
        ims = {}
        for c in model.cameras:
            x = torch.from_numpy(np.stack([imgs[c][i] for i in fr])).to(dev)
            ims[c] = _jitter(x) if augment else x
        idx = fr[:, None] + np.arange(a.chunk)[None]
        valid = idx <= samples.last[pick][:, None]
        idx = np.minimum(idx, samples.last[pick][:, None])
        st = torch.from_numpy(S[fr]).to(dev)
        if augment:                                  # don't let it just copy the arm's joints: noise, and
            st = st + torch.randn_like(st) * torch.tensor([a.state_noise] * 6 + [0.0], device=dev)
            if a.state_dropout > 0:                  # sometimes no joints at all (it must look)
                keep = (torch.rand(st.shape[0], 1, device=dev) >= a.state_dropout).float()
                st = torch.cat([st[:, :6] * keep + model.s_mean * (1 - keep), st[:, 6:]], 1)
        return ims, st, [samples.task[i] for i in pick], torch.from_numpy(A[idx]).to(dev), \
            torch.from_numpy(valid).to(dev)

    def step_loss(b):
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            if a.kind == "pickpoint":
                x, texts, uv = b
                logits = model(x, texts)
                return model.loss(logits.float(), uv), {}, logits
            ims, st, texts, act, valid = b
            pred = model(ims, st, texts)
            loss, parts = model.loss(pred.float(), act, valid)
            return loss, parts, pred

    def validate() -> dict:
        if not len(va):
            return {}
        model.eval()
        losses, errs = [], []
        with torch.no_grad():
            for _ in range(max(1, min(8, len(va) // a.batch))):
                b = batch(va, a.batch, False)
                loss, parts, out_ = step_loss(b)
                losses.append(float(loss))
                if a.kind == "pickpoint":
                    uv = models.PickPointNet.peak(out_.float())
                    w, h = size
                    errs.append(((uv - b[2]) * torch.tensor([w, h], device=dev)).norm(dim=1).cpu().numpy())
        model.train()
        r = {"val_loss": round(float(np.mean(losses)), 4)}
        if errs:
            e = np.concatenate(errs)
            r.update(val_px_error=round(float(np.median(e)), 2), val_within_8px=round(float((e < 8).mean()), 3))
        return r

    model.train()
    t0 = time.perf_counter()
    hist = []
    last_val: dict = {}
    for step in range(1, a.steps + 1):
        b = batch(tr, a.batch, True)
        loss, parts, _ = step_loss(b)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        hist.append(loss.item())
        if step % a.log_every == 0 or step == a.steps:
            if step % (a.log_every * 10) == 0 or step == a.steps:
                last_val = validate()
            el = time.perf_counter() - t0
            emit("progress", phase="training", step=step, steps=a.steps, loss=round(float(np.mean(hist[-a.log_every:])), 4),
                 lr=opt.param_groups[1]["lr"], it_s=round(step / el, 2), eta_s=round(el / step * (a.steps - step)),
                 **last_val, **{k: round(v, 4) for k, v in parts.items()}, **_gpu())
        if step % a.save_every == 0:
            models.save(model, out / "last.pt", {"step": step})
            emit("checkpoint", step=step, path=str(out / "last.pt"))
        if stop_file.exists():
            emit("progress", phase="stopping", step=step, steps=a.steps)
            break
    final = validate()
    models.save(model, out / "model.pt", {"step": step})
    (out / "last.pt").unlink(missing_ok=True)
    # what the episodes really are (a dataset's metadata keeps the first recording's template even
    # when episodes of another kind were added later)
    from collections import Counter
    tmpl = Counter(e.get("template") for e in eps).most_common(1)[0][0] or info.get("cellsim", {}).get("template")
    fam = Counter(e.get("family") for e in eps if e.get("template") == tmpl).most_common(1)[0][0]         or info.get("cellsim", {}).get("family")
    card = {"name": a.model, "kind": a.kind, "dataset": a.dataset, "template": tmpl,
            "family": fam, "steps": step, "planned_steps": a.steps,
            "batch": a.batch, "lr": a.lr, "image_size": list(size), "fps": info["fps"],
            "cameras": ["top"] if a.kind == "pickpoint" else model.cameras,
            **({"chunk": a.chunk, "state_noise": a.state_noise, "state_dropout": a.state_dropout}
               if a.kind == "act" else {}), "pretrained": model.pretrained,
            "params": models.count_params(model), "train_episodes": len(train_eps), "val_episodes": len(val_eps),
            "train_minutes": round((time.perf_counter() - t0) / 60, 1), "final_loss": round(float(np.mean(hist[-50:])), 4),
            **final, "created": time.strftime("%Y-%m-%d %H:%M"), **_gpu()}
    (out / "card.json").write_text(json.dumps(card, indent=2))
    emit("done", card=card)


def _shift(im: np.ndarray, uv: np.ndarray, rng, px: int):
    B, H, W, _ = im.shape
    out = np.empty_like(im)
    uv = uv.copy()
    for i in range(B):
        dx, dy = rng.integers(-px, px + 1, 2)
        out[i] = np.roll(np.roll(im[i], dy, 0), dx, 1)
        uv[i, 0] += dx / W
        uv[i, 1] += dy / H
    return out, np.clip(uv, 0, 0.999)


def _jitter(x):
    """Brightness / contrast / colour jitter on a uint8 B×H×W×3 tensor (stays uint8)."""
    import torch
    B = x.shape[0]
    f = x.float()
    gain = 1 + (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.4
    bias = (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 30
    tint = 1 + (torch.rand(B, 1, 1, 3, device=x.device) - 0.5) * 0.1
    return (f * gain * tint + bias).clamp(0, 255).to(torch.uint8)


# --------------------------------------------------------------------------- using a model
class Runner:
    """A loaded model as the callables the rollouts expect."""

    def __init__(self, name: str):
        import torch

        from . import models
        self.dir = models_root() / name
        p = self.dir / "model.pt"
        if not p.exists():
            raise SystemExit(f"No trained model '{name}' (looked for {p})")
        self.card = json.loads((self.dir / "card.json").read_text()) if (self.dir / "card.json").exists() else {}
        self.dev = _device()
        self.model = models.load(p, self.dev)
        self.torch = torch

    def _img(self, rgb: np.ndarray):
        from PIL import Image
        w, h = self.model.size
        if rgb.shape[1] != w or rgb.shape[0] != h:
            rgb = np.asarray(Image.fromarray(rgb).resize((w, h), Image.BILINEAR))
        return self.torch.from_numpy(np.ascontiguousarray(rgb))[None].to(self.dev)

    def point(self, rgb: np.ndarray, instruction: str) -> tuple[float, float]:
        from .models import PickPointNet
        with self.torch.no_grad():
            uv = PickPointNet.peak(self.model(self._img(rgb), [instruction]).float())[0]
        return float(uv[0]), float(uv[1])

    def act(self, obs) -> np.ndarray:
        with self.torch.no_grad():
            ims = {c: self._img(obs.images[c]) for c in self.model.cameras}
            st = self.torch.from_numpy(np.asarray(obs.state, np.float32))[None].to(self.dev)
            pred = self.model(ims, st, [obs.instruction])
            return self.model.actions(pred.float())[0].cpu().numpy()


def evaluate(a) -> None:
    from ..sim import rollout
    r = Runner(a.model)
    card = r.card
    kind = card.get("kind", r.model.kind)
    template = a.template or card.get("template") or "pick_place"
    family = a.family or card.get("family") or "mixed"
    vids = r.dir / "eval_videos"
    vids.mkdir(exist_ok=True)
    for f in vids.glob("*.mp4"):
        f.unlink()
    emit("start", model=a.model, kind=kind, scenes=a.scenes, first_seed=a.first_seed, template=template,
         family=family, **_gpu())
    outs = []
    shown = 0
    for k in range(a.scenes):
        seed = a.first_seed + k
        try:
            if kind == "pickpoint" and template == "depalletize":
                want_video = shown < a.videos
                o = rollout.run_depal(seed, r.point, tuple(card.get("image_size", (320, 240))),
                                      video_dir=str(vids) if want_video else None)
                if o.video and o.success:
                    Path(o.video).unlink(missing_ok=True)
                    o.video = None
                elif o.video:
                    shown += 1
            elif kind == "pickpoint":
                o = rollout.run_pickpoint(template, seed, r.point, family, tuple(card.get("image_size", (320, 240))))
            else:
                want_video = shown < a.videos
                o = rollout.run_policy(template, seed, r.act, family, card.get("fps", 10), tuple(r.model.size),
                                       tuple(r.model.cameras), video_dir=str(vids) if want_video else None)
                if o.video and o.success:              # keep videos of failures only
                    Path(o.video).unlink(missing_ok=True)
                    o.video = None
                elif o.video:
                    shown += 1
        except Exception as e:                        # a scene that breaks shouldn't stop the evaluation
            o = rollout.Outcome(seed, "", "error", f"{type(e).__name__}: {e}")
        outs.append(o)
        emit("scene", n=k + 1, of=a.scenes, **o.to_dict(), so_far=rollout.summarize(outs))
    res = {"model": a.model, "kind": kind, "template": template, "family": family, "first_seed": a.first_seed,
           **rollout.summarize(outs), "scenes_detail": [o.to_dict() for o in outs],
           "evaluated": time.strftime("%Y-%m-%d %H:%M")}
    (r.dir / "eval.json").write_text(json.dumps(res, indent=2))
    emit("done", result={k: v for k, v in res.items() if k != "scenes_detail"})


def serve(a) -> None:
    """One request per stdin line: {"op": "point", "png": b64, "instruction": "..."} → {"uv": [u, v]};
    {"op": "act", "images": {cam: b64 png}, "state": [7], "instruction": "...", "t": s} → {"actions": K×7};
    {"op": "card"} → the model card. Answers one JSON line each."""
    from PIL import Image

    from ..sim.rollout import Observation
    r = Runner(a.model)
    emit("ready", card=r.card, **_gpu())

    def img(b64):
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            q = json.loads(line)
            if q.get("op") == "point":
                print(json.dumps({"uv": r.point(img(q["png"]), q["instruction"])}), flush=True)
            elif q.get("op") == "act":
                obs = Observation({c: img(v) for c, v in q["images"].items()}, np.asarray(q["state"], np.float32),
                                  q["instruction"], float(q.get("t", 0)))
                print(json.dumps({"actions": r.act(obs).round(5).tolist()}), flush=True)
            elif q.get("op") == "card":
                print(json.dumps({"card": r.card}), flush=True)
            elif q.get("op") == "quit":
                return
            else:
                print(json.dumps({"error": f"unknown op {q.get('op')!r}"}), flush=True)
        except Exception as e:
            print(json.dumps({"error": f"{type(e).__name__}: {e}"}), flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cellsim.train.worker")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--dataset", required=True)
    t.add_argument("--model", required=True)
    t.add_argument("--kind", choices=["pickpoint", "act"], default="pickpoint")
    t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--chunk", type=int, default=20)
    t.add_argument("--width", type=int, default=0)
    t.add_argument("--height", type=int, default=0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--log-every", type=int, default=20)
    t.add_argument("--save-every", type=int, default=500)
    t.add_argument("--no-pretrained", action="store_true")
    t.add_argument("--state-noise", type=float, default=0.01, help="ACT: joint noise during training (rad)")
    t.add_argument("--state-dropout", type=float, default=0.0, help="ACT: share of samples with the joints hidden")
    e = sub.add_parser("evaluate")
    e.add_argument("--model", required=True)
    e.add_argument("--scenes", type=int, default=20)
    e.add_argument("--first-seed", type=int, default=100000)
    e.add_argument("--template", default=None)
    e.add_argument("--family", default=None)
    e.add_argument("--videos", type=int, default=4)
    s = sub.add_parser("serve")
    s.add_argument("--model", required=True)
    a = ap.parse_args(argv)
    try:
        {"train": train, "evaluate": evaluate, "serve": serve}[a.cmd](a)
    except SystemExit as ex:
        if ex.code not in (None, 0):
            emit("error", message=str(ex.code))
            return 1
    except Exception as ex:
        emit("error", message=f"{type(ex).__name__}: {ex}", trace=traceback.format_exc()[-2000:])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
