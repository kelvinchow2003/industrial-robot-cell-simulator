"""
Training data from a recorded LeRobot dataset (``sim/datasets.py``), for the two model kinds.

Video frames are decoded once into an on-disk uint8 cache per (camera, size), so training
reads random frames quickly without holding the whole dataset in RAM:
``%APPDATA%/CellSim/cache/<dataset>/<camera>_<w>x<h>.u8`` (+ a small .json describing it).

* :class:`PickPointSamples` — table-camera frames from the start of each episode up to the
  moment the gripper closes (the part hasn't moved yet), with where the instructed part is
  (``labels.top.pick``, fractions of the image). Depalletizing episodes give one sample per
  pick that worked: the frame of the look and where the cup went (``labels.top.looks``).
* :class:`PolicySamples` — every frame: the cameras, the state, and the next ``chunk`` actions.

No PyTorch here (plain numpy), so it can be tested anywhere.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..sim import datasets as D


def cache_dir(name: str) -> Path:
    return Path(os.environ.get("APPDATA") or Path.home() / ".config") / "CellSim" / "cache" / D.check_name(name)


def frames(name: str, camera: str, size: tuple[int, int], progress=None) -> np.memmap:
    """All frames of one camera, every episode in order, resized to ``size`` (w, h):
    a (total_frames, h, w, 3) uint8 memmap. Built on first use (or when the dataset changed)."""
    import av
    from PIL import Image
    info, eps = D.load(name)
    w, h = size
    d = cache_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    f, meta_f = d / f"{camera}_{w}x{h}.u8", d / f"{camera}_{w}x{h}.json"
    key = {"frames": info["total_frames"], "episodes": [e["length"] for e in eps], "camera": camera, "size": [w, h]}
    if f.exists() and meta_f.exists() and json.loads(meta_f.read_text()) == key:
        return np.memmap(f, np.uint8, "r", shape=(info["total_frames"], h, w, 3))
    mm = np.memmap(f, np.uint8, "w+", shape=(info["total_frames"], h, w, 3))
    i = 0
    for k, e in enumerate(eps):
        path = D._video_file(D.path_of(name), e["episode_index"], camera)
        with av.open(str(path)) as c:
            n = 0
            for fr in c.decode(video=0):
                if n >= e["length"]:
                    break
                img = fr.to_ndarray(format="rgb24")
                if img.shape[1] != w or img.shape[0] != h:
                    img = np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))
                mm[i + n] = img
                n += 1
        if n < e["length"]:                       # a short video: repeat its last frame
            mm[i + n:i + e["length"]] = mm[i + n - 1]
        i += e["length"]
        if progress:
            progress(k + 1, len(eps))
    mm.flush()
    meta_f.write_text(json.dumps(key))
    return np.memmap(f, np.uint8, "r", shape=(info["total_frames"], h, w, 3))


def episodes_table(name: str) -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray]:
    """Episodes, and for every frame: state (N, 7), action (N, 7), episode number (N,)."""
    import pyarrow.parquet as pq
    _, eps = D.load(name)
    S, A, E = [], [], []
    for e in eps:
        t = pq.read_table(D._data_file(D.path_of(name), e["episode_index"]))
        S.append(np.asarray(t.column("observation.state").to_pylist(), np.float32))
        A.append(np.asarray(t.column("action").to_pylist(), np.float32))
        E.append(np.full(t.num_rows, e["episode_index"]))
    return eps, np.concatenate(S), np.concatenate(A), np.concatenate(E)


def split(eps: list[dict], val_fraction: float = 0.1, seed: int = 0) -> tuple[set[int], set[int]]:
    """Train / validation episode numbers (whole episodes, so validation scenes are unseen)."""
    idx = np.array([e["episode_index"] for e in eps])
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    n_val = max(1, int(round(len(idx) * val_fraction))) if len(idx) > 1 else 0
    return set(idx[n_val:].tolist()), set(idx[:n_val].tolist())


def words(text: str) -> list[str]:
    import re
    return re.findall(r"[a-z]+", text.lower())


def vocabulary(eps: list[dict]) -> list[str]:
    v = sorted({w for e in eps for t in e["tasks"] for w in words(t)})
    return ["<unk>", *v]


@dataclass
class PickPointSamples:
    """(frame index into the top-camera cache, instruction, target uv) for each usable frame."""
    frame: np.ndarray
    task: list[str]
    uv: np.ndarray
    episode: np.ndarray

    @classmethod
    def build(cls, name: str, eps: list[dict], actions: np.ndarray, ep_of_frame: np.ndarray,
              only: set[int] | None = None, successes_only: bool = False) -> "PickPointSamples":
        fr, task, uv, epi = [], [], [], []
        start = 0
        for e in eps:
            n = e["length"]
            lab = (e.get("labels") or {}).get("top")
            if lab and "looks" in lab:               # depalletizing: one sample per pick that worked
                if only is None or e["episode_index"] in only:
                    for lk in lab["looks"]:
                        if lk.get("outcome") == "success" and lk.get("uv") and lk["frame"] < n:
                            fr.append(start + lk["frame"])
                            task.append(e["tasks"][0])
                            uv.append(lk["uv"])
                            epi.append(e["episode_index"])
                start += n
                continue
            ok = lab and lab.get("pick_visible") and (only is None or e["episode_index"] in only)
            if ok and successes_only and not e.get("success", True):
                ok = False
            if ok:
                g = actions[start:start + n, 6]
                closes = int(np.argmax(g > 0.5)) if (g > 0.5).any() else n
                for i in range(start, start + max(1, closes)):       # before the part moves
                    fr.append(i)
                    task.append(e["tasks"][0])
                    uv.append(lab["pick"])
                    epi.append(e["episode_index"])
            start += n
        return cls(np.array(fr, np.int64), task, np.array(uv, np.float32).reshape(-1, 2), np.array(epi))

    def __len__(self) -> int:
        return len(self.frame)


@dataclass
class PolicySamples:
    """Every frame of the chosen episodes, with the index of its episode's last frame
    (action chunks never run into the next episode)."""
    frame: np.ndarray
    last: np.ndarray
    task: list[str]

    @classmethod
    def build(cls, eps: list[dict], only: set[int] | None = None, successes_only: bool = True) -> "PolicySamples":
        fr, last, task = [], [], []
        start = 0
        for e in eps:
            n = e["length"]
            use = (only is None or e["episode_index"] in only) and (e.get("success", True) or not successes_only)
            if use:
                fr.extend(range(start, start + n))
                last.extend([start + n - 1] * n)
                task.extend([e["tasks"][0]] * n)
            start += n
        return cls(np.array(fr, np.int64), np.array(last, np.int64), task)

    def __len__(self) -> int:
        return len(self.frame)
