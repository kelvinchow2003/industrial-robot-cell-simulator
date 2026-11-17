"""
The trainable models (PyTorch; runs in the training environment ``.venv-train``).

* :class:`PickPointNet` — "where is *the red can*?": a ResNet-18 image trunk (stride 16), the
  instruction as a bag of words that modulates the features (FiLM), and a heat map over the
  image. The answer is the heat map's peak (refined to sub-cell accuracy).
* :class:`ActPolicy` — an ACT-style visuomotor policy: ResNet-18 features from each camera,
  the joint / gripper state and the instruction go through a transformer encoder; a decoder
  with one query per future frame predicts the next ``chunk`` actions (6 joint targets,
  normalised, + a gripper logit). Without ACT's CVAE: the teacher is deterministic.

Both store everything needed to use them (vocabulary, image size, normalisation) in their
checkpoint, so :func:`load` rebuilds them from the file alone.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import words

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def resnet18_trunk(pretrained: bool, upto: str = "layer4") -> tuple[nn.Module, int, bool]:
    """ResNet-18 up to ``layer3`` (stride 16, 256 ch) or ``layer4`` (stride 32, 512 ch).
    Returns (trunk, channels, whether ImageNet weights were loaded)."""
    import torchvision
    loaded = False
    weights = None
    if pretrained:
        try:
            weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
            net = torchvision.models.resnet18(weights=weights)
            loaded = True
        except Exception:                      # offline: train from scratch
            net = torchvision.models.resnet18(weights=None)
    else:
        net = torchvision.models.resnet18(weights=None)
    layers = [net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3]
    ch = 256
    if upto == "layer4":
        layers.append(net.layer4)
        ch = 512
    return nn.Sequential(*layers), ch, loaded


def normalise_images(x: torch.Tensor) -> torch.Tensor:
    """uint8 B×H×W×3 → float B×3×H×W, ImageNet-normalised."""
    x = x.permute(0, 3, 1, 2).float() / 255.0
    return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)


class Words(nn.Module):
    """An instruction as the mean of its words' embeddings (unknown words are ignored)."""

    def __init__(self, vocab: list[str], dim: int):
        super().__init__()
        self.vocab = list(vocab)
        self.index = {w: i for i, w in enumerate(self.vocab)}
        self.emb = nn.EmbeddingBag(len(self.vocab), dim, mode="mean")

    def forward(self, texts: list[str]) -> torch.Tensor:
        ids, offs = [], []
        for t in texts:
            offs.append(len(ids))
            w = [self.index[x] for x in words(t) if x in self.index] or [0]
            ids.extend(w)
        dev = self.emb.weight.device
        return self.emb(torch.tensor(ids, device=dev), torch.tensor(offs, device=dev))


# --------------------------------------------------------------------------- pick point
class PickPointNet(nn.Module):
    kind = "pickpoint"

    def __init__(self, vocab: list[str], size: tuple[int, int], pretrained: bool = True):
        super().__init__()
        self.size = tuple(size)
        self.trunk, ch, self.pretrained = resnet18_trunk(pretrained, "layer3")
        self.words = Words(vocab, 128)
        self.film = nn.Linear(128, 2 * ch)
        self.head = nn.Sequential(nn.Conv2d(ch + 2, 128, 3, padding=1), nn.ReLU(), nn.Conv2d(128, 64, 3, padding=1),
                                  nn.ReLU(), nn.Conv2d(64, 1, 1))

    def forward(self, images: torch.Tensor, texts: list[str]) -> torch.Tensor:
        """Heat-map logits B×h×w over the image (stride 16)."""
        f = self.trunk(normalise_images(images))
        g, b = self.film(self.words(texts)).chunk(2, dim=1)
        f = F.relu(f * (1 + g[..., None, None]) + b[..., None, None])
        B, _, h, w = f.shape
        ys = torch.linspace(-1, 1, h, device=f.device).view(1, 1, h, 1).expand(B, 1, h, w)
        xs = torch.linspace(-1, 1, w, device=f.device).view(1, 1, 1, w).expand(B, 1, h, w)
        return self.head(torch.cat([f, xs, ys], 1))[:, 0]

    @staticmethod
    def target(uv: torch.Tensor, h: int, w: int, sigma: float = 0.8) -> torch.Tensor:
        """A Gaussian bump (sums to 1) on the grid cell under each uv."""
        cx = uv[:, 0] * w - 0.5
        cy = uv[:, 1] * h - 0.5
        xs = torch.arange(w, device=uv.device).view(1, 1, w)
        ys = torch.arange(h, device=uv.device).view(1, h, 1)
        g = torch.exp(-((xs - cx.view(-1, 1, 1)) ** 2 + (ys - cy.view(-1, 1, 1)) ** 2) / (2 * sigma ** 2))
        return g / g.sum(dim=(1, 2), keepdim=True)

    def loss(self, logits: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
        B, h, w = logits.shape
        t = self.target(uv, h, w)
        return -(t.view(B, -1) * F.log_softmax(logits.view(B, -1), 1)).sum(1).mean()

    @staticmethod
    def peak(logits: torch.Tensor) -> torch.Tensor:
        """uv (fractions) of each heat map's peak, refined by a soft-argmax in its 3×3 neighbourhood."""
        B, h, w = logits.shape
        flat = logits.view(B, -1)
        i = flat.argmax(1)
        cy, cx = (i // w).float(), (i % w).float()
        p = F.softmax(flat, 1).view(B, h, w)
        out = []
        for b in range(B):
            y0, x0 = int(cy[b]), int(cx[b])
            ys, xs = slice(max(0, y0 - 1), min(h, y0 + 2)), slice(max(0, x0 - 1), min(w, x0 + 2))   # clipped at the edges
            win = p[b, ys, xs]
            yy, xx = torch.meshgrid(torch.arange(ys.start, ys.stop, device=p.device).float(),
                                    torch.arange(xs.start, xs.stop, device=p.device).float(), indexing="ij")
            s = win.sum()
            out.append(torch.stack([((win * xx).sum() / s + 0.5) / w, ((win * yy).sum() / s + 0.5) / h]))
        return torch.stack(out)


# --------------------------------------------------------------------------- ACT-style policy
def sine_2d(h: int, w: int, dim: int, device) -> torch.Tensor:
    """2-D sine position embedding, (h*w, dim)."""
    d = dim // 4
    omega = 1.0 / (10000 ** (torch.arange(d, device=device).float() / d))
    ys, xs = torch.meshgrid(torch.arange(h, device=device).float(), torch.arange(w, device=device).float(),
                            indexing="ij")
    out = [torch.sin(xs.flatten()[:, None] * omega), torch.cos(xs.flatten()[:, None] * omega),
           torch.sin(ys.flatten()[:, None] * omega), torch.cos(ys.flatten()[:, None] * omega)]
    return torch.cat(out, 1)


class ActPolicy(nn.Module):
    kind = "act"

    def __init__(self, vocab: list[str], cameras: list[str], size: tuple[int, int], chunk: int = 20,
                 dim: int = 256, layers: int = 4, pretrained: bool = True, stats: dict | None = None):
        super().__init__()
        self.cameras, self.size, self.chunk, self.dim = list(cameras), tuple(size), int(chunk), dim
        self.trunk, ch, self.pretrained = resnet18_trunk(pretrained, "layer4")
        self.proj = nn.Conv2d(ch, dim, 1)
        self.cam_emb = nn.Parameter(torch.zeros(len(self.cameras), dim))
        self.words = Words(vocab, dim)
        self.state_in = nn.Linear(7, dim)
        self.queries = nn.Parameter(torch.randn(self.chunk, dim) * 0.02)
        self.tf = nn.Transformer(d_model=dim, nhead=8, num_encoder_layers=layers, num_decoder_layers=layers,
                                 dim_feedforward=4 * dim, dropout=0.1, batch_first=True, norm_first=True)
        self.out = nn.Linear(dim, 7)
        st = stats or {"mean": [0.0] * 7, "std": [1.0] * 7}
        self.register_buffer("s_mean", torch.tensor(st["mean"][:6], dtype=torch.float32))
        self.register_buffer("s_std", torch.tensor(st["std"][:6], dtype=torch.float32).clamp(min=1e-3))

    def forward(self, images: dict[str, torch.Tensor], state: torch.Tensor, texts: list[str]) -> torch.Tensor:
        """(B, chunk, 7): normalised joint targets and a gripper logit."""
        toks = []
        for k, cam in enumerate(self.cameras):
            f = self.proj(self.trunk(normalise_images(images[cam])))
            B, D, h, w = f.shape
            t = f.flatten(2).transpose(1, 2) + sine_2d(h, w, D, f.device)[None] + self.cam_emb[k]
            toks.append(t)
        s = torch.cat([(state[:, :6] - self.s_mean) / self.s_std, state[:, 6:7]], 1)
        toks.append(self.state_in(s)[:, None])
        toks.append(self.words(texts)[:, None])
        mem = torch.cat(toks, 1)
        q = self.queries[None].expand(mem.shape[0], -1, -1)
        return self.out(self.tf(mem, q))

    def loss(self, pred: torch.Tensor, actions: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """L1 on normalised joints + BCE on the gripper, over the valid (in-episode) chunk steps."""
        tgt = (actions[..., :6] - self.s_mean) / self.s_std
        m = valid[..., None].float()
        l1 = ((pred[..., :6] - tgt).abs() * m).sum() / (m.sum() * 6).clamp(min=1)
        bce = (F.binary_cross_entropy_with_logits(pred[..., 6], actions[..., 6], reduction="none")
               * valid.float()).sum() / valid.float().sum().clamp(min=1)
        return l1 + 0.1 * bce, {"l1": float(l1), "grip_bce": float(bce)}

    def actions(self, pred: torch.Tensor) -> torch.Tensor:
        """Back to absolute joint targets (rad) + gripper command (0 / 1 probability)."""
        return torch.cat([pred[..., :6] * self.s_std + self.s_mean, torch.sigmoid(pred[..., 6:7])], -1)


# --------------------------------------------------------------------------- save / load
def save(model: nn.Module, path, extra: dict | None = None) -> None:
    cfg = {"kind": model.kind, "vocab": model.words.vocab, "size": list(model.size)}
    if isinstance(model, ActPolicy):
        cfg.update(cameras=model.cameras, chunk=model.chunk, dim=model.dim,
                   layers=len(model.tf.encoder.layers),
                   stats={"mean": model.s_mean.tolist() + [0.0], "std": model.s_std.tolist() + [1.0]})
    torch.save({"config": cfg, "state": model.state_dict(), **(extra or {})}, path)


def load(path, device="cpu") -> nn.Module:
    ck = torch.load(path, map_location=device, weights_only=False)
    c = ck["config"]
    if c["kind"] == "pickpoint":
        m = PickPointNet(c["vocab"], c["size"], pretrained=False)
    else:
        m = ActPolicy(c["vocab"], c["cameras"], c["size"], c["chunk"], c["dim"], c["layers"], pretrained=False,
                      stats=c["stats"])
    m.load_state_dict(ck["state"])
    return m.to(device).eval()


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


__all__ = ["PickPointNet", "ActPolicy", "save", "load", "count_params", "math"]
