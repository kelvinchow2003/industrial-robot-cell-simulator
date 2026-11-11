"""
Pallet patterns (PLAN §4.6): where every box goes, layer by layer.

A **pattern** is two layer layouts, ``a`` (layers 1, 3, 5 …) and ``b`` (2, 4 …),
each a list of ``(x, y, yaw)`` box centres in the pallet's frame (metres /
radians, origin = the pallet's centre). Built-ins:

    column     the densest single-orientation grid; every layer the same
               (seams line up: quick, fine for heavy cartons)
    interlock  a two-orientation layout; even layers turned 180° (or mirrored) so
               every box bridges two below it — the stable classic
    pinwheel   four blocks around the centre, turning; even layers mirrored
    custom     whatever was dragged around in the layer editor

A pattern spec is plain JSON, stored on the Palletize program card::

    {"pattern": "interlock", "layers": 5, "gap": 0.004, "overhang": 0.02,
     "a": [[x, y, yaw], ...], "b": [...]}           # a / b only for "custom"

:func:`stack` turns a spec into the ordered box list the planner walks: bottom
layer first, and within a layer the box farthest from the robot first, so the
arm always builds towards itself. Each box also gets the side it should be
tucked in from (its most open side). :func:`check` explains, in plain English,
anything that will make the stack unstable before it is run.

Pure geometry — no Qt, no MuJoCo.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

PATTERNS = ("column", "interlock", "pinwheel", "custom")
PATTERN_TITLES = {"column": "Column", "interlock": "Interlock", "pinwheel": "Pinwheel", "custom": "Custom"}
DEFAULT_SPEC = {"pattern": "interlock", "layers": 5, "gap": 0.004, "overhang": 0.02}

Layout = list[tuple[float, float, float]]          # (x, y, yaw) per box, pallet frame
_EPS = 1e-6


# --------------------------------------------------------------------------- footprints
def footprint(l: float, w: float, yaw: float) -> tuple[float, float]:
    """(x, y) extent of an l×w box turned by yaw (multiples of 90° only)."""
    return (w, l) if int(round(yaw / (math.pi / 2))) % 2 else (l, w)


def _grid(a: float, b: float, region_x: float, region_y: float, gap: float, x0: float, y0: float,
          yaw: float) -> list[tuple]:
    """a×b boxes (footprint) packed from corner (x0, y0) into a region: (x, y, yaw, fx, fy)."""
    nx = int(math.floor((region_x + gap + _EPS) / (a + gap))) if a > 0 else 0
    ny = int(math.floor((region_y + gap + _EPS) / (b + gap))) if b > 0 else 0
    return [(x0 + a / 2 + i * (a + gap), y0 + b / 2 + j * (b + gap), yaw, a, b)
            for j in range(max(ny, 0)) for i in range(max(nx, 0))]


def _centre(cells: list[tuple]) -> Layout:
    """Shift the layout's bounding box onto the pallet centre; drop the footprints."""
    if not cells:
        return []
    x0 = min(c[0] - c[3] / 2 for c in cells)
    x1 = max(c[0] + c[3] / 2 for c in cells)
    y0 = min(c[1] - c[4] / 2 for c in cells)
    y1 = max(c[1] + c[4] / 2 for c in cells)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return [(round(c[0] - cx, 6), round(c[1] - cy, 6), c[2]) for c in cells]


def _column(L: float, W: float, l: float, w: float, gap: float) -> Layout:
    """Densest single-orientation grid (0° wins ties)."""
    g0 = _grid(l, w, L, W, gap, -L / 2, -W / 2, 0.0)
    g90 = _grid(w, l, L, W, gap, -L / 2, -W / 2, math.pi / 2)
    return _centre(g90 if len(g90) > len(g0) else g0)


def _spread(cells: list[tuple], axis: int, lo: float, hi: float) -> list[tuple]:
    """Centre a block of cells along one axis between lo and hi."""
    if not cells:
        return cells
    a = min(c[axis] - c[3 + axis] / 2 for c in cells)
    b = max(c[axis] + c[3 + axis] / 2 for c in cells)
    d = (lo + hi) / 2 - (a + b) / 2
    return [tuple(v + d if i == axis else v for i, v in enumerate(c)) for c in cells]


def _two_region(L: float, W: float, l: float, w: float, gap: float) -> list[list[tuple]]:
    """Every split of the pallet into two blocks of opposite orientation (along x and along y);
    each block is centred along the split line so its rows sit evenly."""
    out = []
    for o1, o2 in ((0.0, math.pi / 2), (math.pi / 2, 0.0)):
        a1, b1 = footprint(l, w, o1)
        a2, b2 = footprint(l, w, o2)
        for k in range(0, int(L / a1) + 1):           # first block k boxes deep along x
            xa = k * a1 + max(k - 1, 0) * gap
            first = _grid(a1, b1, xa, W, gap, -L / 2, -W / 2, o1) if k else []
            rest = L - xa - (gap if k else 0)
            second = _grid(a2, b2, rest, W, gap, -L / 2 + xa + (gap if k else 0), -W / 2, o2)
            out.append(_spread(first, 1, -W / 2, W / 2) + _spread(second, 1, -W / 2, W / 2))
        for k in range(0, int(W / b1) + 1):           # first block k rows deep along y
            ya = k * b1 + max(k - 1, 0) * gap
            first = _grid(a1, b1, L, ya, gap, -L / 2, -W / 2, o1) if k else []
            rest = W - ya - (gap if k else 0)
            second = _grid(a2, b2, L, rest, gap, -L / 2, -W / 2 + ya + (gap if k else 0), o2)
            out.append(_spread(first, 0, -L / 2, L / 2) + _spread(second, 0, -L / 2, L / 2))
    return [c for c in out if c]


def _pinwheel(L: float, W: float, l: float, w: float, gap: float) -> Layout:
    """Four blocks around the centre: bottom-left and top-right with the box along x,
    the other two turned 90° — the densest that fits (empty if none does)."""
    best: list[tuple] = []
    for p in range(1, 8):
        for q in range(1, 8):
            w1, h1 = p * l + (p - 1) * gap, q * w + (q - 1) * gap        # block 1: p×q boxes at 0°
            for r in range(1, 8):
                for s in range(1, 8):
                    w2, h2 = r * w + (r - 1) * gap, s * l + (s - 1) * gap  # block 2: r×s boxes at 90°
                    if w1 + w2 + gap > L + _EPS or h1 + h2 + gap > W + _EPS:
                        continue
                    if (w1 * 2 + gap > L + _EPS and h1 * 2 + gap > W + _EPS) or \
                            (w2 * 2 + gap > L + _EPS and h2 * 2 + gap > W + _EPS):
                        continue                      # opposite blocks would collide in the middle
                    cells = (_grid(l, w, w1, h1, gap, -L / 2, -W / 2, 0.0)
                             + _grid(w, l, w2, h2, gap, L / 2 - w2, -W / 2, math.pi / 2)
                             + _grid(l, w, w1, h1, gap, L / 2 - w1, W / 2 - h1, 0.0)
                             + _grid(w, l, w2, h2, gap, -L / 2, W / 2 - h2, math.pi / 2))
                    if len(cells) > len(best):
                        best = cells
    return _centre(best)


# --------------------------------------------------------------------------- layer pairs
def rotate180(layout: Layout) -> Layout:
    return [(-x, -y, y_) for x, y, y_ in layout]


def mirror(layout: Layout, axis: str) -> Layout:
    return [(-x, y, y_) if axis == "x" else (x, -y, y_) for x, y, y_ in layout]


def bridging(a: Layout, b: Layout, l: float, w: float) -> float:
    """How well layer ``b`` interlocks with ``a`` below it: the mean, over b's boxes,
    of the largest share of one box's footprint resting on any single box of a.
    1.0 = every box sits squarely on one box (a column); lower = boxes bridge."""
    if not a or not b:
        return 1.0
    rects = [_rect(x, y, yaw, l, w) for x, y, yaw in a]
    tot = 0.0
    for x, y, yaw in b:
        r = _rect(x, y, yaw, l, w)
        area = (r[2] - r[0]) * (r[3] - r[1])
        tot += max(_overlap(r, s) for s in rects) / area
    return tot / len(b)


def _rect(x, y, yaw, l, w):
    fx, fy = footprint(l, w, yaw)
    return (x - fx / 2, y - fy / 2, x + fx / 2, y + fy / 2)


def _overlap(r, s) -> float:
    return max(0.0, min(r[2], s[2]) - max(r[0], s[0])) * max(0.0, min(r[3], s[3]) - max(r[1], s[1]))


def _min_support(a: Layout, b: Layout, l: float, w: float) -> float:
    return min(min((support(a, *c, l, w) for c in b), default=1.0), min((support(b, *c, l, w) for c in a), default=1.0))


def _second_layer(a: Layout, l: float, w: float) -> Layout:
    """The even-layer partner of ``a`` (turned 180°, or mirrored) that bridges best while
    every box still rests well on the one below."""
    opts = [rotate180(a), mirror(a, "x"), mirror(a, "y"), a]
    return min(opts, key=lambda b: (_min_support(a, b, l, w) < 0.6, bridging(a, b, l, w)))


def layouts(pallet_xy, box_lwh, spec: dict) -> tuple[Layout, Layout]:
    """(odd-layer layout, even-layer layout) for a spec (cached: the planner and the UI ask often)."""
    pat = spec.get("pattern", "interlock")
    if pat == "custom":
        return _layouts(pallet_xy, box_lwh, spec)
    key = (round(float(pallet_xy[0]), 4), round(float(pallet_xy[1]), 4), *(round(float(v), 4) for v in box_lwh[:2]),
           pat, round(float(spec.get("gap", DEFAULT_SPEC["gap"])), 4),
           round(float(spec.get("overhang", DEFAULT_SPEC["overhang"])), 4))
    if key not in _CACHE:
        if len(_CACHE) > 256:
            _CACHE.clear()
        _CACHE[key] = _layouts(pallet_xy, box_lwh, spec)
    a, b = _CACHE[key]
    return list(a), list(b)


_CACHE: dict = {}


def _layouts(pallet_xy, box_lwh, spec: dict) -> tuple[Layout, Layout]:
    pat = spec.get("pattern", "interlock")
    if pat not in PATTERNS:
        raise ValueError(f"Unknown pattern '{pat}'. Known: {', '.join(PATTERNS)}")
    l, w = float(box_lwh[0]), float(box_lwh[1])
    gap = float(spec.get("gap", DEFAULT_SPEC["gap"]))
    over = float(spec.get("overhang", DEFAULT_SPEC["overhang"]))
    L, W = float(pallet_xy[0]) + 2 * over, float(pallet_xy[1]) + 2 * over
    if pat == "custom":
        a = [tuple(float(v) for v in c) for c in spec.get("a") or []]
        b = spec.get("b")
        return a, ([tuple(float(v) for v in c) for c in b] if b is not None else a)
    if pat == "column":
        a = _column(L, W, l, w, gap)
        return a, a
    if pat == "pinwheel":
        a = _pinwheel(L, W, l, w, gap)
        if not a:
            raise ValueError(f"A {l * 1000:.0f}×{w * 1000:.0f} mm box is too big for a pinwheel on this pallet — "
                             "use column or interlock")
        return a, _second_layer(a, l, w)
    # interlock: the most boxes among layouts whose even layer really bridges,
    # else the densest layout (and check() says the seams line up)
    best, best_key = None, None
    for cells in _two_region(L, W, l, w, gap) + [[(*c, *footprint(l, w, c[2])) for c in _column(L, W, l, w, gap)]]:
        a = _centre(cells)
        b = _second_layer(a, l, w)
        br = bridging(a, b, l, w)
        key = (br < 0.8, len(a), -br)
        if best_key is None or key > best_key:
            best, best_key = (a, b), key
    # an interlock that loses more than one box per layer isn't worth it: column
    col = _column(L, W, l, w, gap)
    if best is None or len(best[0]) < len(col) - 1:
        return col, col
    return best


def counts(pallet_xy, box_lwh, spec: dict) -> dict[str, int]:
    """Boxes per layer for each built-in pattern (to show next to the choices)."""
    out = {}
    for p in ("column", "interlock", "pinwheel"):
        try:
            out[p] = len(layouts(pallet_xy, box_lwh, {**spec, "pattern": p})[0])
        except ValueError:
            out[p] = 0
    return out


# --------------------------------------------------------------------------- the stack
@dataclass
class Box:
    index: int                  # 0-based place order
    layer: int                  # 0-based
    x: float                    # pallet frame, centre of the box's footprint
    y: float
    z: float                    # bottom of the box above the pallet's top
    yaw: float
    tuck: tuple[float, float] = (0.0, 0.0)      # unit xy (pallet frame) to slide in from; (0,0) = straight down


@dataclass
class Stack:
    boxes: list[Box] = field(default_factory=list)
    per_layer: list[int] = field(default_factory=list)
    a: Layout = field(default_factory=list)
    b: Layout = field(default_factory=list)
    box: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def height(self) -> float:
        return len(self.per_layer) * self.box[2]


def stack(pallet_xy, box_lwh, spec: dict, robot_xy_local=None) -> Stack:
    """Ordered boxes for the whole pallet. ``robot_xy_local`` = the robot base in the
    pallet frame: within a layer the farthest box goes first."""
    a, b = layouts(pallet_xy, box_lwh, spec)
    l, w, h = (float(v) for v in box_lwh)
    layers = int(spec.get("layers", DEFAULT_SPEC["layers"]))
    if not 1 <= layers <= 40:
        raise ValueError("layers must be 1-40")
    rx, ry = (robot_xy_local if robot_xy_local is not None else (0.0, -10.0))
    out = Stack(a=a, b=b, box=(l, w, h))
    k = 0
    for layer in range(layers):
        lay = a if layer % 2 == 0 else b
        order = sorted(lay, key=lambda c: (-math.hypot(c[0] - rx, c[1] - ry), -c[1], -c[0]))
        placed: list[tuple] = []
        for x, y, yaw in order:
            bx = Box(k, layer, x, y, layer * h, yaw)
            bx.tuck = _open_side(bx, placed, l, w, (rx, ry))
            placed.append((x, y, yaw))
            out.boxes.append(bx)
            k += 1
        out.per_layer.append(len(lay))
    return out


def _open_side(bx: Box, placed: list[tuple], l: float, w: float, robot_xy) -> tuple[float, float]:
    """A side of the box with no neighbour placed yet, preferring the robot's side —
    the box slides in from there instead of dropping between two walls."""
    x0, y0, x1, y1 = _rect(bx.x, bx.y, bx.yaw, l, w)
    p, e = 0.03, 0.01                     # probe strip depth; ignore neighbours only touching a corner
    strips = {(1, 0): (x1, y0 + e, x1 + p, y1 - e), (-1, 0): (x0 - p, y0 + e, x0, y1 - e),
              (0, 1): (x0 + e, y1, x1 - e, y1 + p), (0, -1): (x0 + e, y0 - p, x1 - e, y0)}
    blocked = [(d, any(_overlap(z, _rect(x, y, yw, l, w)) > 1e-6 for x, y, yw in placed))
               for d, z in strips.items()]
    if not any(h for _, h in blocked):
        return (0.0, 0.0)
    free = [d for d, h in blocked if not h]
    if not free:
        return (0.0, 0.0)
    to_robot = np.array(robot_xy, float) - np.array([bx.x, bx.y])
    to_robot /= (np.linalg.norm(to_robot) + 1e-9)
    d = max(free, key=lambda d: float(np.dot(d, to_robot)))
    return (float(d[0]), float(d[1]))


# --------------------------------------------------------------------------- checks
def support(boxes_below: Layout, x: float, y: float, yaw: float, l: float, w: float) -> float:
    """Share (0–1) of a box's footprint that rests on the layer below."""
    r = _rect(x, y, yaw, l, w)
    area = (r[2] - r[0]) * (r[3] - r[1])
    return min(1.0, sum(_overlap(r, _rect(*c, l, w)) for c in boxes_below) / area)


def check(pallet_xy, box_lwh, spec: dict) -> list[str]:
    """Plain-English problems with a pattern before it is run (empty = fine)."""
    a, b = layouts(pallet_xy, box_lwh, spec)
    l, w, h = (float(v) for v in box_lwh)
    L, W = float(pallet_xy[0]), float(pallet_xy[1])
    gap = float(spec.get("gap", DEFAULT_SPEC["gap"]))
    out = []
    if not a:
        return [f"No {l * 1000:.0f}×{w * 1000:.0f} mm box fits this pallet"]
    for name, lay in (("odd", a), ("even", b)):
        for i, (x, y, yaw) in enumerate(lay):
            r = _rect(x, y, yaw, l, w)
            for j in range(i):
                if _overlap(r, _rect(*lay[j], l, w)) > 1e-6:
                    out.append(f"Two boxes overlap on the {name} layers — drag them apart")
                    break
            else:
                continue
            break
        worst = max((max(-L / 2 - r_[0], r_[2] - L / 2, -W / 2 - r_[1], r_[3] - W / 2)
                     for r_ in (_rect(*c, l, w) for c in lay)), default=0.0)
        if worst > 0.03 + _EPS:
            out.append(f"Boxes hang {worst * 1000:.0f} mm over the pallet edge on the {name} layers — "
                       "they may tip; keep overhang under 30 mm")
    if int(spec.get("layers", 1)) > 1:
        weak = min(support(a, *c, l, w) for c in b) if b else 1.0
        weak = min(weak, min(support(b, *c, l, w) for c in a)) if a and b else weak
        if weak < 0.6:
            out.append(f"Some boxes only rest {weak * 100:.0f}% on the layer below — they may tip; "
                       "use column or interlock")
        if bridging(a, b, l, w) > 0.97 and len(a) > 1:
            out.append("Every layer's seams line up (column) — quick and fine for heavy cartons; "
                       "interlock ties the stack together better")
    if gap < 0.002:
        out.append(f"{gap * 1000:.0f} mm between boxes leaves no room to set them down — use 3–5 mm")
    return out


def describe(pallet_xy, box_lwh, spec: dict, mass: float | None = None) -> dict:
    """Summary for the API / the wizard (mm)."""
    st = stack(pallet_xy, box_lwh, spec)
    n = len(st.boxes)
    return {"pattern": spec.get("pattern", "interlock"), "layers": len(st.per_layer),
            "boxes_per_layer": st.per_layer[0] if st.per_layer else 0, "boxes": n,
            "stack_height_mm": round(st.height * 1000),
            **({"load_kg": round(n * mass, 1)} if mass else {}),
            "layout_odd_mm": [[round(x * 1000), round(y * 1000), round(math.degrees(yaw))] for x, y, yaw in st.a],
            "layout_even_mm": [[round(x * 1000), round(y * 1000), round(math.degrees(yaw))] for x, y, yaw in st.b],
            "other_patterns": counts(pallet_xy, box_lwh, spec),
            "warnings": check(pallet_xy, box_lwh, spec)}
