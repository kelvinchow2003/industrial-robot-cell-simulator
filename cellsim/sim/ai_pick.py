"""
AI pick (PLAN §4.9, Phase 6a): "pick the red can and put it on the pallet".

A planner looks through a cell camera and decides **which part** and **where it
goes**. The robot's motion stays with the normal planner, which turns the decision
into a checked pick & place. Planners:

* ``claude``  — a VLM: Claude gets the camera image with set-of-marks (numbers on
  parts, letters on places, see ``vision.marked``) and the instruction, and answers
  with marks and a reason (structured JSON). Needs an Anthropic API key
  (``ANTHROPIC_API_KEY``) or an ``ant auth login`` profile.
* ``offline`` — no network: reads colour, kind, name and simple words ("left",
  "nearest", "biggest") from the instruction and matches them against what the
  camera sees. Deterministic; used in tests and when Claude isn't set up.
* ``auto``    — ``claude`` when it is set up, else ``offline``.
* ``model:<name>`` — a **pick-point model trained in the app** (Train mode, Phase 6c) looks at
  the camera image with the instruction and points at the part; the place is read from the
  words like the offline planner does. It runs in the training environment (``sim/models.py``).

When Claude drives the app through MCP it can be the planner itself: it looks with
``get_camera_image`` and passes its choice to ``ai_pick`` (planner ``"mcp"``).

The decision is stored on the card, so plans stay deterministic and undoable.
Asking again is an explicit action.
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
from pathlib import Path

import numpy as np

from . import grippers, parts, snapping, vision

#: the vision model (the default Claude model; it reads images)
CLAUDE_MODEL = "claude-opus-5-5"
PLANNERS = ("auto", "claude", "offline", "mcp")


class AIError(ValueError):
    """The AI couldn't decide (with a plain reason)."""


def claude_available() -> bool:
    """Is there a Claude credential on this PC (API key, auth token or an `ant auth login` profile)?"""
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    cfg = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "anthropic"
    return cfg.exists() and any(cfg.rglob("*"))


# --------------------------------------------------------------------------- the decision
def _robot_obj(cell, robot: str | None):
    return cell.objects.get(robot) if robot else (cell.robots() or [None])[0]


def cant_hold(engine, robot: str | None, part_ids) -> dict[str, str]:
    """{part id: why the robot's gripper can't hold it} — the AI is told, and its choice checked."""
    rob = _robot_obj(engine.cell, robot)
    if rob is None:
        return {}
    g = grippers.of_robot(rob.params)
    out = {}
    for pid in part_ids:
        o = engine.part_obj(pid)
        why = grippers.cant_grip(g, o) if o is not None else None
        if why:
            out[pid] = why
    return out

def ask(engine, instruction: str, camera: str | None = None, planner: str = "auto", robot: str | None = None,
        client=None) -> dict:
    """Look through ``camera`` and decide what to pick and where to put it. Returns the decision
    (part, target, place_xy, reason, planner, model, camera, marks legend) — raises AIError."""
    instruction = (instruction or "").strip()
    if not instruction:
        raise AIError("Say what to pick, e.g. “pick the red can and put it on the pallet”")
    if (planner not in PLANNERS or planner == "mcp") and not str(planner).startswith("model:"):
        raise AIError(f"planner must be one of {', '.join(p for p in PLANNERS if p != 'mcp')} or model:<name>")
    try:
        mk = vision.marked(engine, camera)
    except ValueError as e:
        raise AIError(str(e)) from None
    if not mk.parts:
        raise AIError("The camera doesn't see any parts — aim it at them (or add parts)")
    use = planner
    if planner == "auto":
        use = "claude" if (client is not None or claude_available()) else "offline"
    cant = cant_hold(engine, robot, mk.parts.values())
    if use == "claude":
        d = _ask_claude(mk, instruction, client,
                        {k: cant[v] for k, v in mk.parts.items() if v in cant})
    elif use.startswith("model:"):
        d = _ask_model(engine, mk, instruction, use[6:])
    else:
        d = _ask_offline(engine, mk, instruction, robot, cant)
    part = mk.parts.get(str(d["part_mark"]))
    if part is None:
        raise AIError(f"The AI chose mark {d['part_mark']}, which isn't a part it can see")
    if part in cant:
        raise AIError(f"The AI chose {engine.part_obj(part).name} (mark {d['part_mark']}), but the gripper "
                      f"can't hold it: {cant[part]}")
    target = mk.places.get(str(d.get("target_mark") or "")) if d.get("target_mark") else None
    if d.get("target_mark") and target is None:
        raise AIError(f"The AI chose place {d['target_mark']}, which isn't a place it can see")
    if target is None:
        raise AIError("Where should it go? Say “… on the pallet” (or the table, the conveyor…)")
    out = {"instruction": instruction, "part": part, "target": target, "reason": d.get("reason", ""),
           "planner": "model" if use.startswith("model:") else use,
           "model": CLAUDE_MODEL if use == "claude" else use[6:] if use.startswith("model:") else "rules",
           "camera": mk.frame.camera,
           "part_mark": str(d["part_mark"]), "target_mark": str(d.get("target_mark") or ""),
           "marks": {k: v for k, v in [*mk.parts.items(), *mk.places.items()]}}
    xy = free_spot(engine.cell, target, engine.part_obj(part), reserved(engine.cell, target))
    if xy is not None:
        out["place_xy"] = xy
    return out


def reserved(cell, target: str, skip_step: str | None = None) -> list[tuple]:
    """Spots on ``target`` already promised to parts by AI pick cards: (world xy, half extents)."""
    out = []
    for prog in cell.programs.values():
        for st in prog.get("steps", []):
            d = st.get("decision") if st["type"] == "ai_pick" else None
            if not d or d.get("target") != target or st["id"] == skip_step:
                continue
            p = cell.objects.get(d.get("part") or "")
            xy = d.get("place_xy") or cell.get(target).pose.pos[:2]
            if p is not None:
                out.append((np.array(xy[:2], float), snapping.half_extents(p.kind, p.params)))
    return out


def manual(engine, instruction: str, part: str, target: str, reason: str = "", camera: str | None = None) -> dict:
    """A decision made elsewhere (Claude over MCP looked at the image itself)."""
    cell = engine.cell
    obj = engine.part_obj(part)
    if obj is None or not parts.is_part(obj):
        raise AIError(f"'{part}' isn't a part in the cell")
    if target not in cell.objects:
        raise AIError(f"No place '{target}' in the cell")
    why = cant_hold(engine, None, [part]).get(part)
    if why:
        raise AIError(f"The gripper can't hold {obj.name}: {why}")
    out = {"instruction": instruction or f"pick {obj.name}", "part": part, "target": target, "reason": reason,
           "planner": "mcp", "model": "Claude (MCP)", "camera": camera or ""}
    xy = free_spot(cell, target, obj, reserved(cell, target))
    if xy is not None:
        out["place_xy"] = xy
    return out


# --------------------------------------------------------------------------- Claude (VLM)
_SYSTEM = (
    "You are the eyes of a UR robot cell. You see one camera image. Every part the robot could pick has a "
    "blue numbered circle on it; every place it could put a part has an orange lettered square. Read the "
    "operator's instruction, look at the image, and choose the one part to pick and the one place to put it. "
    "Judge colour, shape, size and position from the image itself. If the instruction names no place, "
    "choose the most sensible one. Give a one-sentence reason a salesperson could read out.")

_SCHEMA = {
    "type": "object",
    "properties": {
        "part_mark": {"type": "integer", "description": "the number on the part to pick"},
        "target_mark": {"type": "string", "description": "the letter of the place to put it"},
        "reason": {"type": "string"},
    },
    "required": ["part_mark", "target_mark", "reason"],
    "additionalProperties": False,
}


def _ask_claude(mk: vision.Marks, instruction: str, client=None, cant: dict | None = None) -> dict:
    import anthropic
    try:
        client = client or anthropic.Anthropic()
    except anthropic.AnthropicError as e:
        raise AIError("Claude isn't set up on this PC — set ANTHROPIC_API_KEY (or run `ant auth login`), "
                      f"or use the offline planner ({e})") from None
    img = base64.standard_b64encode(mk.png()).decode("ascii")
    text = (f"Instruction: {instruction}\n"
            f"Parts you can pick: {', '.join(k for k in mk.parts if k not in (cant or {}))}. "
            f"Places: {', '.join(mk.places)}.")
    if cant:
        text += ("\nThe robot's gripper can't hold: " + "; ".join(f"{k} ({w})" for k, w in cant.items())
                 + ". Never choose those.")
    try:
        resp = client.beta.messages.create(
            model=CLAUDE_MODEL, max_tokens=4000, system=_SYSTEM,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": _SCHEMA}},
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img}},
                {"type": "text", "text": text}]}])
    except anthropic.AuthenticationError:
        raise AIError("Claude rejected the API key — check ANTHROPIC_API_KEY") from None
    except anthropic.RateLimitError:
        raise AIError("Claude is rate-limited right now — try again in a minute") from None
    except anthropic.APIConnectionError:
        raise AIError("Can't reach Claude — check the internet connection, or use the offline planner") from None
    except anthropic.APIStatusError as e:
        raise AIError(f"Claude returned an error ({e.status_code}): {e.message}") from None
    if resp.stop_reason == "refusal":
        raise AIError("Claude declined this request")
    txt = next((b.text for b in resp.content if b.type == "text"), "")
    try:
        return json.loads(txt)
    except ValueError:
        raise AIError("Claude's answer wasn't readable — try again") from None


# --------------------------------------------------------------------------- offline (rules)
_KINDS = {"box": ("box", "boxes", "carton", "cartons", "case", "cases", "package"),
          "bottle": ("bottle", "bottles"), "can": ("can", "cans", "tin"),
          "tray": ("tray", "trays", "pack", "packs", "multipack", "multi-pack", "shrink"),
          "bag": ("sack", "sacks", "bag", "bags"), "mesh": ("part", "parts", "piece", "component")}
_PLACES = {"pallet": ("pallet", "skid"), "table": ("table", "bench"), "conveyor": ("conveyor", "belt"),
           "pedestal": ("pedestal", "stand")}
_COLOURS = {"red", "orange", "yellow", "green", "blue", "purple", "white", "black", "grey", "gray", "silver",
            "brown", "beige", "clear"}
_SPLIT = re.compile(r"\b(?:on|onto|on to|into|in|to|at|over)\b")


def _kind_of(obj) -> str:
    if obj.kind == "bottle" and obj.params.get("shape") == "can":
        return "can"
    return obj.kind


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9\-]+", text.lower())


def _ask_offline(engine, mk: vision.Marks, instruction: str, robot: str | None, cant: dict | None = None) -> dict:
    text = instruction.lower()
    m = _SPLIT.search(text)
    what, where = (text[:m.start()], text[m.end():]) if m else (text, "")
    ww = _words(what)
    cands = []
    for key, oid in mk.parts.items():
        o = engine.part_obj(oid)
        score, need = 0, 0
        kind = _kind_of(o)
        named = [k for k, syn in _KINDS.items() if any(w in syn for w in ww)]
        if named:
            need += 1
            if kind in named or (o.kind == "bottle" and "bottle" in named and kind == "can" and "can" in named):
                score += 1
        cols = [w for w in ww if w in _COLOURS]
        if cols:
            need += 1
            cname = vision.colour_name(o)
            c = cols[0].replace("gray", "grey").replace("clear", "light blue")
            if c == cname or c in cname or (c == "grey" and cname == "silver") or (c == "silver" and cname == "grey"):
                score += 1
        name_words = [w for w in _words(o.name) if not w.isdigit() and len(w) > 2]
        if any(w in ww for w in name_words) and not named:
            score += 1
            need = max(need, 1)
        if score == need:
            cands.append((key, oid, o))
    if not cands:
        raise AIError(f"I can't see “{what.strip() or instruction}” — the camera sees: "
                      + ", ".join(f"{k}: {vision.colour_name(engine.part_obj(v))} {engine.part_obj(v).name}"
                                  for k, v in mk.parts.items()))
    holdable = [c for c in cands if c[1] not in (cant or {})]
    if not holdable:
        k, oid, o = cands[0]
        raise AIError(f"The gripper can't hold {o.name} (mark {k}): {cant[oid]}")
    cands = holdable
    # tie-breakers in plain words
    rob = _robot_obj(engine.cell, robot)
    rxy = np.array(rob.pose.pos[:2]) if rob is not None else np.zeros(2)

    def dist(c):
        return float(np.linalg.norm(np.array(engine.object_world_pose(c[1])[0][:2]) - rxy))

    def size(c):
        return float(np.prod(c[2].params["size"]))
    order = {"left": lambda c: mk.at[c[0]][0], "right": lambda c: -mk.at[c[0]][0],
             "top": lambda c: mk.at[c[0]][1], "back": lambda c: mk.at[c[0]][1],
             "bottom": lambda c: -mk.at[c[0]][1], "front": lambda c: -mk.at[c[0]][1],
             "farthest": lambda c: -dist(c), "furthest": lambda c: -dist(c),
             "biggest": lambda c: -size(c), "largest": lambda c: -size(c),
             "smallest": size, "heaviest": lambda c: -float(c[2].params.get("mass", 0)),
             "lightest": lambda c: float(c[2].params.get("mass", 0))}
    key_fn = next((order[w] for w in ww if w in order), dist)        # default: the nearest one
    key, oid, o = min(cands, key=key_fn)
    target = _place_for(engine, mk, where, oid, o)
    reason = (f"{'Only' if len(cands) == 1 else 'Nearest' if key_fn is dist else 'Chosen'} match for "
              f"“{what.strip()}”: the {vision.colour_name(o)} {o.name.lower()} (mark {key})"
              + (f", onto {engine.cell.objects[mk.places[target]].name} (mark {target})" if target else ""))
    return {"part_mark": key, "target_mark": target or "", "reason": reason}


def _split(instruction: str) -> tuple[str, str]:
    text = instruction.lower()
    m = _SPLIT.search(text)
    return (text[:m.start()], text[m.end():]) if m else (text, "")


def _place_for(engine, mk: vision.Marks, where: str, oid: str, o) -> str | None:
    """The place mark the words after "on / to / onto…" name (None if they name none)."""
    tw = _words(where)
    here = snapping.support_under(engine.cell, o.pose.pos, exclude={oid}, below=o.pose.pos[2] + 0.01) \
        if oid in engine.cell.objects else None
    best_t, best_score = None, 0
    for k, oid_t in mk.places.items():
        t = engine.cell.objects[oid_t]
        syn = _PLACES.get(t.kind, ())
        score = 0
        if any(w in syn for w in tw):
            score += 2
        full = " ".join(_words(t.name))
        if (len(full.split()) > 1 or any(ch.isdigit() for ch in full)) and full in " ".join(tw):
            score += 3                                          # its own name ("table 2")
        if score == 0:
            continue
        if here is not None and oid_t == here.id:               # not where it already is…
            score -= 4 if "other" in tw else 1                  # …and never for "the other table"
        if score > best_score:
            best_t, best_score = k, score
    return best_t


def _ask_model(engine, mk: vision.Marks, instruction: str, name: str) -> dict:
    """A trained pick-point model points at the part; the words say where it goes."""
    from . import models
    try:
        kind = models.model_info(name).get("kind")
    except ValueError as e:
        raise AIError(str(e)) from None
    if kind != "pickpoint":
        raise AIError(f"'{name}' is a {kind} policy — it drives the arm itself, so it runs in Train → Evaluate, "
                      "not as an AI pick planner. Use a pick-point model here")
    try:
        u, v = models.predictor(name).point(mk.frame.rgb, instruction)
    except ValueError as e:
        raise AIError(f"The model '{name}' couldn't answer: {e}") from None
    h, w = mk.frame.objects.shape
    x, y = int(np.clip(u * w, 0, w - 1)), int(np.clip(v * h, 0, h - 1))
    # the part under the pixel — or, if it hit a gap, the visible part nearest it (within 25 px)
    oid = None
    idx = int(mk.frame.objects[y, x])
    if idx >= 0 and mk.frame.ids[idx] in mk.parts.values():
        oid = mk.frame.ids[idx]
    else:
        best = None
        for pid in mk.parts.values():
            px = mk.frame.pixels_of(pid)
            if len(px):
                d = float(np.min(np.hypot(px[:, 0] - x, px[:, 1] - y)))
                if d < 25 and (best is None or d < best[0]):
                    best = (d, pid)
        oid = best[1] if best else None
    if oid is None:
        raise AIError(f"The model '{name}' pointed at nothing it can pick (at {u:.2f}, {v:.2f} of the image)")
    key = mk.mark_of(oid)
    o = engine.part_obj(oid)
    _, where = _split(instruction)
    target = _place_for(engine, mk, where, oid, o)
    return {"part_mark": key, "target_mark": target or "",
            "reason": f"Pointed at the {_called(o)} (mark {key})"
                      + (f"; it goes onto {engine.cell.objects[mk.places[target]].name}" if target else "")}


def _called(o) -> str:
    """'yellow can' — the colour word unless the part's name already says it."""
    name, colour = o.name.lower(), vision.colour_name(o)
    return name if colour in name else f"{colour} {name}"


# --------------------------------------------------------------------------- where on the place
def free_spot(cell, target: str, part, taken=(), step: float = 0.02):
    """A clear spot (world xy) on ``target``'s top for ``part``, nearest its centre;
    None = the centre is free (or nothing better was found)."""
    tgt = cell.objects.get(target)
    if tgt is None or part is None:
        return None
    hx, hy = snapping.half_extents(part.kind, part.params)
    Hx, Hy = snapping.half_extents(tgt.kind, tgt.params)
    top = snapping.top_z(tgt)
    others = [o for o in cell.objects.values()
              if o.id not in (part.id, target) and parts.is_part(o) and abs(o.pose.pos[2] - top) < 0.01
              and snapping.contains(tgt, o.pose.pos, margin=0.05)]
    from .planner import _rect_overlap
    c, s_ = math.cos(tgt.pose.rpy[2]), math.sin(tgt.pose.rpy[2])

    def clear(lx, ly) -> bool:
        w = np.array(tgt.pose.pos[:2]) + [c * lx - s_ * ly, s_ * lx + c * ly]
        hit = any(_rect_overlap(w, (hx + 0.02, hy + 0.02), float(tgt.pose.rpy[2]), np.array(o.pose.pos[:2]),
                                snapping.half_extents(o.kind, o.params), float(o.pose.rpy[2]), 0.0) for o in others)
        hit = hit or any(_rect_overlap(w, (hx + 0.02, hy + 0.02), float(tgt.pose.rpy[2]), xy, half, 0.0, 0.0)
                         for xy, half in taken)
        return not hit, w
    ok, w = clear(0.0, 0.0)
    if ok:
        return None
    best = None
    for lx in np.arange(-Hx + hx, Hx - hx + 1e-9, step):
        for ly in np.arange(-Hy + hy, Hy - hy + 1e-9, step):
            ok, w = clear(lx, ly)
            if ok and (best is None or lx * lx + ly * ly < best[0]):
                best = (lx * lx + ly * ly, w)
    return [float(v) for v in best[1]] if best else None
