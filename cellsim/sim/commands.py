"""
The command layer: every change to a Cell goes through here.

A drag in the viewport, a click in the Inspector and a Claude tool call all end
up as the same ``Command``. That gives us, by construction:

* **Claude can do anything the UI can** — the API exposes the registry.
* **Undo / redo** for every action.
* **Headless tests** for every action.

Commands take JSON-friendly SI arguments (metres, radians, kg) so they can be
built straight from an API request with :func:`build_command`.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Callable, ClassVar

from .cell import KIND_DEFAULTS, Cell, CellObject, Pose

#: name -> Command subclass
REGISTRY: dict[str, type["Command"]] = {}


def register(cls: type["Command"]) -> type["Command"]:
    REGISTRY[cls.name] = cls
    return cls


class CommandError(ValueError):
    """A command was rejected (bad arguments, unknown object, ...)."""


class Command:
    name: ClassVar[str] = ""
    summary: ClassVar[str] = ""
    #: True when the change alters model structure (needs a MuJoCo rebuild),
    #: False when it only moves things (a cheap pose update is enough).
    structural: ClassVar[bool] = True
    #: True when it changes a robot's rest pose (the engine re-poses the arms)
    robot_pose: ClassVar[bool] = False

    def do(self, cell: Cell) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError

    def undo(self, cell: Cell) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def merge(self, other: "Command") -> bool:
        """Fold ``other`` into self (e.g. a drag's many moves -> one undo step)."""
        return False

    def label(self) -> str:
        return self.summary or self.name


def _vec3(v: Any, what: str) -> list[float]:
    try:
        out = [float(x) for x in v]
    except TypeError:
        raise CommandError(f"{what} must be a list of 3 numbers") from None
    if len(out) != 3:
        raise CommandError(f"{what} must have 3 values, got {len(out)}")
    return out


# --------------------------------------------------------------------------- commands
@register
@dataclass
class NewCell(Command):
    name: ClassVar[str] = "new_cell"
    summary: ClassVar[str] = "Start an empty cell"
    cell_name: str = "Untitled cell"
    _before: dict | None = None

    def do(self, cell: Cell) -> dict:
        self._before = cell.to_dict()
        cell.replace_with(Cell(name=self.cell_name))
        return {"name": cell.name}

    def undo(self, cell: Cell) -> None:
        cell.replace_with(Cell.from_dict(self._before))


@register
@dataclass
class RandomScene(Command):
    name: ClassVar[str] = "random_scene"
    summary: ClassVar[str] = ("Replace the cell with a random training scene (see list_scene_templates): a UR10e with a "
                              "contact-mode gripper, parts on a table, a second table, a table camera and a wrist "
                              "camera, and the teacher's pick & place program. Same template + seed = same scene.")
    template: str = "pick_place"
    seed: int = 0
    family: str = "mixed"
    grasp_noise_mm: float = 0.0
    camera: str = "overhead"                 # template "moving": the tracking camera, "overhead" or "base"
    rolling: str = "ball"                    # family "roll": what is rolled, "ball" or "bottle"
    sensing: str = "depth"                   # template "moving": locate parts from the "depth" or "color" image
    color_source: str = "sharp"              # ... colour: "sharp" frames or the full emulated "d435" stream
    roll_speed: float | None = None          # family "roll": launch speed (m/s); None = random
    roll_decel: float | None = None          # ... deceleration on a level table (m/s²); None = random
    roll_distance: float | None = None       # ... how far it rolls before stopping (m); None = random
    _before: dict | None = None
    _after: dict | None = None
    _task: dict | None = None

    def do(self, cell: Cell) -> dict:
        from . import scenes
        self._before = cell.to_dict()
        if self._after is None:
            try:
                sc = scenes.build(self.template, int(self.seed), self.family, float(self.grasp_noise_mm),
                                  camera=str(self.camera), rolling=str(self.rolling), sensing=str(self.sensing),
                                  color_source=str(self.color_source),
                                  roll_speed=None if self.roll_speed is None else float(self.roll_speed),
                                  roll_decel=None if self.roll_decel is None else float(self.roll_decel),
                                  roll_distance=None if self.roll_distance is None else float(self.roll_distance))
            except (ValueError, KeyError) as e:
                raise CommandError(str(e.args[0]) if e.args else str(e)) from None
            self._after, self._task = sc.cell.to_dict(), sc.task
        cell.replace_with(Cell.from_dict(self._after))
        return {"name": cell.name, "task": dict(self._task)}

    def undo(self, cell: Cell) -> None:
        cell.replace_with(Cell.from_dict(self._before))

    def label(self) -> str:
        return "Random scene"


def _unique_name(cell: Cell, base: str) -> str:
    names = {o.name for o in cell.objects.values()}
    if base not in names:
        return base
    k = 2
    while f"{base} {k}" in names:
        k += 1
    return f"{base} {k}"


def _normalize_part(kind: str, params: dict) -> None:
    from . import parts
    try:
        parts.normalize(kind, params)
    except (ValueError, KeyError, TypeError) as e:
        raise CommandError(str(e.args[0]) if e.args else str(e)) from None


def _normalize_conveyor(kind: str, params: dict) -> None:
    """A conveyor's feed may be given as a part key ("carton") or {"item", "turned", "count"}."""
    if kind != "conveyor":
        return
    from . import conveyor
    fd = params.get("feed")
    try:
        if isinstance(fd, str):
            params["feed"] = conveyor.make_feed(fd)
        elif isinstance(fd, dict) and "params" not in fd:
            params["feed"] = conveyor.make_feed(fd.get("item", ""), bool(fd.get("turned")), fd.get("count"))
        if not 0.02 <= float(params.get("speed", 0.3)) <= 2.0:
            raise ValueError("Belt speed must be 20-2000 mm/s")
    except (ValueError, KeyError) as e:
        raise CommandError(str(e.args[0]) if e.args else str(e)) from None


def _check_robot_model(params: dict) -> None:
    from .library import resolve_robot  # local import keeps cell/commands MuJoCo-free
    try:
        params["model"] = resolve_robot(params["model"])
    except KeyError as e:
        raise CommandError(str(e.args[0])) from None


@register
@dataclass
class AddObject(Command):
    name: ClassVar[str] = "add_object"
    summary: ClassVar[str] = ("Add an object. Give a library `item` (e.g. 'ur10e', 'pedestal', "
                              "'eur_pallet', 'carton') or a `kind` (robot, box, table, pedestal, pallet). "
                              "`on`=<object id> stands it on top of that object (centred unless pos is given).")
    kind: str | None = None
    item: str | None = None
    pos: list | None = None
    rpy: list | None = None
    params: dict | None = None
    object_name: str | None = None
    on: str | None = None
    _id: str | None = None

    def do(self, cell: Cell) -> dict:
        from . import snapping
        from .library import ITEMS_BY_KEY, find_item
        kind, params, title = self.kind, {}, None
        if self.item is not None:
            it = find_item(self.item)
            if it is None:
                raise CommandError(f"Unknown library item '{self.item}'. Known: {sorted(ITEMS_BY_KEY)}")
            kind, params, title = it.kind, copy.deepcopy(it.params), it.title
            if kind == "gripper":
                raise CommandError(f"{it.title} is a gripper — mount it on a robot with mount_gripper")
        kind = kind or "box"
        if kind not in KIND_DEFAULTS:
            raise CommandError(f"Unknown kind '{kind}'. Known: {sorted(KIND_DEFAULTS)}")
        full = copy.deepcopy(KIND_DEFAULTS[kind])
        full.update(params)
        full.update(copy.deepcopy(self.params or {}))
        if kind == "robot":
            _check_robot_model(full)
        _normalize_part(kind, full)
        _normalize_conveyor(kind, full)
        pos = _vec3(self.pos or [0, 0, 0], "pos")
        if kind == "camera" and abs(pos[2]) < 1e-9 and not self.on:
            pos[2] = float(full.get("mount_height", 2.0))      # dropped on the floor: it hangs at its mount height
        if self.on:
            try:
                pos = snapping.place_on(cell, self.on, kind, full, pos[:2] if self.pos else None)
            except (KeyError, ValueError) as e:
                raise CommandError(str(e.args[0])) from None
        oid = self._id or cell.new_id(kind)   # reuse id on redo
        self._id = oid
        name = self.object_name or _unique_name(cell, full["model"] if kind == "robot" else
                                                "Conveyor" if kind == "conveyor" else
                                                "Camera" if kind == "camera" else (title or kind.capitalize()))
        cell.objects[oid] = CellObject(oid, kind, name, Pose(pos, _vec3(self.rpy or [0, 0, 0], "rpy")), full)
        return {"id": oid, "name": name, "pos": pos}

    def undo(self, cell: Cell) -> None:
        cell.objects.pop(self._id, None)

    def label(self) -> str:
        return f"Add {self.item or self.kind or 'box'}"


@register
@dataclass
class DuplicateObject(Command):
    name: ClassVar[str] = "duplicate_object"
    summary: ClassVar[str] = "Copy an object next to the original (offset in metres, default: beside it)"
    id: str = ""
    offset: list | None = None
    _id: str | None = None

    def do(self, cell: Cell) -> dict:
        from . import snapping
        try:
            src = cell.get(self.id)
        except KeyError as e:
            raise CommandError(str(e)) from None
        if self.offset is None:
            hx, _ = snapping.half_extents(src.kind, src.params)
            off = [2 * hx + (0.6 if src.kind == "robot" else 0.1), 0.0, 0.0]
        else:
            off = _vec3(self.offset, "offset")
        oid = self._id or cell.new_id(src.kind)
        self._id = oid
        pos = [a + b for a, b in zip(src.pose.pos, off)]
        base = src.params["model"] if src.kind == "robot" else src.name
        cell.objects[oid] = CellObject(oid, src.kind, _unique_name(cell, base),
                                       Pose(pos, list(src.pose.rpy)), copy.deepcopy(src.params))
        return {"id": oid, "pos": pos}

    def undo(self, cell: Cell) -> None:
        cell.objects.pop(self._id, None)

    def label(self) -> str:
        return f"Duplicate {self.id}"


@register
@dataclass
class RenameCell(Command):
    name: ClassVar[str] = "rename_cell"
    summary: ClassVar[str] = "Rename the cell"
    structural: ClassVar[bool] = False
    cell_name: str = ""
    _before: str = ""

    def do(self, cell: Cell) -> dict:
        if not self.cell_name.strip():
            raise CommandError("Cell name can't be empty")
        self._before = cell.name
        cell.name = self.cell_name.strip()
        return {"name": cell.name}

    def undo(self, cell: Cell) -> None:
        cell.name = self._before


@register
@dataclass
class RemoveObject(Command):
    name: ClassVar[str] = "remove_object"
    summary: ClassVar[str] = "Delete an object from the cell"
    id: str = ""
    _obj: dict | None = None
    _index: int = 0
    _program: dict | None = None

    def do(self, cell: Cell) -> dict:
        try:
            obj = cell.get(self.id)
        except KeyError as e:
            raise CommandError(str(e)) from None
        self._index = list(cell.objects).index(self.id)
        self._obj = obj.to_dict()
        del cell.objects[self.id]
        self._program = cell.programs.pop(self.id, None)     # a robot's program goes with it
        return {"removed": self.id}

    def undo(self, cell: Cell) -> None:
        items = list(cell.objects.items())
        items.insert(self._index, (self.id, CellObject.from_dict(self._obj)))
        cell.objects = dict(items)
        if self._program is not None:
            cell.programs[self.id] = self._program


@register
@dataclass
class MoveObject(Command):
    name: ClassVar[str] = "move_object"
    summary: ClassVar[str] = ("Move/rotate an object to a new pose. Things standing on it "
                              "(a robot on a pedestal, cartons on a pallet) move with it.")
    structural: ClassVar[bool] = False
    id: str = ""
    pos: list | None = None
    rpy: list | None = None
    carry: bool = True
    _before: dict | None = None
    _riders: dict | None = None    # id -> pose dict at the start (fixed for a whole drag)

    def do(self, cell: Cell) -> dict:
        from . import snapping
        try:
            obj = cell.get(self.id)
        except KeyError as e:
            raise CommandError(str(e)) from None
        if self._before is None:
            self._before = obj.pose.to_dict()
            self._riders = ({r: cell.get(r).pose.to_dict() for r in snapping.riders(cell, self.id)}
                            if self.carry else {})
        b = self._before
        new_pos = _vec3(self.pos, "pos") if self.pos is not None else list(b["pos"])
        new_rpy = _vec3(self.rpy, "rpy") if self.rpy is not None else list(b["rpy"])
        obj.pose.pos, obj.pose.rpy = new_pos, new_rpy
        # riders: rigid transform about the object's own vertical axis
        dyaw = new_rpy[2] - b["rpy"][2]
        c, s_ = math.cos(dyaw), math.sin(dyaw)
        for rid, rp in (self._riders or {}).items():
            if rid not in cell.objects:
                continue
            dx, dy = rp["pos"][0] - b["pos"][0], rp["pos"][1] - b["pos"][1]
            cell.objects[rid].pose = Pose(
                [new_pos[0] + c * dx - s_ * dy, new_pos[1] + s_ * dx + c * dy,
                 rp["pos"][2] + new_pos[2] - b["pos"][2]],
                [rp["rpy"][0], rp["rpy"][1], rp["rpy"][2] + dyaw])
        return {"id": self.id, "pose": obj.pose.to_dict(), "carried": sorted(self._riders or {})}

    def undo(self, cell: Cell) -> None:
        cell.get(self.id).pose = Pose.from_dict(self._before)
        for rid, rp in (self._riders or {}).items():
            if rid in cell.objects:
                cell.objects[rid].pose = Pose.from_dict(rp)

    def merge(self, other: Command) -> bool:
        if isinstance(other, MoveObject) and other.id == self.id:
            self.pos = other.pos if other.pos is not None else self.pos
            self.rpy = other.rpy if other.rpy is not None else self.rpy
            return True
        return False

    def label(self) -> str:
        return f"Move {self.id}"


@register
@dataclass
class RotateObject(MoveObject):
    name: ClassVar[str] = "rotate_object"
    summary: ClassVar[str] = "Turn an object about its vertical axis by `degrees` (default 90)"
    degrees: float = 90.0

    def do(self, cell: Cell) -> dict:
        if self.rpy is None:
            try:
                r = cell.get(self.id).pose.rpy
            except KeyError as e:
                raise CommandError(str(e)) from None
            yaw = math.remainder(r[2] + math.radians(float(self.degrees)), 2 * math.pi)
            self.rpy = [r[0], r[1], yaw]
        return super().do(cell)

    def label(self) -> str:
        return f"Rotate {self.id}"


@register
@dataclass
class SetParams(Command):
    name: ClassVar[str] = "set_params"
    summary: ClassVar[str] = "Change an object's properties (size, mass, colour, model, name)"
    id: str = ""
    params: dict | None = None
    object_name: str | None = None
    _before: dict | None = None

    def do(self, cell: Cell) -> dict:
        try:
            obj = cell.get(self.id)
        except KeyError as e:
            raise CommandError(str(e)) from None
        from . import snapping
        self._before = obj.to_dict()
        self._riders = {}
        if self.params:
            new = copy.deepcopy(self.params)
            if "size" in new:
                size = _vec3(new["size"], "size")
                if min(size) <= 0:
                    raise CommandError("size values must be positive")
                new["size"] = size
            if "mass" in new and not float(new["mass"]) > 0:
                raise CommandError("mass must be positive")
            if "material" in new and "color" not in new:
                obj.params.pop("color", None)            # the new material brings its colour
            if obj.kind == "robot" and "model" in new:
                _check_robot_model(new)
                if new["model"] != obj.params.get("model") and "q" not in new:
                    obj.params.pop("q", None)            # another arm: its taught pose doesn't fit
                if self.object_name is None and obj.name.split(" ")[0] == obj.params.get("model"):
                    obj.name = _unique_name(cell, new["model"])   # keep "UR10e" labels honest
            old_top = snapping.top_z(obj)
            self._riders = {r: cell.get(r).pose.to_dict() for r in snapping.riders(cell, self.id)}
            merged = {**obj.params, **new}
            if obj.kind == "bottle" and "size" in new and "diameter" not in new:
                merged["diameter"] = merged["size"][0]
            _normalize_part(obj.kind, merged)
            _normalize_conveyor(obj.kind, merged)
            obj.params.clear()
            obj.params.update(merged)
            dz = snapping.top_z(obj) - old_top           # taller pedestal lifts its robot
            for rid in self._riders:
                cell.objects[rid].pose.pos[2] += dz
        if self.object_name:
            obj.name = self.object_name
        return {"id": self.id, "params": obj.params}

    def undo(self, cell: Cell) -> None:
        cell.objects[self.id] = CellObject.from_dict(self._before)
        for rid, rp in (getattr(self, "_riders", None) or {}).items():
            if rid in cell.objects:
                cell.objects[rid].pose = Pose.from_dict(rp)


# --------------------------------------------------------------------------- grippers (Phase 4)
@register
@dataclass
class MountGripper(Command):
    name: ClassVar[str] = "mount_gripper"
    summary: ClassVar[str] = ("Mount a gripper on a robot's flange and/or configure it. `gripper` = library key "
                              "(vacuum_cup, vacuum_quad, vacuum_foam, jaw, robotiq_2f85, bag_clamp, custom_…); "
                              "omit it to keep the current one. `mode` = 'assisted' (weld when it closes on a "
                              "part — demo default), 'physical' (a weld that lets go above what the cups / fingers "
                              "hold) or 'contact' (no weld: finger friction and a vacuum seal model). "
                              "`tcp` = [x, y, z] m from the flange, `mass` = kg (override the gripper's own). "
                              "Existing pick & place steps are re-fitted to the new gripper.")
    robot: str | None = None
    gripper: str | None = None
    mode: str | None = None
    tcp: list | None = None
    mass: float | None = None
    _before: dict | None = None
    _prog: dict | None = None
    _rid: str | None = None

    def do(self, cell: Cell) -> dict:
        from . import grippers as G
        from . import planner
        rob = _robot(cell, self.robot or self._rid)
        self._rid = rob.id
        cfg = G.config(rob.params)
        if self.gripper is not None:
            try:
                key = G.resolve(self.gripper).key
            except KeyError as e:
                raise CommandError(str(e.args[0])) from None
            if key != cfg["key"]:
                cfg = {"key": key, "mode": cfg.get("mode", "assisted")}      # a new gripper: its own TCP / weight
        if self.mode is not None:
            cfg["mode"] = str(self.mode).lower()
        if self.tcp is not None:
            cfg["tcp"] = _vec3(self.tcp, "tcp")
        if self.mass is not None:
            cfg["mass"] = float(self.mass)
        try:
            cfg = G.check_config(cfg)
        except (ValueError, KeyError) as e:
            raise CommandError(str(e.args[0])) from None
        self._before = copy.deepcopy(rob.params)
        self._prog = copy.deepcopy(cell.programs.get(rob.id))
        rob.params["gripper"] = cfg
        rob.params.pop("tool_length", None)
        new = G.of_robot(rob.params)
        refit, warnings = planner.refit_program(cell, rob.id, new)
        return {"robot": rob.id, **G.describe(rob.params), **({"steps_refitted": refit} if refit else {}),
                **({"warnings": warnings} if warnings else {})}

    def undo(self, cell: Cell) -> None:
        rob = cell.objects.get(self._rid)
        if rob is None:
            return
        rob.params.clear()
        rob.params.update(copy.deepcopy(self._before))
        if self._prog is None:
            cell.programs.pop(self._rid, None)
        else:
            cell.programs[self._rid] = copy.deepcopy(self._prog)

    def label(self) -> str:
        if self.gripper:
            return "Mount gripper"
        return "Gripper settings"


# --------------------------------------------------------------------------- programs (Phase 2)
def _robot(cell: Cell, rid: str | None) -> CellObject:
    if rid is None:
        robots = cell.robots()
        if len(robots) == 1:
            return robots[0]
        raise CommandError("Which robot? " + (f"Give robot= one of {[r.id for r in robots]}" if robots
                                              else "Add a robot first"))
    try:
        obj = cell.get(rid)
    except KeyError as e:
        raise CommandError(str(e)) from None
    if obj.kind != "robot":
        raise CommandError(f"'{rid}' is a {obj.kind}, not a robot")
    return obj


def _ref(cell: Cell, ref: str | None) -> str | None:
    if ref in (None, "", "cell", "world"):
        return None
    if ref not in cell.objects:
        raise CommandError(f"No object '{ref}' to tie the waypoint to. Existing: {sorted(cell.objects)}")
    return ref


class _ProgramCommand(Command):
    """Program edits snapshot every program, so undo is exact and cheap."""
    structural: ClassVar[bool] = False

    def _snap(self, cell: Cell) -> None:
        if getattr(self, "_before", None) is None:
            self._before = copy.deepcopy(cell.programs)

    def undo(self, cell: Cell) -> None:
        cell.programs = copy.deepcopy(self._before)


def _insert(prog: dict, step: dict, index) -> int:
    steps = prog["steps"]
    i = len(steps) if index is None else max(0, min(len(steps), int(index)))
    steps.insert(i, step)
    return i


@register
@dataclass
class AddStep(_ProgramCommand):
    name: ClassVar[str] = "add_step"
    summary: ClassVar[str] = ("Add a program step (type move | pick | place | wait) to a robot. Waypoints: pos/rpy "
                              "of the tool in the frame of object `ref` (bottom-centre of its footprint), or in "
                              "the cell frame when ref is empty; rpy defaults to pointing straight down. "
                              "motion: joint (free) or linear (straight). index: where to insert (default: end).")
    robot: str | None = None
    type: str = "move"
    ref: str | None = None
    pos: list | None = None
    rpy: list | None = None
    motion: str = "joint"
    speed: float = 1.0
    seconds: float = 1.0
    title: str = ""
    index: int | None = None
    _before: dict | None = None
    _sid: str | None = None

    def do(self, cell: Cell) -> dict:
        from . import program as P
        rob = _robot(cell, self.robot)
        if self.motion not in P.MOTIONS:
            raise CommandError(f"motion must be one of {P.MOTIONS}")
        if not 0.05 <= float(self.speed) <= 1.0:
            raise CommandError("speed is a fraction between 0.05 and 1")
        if self.type == "wait" and not 0 <= float(self.seconds) <= 600:
            raise CommandError("seconds must be between 0 and 600")
        self._snap(cell)
        self._sid = self._sid or P.new_step_id(cell)
        try:
            step = P.make_step(self.type, self._sid, ref=_ref(cell, self.ref),
                               pos=_vec3(self.pos if self.pos is not None else [0, 0, 0], "pos"),
                               rpy=_vec3(self.rpy if self.rpy is not None else P.DOWN, "rpy"),
                               motion=self.motion, speed=self.speed, seconds=self.seconds, title=self.title)
        except ValueError as e:
            raise CommandError(str(e)) from None
        i = _insert(P.program_of(cell, rob.id, create=True), step, self.index)
        return {"robot": rob.id, "step": self._sid, "index": i}

    def label(self) -> str:
        return f"Add {self.type} step"


@register
@dataclass
class AddWaypoint(_ProgramCommand):
    name: ClassVar[str] = "add_waypoint"
    summary: ClassVar[str] = ("Teach a waypoint: add a Move step at a tool pose in the CELL frame (pos, rpy; "
                              "default: where the robot's tool is right now). `ref` ties it to an object so it "
                              "follows that object when it moves.")
    robot: str | None = None
    pos: list | None = None
    rpy: list | None = None
    ref: str | None = None
    motion: str = "joint"
    title: str = ""
    index: int | None = None
    _before: dict | None = None
    _sid: str | None = None

    def do(self, cell: Cell) -> dict:
        from . import planner
        from . import program as P
        rob = _robot(cell, self.robot)
        if self.motion not in P.MOTIONS:
            raise CommandError(f"motion must be one of {P.MOTIONS}")
        T = planner.tcp_world(cell, rob.id)
        if self.pos is not None or self.rpy is not None:
            T = P.pose_matrix(_vec3(self.pos, "pos") if self.pos is not None else T[:3, 3],
                              _vec3(self.rpy, "rpy") if self.rpy is not None else P.DOWN)
        ref = _ref(cell, self.ref)
        pos, rpy = P.world_to_ref(cell, ref, T)
        self._snap(cell)
        self._sid = self._sid or P.new_step_id(cell)
        step = P.make_step("move", self._sid, ref=ref, pos=pos, rpy=rpy, motion=self.motion, title=self.title)
        i = _insert(P.program_of(cell, rob.id, create=True), step, self.index)
        return {"robot": rob.id, "step": self._sid, "index": i,
                "world_mm": [round(float(v) * 1000, 1) for v in T[:3, 3]]}

    def label(self) -> str:
        return "Add waypoint"


@register
@dataclass
class UpdateStep(_ProgramCommand):
    name: ClassVar[str] = "update_step"
    summary: ClassVar[str] = ("Change a step: pos/rpy (in its ref frame), world_pos (cell frame, keeps its ref), "
                              "ref (re-ties it, keeping the waypoint where it is), motion, speed, seconds, title; "
                              "a moving-parts card: sensing ('depth' | 'color') and color_source ('sharp' | 'd435').")
    step: str = ""
    pos: list | None = None
    rpy: list | None = None
    world_pos: list | None = None
    ref: str | None = None
    motion: str | None = None
    speed: float | None = None
    seconds: float | None = None
    title: str | None = None
    sensing: str | None = None               # moving-parts card: "depth" or "color" (its colour image alone)
    color_source: str | None = None          # ... colour: "sharp" frames or the full emulated "d435" stream
    _before: dict | None = None

    def do(self, cell: Cell) -> dict:
        from . import program as P
        try:
            rid, i, _ = P.find_step(cell, self.step)
        except KeyError as e:
            raise CommandError(str(e.args[0])) from None
        self._snap(cell)
        # always apply onto the original step so a merged drag is one clean edit
        orig = next(s for s in self._before[rid]["steps"] if s["id"] == self.step)
        st = copy.deepcopy(orig)
        if st["type"] in ("palletize", "ai_pick", "depalletize", "track_pick"):
            if any(v is not None for v in (self.pos, self.rpy, self.world_pos, self.ref, self.motion, self.seconds)):
                raise CommandError("A Palletize card has no waypoint to move — change its pattern with palletize(step=…)"
                                   if st["type"] == "palletize" else
                                   "A Depalletize card has no waypoint to move — change it with depalletize(step=…)"
                                   if st["type"] == "depalletize" else
                                   "A moving-parts card has no waypoint — it decides every pick from the camera"
                                   if st["type"] == "track_pick" else
                                   "An AI pick card has no waypoint to move — ask it again, or change the instruction")
            if self.speed is not None:
                if not 0.05 <= float(self.speed) <= 1.0:
                    raise CommandError("speed is a fraction between 0.05 and 1")
                st["speed"] = float(self.speed)
        elif st["type"] != "wait":
            if self.ref is not None:
                new_ref = _ref(cell, self.ref)
                try:
                    T = P.step_world(cell, st)
                except KeyError:
                    T = P.pose_matrix(st["pos"], st["rpy"])
                st["ref"] = new_ref
                st["pos"], st["rpy"] = P.world_to_ref(cell, new_ref, T)
            if self.pos is not None:
                st["pos"] = _vec3(self.pos, "pos")
            if self.rpy is not None:
                st["rpy"] = _vec3(self.rpy, "rpy")
            if self.world_pos is not None:
                try:
                    T = P.step_world(cell, st)
                except KeyError as e:
                    raise CommandError(str(e.args[0])) from None
                T[:3, 3] = _vec3(self.world_pos, "world_pos")
                st["pos"], st["rpy"] = P.world_to_ref(cell, st.get("ref"), T)
            if self.motion is not None:
                if self.motion not in P.MOTIONS:
                    raise CommandError(f"motion must be one of {P.MOTIONS}")
                if st["type"] == "move":
                    st["motion"] = self.motion
            if self.speed is not None:
                if not 0.05 <= float(self.speed) <= 1.0:
                    raise CommandError("speed is a fraction between 0.05 and 1")
                st["speed"] = float(self.speed)
        elif self.seconds is not None:
            if not 0 <= float(self.seconds) <= 600:
                raise CommandError("seconds must be between 0 and 600")
            st["seconds"] = float(self.seconds)
        if self.sensing is not None or self.color_source is not None:
            if st["type"] != "track_pick":
                raise CommandError("sensing / color_source belong to a moving-parts card")
            from . import tracking
            sensing = self.sensing if self.sensing is not None else st.get("sensing") or "depth"
            source = self.color_source if self.color_source is not None else st.get("color_source") or "sharp"
            why = tracking.sensing_problem(st.get("motion") or "belt", sensing, source)
            if why:
                raise CommandError(why)
            st["sensing"], st["color_source"] = sensing, source
        if self.title is not None:
            st["title"] = self.title
        cell.programs[rid]["steps"][i] = st
        return {"step": self.step, "robot": rid}

    def merge(self, other: Command) -> bool:
        if isinstance(other, UpdateStep) and other.step == self.step:
            for f in ("pos", "rpy", "world_pos", "ref", "motion", "speed", "seconds", "title"):
                v = getattr(other, f)
                if v is not None:
                    setattr(self, f, v)
            return True
        return False

    def label(self) -> str:
        return "Edit step"


@register
@dataclass
class SetRollLaunch(Command):
    """A rolling-parts card's launch, set by hand: every part's speed (m/s), slowing on a level table (m/s²) and
    how far it rolls (m). None = random (its seed's draw). At most two: v² = 2·a·d fixes the third. The parts'
    rolling resistance changes with the slowing, so the physics is rebuilt (structural)."""
    name: ClassVar[str] = "set_roll_launch"
    summary: ClassVar[str] = ("A rolling-parts card: set every part's launch speed (roll_speed, m/s), slowing on a "
                              "level table (roll_decel, m/s²) and distance it rolls (roll_distance, m); omitted or "
                              "null = random. At most two of the three (v² = 2·a·d fixes the third).")
    step: str = ""
    roll_speed: float | None = None
    roll_decel: float | None = None
    roll_distance: float | None = None
    _before: dict | None = None
    _mus_before: dict | None = None

    def do(self, cell: Cell) -> dict:
        from . import program as P, tracking
        try:
            rid, i, st = P.find_step(cell, self.step)
        except KeyError as e:
            raise CommandError(str(e.args[0])) from None
        vals = [None if v is None else float(v) for v in (self.roll_speed, self.roll_decel, self.roll_distance)]
        try:
            launches, mus = tracking.roll_relaunch(cell, st, *vals)
        except ValueError as e:
            raise CommandError(str(e.args[0])) from None
        if self._before is None:
            self._before = copy.deepcopy(cell.programs)
            self._mus_before = {pid: cell.get(pid).params.get("rolling") for pid in mus}
        new = copy.deepcopy(st)
        new["launches"] = launches
        new["roll"] = tracking.roll_settings(*vals)
        cell.programs[rid]["steps"][i] = new
        for pid, mu in mus.items():
            cell.get(pid).params["rolling"] = mu
        return {"step": self.step, "robot": rid, "roll_launch": tracking.roll_resolved(new["roll"])}

    def undo(self, cell: Cell) -> None:
        cell.programs = copy.deepcopy(self._before)
        for pid, mu in (self._mus_before or {}).items():
            obj = cell.objects.get(pid)
            if obj is not None:
                if mu is None:
                    obj.params.pop("rolling", None)
                else:
                    obj.params["rolling"] = mu

    def label(self) -> str:
        return "Set rolling speed"


@register
@dataclass
class RemoveStep(_ProgramCommand):
    name: ClassVar[str] = "remove_step"
    summary: ClassVar[str] = "Delete a program step"
    step: str = ""
    _before: dict | None = None

    def do(self, cell: Cell) -> dict:
        from . import program as P
        try:
            rid, i, _ = P.find_step(cell, self.step)
        except KeyError as e:
            raise CommandError(str(e.args[0])) from None
        self._snap(cell)
        del cell.programs[rid]["steps"][i]
        return {"removed": self.step, "robot": rid}

    def label(self) -> str:
        return "Delete step"


@register
@dataclass
class MoveStep(_ProgramCommand):
    name: ClassVar[str] = "move_step"
    summary: ClassVar[str] = "Reorder: move a step to position `index` (0 = first)"
    step: str = ""
    index: int = 0
    _before: dict | None = None

    def do(self, cell: Cell) -> dict:
        from . import program as P
        try:
            rid, i, st = P.find_step(cell, self.step)
        except KeyError as e:
            raise CommandError(str(e.args[0])) from None
        self._snap(cell)
        steps = cell.programs[rid]["steps"]
        steps.pop(i)
        j = max(0, min(len(steps), int(self.index)))
        steps.insert(j, st)
        return {"step": self.step, "index": j}

    def label(self) -> str:
        return "Reorder steps"


@register
@dataclass
class ClearProgram(_ProgramCommand):
    name: ClassVar[str] = "clear_program"
    summary: ClassVar[str] = "Delete every step of a robot's program"
    robot: str | None = None
    _before: dict | None = None

    def do(self, cell: Cell) -> dict:
        from . import program as P
        rob = _robot(cell, self.robot)
        self._snap(cell)
        P.program_of(cell, rob.id, create=True)["steps"] = []
        return {"robot": rob.id}


@register
@dataclass
class SetProgramSettings(_ProgramCommand):
    name: ClassVar[str] = "set_program_settings"
    summary: ClassVar[str] = ("Program-wide defaults: speed (fraction of the robot's max, 0.05-1) and approach "
                              "(m above picks/places used when generating steps)")
    robot: str | None = None
    speed: float | None = None
    approach: float | None = None
    _before: dict | None = None

    def do(self, cell: Cell) -> dict:
        from . import program as P
        rob = _robot(cell, self.robot)
        if self.speed is not None and not 0.05 <= float(self.speed) <= 1.0:
            raise CommandError("speed is a fraction between 0.05 and 1")
        if self.approach is not None and not 0.02 <= float(self.approach) <= 1.0:
            raise CommandError("approach must be between 0.02 and 1 m")
        self._snap(cell)
        prog = P.program_of(cell, rob.id, create=True)
        if self.speed is not None:
            prog["speed"] = float(self.speed)
        if self.approach is not None:
            prog["approach"] = float(self.approach)
        return {"robot": rob.id, **P.settings(prog)}

    def merge(self, other: Command) -> bool:
        if isinstance(other, SetProgramSettings) and other.robot == self.robot:
            self.speed = other.speed if other.speed is not None else self.speed
            self.approach = other.approach if other.approach is not None else self.approach
            return True
        return False

    def label(self) -> str:
        return "Program settings"


@register
@dataclass
class GeneratePickPlace(_ProgramCommand):
    name: ClassVar[str] = "generate_pick_place"
    summary: ClassVar[str] = ("3-click pick & place: robot picks `part` and places it on `target` (pallet, table, "
                              "another part; `pos` = cell-frame point on it, default its centre) or on the floor "
                              "at `pos`. Adds 6 steps tied to the part and the target: move above, pick, lift, "
                              "move above target, place, retract. robot defaults to the one that reaches both. "
                              "half='pick' / 'place' adds only the first / last three (for 'place', `part` is the "
                              "part being carried).")
    part: str = ""
    target: str | None = None
    pos: list | None = None
    robot: str | None = None
    approach: float | None = None
    place_yaw: float | None = None
    index: int | None = None
    half: str | None = None
    _before: dict | None = None
    _ids: list | None = None
    _robot_id: str | None = None

    def do(self, cell: Cell) -> dict:
        from . import planner
        from . import program as P
        try:
            part = cell.get(self.part)
        except KeyError as e:
            raise CommandError(str(e)) from None
        target = _ref(cell, self.target)
        if self.half not in (None, "pick", "place"):
            raise CommandError("half must be 'pick' or 'place' (or omitted for both)")
        xy = None if self.pos is None else [float(v) for v in list(self.pos)[:2]]
        if self.robot is None and self._robot_id is None:
            pts = [part.pose.pos, cell.get(target).pose.pos if target else (xy or part.pose.pos)]
            self._robot_id = planner.nearest_robot(cell, pts)
            if self._robot_id is None:
                raise CommandError("Add a robot first")
        rob = _robot(cell, self.robot or self._robot_id)
        try:
            steps = planner.pick_place_steps(cell, rob.id, part.id, target, xy, self.approach, self.place_yaw,
                                             self.half)
        except (KeyError, ValueError) as e:
            raise CommandError(str(e.args[0])) from None
        self._snap(cell)
        prog = P.program_of(cell, rob.id, create=True)
        if self._ids is None:
            used = P.all_step_ids(cell)
            self._ids, k = [], 1
            while len(self._ids) < len(steps):
                if f"s{k}" not in used:
                    self._ids.append(f"s{k}")
                k += 1
        n = len(prog["steps"])
        i0 = n if self.index is None else max(0, min(n, int(self.index)))
        for k, (st, sid) in enumerate(zip(steps, self._ids)):
            st["id"] = sid
            prog["steps"].insert(i0 + k, st)
        return {"robot": rob.id, "steps": list(self._ids), "index": i0,
                "titles": [s["title"] for s in steps]}

    def label(self) -> str:
        return {"pick": "Pick", "place": "Place"}.get(self.half or "", "Pick & place")


@register
@dataclass
class Palletize(_ProgramCommand):
    name: ClassVar[str] = "palletize"
    summary: ClassVar[str] = ("Build a whole pallet from a conveyor in one program card: the robot takes each part the "
                              "conveyor `source` brings and stacks it on `pallet` in `pattern` (column | interlock | "
                              "pinwheel | custom) for `layers` layers, `gap` (m) between boxes, up to `overhang` (m) "
                              "over each pallet edge. custom: `layout` = [[x, y, yaw], ...] (m, rad, pallet frame, "
                              "centre origin) for odd layers, `layout_even` for even ones (default: the same). "
                              "`step` = an existing Palletize card to change instead. robot / source default to the "
                              "only (or best-placed) one.")
    structural: ClassVar[bool] = True              # the conveyor's pool of parts changes size
    pallet: str | None = None
    source: str | None = None
    robot: str | None = None
    pattern: str | None = None
    layers: int | None = None
    gap: float | None = None
    overhang: float | None = None
    layout: list | None = None
    layout_even: list | None = None
    speed: float | None = None
    step: str | None = None
    index: int | None = None
    _before: dict | None = None
    _sid: str | None = None
    _robot_id: str | None = None

    def do(self, cell: Cell) -> dict:
        from . import conveyor, grippers
        from . import pallet_pattern as pp
        from . import planner
        from . import program as P
        old = None
        if self.step is not None:
            try:
                rid0, i0, old = P.find_step(cell, self.step)
            except KeyError as e:
                raise CommandError(str(e.args[0])) from None
            if old["type"] != "palletize":
                raise CommandError(f"Step {self.step} is a {old['type']} step, not a Palletize card")
        pallet_id = self.pallet or (old or {}).get("pallet")
        if pallet_id is None:
            pals = [o for o in cell.objects.values() if o.kind == "pallet"]
            if len(pals) != 1:
                raise CommandError("Which pallet? " + (f"Give pallet= one of {[p.id for p in pals]}" if pals
                                                       else "Add a pallet first"))
            pallet_id = pals[0].id
        try:
            pal = cell.get(pallet_id)
        except KeyError as e:
            raise CommandError(str(e)) from None
        if pal.kind not in ("pallet", "table"):
            raise CommandError(f"{pal.name} is a {pal.kind} — stack onto a pallet (or a table)")
        source = self.source or (old or {}).get("source")
        if source is None:
            convs = [o for o in cell.objects.values() if conveyor.is_conveyor(o) and conveyor.feed(o)]
            if len(convs) != 1:
                raise CommandError("Which conveyor brings the boxes? " + (
                    f"Give source= one of {[c.id for c in convs]}" if convs else
                    "Add a conveyor and drop a carton on it"))
            source = convs[0].id
        try:
            src = cell.get(source)
        except KeyError as e:
            raise CommandError(str(e)) from None
        if not conveyor.is_conveyor(src):
            raise CommandError(f"{src.name} is a {src.kind} — the boxes come from a conveyor")
        if conveyor.feed(src) is None:
            raise CommandError(f"{src.name} has nothing to bring — drop a part on it (or set its feed)")
        spec = {**pp.DEFAULT_SPEC, **((old or {}).get("pattern") or {})}
        if self.pattern is not None:
            if self.pattern not in pp.PATTERNS:
                raise CommandError(f"Unknown pattern '{self.pattern}'. Known: {', '.join(pp.PATTERNS)}")
            spec["pattern"] = self.pattern
        if self.layout is not None:
            spec["pattern"] = "custom"
            spec["a"] = [[float(v) for v in c][:3] + [0.0] * (3 - len(c)) for c in self.layout]
            spec["b"] = None
        if self.layout_even is not None:
            spec["b"] = [[float(v) for v in c][:3] + [0.0] * (3 - len(c)) for c in self.layout_even]
        if spec["pattern"] == "custom" and not spec.get("a"):
            if old is None or not (old.get("pattern") or {}).get("a"):
                # start the editor from what the pattern was (or interlock)
                base = (old or {}).get("pattern") or pp.DEFAULT_SPEC
                a, b = pp.layouts(pal.params["size"][:2], conveyor.feed(src)["params"]["size"],
                                  {**base, "pattern": base.get("pattern") if base.get("pattern") != "custom"
                                   else "interlock"})
                spec["a"], spec["b"] = [list(c) for c in a], [list(c) for c in b]
        if spec["pattern"] != "custom":
            spec.pop("a", None)
            spec.pop("b", None)
        for k, v in (("layers", self.layers), ("gap", self.gap), ("overhang", self.overhang)):
            if v is not None:
                spec[k] = int(v) if k == "layers" else float(v)
        if not 1 <= int(spec["layers"]) <= 40:
            raise CommandError("layers must be 1-40")
        if not 0 <= float(spec["gap"]) <= 0.2:
            raise CommandError("gap must be 0-200 mm")
        if not -0.1 <= float(spec["overhang"]) <= 0.15:
            raise CommandError("overhang must be -100 to 150 mm")
        fd = conveyor.feed(src)
        try:
            info = pp.describe(pal.params["size"][:2], fd["params"]["size"], spec, fd["params"].get("mass"))
        except ValueError as e:
            raise CommandError(str(e.args[0])) from None
        if info["boxes"] == 0:
            raise CommandError(f"No {fd['title']} fits on {pal.name} with this pattern")
        if old is not None:
            rob = _robot(cell, rid0)
        elif self.robot is None and self._robot_id is None:
            self._robot_id = planner.nearest_robot(cell, [pal.pose.pos, conveyor.pick_world(src)[:3, 3]])
            if self._robot_id is None:
                raise CommandError("Add a robot first")
            rob = _robot(cell, self._robot_id)
        else:
            rob = _robot(cell, self.robot or self._robot_id)
        why = grippers.cant_grip(grippers.of_robot(rob.params), conveyor.next_part(src))
        if why:
            raise CommandError(f"{rob.name}'s gripper can't take these: {why}")
        self._snap(cell)
        if old is not None:
            st = P.find_step(cell, self.step)[2]
            st.update(source=src.id, pallet=pal.id, pattern=spec)
            if self.speed is not None:
                st["speed"] = float(self.speed)
            sid = st["id"]
        else:
            prog = P.program_of(cell, rob.id, create=True)
            self._sid = self._sid or P.new_step_id(cell)
            st = P.make_step("palletize", self._sid, source=src.id, pallet=pal.id, pattern=spec,
                             speed=self.speed if self.speed is not None else 1.0)
            _insert(prog, st, self.index)
            sid = self._sid
        return {"step": sid, "robot": rob.id, "pallet": pal.id, "source": src.id, **info}

    def label(self) -> str:
        return "Palletize" if self.step is None else "Change pallet pattern"


@register
@dataclass
class AddAiPick(_ProgramCommand):
    name: ClassVar[str] = "ai_pick"
    summary: ClassVar[str] = ("Add (or with `step`, update) an AI pick card: `instruction` (\"pick the red can and put "
                              "it on the pallet\") and the AI's `decision` {part, target, place_xy?, reason, planner, "
                              "model, camera}. The API's ai_pick method looks through a camera and fills the decision "
                              "for you; this command just records it.")
    robot: str | None = None
    instruction: str = ""
    decision: dict | None = None
    speed: float | None = None
    step: str | None = None
    index: int | None = None
    _before: dict | None = None
    _sid: str | None = None

    def do(self, cell: Cell) -> dict:
        from . import parts
        from . import program as P
        d = self.decision
        if d is not None:
            if not isinstance(d, dict) or "part" not in d or "target" not in d:
                raise CommandError("decision needs at least part and target")
            if d["target"] not in cell.objects:
                raise CommandError(f"No place '{d['target']}' in the cell")
            if d["part"] in cell.objects and not parts.is_part(cell.objects[d["part"]]):
                raise CommandError(f"'{d['part']}' isn't a part")
        self._snap(cell)
        if self.step is not None:
            try:
                _, _, st = P.find_step(cell, self.step)
            except KeyError as e:
                raise CommandError(str(e.args[0])) from None
            if st["type"] != "ai_pick":
                raise CommandError(f"Step {self.step} is a {st['type']} step, not an AI pick card")
            if self.instruction:
                st["instruction"] = self.instruction
            if d is not None:
                st["decision"] = copy.deepcopy(d)
            if self.speed is not None:
                st["speed"] = float(self.speed)
            return {"step": st["id"], "summary": P.ai_summary(cell, st)}
        rob = _robot(cell, self.robot)
        prog = P.program_of(cell, rob.id, create=True)
        self._sid = self._sid or P.new_step_id(cell)
        st = P.make_step("ai_pick", self._sid, instruction=self.instruction, decision=copy.deepcopy(d),
                         speed=self.speed if self.speed is not None else 1.0)
        i = _insert(prog, st, self.index)
        return {"step": self._sid, "robot": rob.id, "index": i, "summary": P.ai_summary(cell, st)}

    def label(self) -> str:
        return "AI pick"


@register
@dataclass
class AddDepalletize(_ProgramCommand):
    name: ClassVar[str] = "depalletize"
    summary: ClassVar[str] = ("Add (or with `step`, change) a Depalletize card: the robot clears the boxes on `pallet` "
                              "onto `outfeed` (a conveyor), looking before every pick — so it carries on when the stack "
                              "gets knocked over. `mode`: continue (fallen boxes go to the outfeed too) or restack "
                              "(fallen boxes go back on the stack first). `planner`: teacher (sees where every box is) or "
                              "model:<name> (a trained pick-point model looking through the cell's camera).")
    robot: str | None = None
    pallet: str | None = None
    outfeed: str | None = None
    mode: str | None = None
    planner: str | None = None
    step: str | None = None
    index: int | None = None
    _before: dict | None = None
    _sid: str | None = None

    def do(self, cell: Cell) -> dict:
        from . import conveyor
        from . import program as P
        from .depal import MODES
        if self.mode is not None and self.mode not in MODES:
            raise CommandError(f"mode must be one of {', '.join(MODES)}")
        if self.planner is not None and self.planner != "teacher" and not str(self.planner).startswith("model:"):
            raise CommandError("planner must be teacher or model:<name>")
        if self.pallet is not None and (self.pallet not in cell.objects or cell.objects[self.pallet].kind != "pallet"):
            raise CommandError(f"'{self.pallet}' isn't a pallet in this cell")
        if self.outfeed is not None and not conveyor.is_conveyor(cell.objects.get(self.outfeed)):
            raise CommandError(f"'{self.outfeed}' isn't a conveyor in this cell")
        self._snap(cell)
        fields = {k: v for k, v in (("pallet", self.pallet), ("outfeed", self.outfeed), ("mode", self.mode),
                                    ("planner", self.planner)) if v is not None}
        if self.step is not None:
            try:
                _, _, st = P.find_step(cell, self.step)
            except KeyError as e:
                raise CommandError(str(e.args[0])) from None
            if st["type"] != "depalletize":
                raise CommandError(f"Step {self.step} is a {st['type']} step, not a Depalletize card")
            st.update(fields)
            return {"step": st["id"], "summary": P.depal_summary(cell, st)}
        rob = _robot(cell, self.robot)
        fields.setdefault("pallet", next((o.id for o in cell.objects.values() if o.kind == "pallet"), None))
        fields.setdefault("outfeed", next((o.id for o in cell.objects.values() if conveyor.is_conveyor(o)
                                           and o.params.get("sink")), None)
                          or next((o.id for o in cell.objects.values() if conveyor.is_conveyor(o)), None))
        if fields["pallet"] is None:
            raise CommandError("Add a pallet with boxes on it first")
        if fields["outfeed"] is None:
            raise CommandError("Add an outfeed conveyor first (library: Conveyors → Outfeed conveyor)")
        prog = P.program_of(cell, rob.id, create=True)
        self._sid = self._sid or P.new_step_id(cell)
        st = P.make_step("depalletize", self._sid, **fields)
        i = _insert(prog, st, self.index)
        return {"step": self._sid, "robot": rob.id, "index": i, "summary": P.depal_summary(cell, st)}

    def label(self) -> str:
        return "Depalletize"


@register
@dataclass
class SetRobotPose(Command):
    name: ClassVar[str] = "set_robot_pose"
    summary: ClassVar[str] = ("Put a robot's arm in a pose: its joint angles `q` (radians; 6 on a UR, 7 on a "
                              "Franka FR3). It starts its program from here.")
    structural: ClassVar[bool] = False
    robot_pose: ClassVar[bool] = True
    robot: str | None = None
    q: list | None = None
    _before: list | None = None
    _rid: str | None = None
    _had: bool = False

    def do(self, cell: Cell) -> dict:
        rob = _robot(cell, self.robot or self._rid)
        try:
            q = [float(v) for v in self.q]
        except TypeError:
            raise CommandError("q must be a list of joint angles (rad)") from None
        from .library import ROBOTS
        entry = ROBOTS.get(rob.params.get("model"))
        n = entry.dof if entry else 6
        if len(q) != n:
            raise CommandError(f"q needs {n} joint angles for the {rob.params.get('model')}, got {len(q)}")
        if entry is not None and not entry.is_ur:
            from ..core.ur_models import get_model
            m = get_model(entry.core_model)
            bad = [i + 1 for i, v in enumerate(q) if not m.q_min[i] - 1e-6 <= v <= m.q_max[i] + 1e-6]
            if bad:
                raise CommandError(f"Joint {bad[0]} is outside its range ({m.q_min[bad[0] - 1]:.2f} to "
                                   f"{m.q_max[bad[0] - 1]:.2f} rad)")
        if self._rid is None:
            self._rid, self._had = rob.id, "q" in rob.params
            self._before = copy.deepcopy(rob.params.get("q"))
        rob.params["q"] = q
        return {"robot": rob.id, "q": q}

    def undo(self, cell: Cell) -> None:
        rob = cell.objects.get(self._rid)
        if rob is None:
            return
        if self._had:
            rob.params["q"] = self._before
        else:
            rob.params.pop("q", None)

    def merge(self, other: Command) -> bool:
        if isinstance(other, SetRobotPose) and (other.robot or other._rid) == self._rid:
            self.q = other.q
            return True
        return False

    def label(self) -> str:
        return "Move robot"


@register
@dataclass
class JogTool(SetRobotPose):
    name: ClassVar[str] = "jog_tool"
    summary: ClassVar[str] = ("Move a robot's tool to a cell-frame pose (pos; rpy default pointing down) — the "
                              "same as dragging the tool. Rejected with the reason if it can't reach.")
    pos: list | None = None
    rpy: list | None = None
    _reach: tuple = ("ok", "")

    def do(self, cell: Cell) -> dict:
        from . import planner
        from . import program as P
        rob = _robot(cell, self.robot or self._rid)
        if self.q is None:
            T = P.pose_matrix(_vec3(self.pos, "pos"), _vec3(self.rpy, "rpy") if self.rpy is not None else P.DOWN)
            r = planner.reach_check(cell, rob.id, T)
            if not r.ok:
                raise CommandError(r.reason)
            self.q = [float(v) for v in r.q]
            self._reach = (r.level, r.reason)
        self.robot = rob.id
        out = super().do(cell)
        level, reason = self._reach
        return {**out, "reach": level, **({"note": reason} if level != "ok" else {})}

    def label(self) -> str:
        return "Move tool"


def build_command(name: str, args: dict | None = None) -> Command:
    """Create a command from a JSON request (API / MCP)."""
    cls = REGISTRY.get(name)
    if cls is None:
        raise CommandError(f"Unknown command '{name}'. Known: {sorted(REGISTRY)}")
    args = dict(args or {})
    # 'name' would clash with the ClassVar; accept it as the object/cell name.
    if "name" in args:
        args["cell_name" if cls in (NewCell, RenameCell) else "object_name"] = args.pop("name")
    allowed = {f for f in cls.__dataclass_fields__ if not f.startswith("_")}
    unknown = set(args) - allowed
    if unknown:
        raise CommandError(f"{name}: unknown argument(s) {sorted(unknown)}; allowed {sorted(allowed)}")
    return cls(**args)


# --------------------------------------------------------------------------- stack
class CommandStack:
    """Executes commands against one Cell and keeps undo/redo history."""

    def __init__(self, cell: Cell | None = None, limit: int = 200):
        self.cell = cell or Cell()
        self._undo: list[Command] = []
        self._redo: list[Command] = []
        self._limit = limit
        self._listeners: list[Callable[[Command | None, bool], None]] = []
        self._merge_open = False

    def subscribe(self, fn: Callable[[Command | None, bool], None]) -> None:
        """fn(command, structural) after every change (command None for undo/redo of many)."""
        self._listeners.append(fn)

    def _notify(self, cmd: Command | None, structural: bool) -> None:
        for fn in list(self._listeners):
            fn(cmd, structural)

    def execute(self, cmd: Command, *, merge: bool = False) -> Any:
        """Run ``cmd``. ``merge=True`` folds it into the previous command when
        compatible (used while a drag is in progress so one drag = one undo)."""
        result = cmd.do(self.cell)
        if merge and self._merge_open and self._undo and self._undo[-1].merge(cmd):
            pass
        else:
            self._undo.append(cmd)
            del self._undo[:-self._limit]
        self._merge_open = merge
        self._redo.clear()
        self._notify(cmd, cmd.structural)
        return result

    def end_merge(self) -> None:
        self._merge_open = False

    def run(self, name: str, args: dict | None = None) -> Any:
        return self.execute(build_command(name, args))

    def undo(self) -> str | None:
        if not self._undo:
            return None
        cmd = self._undo.pop()
        cmd.undo(self.cell)
        self._redo.append(cmd)
        self._merge_open = False
        self._notify(cmd, cmd.structural)
        return cmd.label()

    def redo(self) -> str | None:
        if not self._redo:
            return None
        cmd = self._redo.pop()
        cmd.do(self.cell)
        self._undo.append(cmd)
        self._notify(cmd, cmd.structural)
        return cmd.label()

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)


def command_catalog() -> list[dict]:
    """Describe every command (for the API's ``list_commands`` and docs)."""
    out = []
    for name, cls in sorted(REGISTRY.items()):
        args = [f for f in cls.__dataclass_fields__ if not f.startswith("_")]
        args = ["name" if a in ("cell_name", "object_name") else a for a in args]
        out.append({"name": name, "summary": cls.summary, "args": args})
    return out
