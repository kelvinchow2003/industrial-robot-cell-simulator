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


def _unique_name(cell: Cell, base: str) -> str:
    names = {o.name for o in cell.objects.values()}
    if base not in names:
        return base
    k = 2
    while f"{base} {k}" in names:
        k += 1
    return f"{base} {k}"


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
        from .library import ITEMS_BY_KEY
        kind, params, title = self.kind, {}, None
        if self.item is not None:
            it = ITEMS_BY_KEY.get(str(self.item).lower())
            if it is None:
                raise CommandError(f"Unknown library item '{self.item}'. Known: {sorted(ITEMS_BY_KEY)}")
            kind, params, title = it.kind, copy.deepcopy(it.params), it.title
        kind = kind or "box"
        if kind not in KIND_DEFAULTS:
            raise CommandError(f"Unknown kind '{kind}'. Known: {sorted(KIND_DEFAULTS)}")
        full = copy.deepcopy(KIND_DEFAULTS[kind])
        full.update(params)
        full.update(copy.deepcopy(self.params or {}))
        if kind == "robot":
            _check_robot_model(full)
        pos = _vec3(self.pos or [0, 0, 0], "pos")
        if self.on:
            try:
                pos = snapping.place_on(cell, self.on, kind, full, pos[:2] if self.pos else None)
            except (KeyError, ValueError) as e:
                raise CommandError(str(e.args[0])) from None
        oid = self._id or cell.new_id(kind)   # reuse id on redo
        self._id = oid
        name = self.object_name or _unique_name(cell, full["model"] if kind == "robot" else
                                                (title or kind.capitalize()))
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

    def do(self, cell: Cell) -> dict:
        try:
            obj = cell.get(self.id)
        except KeyError as e:
            raise CommandError(str(e)) from None
        self._index = list(cell.objects).index(self.id)
        self._obj = obj.to_dict()
        del cell.objects[self.id]
        return {"removed": self.id}

    def undo(self, cell: Cell) -> None:
        items = list(cell.objects.items())
        items.insert(self._index, (self.id, CellObject.from_dict(self._obj)))
        cell.objects = dict(items)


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
            if obj.kind == "robot" and "model" in new:
                _check_robot_model(new)
                if self.object_name is None and obj.name.split(" ")[0] == obj.params.get("model"):
                    obj.name = _unique_name(cell, new["model"])   # keep "UR10e" labels honest
            old_top = snapping.top_z(obj)
            self._riders = {r: cell.get(r).pose.to_dict() for r in snapping.riders(cell, self.id)}
            obj.params.update(new)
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
