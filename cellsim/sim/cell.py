"""
The Cell: the single source of truth for a robot cell.

Everything the user (or Claude) builds lives here as plain data. It is
serialised to ``.cell`` JSON and compiled to a MuJoCo model by
``scene_builder``. Nothing in this module imports Qt or MuJoCo.

Units are SI throughout: metres, kilograms, radians. Front-ends that speak
millimetres/degrees (the Inspector, the MCP server) convert at their edge.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CELL_FORMAT_VERSION = 1

#: Object kinds the scene builder knows how to compile, with default params.
KIND_DEFAULTS: dict[str, dict[str, Any]] = {
    "robot": {"model": "UR10e"},
    "box": {"size": [0.3, 0.2, 0.2], "mass": 2.0, "color": [0.76, 0.6, 0.42, 1.0], "dynamic": True},
    "table": {"size": [1.2, 0.8, 0.75], "color": [0.55, 0.57, 0.6, 1.0]},
    "pedestal": {"size": [0.4, 0.4, 0.6], "color": [0.25, 0.27, 0.3, 1.0]},
    "pallet": {"size": [1.2, 0.8, 0.144], "color": [0.72, 0.56, 0.38, 1.0]},
}


@dataclass
class Pose:
    """Position (m) and roll/pitch/yaw (rad) in the cell (world) frame."""
    pos: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    rpy: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])

    def to_dict(self) -> dict:
        return {"pos": list(self.pos), "rpy": list(self.rpy)}

    @classmethod
    def from_dict(cls, d: dict | None) -> "Pose":
        d = d or {}
        return cls(list(d.get("pos", [0, 0, 0])), list(d.get("rpy", [0, 0, 0])))


@dataclass
class CellObject:
    id: str
    kind: str
    name: str
    pose: Pose = field(default_factory=Pose)
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "name": self.name,
                "pose": self.pose.to_dict(), "params": copy.deepcopy(self.params)}

    @classmethod
    def from_dict(cls, d: dict) -> "CellObject":
        return cls(d["id"], d["kind"], d.get("name", d["id"]),
                   Pose.from_dict(d.get("pose")), dict(d.get("params", {})))


@dataclass
class Cell:
    name: str = "Untitled cell"
    objects: dict[str, CellObject] = field(default_factory=dict)
    _counter: int = 0

    # ---- ids / lookup -------------------------------------------------------
    def new_id(self, kind: str) -> str:
        while True:
            self._counter += 1
            oid = f"{kind}{self._counter}"
            if oid not in self.objects:
                return oid

    def get(self, oid: str) -> CellObject:
        try:
            return self.objects[oid]
        except KeyError:
            raise KeyError(f"No object with id '{oid}'. Existing: {sorted(self.objects)}") from None

    def robots(self) -> list[CellObject]:
        return [o for o in self.objects.values() if o.kind == "robot"]

    # ---- serialisation ------------------------------------------------------
    def to_dict(self) -> dict:
        return {"format": "cellsim.cell", "version": CELL_FORMAT_VERSION, "name": self.name,
                "counter": self._counter,
                "objects": [o.to_dict() for o in self.objects.values()]}

    @classmethod
    def from_dict(cls, d: dict) -> "Cell":
        if d.get("format") not in (None, "cellsim.cell"):
            raise ValueError("Not a cell file")
        cell = cls(name=d.get("name", "Untitled cell"))
        for od in d.get("objects", []):
            o = CellObject.from_dict(od)
            cell.objects[o.id] = o
        cell._counter = int(d.get("counter", len(cell.objects)))
        return cell

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Cell":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def replace_with(self, other: "Cell") -> None:
        """Swap contents in place (front-ends hold a reference to this object)."""
        self.name, self.objects, self._counter = other.name, other.objects, other._counter
