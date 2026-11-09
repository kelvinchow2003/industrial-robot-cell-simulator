"""
MCP server: lets Claude build and run robot cells.

If the desktop app is running with ``--api`` the tools act on the open cell
(live, undoable). Otherwise they run the same engine headless in this process.

Units at this boundary: millimetres, degrees, kilograms (converted to SI for
the core).

Claude Desktop config (claude_desktop_config.json):

    "cellsim": {
      "command": "C:/Users/kelvi/Desktop/Industrial Robot Cell Simulator/.venv/Scripts/python.exe",
      "args": ["C:/Users/kelvi/Desktop/Industrial Robot Cell Simulator/mcp_server.py"]
    }

Claude Code:  claude mcp add cellsim -- <python.exe> <path>/mcp_server.py
"""
from __future__ import annotations

import base64
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcp.server.mcpserver import Image, MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

from cellsim.api.backends import AppBackend, HeadlessBackend  # noqa: E402
from cellsim.api.dispatch import ApiError  # noqa: E402

server = MCPServer(
    name="cellsim",
    instructions=(
        "Builds and simulates UR robot cells in MuJoCo for sales demos. Units: mm, degrees, kg. "
        "Object poses are the centre of the object's footprint (bottom face). To mount a robot on a "
        "pedestal or put cartons on a pallet use on=<object id> — it snaps exactly like a drag in the app. "
        "Call list_library for what can be placed, get_state to see the cell and render_view to look at "
        "it after changes. Every change is undoable with undo."),
)

_backend: AppBackend | HeadlessBackend | None = None


def _b() -> AppBackend | HeadlessBackend:
    """Prefer the running app; re-check each call in case it was opened/closed."""
    global _backend
    app = AppBackend.discover()
    if app is not None:
        _backend = app
    elif not isinstance(_backend, HeadlessBackend):
        _backend = HeadlessBackend()
    return _backend


def _raw(method: str, params: dict):
    """Call the backend; turn rejections into ToolError so Claude sees the reason."""
    b = _b()
    try:
        return b, b.call(method, params)
    except (ApiError, ValueError, KeyError) as e:
        raise ToolError(str(e)) from None


def _call(method: str, **params):
    b, res = _raw(method, params)
    return {"backend": b.name, **res} if isinstance(res, dict) else {"backend": b.name, "result": res}


def _m(*mm: float) -> list[float]:
    return [v / 1000.0 for v in mm]


def _add(kind: str | None, x_mm, y_mm, z_mm, yaw_deg, params: dict, name: str | None,
         on: str | None = None, item: str | None = None):
    args: dict = {"rpy": [0, 0, math.radians(yaw_deg)], "params": params}
    if kind:
        args["kind"] = kind
    if item:
        args["item"] = item
    if on:
        args["on"] = on
        if x_mm is not None and y_mm is not None:      # a spot on top of `on`
            args["pos"] = _m(x_mm, y_mm, 0)
    else:
        args["pos"] = _m(x_mm or 0, y_mm or 0, z_mm or 0)
    if name:
        args["name"] = name
    return _call("execute", command="add_object", args=args)


# ---------------------------------------------------------------- cell building
@server.tool()
def new_cell(name: str = "Untitled cell") -> dict:
    """Start a new, empty cell (undoable)."""
    return _call("execute", command="new_cell", args={"name": name})


@server.tool()
def rename_cell(name: str) -> dict:
    """Rename the current cell."""
    return _call("execute", command="rename_cell", args={"name": name})


@server.tool()
def list_library() -> dict:
    """Everything that can be placed: library items (for add_item) and robot models
    with payload and reach."""
    return _call("list_library")


@server.tool()
def add_robot(model: str = "UR10e", on: str | None = None, x_mm: float | None = None, y_mm: float | None = None,
              z_mm: float = 0, yaw_deg: float = 0, name: str | None = None) -> dict:
    """Place a UR robot. Models: UR3e, UR5e, UR10e, UR16e, UR20, UR30.
    on=<object id> mounts it on top of a pedestal/table (centred unless x/y are given) —
    the same as dropping it there in the app. Without `on`, x/y/z are the base position."""
    return _add("robot", x_mm, y_mm, z_mm, yaw_deg, {"model": model}, name, on)


@server.tool()
def add_pedestal(height_mm: float = 600, length_mm: float = 400, width_mm: float = 400,
                 x_mm: float = 0, y_mm: float = 0, yaw_deg: float = 0, name: str | None = None) -> dict:
    """Add a robot pedestal/riser. Then add_robot(on=<its id>) to mount a robot on it."""
    return _add("pedestal", x_mm, y_mm, 0, yaw_deg, {"size": _m(length_mm, width_mm, height_mm)}, name)


@server.tool()
def add_table(length_mm: float = 1200, width_mm: float = 800, height_mm: float = 750,
              x_mm: float = 0, y_mm: float = 0, yaw_deg: float = 0, name: str | None = None) -> dict:
    """Add a static table. Its top surface is at height_mm; put things on it with on=<its id>."""
    return _add("table", x_mm, y_mm, 0, yaw_deg, {"size": _m(length_mm, width_mm, height_mm)}, name)


@server.tool()
def add_pallet(type: str = "EUR", x_mm: float = 0, y_mm: float = 0, yaw_deg: float = 0,
               name: str | None = None) -> dict:
    """Add a pallet on the floor: type 'EUR' (1200×800) or 'US' (1219×1016)."""
    key = {"eur": "eur_pallet", "us": "us_pallet"}.get(type.strip().lower())
    if key is None:
        raise ToolError("type must be 'EUR' or 'US'")
    return _add(None, x_mm, y_mm, 0, yaw_deg, {}, name, item=key)


@server.tool()
def add_box(length_mm: float = 400, width_mm: float = 300, height_mm: float = 250, mass_kg: float = 8.0,
            on: str | None = None, x_mm: float | None = None, y_mm: float | None = None, z_mm: float = 0,
            yaw_deg: float = 0, dynamic: bool = True, name: str | None = None) -> dict:
    """Add a carton/box. on=<id> stands it on a pallet/table/other box (centred unless x/y given).
    dynamic=True means physics moves it (it falls, stacks, tips)."""
    return _add("box", x_mm, y_mm, z_mm, yaw_deg,
                {"size": _m(length_mm, width_mm, height_mm), "mass": mass_kg, "dynamic": dynamic}, name, on)


@server.tool()
def add_item(item: str, on: str | None = None, x_mm: float | None = None, y_mm: float | None = None,
             yaw_deg: float = 0, name: str | None = None) -> dict:
    """Place any library item by its key from list_library (e.g. 'ur20', 'pedestal_low', 'eur_pallet',
    'carton'), exactly as dragging its tile into the scene. on=<id> puts it on top of that object."""
    return _add(None, x_mm, y_mm, 0, yaw_deg, {}, name, on, item=item)


@server.tool()
def move_object(id: str, x_mm: float | None = None, y_mm: float | None = None, z_mm: float | None = None,
                yaw_deg: float | None = None) -> dict:
    """Move/rotate an object. Omitted coordinates keep their current value. Things standing on it
    (a robot on a pedestal, cartons on a pallet) move with it."""
    _, cell = _raw("get_cell", {})
    obj = next((o for o in cell["objects"] if o["id"] == id), None)
    if obj is None:
        raise ToolError(f"No object '{id}'. Use get_state to list objects.")
    pos, rpy = obj["pose"]["pos"], obj["pose"]["rpy"]
    new = [pos[i] if v is None else v / 1000 for i, v in enumerate((x_mm, y_mm, z_mm))]
    if yaw_deg is not None:
        rpy = [rpy[0], rpy[1], math.radians(yaw_deg)]
    return _call("execute", command="move_object", args={"id": id, "pos": new, "rpy": rpy})


@server.tool()
def rotate_object(id: str, degrees: float = 90) -> dict:
    """Turn an object about its vertical axis (positive = counter-clockwise seen from above)."""
    return _call("execute", command="rotate_object", args={"id": id, "degrees": degrees})


@server.tool()
def duplicate_object(id: str, dx_mm: float | None = None, dy_mm: float | None = None) -> dict:
    """Copy an object. Default: placed beside the original; or give an offset in mm."""
    args: dict = {"id": id}
    if dx_mm is not None or dy_mm is not None:
        args["offset"] = _m(dx_mm or 0, dy_mm or 0, 0)
    return _call("execute", command="duplicate_object", args=args)


@server.tool()
def set_object(id: str, name: str | None = None, length_mm: float | None = None, width_mm: float | None = None,
               height_mm: float | None = None, mass_kg: float | None = None, dynamic: bool | None = None) -> dict:
    """Change an object's name, size (mm) or a box's weight/physics — like editing the Inspector.
    Making a pedestal taller lifts the robot on it."""
    _, cell = _raw("get_cell", {})
    obj = next((o for o in cell["objects"] if o["id"] == id), None)
    if obj is None:
        raise ToolError(f"No object '{id}'. Use get_state to list objects.")
    params: dict = {}
    if any(v is not None for v in (length_mm, width_mm, height_mm)):
        if "size" not in obj["params"]:
            raise ToolError(f"{id} has no size (robots are sized by their model; use set_robot_model)")
        size = list(obj["params"]["size"])
        for i, v in enumerate((length_mm, width_mm, height_mm)):
            if v is not None:
                size[i] = v / 1000
        params["size"] = size
    if mass_kg is not None:
        params["mass"] = mass_kg
    if dynamic is not None:
        params["dynamic"] = dynamic
    args: dict = {"id": id, "params": params}
    if name:
        args["name"] = name
    return _call("execute", command="set_params", args=args)


@server.tool()
def remove_object(id: str) -> dict:
    """Delete an object from the cell (undoable)."""
    return _call("execute", command="remove_object", args={"id": id})


@server.tool()
def set_robot_model(id: str, model: str) -> dict:
    """Swap a robot to another UR model in place (UR3e, UR5e, UR10e, UR16e, UR20, UR30)."""
    return _call("execute", command="set_params", args={"id": id, "params": {"model": model}})


@server.tool()
def undo() -> dict:
    """Undo the last change (same history as Ctrl+Z in the app)."""
    return _call("undo")


@server.tool()
def redo() -> dict:
    """Redo the last undone change."""
    return _call("redo")


# ---------------------------------------------------------------- inspecting / running
@server.tool()
def get_state() -> dict:
    """List every object with its pose (mm/deg), simulated box positions and robot joints."""
    return _call("get_state")


@server.tool()
def simulate(action: str = "step", seconds: float = 2.0) -> dict:
    """Control physics: 'step' runs `seconds` of simulation now; 'play'/'pause' toggle the
    app's real-time playback; 'reset' returns everything to its starting pose."""
    return _call("sim", action=action, seconds=seconds)


@server.tool()
def render_view(width: int = 960, height: int = 600, azimuth_deg: float | None = None,
                elevation_deg: float | None = None, distance_mm: float | None = None) -> Image:
    """Take a picture of the cell (doesn't move the user's camera)."""
    params = {"width": width, "height": height, "azimuth": azimuth_deg, "elevation": elevation_deg,
              "distance": None if distance_mm is None else distance_mm / 1000}
    _, res = _raw("render_view", params)
    return Image(data=base64.b64decode(res["png_base64"]), format="png")


@server.tool()
def save_cell(path: str) -> dict:
    """Save the cell to a .cell file."""
    return _call("save_cell", path=path)


@server.tool()
def open_cell(path: str) -> dict:
    """Open a .cell file (replaces the current cell)."""
    return _call("load_cell", path=path)


@server.tool()
def list_commands() -> dict:
    """Every core command (the same ones the app's UI uses), for run_command."""
    return _call("list_commands")


@server.tool()
def run_command(command: str, args: dict | None = None) -> dict:
    """Escape hatch: run any core command by name with SI arguments (metres, radians, kg)."""
    return _call("execute", command=command, args=args or {})


if __name__ == "__main__":
    server.run("stdio")
