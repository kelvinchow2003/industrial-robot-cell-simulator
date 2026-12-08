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
import os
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
        "it after changes. Every change is undoable with undo. "
        "Programming: generate_pick_place(part, target) writes a complete pick & place (6 steps tied to the "
        "part and the target, so moving them keeps the program right); get_program shows each step's "
        "status (ok / warn / bad + the reason); run_program simulates it with physics and reports cycle "
        "time, grips and where the parts ended up. Teach custom moves with jog_tool + add_waypoint. "
        "Grippers: every robot starts with a single vacuum cup; mount_gripper swaps it (4-cup vacuum or foam "
        "pad for cartons, parallel jaw / Robotiq 2F-85 for bottles, cans and machined parts, bag clamp for "
        "sacks) and re-fits existing picks. The run report gives each carry's peak grip load (% of what the "
        "gripper can hold); grasp mode 'physical' makes parts really slip when it exceeds 100 %, and "
        "'contact' holds by finger friction / a vacuum seal model only (no weld). "
        "Palletizing: add_conveyor brings parts (a carton by default) to an end stop with a photo-eye; "
        "add_pallet; then palletize(pattern, layers) writes ONE program card that stacks the whole pallet "
        "(column / interlock / pinwheel, or your own layout). preview_pallet compares patterns without "
        "changing anything. run_program reports boxes placed, boxes per hour and any box that shifted, "
        "tipped or fell, with what to change. A good layout: robot on a pedestal, conveyor end and pallet "
        "each 0.7-1.1 m from the robot base, about 90° apart. "
        "AI picking: add_camera (overhead / side, or a robot's wrist camera) and ai_pick(\"pick the red can and "
        "put it on the pallet\") — a vision planner looks through the camera and the robot's pick & place is "
        "planned from its choice. You can be the planner yourself: get_camera_image shows numbered parts and "
        "lettered places; then call ai_pick with part= and target=. "
        "Training data: list_scene_templates, load_random_scene to see one, generate_dataset to record many "
        "expert episodes (LeRobot format, contact grasping) in the background, dataset_job for progress, "
        "list_datasets / get_dataset / look_at_episode to inspect them. "
        "Training: train_model (pickpoint or act) on a dataset, model_job for progress, evaluate_model in unseen "
        "scenes, list_models / get_model for results; ai_pick(planner='model:<name>') uses a pick-point model."),
)

_backend: AppBackend | HeadlessBackend | None = None


def _b() -> AppBackend | HeadlessBackend:
    """Prefer the running app; re-check each call in case it was opened/closed."""
    global _backend
    # CELLSIM_BACKEND=headless never touches a running app (scripted checks)
    app = None if os.environ.get("CELLSIM_BACKEND") == "headless" else AppBackend.discover()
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
    with maker, payload, reach and joint count (UR arms: 6; Franka FR3 'fr3': 7 joints, 3 kg)."""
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
               height_mm: float | None = None, mass_kg: float | None = None, dynamic: bool | None = None,
               material: str | None = None, diameter_mm: float | None = None, rows: int | None = None,
               cols: int | None = None, color_hex: str | None = None) -> dict:
    """Change an object's name, size (mm), colour (color_hex like "#d92626"; "" = back to the material's
    colour), or a part's weight / material / physics — like editing the Inspector. Bottles take
    diameter_mm; trays take rows / cols. Making a pedestal taller lifts the robot on it."""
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
    if material is not None:
        params["material"] = material
    if diameter_mm is not None:
        params["diameter"] = diameter_mm / 1000
    for k, v in (("rows", rows), ("cols", cols)):
        if v is not None:
            params[k] = v
    if color_hex is not None:
        h = color_hex.strip().lstrip("#")
        if h and (len(h) != 6 or any(c not in "0123456789abcdefABCDEF" for c in h)):
            raise ToolError("color_hex must look like #d92626")
        params["color"] = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)] + [1.0] if h else None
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


# ---------------------------------------------------------------- parts (Phase 3)
_PART_ITEMS = {"carton": "carton", "box": "small_box", "bottle": "bottle", "can": "can", "tray": "bottle_tray",
               "shrink_pack": "shrink_pack", "sack": "sack", "bag": "sack"}


@server.tool()
def add_part(type: str = "carton", on: str | None = None, x_mm: float | None = None, y_mm: float | None = None,
             yaw_deg: float = 0, mass_kg: float | None = None, material: str | None = None,
             length_mm: float | None = None, width_mm: float | None = None, height_mm: float | None = None,
             diameter_mm: float | None = None, rows: int | None = None, cols: int | None = None,
             shrink_wrapped: bool | None = None, name: str | None = None) -> dict:
    """Add a part: type carton | box | bottle | can | tray (N×M bottles) | shrink_pack | sack. Sizes in mm:
    cartons / sacks take length / width / height; bottles / cans diameter + height; trays rows, cols,
    diameter + height of each bottle (shrink_wrapped=True for a film pack). material sets friction and
    bounce (list_library lists them). on=<id> stands it on a pallet / table / other part."""
    key = _PART_ITEMS.get(type.strip().lower())
    if key is None:
        raise ToolError(f"type must be one of {', '.join(_PART_ITEMS)} (or use add_item for an imported part)")
    params: dict = {}
    if mass_kg is not None:
        params["mass"] = mass_kg
    if material is not None:
        params["material"] = material
    if key in ("bottle", "can"):
        if diameter_mm is not None:
            params["diameter"] = diameter_mm / 1000
        if height_mm is not None:
            params["size"] = [0.1, 0.1, height_mm / 1000]
            params.setdefault("diameter", {"bottle": 0.09, "can": 0.066}[key])
    elif key in ("bottle_tray", "shrink_pack"):
        for k, v in (("rows", rows), ("cols", cols)):
            if v is not None:
                params[k] = v
        if diameter_mm is not None:
            params["item_diameter"] = diameter_mm / 1000
        if height_mm is not None:
            params["item_height"] = height_mm / 1000
        if shrink_wrapped is not None:
            params["wrap"] = "shrink" if shrink_wrapped else "tray"
    elif any(v is not None for v in (length_mm, width_mm, height_mm)):
        default = {"carton": [400, 300, 250], "small_box": [250, 200, 180], "sack": [700, 450, 140]}[key]
        params["size"] = [(v if v is not None else d) / 1000 for v, d in zip((length_mm, width_mm, height_mm), default)]
    return _add(None, x_mm, y_mm, 0, yaw_deg, params, name, on, item=key)


@server.tool()
def import_part(path: str, mass_kg: float | None = None, material: str = "steel", units: str = "auto",
                up: str = "z", name: str | None = None, collision: str = "auto", on: str | None = None,
                x_mm: float | None = None, y_mm: float | None = None) -> dict:
    """Import a CAD part (STEP / STL / OBJ file path) into the part library: weight in kg (default:
    from the material's density), units auto | mm | cm | m | in (STEP is always mm), up z | y. The
    inertia is computed from the shape and scaled to the weight; collision is fitted automatically
    (box / cylinder / convex hull / convex pieces; or force one). Returns the library item key; give
    on=<id> or x/y to also place it in the cell right away."""
    _, res = _raw("import_part", {"path": path, "mass": mass_kg, "material": material, "units": units, "up": up,
                                  "name": name, "collision": collision})
    out = {"backend": _b().name, **res}
    if on is not None or x_mm is not None:
        out["placed"] = _add(None, x_mm, y_mm, 0, 0, {}, None, on, item=res["item"])
    return out


@server.tool()
def set_grasp_point(id: str, x_mm: float, y_mm: float, z_mm: float) -> dict:
    """Where the gripper takes hold of a part, in the part's own frame (mm, origin = bottom centre of
    its footprint; default = top centre). Vacuum cups sit on this point; jaws hold just below it, around
    it. Regenerate its pick & place afterwards."""
    return _call("execute", command="set_params", args={"id": id, "params": {"grasp": _m(x_mm, y_mm, z_mm)}})


# ---------------------------------------------------------------- grippers (Phase 4)
@server.tool()
def mount_gripper(gripper: str | None = None, robot: str | None = None, grasp_mode: str | None = None,
                  tcp_z_mm: float | None = None, tcp_x_mm: float | None = None, tcp_y_mm: float | None = None,
                  mass_kg: float | None = None) -> dict:
    """Mount a gripper on a robot's flange, or change its settings (omit gripper to keep the current one).
    gripper: vacuum_cup | vacuum_quad (4 cups, cartons) | vacuum_foam (2-zone foam pad, cartons / packs /
    sacks) | jaw (parallel jaw, 0-120 mm) | robotiq_2f85 (0-85 mm) | bag_clamp (sacks) | custom_… (see
    import_gripper; list_library lists them all with weight, stroke and rated load). grasp_mode: 'assisted'
    (demo default: holds whatever it closes on), 'physical' (lets go when the load exceeds what the
    cups / fingers can hold — slips show in run_program's report) or 'contact' (no weld at all: fingers
    squeeze with their rated force and hold by friction, cups pull only while they seal flat on a face
    they fully cover — misses and slips are pure physics; used for AI grasp training). tcp_* override the tool centre point (mm
    from the flange), mass_kg the gripper's weight. Existing pick & place steps are re-fitted (a jaw grips
    lower and may turn 90° to fit the part). The gripper's weight counts against the robot's payload."""
    args: dict = {"robot": robot}
    if gripper is not None:
        args["gripper"] = gripper
    if grasp_mode is not None:
        args["mode"] = grasp_mode
    if any(v is not None for v in (tcp_x_mm, tcp_y_mm, tcp_z_mm)):
        cur = _raw("get_gripper", {"robot": robot})[1]["tcp_mm"] if gripper is None else [0, 0, None]
        x = tcp_x_mm if tcp_x_mm is not None else cur[0]
        y = tcp_y_mm if tcp_y_mm is not None else cur[1]
        z = tcp_z_mm if tcp_z_mm is not None else cur[2]
        if z is None:
            raise ToolError("Give tcp_z_mm too when mounting a new gripper with a custom TCP")
        args["tcp"] = _m(x, y, z)
    if mass_kg is not None:
        args["mass"] = mass_kg
    return _call("execute", command="mount_gripper", args=args)


@server.tool()
def get_gripper(robot: str | None = None) -> dict:
    """The robot's gripper: type, grasp mode, weight, TCP (mm from the flange), stroke or pad size, rated load."""
    return _call("get_gripper", robot=robot)


@server.tool()
def import_gripper(path: str, type: str = "vacuum", mass_kg: float | None = None, tcp_x_mm: float = 0,
                   tcp_y_mm: float = 0, tcp_z_mm: float | None = None, units: str = "auto", axis: str = "z",
                   name: str | None = None, stroke_mm: float | None = None, rated_part_kg: float | None = None,
                   mount_on: str | None = None) -> dict:
    """Import a custom gripper from CAD (STEP / STL / OBJ path). type: vacuum | jaw | clamp. axis: the
    direction the tool points in the file (z, y, x or -z …); the model is mounted with its back face on
    the flange, centred. tcp_z_mm defaults to the tip; mass_kg defaults to an estimate from the volume.
    stroke_mm (jaw / clamp): widest opening. mount_on=<robot id> also mounts it right away."""
    tcp = None if tcp_z_mm is None else _m(tcp_x_mm, tcp_y_mm, tcp_z_mm)
    _, res = _raw("import_gripper", {"path": path, "type": type, "mass": mass_kg, "tcp": tcp, "units": units,
                                     "axis": axis, "name": name,
                                     "stroke": None if stroke_mm is None else stroke_mm / 1000,
                                     "max_part_kg": rated_part_kg})
    out = {"backend": _b().name, **res}
    if mount_on is not None:
        out["mounted"] = _call("execute", command="mount_gripper", args={"robot": mount_on,
                                                                          "gripper": res["gripper"]})
    return out


# ---------------------------------------------------------------- conveyors + palletizing (Phase 5)
def _feed(part: str | None, turned: bool, count: int | None):
    if part is None:
        return None
    if part.strip().lower() in ("", "none", "nothing", "empty"):
        return None
    return {"item": part, "turned": turned, "count": count}


@server.tool()
def add_conveyor(length_mm: float = 2000, width_mm: float = 600, height_mm: float = 750,
                 speed_mm_s: float = 300, part: str | None = "carton", part_turned: bool = False,
                 count: int | None = None, x_mm: float = 0, y_mm: float = 0, yaw_deg: float = 0,
                 name: str | None = None) -> dict:
    """Add a belt conveyor that brings parts to the robot. Parts flow along the conveyor's own +x
    (turn it with yaw_deg) and queue at an end stop at that end, where a photo-eye tells the robot
    one is ready. x/y = the conveyor's centre; height_mm = belt top. `part` = a part key from
    list_library (carton, small_box, sack, bottle_tray, an imported part…) or 'none';
    part_turned=True turns it 90° on the belt; count = how many it brings (default: as many as the
    programs pick). Then palletize() or generate_pick_place(part=<conveyor id>) picks from it."""
    params = {"size": _m(length_mm, width_mm, height_mm), "speed": speed_mm_s / 1000,
              "feed": _feed(part, part_turned, count)}
    return _add("conveyor", x_mm, y_mm, 0, yaw_deg, params, name)


@server.tool()
def set_conveyor(id: str, part: str | None = None, part_turned: bool | None = None, count: int | None = None,
                 speed_mm_s: float | None = None, length_mm: float | None = None, width_mm: float | None = None,
                 height_mm: float | None = None) -> dict:
    """Change a conveyor: what it brings (`part` key, or 'none'), whether the part is turned 90° on
    the belt, how many (count), belt speed, or its size. Only what you give changes."""
    b = _b()
    try:
        obj = next(o for o in b.call("get_cell", {})["objects"] if o["id"] == id)
    except StopIteration:
        raise ToolError(f"No object '{id}'") from None
    if obj["kind"] != "conveyor":
        raise ToolError(f"'{id}' is a {obj['kind']}, not a conveyor")
    p = obj["params"]
    params: dict = {}
    fd = p.get("feed")
    if part is not None or part_turned is not None or count is not None:
        item = part if part is not None else (fd or {}).get("item")
        if item is None and part is None:
            raise ToolError("This conveyor brings nothing yet — give part=")
        turned = part_turned if part_turned is not None else bool((fd or {}).get("turned"))
        params["feed"] = _feed(item, turned, count if count is not None else (fd or {}).get("count"))
    if speed_mm_s is not None:
        params["speed"] = speed_mm_s / 1000
    if any(v is not None for v in (length_mm, width_mm, height_mm)):
        size = [v * 1000 for v in p["size"]]
        for i, v in enumerate((length_mm, width_mm, height_mm)):
            if v is not None:
                size[i] = v
        params["size"] = _m(*size)
    if not params:
        raise ToolError("Nothing to change")
    return _call("execute", command="set_params", args={"id": id, "params": params})


def _layout(rows):
    if rows is None:
        return None
    try:
        return [[float(r[0]) / 1000, float(r[1]) / 1000, math.radians(float(r[2]) if len(r) > 2 else 0.0)]
                for r in rows]
    except (TypeError, ValueError, IndexError):
        raise ToolError("layouts are lists of [x_mm, y_mm, yaw_deg] box centres on the pallet") from None


@server.tool()
def palletize(pallet: str | None = None, source: str | None = None, pattern: str | None = None,
              layers: int | None = None, gap_mm: float | None = None, overhang_mm: float | None = None,
              robot: str | None = None, layout_mm: list[list[float]] | None = None,
              layout_even_mm: list[list[float]] | None = None, speed_pct: float | None = None,
              step: str | None = None) -> dict:
    """Stack a whole pallet in ONE program card: the robot takes every part the conveyor `source`
    brings and builds `layers` layers on `pallet`. pattern: 'column' (densest, seams line up),
    'interlock' (default: even layers turned so boxes bridge — most stable), 'pinwheel', or your own
    layout via layout_mm = [[x_mm, y_mm, yaw_deg], ...] (box centres, pallet centre = 0,0, for the
    odd layers; layout_even_mm for the even ones, default the same). gap_mm (default 4) between
    boxes; overhang_mm (default 20) allowed past each pallet edge. Within each layer the farthest
    box goes first and each box slides in from its open side. step=<id> changes an existing
    Palletize card instead of adding one. Returns boxes per layer, the total, stack height, load
    and any warnings; then get_program shows per-box reach problems and run_program the physics."""
    args: dict = {}
    for k, v in (("pallet", pallet), ("source", source), ("pattern", pattern), ("layers", layers),
                 ("robot", robot), ("step", step)):
        if v is not None:
            args[k] = v
    if gap_mm is not None:
        args["gap"] = gap_mm / 1000
    if overhang_mm is not None:
        args["overhang"] = overhang_mm / 1000
    if speed_pct is not None:
        args["speed"] = speed_pct / 100
    if layout_mm is not None:
        args["layout"] = _layout(layout_mm)
    if layout_even_mm is not None:
        args["layout_even"] = _layout(layout_even_mm)
    res = _call("execute", command="palletize", args=args)
    return res


@server.tool()
def preview_pallet(pallet: str | None = None, source: str | None = None, part: str | None = None,
                   box_mm: list[float] | None = None, pattern: str = "interlock", layers: int = 5,
                   gap_mm: float = 4, overhang_mm: float = 20,
                   layout_mm: list[list[float]] | None = None) -> dict:
    """Try a pallet pattern without changing anything: boxes per layer, total, stack height, the
    odd / even layer layouts (x_mm, y_mm, yaw_deg), how many boxes each other pattern would fit,
    and stability warnings. The box comes from `source` (a conveyor), `part` (a library key) or
    box_mm [l, w, h]; the pallet from `pallet` (default EUR 1200×800)."""
    args: dict = {"pallet": pallet, "source": source, "item": part, "pattern": pattern, "layers": layers,
                  "gap": gap_mm / 1000, "overhang": overhang_mm / 1000}
    if box_mm is not None:
        args["box"] = _m(*box_mm)
    if layout_mm is not None:
        args["layout"] = _layout(layout_mm)
    return _call("preview_pallet", **args)


# ---------------------------------------------------------------- cameras + AI pick (Phase 6a)
@server.tool()
def add_camera(kind: str = "overhead", x_mm: float = 0, y_mm: float = 0, z_mm: float | None = None,
               aim_at: str | None = None, fov_deg: float = 58, name: str | None = None) -> dict:
    """Add a camera that an AI can look through. kind 'overhead' looks straight down from z_mm (default
    2000); 'side' (default 1600 high) aims at the middle of the cell, or at object `aim_at`.
    For a camera on the robot's wrist use set_wrist_camera instead."""
    k = kind.strip().lower()
    if k not in ("overhead", "side"):
        raise ToolError("kind must be 'overhead' or 'side'")
    params: dict = {"fov": fov_deg, "aim": aim_at if aim_at else (None if k == "overhead" else "auto")}
    if z_mm is not None:
        params["mount_height"] = z_mm / 1000
    return _add(None, x_mm, y_mm, 0, 0, params, name, item=f"{k}_camera")


@server.tool()
def set_wrist_camera(on: bool = True, robot: str | None = None) -> dict:
    """Mount (or remove) a camera on the robot's wrist, beside the gripper, looking along the tool."""
    b = _b()
    rid = robot or next((o["id"] for o in b.call("get_state", {})["objects"] if o["kind"] == "robot"), None)
    if rid is None:
        raise ToolError("Add a robot first")
    return _call("execute", command="set_params", args={"id": rid, "params": {"wrist_camera": bool(on)}})


@server.tool()
def get_camera_image(camera: str | None = None, marks: bool = True, width: int = 800, height: int = 600):
    """See through a cell camera (camera id, a robot id for its wrist camera, or omit for the first
    camera). With marks=True every visible part has a blue NUMBER and every place (pallet, table,
    conveyor) an orange LETTER; the legend maps them to object ids. Use it to choose a part and a
    place, then call ai_pick(part=..., target=...)."""
    _, res = _raw("get_camera_image", {"camera": camera, "marks": marks, "width": width, "height": height})
    img = Image(data=base64.b64decode(res["png_base64"]), format="png")
    return [img, {"camera": res["camera"], "marks": res.get("marks", [])}]


@server.tool()
def get_d435_image(camera: str | None = None):
    """The picture an Intel RealSense D435 would give from a camera — its colour stream at 960x540 (69x42 deg,
    the RGB lens 15 mm from the depth origin), with sensor noise, Bayer demosaicing and YUYV chroma. Omit
    camera for the moving-parts card's tracking camera. While a moving-parts run plays it is the live 60 fps
    stream (rolling shutter, motion blur) and this returns the latest frame; otherwise a still of the cell.
    Depth is not emulated (the robot's depth is taken as calibrated)."""
    _, res = _raw("get_d435_image", {"camera": camera})
    img = Image(data=base64.b64decode(res["png_base64"]), format="png")
    return [img, {k: res[k] for k in ("camera", "mode", "frame", "timestamp_s", "sensor")}]


@server.tool()
def ai_pick(instruction: str, robot: str | None = None, camera: str | None = None, planner: str = "auto",
            part: str | None = None, target: str | None = None, reason: str = "", step: str | None = None) -> dict:
    """Add an AI pick card: "pick the red can and put it on the pallet". A vision planner looks through
    `camera` and chooses the part and the place; the robot's pick & place is planned from that.
    planner: 'claude' (VLM, needs an Anthropic API key on the PC running the app), 'offline' (reads
    colour / kind / name / left-right-nearest from the instruction), 'auto' (claude if set up), or
    'model:<name>' (a pick-point model trained in the app — see list_models).
    To decide yourself, look with get_camera_image and pass part= and target= (object ids).
    step=<id> asks again for an existing card. Returns the decision, its reason and the plan status."""
    args: dict = {"instruction": instruction, "planner": planner, "reason": reason}
    for k, v in (("robot", robot), ("camera", camera), ("part", part), ("target", target), ("step", step)):
        if v is not None:
            args[k] = v
    return _call("ai_pick", **args)


@server.tool()
def depalletize(robot: str | None = None, pallet: str | None = None, outfeed: str | None = None,
                mode: str | None = None, planner: str | None = None, step: str | None = None) -> dict:
    """Add a Depalletize card (ONE card clears the whole pallet): the robot picks the boxes on `pallet`
    with a vacuum gripper and puts them on `outfeed` (a conveyor; the 'conveyor_out' library item
    takes boxes away). It LOOKS BEFORE EVERY PICK, so when the stack gets knocked over it carries on
    with the boxes wherever they lie. mode: 'continue' (default: fallen boxes go to the outfeed too)
    or 'restack' (boxes lying flat go back into free places on the stack first, then it clears it).
    planner: 'teacher' (default: knows where every box is) or 'model:<name>' (a pick-point model
    trained in Train mode on a 'depalletize' dataset, looking through the cell's overhead camera).
    step=<id> changes an existing card. Then run_program (or the app's Run mode) plays it and
    knock_stack shoves the stack while it runs. load_random_scene(template='depalletize') builds a
    ready cell with this card."""
    args: dict = {}
    for k, v in (("robot", robot), ("pallet", pallet), ("outfeed", outfeed), ("mode", mode),
                 ("planner", planner), ("step", step)):
        if v is not None:
            args[k] = v
    return _call("depalletize", **args)


@server.tool()
def knock_stack(speed_mps: float | None = None, direction_deg: float | None = None,
                from_layer: int | None = None) -> dict:
    """Knock the depalletizing stack over (a forklift bump): every box from layer `from_layer` up
    (0 = bottom) is shoved at `speed_mps` (default 1.3) towards `direction_deg` (cell frame; default
    sideways to the robot). While a Depalletize card is running in the app, the robot sees the mess
    at its next look and recovers; between runs it just knocks the stack in the 3D view."""
    return _call("knock_stack", speed_mps=speed_mps, direction_deg=direction_deg, from_layer=from_layer)


@server.tool()
def moving_status() -> dict:
    """While a moving-parts card runs (load_random_scene(template='moving'), then run_program or the app's
    Run mode): what the robot is doing, parts placed / missed / out of reach so far, and for every part the
    static depth camera is tracking, what the robot BELIEVES right now — position (mm), velocity (mm/s),
    yaw and spin (deg, deg/s), whether it is in flight and whether the track is locked on. After the run,
    `result` has every part's outcome and the estimate errors against the simulator's truth."""
    return _call("moving_status")


@server.tool()
def depal_status() -> dict:
    """How a running Depalletize card is doing: what it's doing now, boxes cleared / restacked,
    pick outcomes (success, missed, dropped, misplaced, unreachable) and knocks so far."""
    return _call("depal_status")


# ---------------------------------------------------------------- programming (Phase 2)
_MOTION = {"free": "joint", "joint": "joint", "straight": "linear", "linear": "linear"}


def _motion(m: str | None) -> str | None:
    if m is None:
        return None
    try:
        return _MOTION[m.strip().lower()]
    except KeyError:
        raise ToolError("motion must be 'free' (fastest, joint space) or 'straight' (straight line)") from None


def _down(yaw_deg: float | None) -> list[float]:
    return [math.pi, 0.0, math.radians(yaw_deg or 0.0)]


@server.tool()
def generate_pick_place(part: str, target: str | None = None, x_mm: float | None = None,
                        y_mm: float | None = None, robot: str | None = None, approach_mm: float | None = None,
                        rotate_part_deg: float | None = None, index: int | None = None) -> dict:
    """Pick & place in one call (the app's "3 clicks"): the robot picks `part` (a part id — or a
    conveyor id: the next part it brings, the robot waits for it) and puts it
    on `target` (pallet / table / pedestal / another box), at cell point x/y on it (default: its
    centre) — or on the floor at x/y when target is omitted. Adds 6 steps: move above part, pick,
    lift, move above target, place, retract. robot defaults to the one that can reach both.
    rotate_part_deg turns the part on the target (0 or 180 = aligned with it). Returns the new steps;
    then call get_program to see whether every step is reachable."""
    args: dict = {"part": part, "target": target}
    if x_mm is not None and y_mm is not None:
        args["pos"] = _m(x_mm, y_mm, 0)
    elif x_mm is not None or y_mm is not None:
        raise ToolError("give both x_mm and y_mm, or neither")
    for k, v in (("robot", robot), ("index", index)):
        if v is not None:
            args[k] = v
    if approach_mm is not None:
        args["approach"] = approach_mm / 1000
    if rotate_part_deg is not None:
        args["place_yaw"] = math.radians(rotate_part_deg)
    return _call("execute", command="generate_pick_place", args=args)


@server.tool()
def jog_tool(x_mm: float, y_mm: float, z_mm: float, yaw_deg: float = 0, robot: str | None = None) -> dict:
    """Move the robot's tool (pointing straight down, turned by yaw_deg) to a cell point — the same as
    dragging the tool in the app. Rejected with the reason (out of reach, singular, below the floor)
    if it can't get there. The robot starts its program from this pose."""
    args: dict = {"pos": _m(x_mm, y_mm, z_mm), "rpy": _down(yaw_deg)}
    if robot:
        args["robot"] = robot
    return _call("execute", command="jog_tool", args=args)


@server.tool()
def set_robot_joints(joints_deg: list[float], robot: str | None = None) -> dict:
    """Put the arm in a pose given as joint angles in degrees: 6 on a UR (base, shoulder, elbow,
    wrist 1-3), 7 on a Franka FR3 (joints 1-7, within its joint ranges)."""
    args: dict = {"q": [math.radians(v) for v in joints_deg]}
    if robot:
        args["robot"] = robot
    return _call("execute", command="set_robot_pose", args=args)


@server.tool()
def check_reach(x_mm: float, y_mm: float, z_mm: float, yaw_deg: float = 0, robot: str | None = None) -> dict:
    """Can the robot put its tool (pointing down) here? 'ok' / 'warn' / 'bad' with a plain reason.
    Changes nothing."""
    return _call("check_reach", robot=robot, pos=_m(x_mm, y_mm, z_mm), rpy=_down(yaw_deg))


@server.tool()
def add_waypoint(x_mm: float | None = None, y_mm: float | None = None, z_mm: float | None = None,
                 yaw_deg: float = 0, relative_to: str | None = None, motion: str = "free",
                 robot: str | None = None, index: int | None = None, title: str | None = None) -> dict:
    """Add a Move step. Without coordinates it records where the tool is now (after jog_tool).
    Coordinates are cell mm (tool pointing down, turned by yaw_deg). relative_to=<object id> ties the
    waypoint to that object so it follows it when moved. motion: 'free' (fastest) or 'straight'.
    index inserts it at that position (0 = first; default last)."""
    args: dict = {"motion": _motion(motion)}
    coords = (x_mm, y_mm, z_mm)
    if any(v is not None for v in coords):
        if any(v is None for v in coords):
            raise ToolError("give x_mm, y_mm and z_mm together (or none to use the current tool pose)")
        args["pos"] = _m(*coords)
        args["rpy"] = _down(yaw_deg)
    for k, v in (("robot", robot), ("index", index), ("ref", relative_to), ("title", title)):
        if v is not None:
            args[k] = v
    return _call("execute", command="add_waypoint", args=args)


@server.tool()
def add_wait(seconds: float, robot: str | None = None, index: int | None = None) -> dict:
    """Add a Wait step (pause) to a robot's program."""
    args: dict = {"type": "wait", "seconds": seconds}
    for k, v in (("robot", robot), ("index", index)):
        if v is not None:
            args[k] = v
    return _call("execute", command="add_step", args=args)


@server.tool()
def edit_step(step: str, x_mm: float | None = None, y_mm: float | None = None, z_mm: float | None = None,
              motion: str | None = None, speed_pct: float | None = None, seconds: float | None = None,
              relative_to: str | None = None, title: str | None = None, sensing: str | None = None,
              color_source: str | None = None) -> dict:
    """Change a program step (ids from get_program). x/y/z move its waypoint (cell mm; omitted ones
    keep their value); relative_to re-ties it to another object ('cell' for none) without moving it;
    motion 'free' / 'straight'; speed_pct 5-100; seconds for a Wait.
    A moving-parts card: sensing 'depth' (the camera's depth image) or 'color' (its colour image alone: the
    calibrated camera's rays meet the surface each part rests on; belt and rolling parts only — not parts in
    the air); color_source 'sharp' (each frame rendered at its instant; fast) or 'd435' (the emulated RealSense
    D435 colour stream, 960x540 at 60 fps with rolling shutter and motion blur; slower)."""
    args: dict = {"step": step}
    if any(v is not None for v in (x_mm, y_mm, z_mm)):
        prog = _raw("get_program", {})[1]["programs"]
        cur = next((st for p in prog for st in p["steps"] if st["step"] == step), None)
        if cur is None or "world_mm" not in cur:
            raise ToolError(f"No waypoint step '{step}'. Use get_program to list steps.")
        args["world_pos"] = [(cur["world_mm"][i] if v is None else v) / 1000
                             for i, v in enumerate((x_mm, y_mm, z_mm))]
    if motion is not None:
        args["motion"] = _motion(motion)
    if speed_pct is not None:
        args["speed"] = speed_pct / 100
    for k, v in (("seconds", seconds), ("ref", relative_to), ("title", title), ("sensing", sensing),
                 ("color_source", color_source)):
        if v is not None:
            args[k] = v
    return _call("execute", command="update_step", args=args)


@server.tool()
def set_roll_launch(step: str, roll_speed: float | None = None, roll_decel: float | None = None,
                    roll_distance: float | None = None) -> dict:
    """A rolling-parts card (load_random_scene template='moving', family='roll'; step id from get_program): set
    how every part is rolled in — roll_speed (launch speed, m/s, 0.05-3), roll_decel (how fast it slows on a
    level table, m/s^2, 0.02-2), roll_distance (how far it rolls before stopping, m, 0.2-3). Omitted = random
    (the card's seed draws it), so call with none to go back to random. At most two: v^2 = 2*a*d fixes the
    third. The slowing comes from each part's rolling resistance; the robot still estimates it from the camera.
    Undoable; the same as the card's Speed / Slowing / Distance fields in the app."""
    return _call("execute", command="set_roll_launch",
                 args={"step": step, "roll_speed": roll_speed, "roll_decel": roll_decel,
                       "roll_distance": roll_distance})


@server.tool()
def remove_step(step: str) -> dict:
    """Delete a program step."""
    return _call("execute", command="remove_step", args={"step": step})


@server.tool()
def move_step(step: str, index: int) -> dict:
    """Reorder: move a step to position `index` (0 = first)."""
    return _call("execute", command="move_step", args={"step": step, "index": index})


@server.tool()
def clear_program(robot: str | None = None) -> dict:
    """Delete every step of a robot's program."""
    return _call("execute", command="clear_program", args={"robot": robot} if robot else {})


@server.tool()
def set_program_settings(speed_pct: float | None = None, approach_mm: float | None = None,
                         robot: str | None = None) -> dict:
    """Program-wide defaults: speed_pct (5-100 % of the robot's maximum) and approach_mm (how far above
    a pick / place the generated approach and retract waypoints sit)."""
    args: dict = {}
    if speed_pct is not None:
        args["speed"] = speed_pct / 100
    if approach_mm is not None:
        args["approach"] = approach_mm / 1000
    if robot:
        args["robot"] = robot
    return _call("execute", command="set_program_settings", args=args)


@server.tool()
def get_program(robot: str | None = None) -> dict:
    """Every robot's program: steps with type, title, waypoint (cell mm), what it is tied to, status
    (ok / warn / bad) and a plain-English problem for anything not ok, plus the cycle time."""
    return _call("get_program", robot=robot)


@server.tool()
def run_program(seconds: float | None = None) -> dict:
    """Run every robot's program from the start with physics (to the end, or for `seconds`) and report:
    cycle time, places per hour, each step's status, grips / releases / missed picks, and where
    every part ended up. Palletizing: boxes placed, boxes per hour, time spent waiting for the
    conveyor, and every box that shifted / tipped / fell, with a suggested fix. The app (if open)
    shows the result."""
    return _call("run_program", seconds=seconds)


@server.tool()
def get_report() -> dict:
    """The current run report (cycle time, step status, events, part positions) without re-running."""
    return _call("get_report")


@server.tool()
def export_urscript(robot: str | None = None, path: str | None = None) -> dict:
    """The robot's program as URScript for a real UR controller (vacuum on digital out 0) — UR
    arms only. With
    `path`, also writes a .script file."""
    return _call("export_urscript", robot=robot, path=path)


# ---------------------------------------------------------------- inspecting / running
@server.tool()
def get_state() -> dict:
    """List every object with its pose (mm/deg), simulated box positions and robot joints."""
    return _call("get_state")


@server.tool()
def simulate(action: str = "step", seconds: float = 2.0) -> dict:
    """Control the simulation: 'step' runs `seconds` now (robots follow their programs); 'play' /
    'pause' the app's real-time playback; 'reset' back to the start; 'next_step' runs to the end of
    the current program step; 'seek' jumps to time `seconds` of the program."""
    return _call("sim", action=action, seconds=seconds)


@server.tool()
def render_view(width: int = 960, height: int = 600, azimuth_deg: float | None = None,
                elevation_deg: float | None = None, distance_mm: float | None = None) -> Image:
    """Take a picture of the cell (doesn't move the user's camera)."""
    params = {"width": width, "height": height, "azimuth": azimuth_deg, "elevation": elevation_deg,
              "distance": None if distance_mm is None else distance_mm / 1000}
    _, res = _raw("render_view", params)
    return Image(data=base64.b64decode(res["png_base64"]), format="png")


# --------------------------------------------------------------------------- training data (Phase 6b)
@server.tool()
def list_scene_templates() -> dict:
    """The random training-scene templates and part families (each family comes with the gripper made
    for it). Use them with load_random_scene and generate_dataset."""
    return _call("list_scene_templates")


@server.tool()
def load_random_scene(template: str = "pick_place", seed: int = 0, family: str = "mixed",
                      grasp_noise_mm: float = 0, camera: str = "overhead", rolling: str = "ball",
                      sensing: str = "depth", color_source: str = "sharp", roll_speed: float | None = None,
                      roll_decel: float | None = None, roll_distance: float | None = None) -> dict:
    """Replace the cell with one random training scene (undoable): a UR10e with a contact-mode gripper,
    parts on a table, a second table, a table camera, a wrist camera and the teacher's pick & place.
    template='depalletize' (family 'box'): a UR20 with a vacuum cup, a 2-3 layer box stack on a
    pallet, an outfeed conveyor, an overhead camera and a Depalletize card (mode and a knock-over
    chosen by the seed when recording datasets).
    template='moving' (family 'belt', 'fall', 'throw', 'roll' or 'mixed'): parts that MOVE — riding a
    free-running belt at a random angle, dropped from a chute high above, thrown across the cell, or balls
    rolled along a table that slow down and stop (rolling resistance) — a UR10e with a fast jaw (belt, roll)
    or the Catch gripper (in the air), a static overhead depth camera and a moving-parts card. Balls are
    found by fitting a sphere to the depth points and tracked with a constant-acceleration Kalman filter;
    the jaw closes along the ball's heading, moving with it ('mixed' never picks 'roll'). The robot estimates each part's position, velocity, yaw and spin from the depth images alone,
    intercepts it within its joint limits and places it squared on the table; MuJoCo contact physics
    decides if the grip holds. run_program runs it; moving_status shows what the robot believes.
    camera (template='moving'): 'overhead' (on a gantry, looking straight down; the default) or 'base' (on a
    mast fixed to the robot's pedestal, looking out over the work at an angle; the arm can hide parts).
    rolling (family='roll'): 'ball' (the default) or 'bottle' — PET bottles rolled on their side; the camera
    finds each one's axis and centre, the jaw closes across it, and it is laid down squared on the table.
    sensing (template='moving'): 'depth' (the default) or 'color' — the parts are located from the camera's
    colour image alone (calibrated rays onto the belt / table, each product's known size and colour); belt
    and roll only. color_source: 'sharp' (fast) or 'd435' (the emulated RealSense D435 colour stream at 60 fps,
    rolling shutter and motion blur; slower). edit_step changes both on an existing card.
    roll_speed (m/s, 0.05-3), roll_decel (m/s^2 on a level table, 0.02-2), roll_distance (m, 0.2-3)
    (family='roll'): set every part's launch by hand instead of at random — give at most two (v^2 = 2*a*d
    fixes the third). The deceleration comes from rolling resistance; the robot still has to estimate it.
    The same template + seed always gives the same scene. run_program plays it; render_view or
    get_camera_image shows it."""
    return _call("execute", command="random_scene",
                 args={"template": template, "seed": seed, "family": family, "grasp_noise_mm": grasp_noise_mm,
                       "camera": camera, "rolling": rolling, "sensing": sensing, "color_source": color_source,
                       "roll_speed": roll_speed, "roll_decel": roll_decel, "roll_distance": roll_distance})


@server.tool()
def generate_dataset(name: str, episodes: int = 20, template: str = "pick_place", family: str = "mixed",
                     seed: int = 0, grasp_noise_mm: float = 0, keep_failures: bool = True, fps: int = 10,
                     width: int = 320, height: int = 240, cameras: list[str] | None = None,
                     workers: int | None = None) -> dict:
    """Record expert demonstrations into a LeRobot (v2.1) dataset, in the background: each episode is a
    random scene (seeds seed, seed+1, …) that the planner does in contact grasp mode while the table and
    wrist cameras, the joints and the gripper are recorded. Physics decides the outcome (success / missed /
    dropped / misplaced); failures are kept as negatives unless keep_failures=False. grasp_noise_mm moves
    the grasp off-centre (σ) for more varied — and some failed — grasps. An existing name gets more
    episodes. Returns at once: poll dataset_job (about 2-5 s per episode per worker)."""
    args = dict(name=name, episodes=episodes, template=template, family=family, seed=seed,
                grasp_noise_mm=grasp_noise_mm, keep_failures=keep_failures, fps=fps, width=width, height=height)
    if cameras:
        args["cameras"] = cameras
    if workers is not None:
        args["workers"] = workers
    return _call("generate_dataset", **args)


@server.tool()
def dataset_job(stop: bool = False) -> dict:
    """Progress of the dataset being generated (episodes written, outcomes, the last scene). stop=True
    ends it early; what was written stays."""
    return _call("stop_dataset_job" if stop else "dataset_job")


@server.tool()
def list_datasets() -> dict:
    """Every recorded dataset: episodes, frames, cameras, success rate, where it is on disk."""
    return _call("list_datasets")


@server.tool()
def get_dataset(name: str, first: int = 0, count: int = 50) -> dict:
    """One dataset's summary and its episodes (instruction, outcome, why, seed, grip load…)."""
    return _call("get_dataset", name=name, first=first, count=count)


@server.tool()
def look_at_episode(name: str, episode: int, camera: str = "top", frames: int = 4):
    """See one recorded episode: evenly spaced frames from one camera ('top' or 'wrist') side by side,
    plus its metadata."""
    _, res = _raw("get_episode", {"name": name, "episode": episode, "camera": camera, "frames": frames})
    img = Image(data=base64.b64decode(res.pop("png_base64")), format="png")
    return [img, res]


@server.tool()
def delete_episode(name: str, episode: int) -> dict:
    """Remove one episode from a dataset (later episodes move up). This deletes files — it can't be undone."""
    return _call("delete_episode", name=name, episode=episode)


# --------------------------------------------------------------------------- training models (Phase 6c)
@server.tool()
def train_model(dataset: str, name: str, kind: str = "pickpoint", steps: int | None = None, batch: int = 32) -> dict:
    """Train an AI model on a recorded dataset, on this PC's GPU, in the background. kind='pickpoint': looks
    at the table camera with the instruction and points at the part to pick (the planner then moves the
    arm) — trains in minutes. kind='act': a visuomotor policy (ACT) that drives the arm itself from both
    cameras — needs hundreds of episodes and an hour or more. Poll model_job; then evaluate_model."""
    return _call("train_model", dataset=dataset, name=name, kind=kind, steps=steps, batch=batch)


@server.tool()
def model_job(stop: bool = False) -> dict:
    """Progress of the model being trained or evaluated (step, loss, validation error, time left; or scenes
    done and success so far). stop=True ends it (training keeps what it has learnt)."""
    return _call("model_job", stop=stop)


@server.tool()
def evaluate_model(name: str, scenes: int = 20, first_seed: int = 100000) -> dict:
    """Run a trained model in random scenes it has never seen (seeds from first_seed, never used for
    recording) with physics deciding each pick. Background job: poll model_job; results in get_model."""
    return _call("evaluate_model", name=name, scenes=scenes, first_seed=first_seed)


@server.tool()
def list_models() -> dict:
    """Every trained model: kind, dataset, training time, validation results and its last evaluation
    (success rate). Also says whether the training environment is installed."""
    return _call("list_models")


@server.tool()
def get_model(name: str) -> dict:
    """One model's card and its evaluation, scene by scene (outcome, why, video path)."""
    return _call("get_model", name=name)


@server.tool()
def delete_model(name: str) -> dict:
    """Delete a trained model's files (can't be undone)."""
    return _call("delete_model", name=name)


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
