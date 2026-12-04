# Industrial Robot Cell Simulator

A MuJoCo-based simulator for building UR robot cells for sales demos. The full
plan is in [PLAN.md](PLAN.md). **Status: Phases 6a–6c (cameras, AI pick, contact grasping,
datasets, training and evaluation) done; the ACT policy doesn't reach its target yet (PLAN §17).
6e (depalletizing that recovers from a knocked-over stack) is done: its model clears 16 / 20 unseen
knocked-over scenes, as many as the teacher (PLAN §18).**

Training models needs a second environment with PyTorch + CUDA (about 3 GB):
`python scripts/setup_training.py` creates `.venv-train`.

## Setup (Windows, Python 3.14)

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

The robot models in `assets/robots/` (UR3e, UR5e, UR10e, UR16e, UR20, UR30, and the
7-joint Franka Research 3) and the library thumbnails are committed. To regenerate them
from UR's meshes (as kept in the UR GUI Simulator repo) and MuJoCo Menagerie's
`franka_fr3`:

```bash
.venv/Scripts/python.exe scripts/build_ur_mjcf.py --src "<UR GUI Simulator>/assets"
.venv/Scripts/python.exe scripts/build_fr3_mjcf.py --src "<mujoco_menagerie>/franka_fr3"
.venv/Scripts/python.exe scripts/build_thumbnails.py
```

## Run

| What | Command |
|---|---|
| Desktop app | `.venv/Scripts/python.exe -m cellsim.app [file.cell]` |
| …with Claude connected at start (or click the Claude pill) | `.venv/Scripts/python.exe -m cellsim.app --api` |
| Scripted self-test (build, program and run with real mouse events; screenshots) | `.venv/Scripts/python.exe -m cellsim.app --selftest out_dir` |
| Tests | `.venv/Scripts/python.exe -m pytest -q` |
| Export a cell for the browser | `.venv/Scripts/python.exe -m cellsim.export.web_bundle` |
| Serve browser spike + UI mockups | `.venv/Scripts/python.exe -m http.server 8710 --directory web` then open `/spike/` and `/mockups/` |
| MCP end-to-end check (`--headless` leaves a running app alone) | `.venv/Scripts/python.exe scripts/mcp_smoke.py out_dir [--headless]` |

Build mode: drag a tile from the library into the scene (it lands on whatever is
under it — pedestal, table, pallet or floor — with a live preview; Alt = no
snapping), or double-click a tile. Drag objects to move them (things on top come
along), R / Shift+R rotate 90°, Ctrl+D duplicate, Delete, F frame, Ctrl+Z / Ctrl+Y.
Orbit by dragging empty space, right-drag to pan, wheel to zoom. Space plays,
F5 presents, Esc leaves Present.

Program mode:
- **Click a part, then click where it should go.** Six steps are written for you, tied to the part and the target, so moving them keeps the program right.
- Or grab the blue handle on the robot's tool and drag it (Shift = up/down, Alt = no snapping). The ghost shows green / amber / red with the reason. Space adds a waypoint; R turns the tool.
- Drag blocks from the left onto the program strip, drag cards to reorder, and drag the numbered markers in 3D.
- ▶ Play runs it with physics in Run mode (timeline, next step, speed, loop, cycle time, places / hour).
- Export URScript from the left panel.

Parts: cartons, bottles, cans, bottle trays, shrink packs and sacks are library
tiles (pick a material in the Inspector). **Import CAD part…** (or drag a STEP /
STL / OBJ from Explorer into the scene) opens a dialog: check the size, type the
weight, click where the vacuum cup should hold it. Imported parts are kept in
`%APPDATA%/CellSim/parts` (`CELLSIM_PARTS` overrides).

Grippers: drag a gripper tile (vacuum cup, 4-cup vacuum, foam pad, parallel jaw,
Robotiq 2F-85, bag clamp) onto a robot, or pick one in the robot's Inspector.
Existing picks are re-fitted to the new gripper. **Assisted** grasp (the default)
holds whatever the gripper closes on. **Physical** grasp lets go when the load is
more than the cups or fingers can hold. Either way, the run report gives each
carry's peak grip load. **Custom gripper from CAD…** (in the robot's Inspector)
opens a wizard: pick the tool direction, type and weight, then click the TCP on a
side view. Custom grippers are kept in `%APPDATA%/CellSim/grippers`
(`CELLSIM_GRIPPERS` overrides).

Palletizing: drag a **conveyor** tile onto the floor (it brings cartons; drop any part tile on
the belt to change what it brings). Parts queue at its end stop, where a photo-eye tells the
robot one is ready. Add a pallet, then **Palletize…** (Program mode, or the pallet's Inspector):
choose column / interlock / pinwheel, or drag boxes around in the layer editor, and set the layers.
One Palletize card stacks the whole pallet. The run report gives boxes per hour, any time spent
waiting for the conveyor, and every box that shifted, tipped or fell, with what to change.

AI pick: drag a **camera** tile over the work area, or tick **Wrist camera** on a robot. Its live
view is in the Inspector. In Program mode, **AI pick…**: type "pick the red can and put it on
table 2", and a vision planner looks through the camera, numbers the parts and letters the
places, and chooses. The card is planned like any pick & place. The **Claude** planner (a VLM)
needs `ANTHROPIC_API_KEY` set (or `ant auth login`) on the PC running the app; the **offline**
planner reads colours, kinds, names and left / right / nearest / biggest with no network.

Training data (Train mode): choose a scene template (pick & place, pick by colour), the parts
(cans, bottles, boxes or mixed) and how many episodes, then **Record**. The robot does that many
random scenes. The planner is the teacher, and **contact** grasping (friction and a vacuum seal
model, no weld) decides whether each grip held. The table and wrist cameras, joints and gripper
are saved as a **LeRobot** dataset in `%APPDATA%/CellSim/datasets`. Recording runs in the
background in several processes. **Preview scene** shows one random scene in 3D (▶ to watch it;
Ctrl+Z brings your cell back). The Datasets tab plays any episode from either camera.
The **Train** tab trains a model on a dataset in the background on the GPU: a **pick-point** model
(points at the part to pick in the camera image) or an **ACT** policy (drives the arm from the
cameras). It shows a live loss curve and keeps the model so far if you stop. **Evaluate** runs a
model in random scenes it has never seen and gives the success rate, what went wrong in each scene,
and videos of the failures. A pick-point model can then be the planner of an **AI pick** card.

Depalletizing: add an **Outfeed conveyor** (takes boxes away) next to a pallet of boxes and a robot
with a vacuum gripper, then the **Depalletize** block (Program mode). Or in Train mode choose the
*Depalletize* scene and **Preview scene**: a ready cell. In Run mode ▶ plays it live: the robot
**looks before every pick**, so press **💥 Knock over** while it runs and it carries on with the
boxes wherever they fell. On the card, *Fallen boxes* chooses **keep going** (they go to the
outfeed too) or **restack** (boxes lying flat go back on the stack first). *Decides* is the
**teacher** (knows where every box is) or a pick-point model trained on a *Depalletize* dataset,
looking through the overhead camera.

## Connect Claude (MCP)

Claude Code:

```bash
claude mcp add cellsim -- "C:/Users/kelvi/Desktop/Industrial Robot Cell Simulator/.venv/Scripts/python.exe" "C:/Users/kelvi/Desktop/Industrial Robot Cell Simulator/mcp_server.py"
```

Claude Desktop (`claude_desktop_config.json`):

```json
"cellsim": {
  "command": "C:/Users/kelvi/Desktop/Industrial Robot Cell Simulator/.venv/Scripts/python.exe",
  "args": ["C:/Users/kelvi/Desktop/Industrial Robot Cell Simulator/mcp_server.py"]
}
```

If the app is running with `--api`, Claude's changes appear live in it and are
undoable. Otherwise the tools run the same engine headless (set
`CELLSIM_BACKEND=headless` to force that). Claude can program the robot too, with
`generate_pick_place`, `get_program`, `run_program`, `jog_tool`, `add_waypoint`,
`edit_step`, `export_urscript` and more, plus parts: `add_part`, `import_part` (by file
path), `set_grasp_point`, plus grippers: `mount_gripper`, `get_gripper`, `import_gripper`
plus palletizing: `add_conveyor`, `set_conveyor`, `palletize`, `preview_pallet`, plus AI pick:
`add_camera`, `set_wrist_camera`, `get_camera_image` (with numbered marks), `ai_pick`, plus training
data: `list_scene_templates`, `load_random_scene`, `generate_dataset`, `dataset_job`, `list_datasets`,
`get_dataset`, `look_at_episode`, `delete_episode`, plus models: `train_model`, `model_job`,
`evaluate_model`, `list_models`, `get_model`, `delete_model`, plus depalletizing: `depalletize`,
`knock_stack`, `depal_status` (70 tools).

## Layout

```
cellsim/
  core/     UR kinematics + models (ported from UR GUI Simulator)
  sim/      cell.py (data model) · commands.py (every action, undo/redo)
            snapping.py (placement rules) · scene_builder.py (Cell → MuJoCo)
            engine.py · library.py (robots + library items)
            program.py (steps tied to objects) · planner.py (reach, trajectories,
            pick & place generator, URScript) · runner.py (runs programs in physics)
            parts.py (part kinds, materials, grasp points) · cad_import.py (STEP/STL/OBJ
            → mass, inertia, fitted collision, part library)
            grippers.py (gripper library, what fits what, grasp points, custom CAD
            grippers) · gripper_mjcf.py (gripper geometry + fingers on the flange)
            conveyor.py (belt, feed, pick spot) · pallet_pattern.py (patterns, stack
            order, stability checks)
            cameras.py (cameras, aiming, wrist camera) · vision.py (RGB / depth / segmentation,
            set-of-marks) · ai_pick.py (Claude VLM + offline planners, free spots)
            scenes.py (random training scenes from a template + seed) · datasets.py
            (expert episodes, LeRobot writer / reader, background job)
            models.py (training / evaluation jobs and loaded models, no PyTorch)
            rollout.py (a model in closed loop in unseen scenes, judged by physics)
            depal.py (depalletizing: scene, knocks, teacher, the look-pick-place loop,
            restacking, the Depalletize card running live)
  train/    (runs in .venv-train) data.py (samples + frame cache) · models.py
            (pick-point net, ACT policy) · worker.py (train / evaluate / serve)
  session.py   Cell + commands + engine, shared by app and headless
  api/      dispatch.py (one method table) · server.py (localhost WebSocket)
            backends.py (app vs headless)
  ui/       viewport.py (3D view, drag & drop, snapping overlays) · library_panel.py
            inspector.py · theme.py · program_view.py (tool drag, ghost, markers,
            3-click pick & place) · program_strip.py · program_panel.py
            program_inspector.py · run_bar.py (Run controls + timeline)
            import_dialog.py (CAD import: preview, weight, click the grasp point)
            gripper_dialog.py (custom gripper wizard: click the TCP)
            pallet_dialog.py (palletizing wizard + drag-and-drop layer editor)
            ai_pick_dialog.py (say what to pick; see what the AI saw and chose)
            data_panel.py (Train mode: record datasets, browse and play episodes)
            train_panel.py (Train mode: train and evaluate models)
  export/   web_bundle.py (.mjb + init.json for the browser)
  app.py    desktop entry point
mcp_server.py   MCP tools for Claude (mm / deg / kg)
web/spike/      MuJoCo WebAssembly + three.js browser spike
web/mockups/    clickable UI mockup of the four modes (for sign-off)
```
