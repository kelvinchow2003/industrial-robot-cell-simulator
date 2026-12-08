# Industrial Robot Cell Simulator — Project Plan (rev 3)

A tool for building **UR robot cells for sales demos** (and, from Phase 6, training AI picking models in simulation) on the **MuJoCo**
physics engine. You drag robots, grippers, parts, pallets and conveyors into a
cell, program the robot by **dragging and clicking**, and let real physics decide
what happens to the parts. Cells are **built in a desktop app**, **shown in a
browser** (as a file or a hosted gallery link), and **Claude can drive every
feature** through MCP.

The earlier **UR GUI Simulator** (`Desktop/UR GUI Sim/UR-GUI-Simulator`) was
kinematic only and engineer-oriented. This project keeps its proven internals
(kinematics, posture, singularity, palletizer, rail, URScript, meshes, MCP
pattern, web export) but gets a new physics world and a **new, much simpler UI**.

### Decisions made
| Question | Answer |
|---|---|
| Platform | **Both**: desktop authoring app, plus a browser viewer |
| Browser sharing | **Both**: export a self-contained HTML file **and** one-click publish to a hosted demo gallery |
| Grippers | Vacuum/suction, parallel jaw, bag fork/clamp, **and** custom CAD import |
| Parts | Cartons, bags/sacks, machined/metal parts, bottles/cans/trays |
| UR models | **All**, in batches: UR10e/UR20/UR30 → UR5e/UR3e → UR7e/UR12e/UR16e → UR15 and newest |
| 7th axis | Generic lift/track (editable stroke/speed) **plus product presets** |
| In v1 | 7th axis, multi-robot cells, Claude/MCP |
| **Top priority (rev 3)** | **Extremely easy programming and 3D dragging, drag and drop for everything, a very clean UI** |
| **Top priority (rev 3)** | **Claude/MCP can use every feature, built in from day 1, not bolted on at the end** |

---

## 1. Goals and non-goals

**Goals (v1)**
1. **Ease of use above all**: a sales engineer with no robot-programming background builds and runs a pick-and-place cell in under 10 minutes, without typing a coordinate.
2. **Drag and drop everything**: robots, grippers, parts, pallets, conveyors, program blocks, waypoints.
3. **Claude can do anything the UI can**, on the running app or headless.
4. **Pick UR models** (all of them) and swap them live.
5. **Multi-robot cells** synced by signals and shared zones.
6. **7th axis**: lift or track, generic or from a preset.
7. **Palletizing wizard** for cartons, bags, bottle packs and trays.
8. **Import a part from CAD** with its **weight**, or generate cartons, bottles, trays and bags.
9. **Grippers**: library plus custom CAD wizard.
10. **Browser viewer**: HTML file export and a hosted gallery; live in-browser physics in v1.1.
11. **Demo polish**: presenter mode, camera presets, recording, cycle time, URScript export.

**Non-goals (v1)**: live control of a real robot, safety certification,
offline-programming accuracy beyond about 1 mm, true granular bag contents.

---

## 2. UX principles (the most important section)

The old app was dock panels full of numbers. This one should feel like a
modern design tool: **you work in the 3D scene, and the panels only help.**

### 2.1 Layout: four modes, one clean screen
```
┌──────────────────────────────────────────────────────────────────────┐
│  [Build] [Program] [Run] [Present]          cell name      ▶ ⏸ ⟲  ⚙ │
├────────────┬───────────────────────────────────────────┬─────────────┤
│  Library   │                                           │  Inspector  │
│  (Build)   │                                           │  (whatever  │
│  or        │              3D scene                     │   is        │
│  Blocks    │      (the main thing, always big)         │  selected,  │
│  (Program) │                                           │  few fields)│
│            │                                           │             │
├────────────┴───────────────────────────────────────────┴─────────────┤
│  Program strip / timeline   ● Move above part → ● Pick → ● Place …   │
└──────────────────────────────────────────────────────────────────────┘
```
- **Build**: the library on the left shows thumbnails (robots, grippers, parts, pallets, conveyors, props). Drag into the scene.
- **Program**: the left side becomes **program blocks**. The bottom strip shows the program as a row of cards. Waypoints are numbered markers in 3D.
- **Run**: play/pause/speed, the timeline, and a cycle-time HUD. Editing is locked so nothing moves by accident.
- **Present**: full-screen 3D, big cycle-time and throughput numbers, logo, and camera fly-through. No panels.
- **Inspector shows few fields** (name, weight, size). Everything else is under an "Advanced" fold. Coordinates are never required, though they're always available.
- Visuals:
  - a modern flat theme (light and dark) and one icon set;
  - generous spacing, plain-English labels ("Move above pallet", not "MoveL p[...]");
  - empty states that tell you what to do next ("Drag a robot onto the floor to start").

### 2.2 Drag and drop: everything
| Drag… | …onto | Result |
|---|---|---|
| Robot from library | Floor / table / pedestal / rail | Robot placed, snapped to the surface top |
| Gripper | Robot flange | Gripper mounted, TCP set |
| Part / CAD file (from Windows Explorer too) | Scene | Import dialog (weight, material); part dropped with physics |
| Part | Conveyor / spawner | That spawner now feeds this part |
| Pallet | Floor | Pallet placed; the palletizing wizard is offered |
| Robot | Lift / track preset | Robot mounted on the 7th axis |
| Program block | Program strip | Step inserted where dropped |
| Program card | Another position in the strip | Reordered |
| **Part** | **Robot** | **"Pick this part" is generated** (approach → grip → retract) |
| **Part (held)** | **Pallet / table / conveyor / machine** | **"Place here" is generated** |
| Waypoint marker (3D) | Anywhere | The waypoint moves; a ghost robot previews the pose |

Every drop **snaps intelligently** and shows guides while you drag:
- to surface tops, edges and centres;
- to a 10 mm grid (hold Alt to turn it off);
- to 90° rotations;
- with alignment guides and live distance labels between objects.

### 2.3 3D dragging of the robot: extremely easy
- **Grab the tool itself** and drag. The tool slides on a smart plane (horizontal by default, vertical with Shift) and **keeps its orientation** (gripper pointing down unless you rotate it). No 6-handle gizmo is needed for 90% of moves.
- **Rotate**: one ring around the tool axis (the most common need for cartons), with 90° snaps. Full 3-axis rotation is in "Advanced".
- **Ghost preview**: a transparent robot shows the pose **before** you let go. Live colour feedback:
  - **green** = reachable;
  - **amber** = near a singularity or joint limit;
  - **red** = unreachable or colliding, shown with a one-line reason.
- **Reach envelope** appears faintly while dragging, so users learn where the robot can go.
- **Snap to targets**: near a part's grasp point, a pallet slot or a conveyor end, the tool snaps on with a soft "click".
- Joint jogging is still available (one slider per joint in the Inspector) but is not the main way to move.
- **Undo/redo on everything** (Ctrl+Z), including every drag.

### 2.4 Programming: extremely easy
- **Pick & place in 3 clicks**: click a part → click where it should go → done. The app generates approach, grip, retract, travel, approach, release and retract, using the posture optimizer for good joint configurations.
- **Teach by dragging**: drag the tool somewhere and press **＋ Add waypoint** (or Space).
- **Program strip**: a row of cards with icons, each with a plain-English title and thumbnail:
  - 🟦 **Move** (free / straight line / smooth);
  - 🟩 **Pick**, 🟥 **Place**;
  - ⏱ **Wait**, 🔁 **Repeat**, 📦 **Palletize**, 🏭 **Tend machine**, ↕ **Move rail**, 📡 **Signal**.

  Click a card to highlight its waypoint in 3D, and the reverse.
- **Smart defaults**: approach height, speeds and blend radii come from the part and gripper. Change them once per program, not per step.
- **Relative waypoints**: steps are tied to the part, pallet or machine they reference, so dragging the pallet keeps the program working.
- **Templates**: Pick & place, Palletize, Depalletize, Machine tending, Two-robot handoff. Each starts as a working program you then adjust.
- **Validation as you go**: a card turns amber or red with a one-line fix suggestion ("Too far — move pallet 150 mm closer, or add a rail"). Reuses the old app's singularity/reach diagnostics.
- URScript export is still there for engineers.

### 2.5 Usability targets (tested every phase with someone who has never used it)
| Task | Target |
|---|---|
| Place a UR10e on a pedestal, mount a vacuum gripper | < 1 min |
| Import a STEP part, set weight, drop it on a conveyor | < 1 min |
| Build a pick-and-place program and run it | < 2 min, no typing |
| Build a 5-layer palletizing cell from scratch | < 10 min |
| Switch to Present mode and run a demo | 1 click |

---

## 3. Architecture

### 3.1 Headless core and one command layer
Every action is a **Command** in the core, whether it starts as a drag, a click or a
Claude tool call. Examples: `AddRobot`, `MoveObject`, `MountGripper`, `ImportPart`,
`AddWaypoint`, `GeneratePickPlace`, `Run`. The UI and MCP call the **same**
commands. That gives three things at once:

1. **Claude can do anything the UI can**, by construction. A new feature isn't done until its command has an MCP tool.
2. **Undo/redo** for free: commands are reversible.
3. **Scriptability and tests**: every command is unit-tested headless.

```
  Desktop app (PySide6)          Claude (MCP server)           Browser viewer
  drags / clicks                 tool calls                     replay / live
        │                              │                              ▲
        ▼                              ▼                              │
  ┌──────────────────── Command layer (do / undo / validate) ──────────┴──┐
  │ core/ (kinematics, planner)  ·  sim/ (Cell, MJCF, engine, scheduler) │
  └──────────────────────────────── MuJoCo ──────────────────────────────┘
```

### 3.2 How Claude connects
- The **desktop app hosts a local command API** (JSON-RPC over a localhost WebSocket, off by default, with a toggle in Settings).
- `mcp_server.py` **forwards tool calls to the running app** when it is open: Claude's changes appear live, can be undone, and the user can keep working alongside.
- With no app open, the MCP server runs the **same core headless**, so Claude can still build, simulate and export.
- This replaces the old app's file-watch reload: it's faster, two-way, and has no save races.
- Claude can also **see** the cell. `render_view(camera)` returns a screenshot and `get_report()` returns cycle time, failures, payload and collisions, so it can iterate: "cycle is 9.8 s, try a 2-pick gripper".
- MCP tools mirror the commands:
  - cell: `new_cell`, `add_robot`, `mount_gripper`, `add_part`, `import_part_cad`, `add_pallet`, `add_conveyor`, `add_object`, `move_object`;
  - program: `add_waypoint`, `generate_pick_place`, `plan_palletize`;
  - signals and multi-robot: `set_signal`, `add_shared_zone`;
  - run and output: `run`, `get_report`, `render_view`, `export_web`, `publish_gallery`, `export_urscript`, `undo`.
- Units are mm, degrees and kg.

### 3.3 Technology choices
| Decision | Choice | Why |
|---|---|---|
| Desktop UI | **Python + PySide6** with a custom flat theme (QSS + one icon set) | Reuse; offline laptop at customer sites |
| Physics | **MuJoCo 3.x** | Stable contacts, fast, Apache-2.0, has a WebAssembly build |
| Desktop rendering | MuJoCo native renderer in a `QOpenGLWidget`, plus our own overlay layer for gizmos, ghosts, guides, labels and reach envelope | What you see is what is simulated; overlays make it feel like a design tool |
| Browser | three.js baked replay (v1), MuJoCo WASM live (v1.1) | Tier 1 is guaranteed; tier 2 is the "wow" |
| Gallery hosting | Static site (e.g. Vercel). "Publish" uploads the exported HTML and a thumbnail and returns a link. | One click from desktop to a shareable link |
| Python | **3.14 venv** (Phase 0: MuJoCo 4.0, OCP, CoACD and PySide6 all ship 3.14 wheels) | No second Python install needed |
| Scene format | `.cell` JSON → compiled to MJCF | Commands edit JSON concepts, never XML |
| Robots | MJCF from UR's official `ur_description`; Menagerie UR5e/UR10e as cross-check | One pipeline for all models |
| Control | Position actuators + gravity compensation tracking planned trajectories | Real URs follow their path; physics matters mainly for parts |
| CAD → physics | `trimesh`, **OCP** (STEP), **CoACD** | MuJoCo collides with convex hulls |

### 3.4 Module layout
```
core/                      ← ported from UR GUI Simulator, Qt-free, with tests
  ur_models.py  kinematics.py  posture.py  singularity.py
  program.py  urscript_export.py  palletizer.py  rail.py  cycle_time.py
sim/
  cell.py                  Cell model: robots[], rails, grippers, parts, objects, signals, zones
  commands/                every user/Claude action: do / undo / validate (+ registry)
  mjcf_builder.py          Cell → MJCF (namespaced N robots, rails, grippers, world, parts)
  robot_mjcf.py            UR model → MJCF (+ optional lift/track slide joint)
  engine.py  controller.py  scheduler.py  grasp.py  parts.py
  conveyor.py  spawner.py  sensors.py  recorder.py
  snapping.py              surface/edge/grid/target snapping shared by UI and commands
  autoprogram.py           3-click pick & place, templates, smart defaults
assets/
  cad_import.py  inertia.py  gripper_import.py
  library/ robots/ grippers/ parts/ pallets/ conveyors/ rails/ props/ machines/ (+ thumbnails)
api/
  local_server.py          localhost JSON-RPC/WebSocket the app exposes
mcp_server.py              MCP tools → forwards to the app, or runs the core headless
export/
  web_replay.py  web_live/  gallery_publish.py  video.py  spec_sheet.py
ui/
  theme/ (QSS, icons)  main_window.py  modes/ (build, program, run, present)
  viewport/ (mujoco_view.py, overlays.py, drag_controller.py, ghost.py)
  library_panel.py  inspector.py  program_strip.py  blocks_panel.py
tests/
```

---

## 4. Key technical designs

### 4.1 Robots, 7th axis and multi-robot
- MJCF per model from official params plus existing meshes; UR colours; simplified collision links; position actuators with gravcomp. Models ship in batches (see Decisions). Each model is checked: MuJoCo FK = `core.kinematics` FK within 0.1 mm.
- Robot instances are namespaced (`r1_`, `r2_`…) so N robots coexist.
- **7th axis**: a slide joint under the base, lift or track. `rails/` library has a **generic** item (stroke, speed, carriage height) plus **product presets**; you'll supply the product list and we model stroke, speed and footprint. `core/rail.py` provides minimal-move station planning and retract-before-move.
- Robot↔robot contacts show red; signals and shared zones prevent them (4.5).

### 4.2 Grippers
| Type | Physics |
|---|---|
| Vacuum (single, multi-cup, zoned foam pad) | MuJoCo `adhesion` per zone; holds only on contact |
| Parallel jaw (generic, Robotiq 2F-85 from Menagerie) | Finger slide joints + friction |
| Bag fork / clamp | Static tines + actuated clamp plate |
| Custom CAD | Wizard: mount offset (ISO 9409 preview), **click to set TCP**, type, mass/COM, fingers or cup faces; URDF/MJCF import |

- **Assisted grasp** (demo default) is a weld constraint that turns on when the part is in the grasp zone. The part keeps its real mass, and on release it falls under real physics.
- **Physical grasp** relies only on adhesion and friction, for engineering checks.
- Gripper mass is added to the payload check automatically.

### 4.3 Parts
| Kind | Built from | Collision |
|---|---|---|
| Carton | L×W×H, weight, material | Box primitive |
| Bottle / can | Ø, height, weight | Cylinder / capsule |
| Multi-pack / tray | N×M bottles in a tray or a shrink block | Compound primitives |
| Bag / sack | L×W×H, weight, fill, stiffness | v1: soft-contact rounded box; v1.1: `flexcomp` soft body |
| CAD part | STEP/STL/OBJ (drag in from Explorer) | Primitive fit → convex hull → **CoACD** (cached) |

**Import dialog** (one screen):
1. Preview, with mm/m auto-detected and confirmed.
2. **Weight (kg)** and **material** (sets friction and restitution).
3. Inertia is computed from the mesh and **scaled to the weight**; COM override is under Advanced.
4. **Click grasp points** on the part.
5. Save to the library.

### 4.4 Auto-programming (what makes "3 clicks" work)
- `autoprogram.generate_pick_place(part, target)` picks the grasp point from the part and the gripper type, sets approach/retract heights from part size, chooses posture with the optimizer, and validates reach and singularity before inserting cards.
- **Targets** are anything with a "place frame": pallet slots, table spots, conveyor ends, machine fixtures, another robot's handoff point.
- The palletizer, machine tending and two-robot handoff are templates on top of the same generator.

### 4.5 Multi-robot coordination
- **Signals**: shared named booleans for robots, conveyors, sensors and machines. Programs Set, Wait for and Pulse them.
- **Shared zones**: drag out a box; one robot may be inside at a time.
- The **scheduler** steps all controllers with the physics and records a Gantt timeline (moving / waiting / gripping per robot) that shows bottlenecks.

### 4.6 Palletizing
- **Wizard** (or drag a pallet in):
  - pallet type, plus a part from the library;
  - pattern (column, interlock, pinwheel, bag 3-2 / 5-block) or the **drag-and-drop layer editor**, where you drag cartons around a top-down layer view;
  - layers, slip sheets, label-out;
  - pick source (conveyor + spawner or a fixed station);
  - multi-pick.
- Planning: posture optimizer, reach/singularity checks, and rail stations.
- **Two-robot split** across pallets or layers, with a shared infeed zone.
- **Runs under physics**: stacks settle, and bad patterns tip. Per-box diagnostics come with a suggested fix.

### 4.7 Cell objects
- Tables, pedestals, pallets, fences.
- Moving equipment: conveyors (surface-velocity belt zone), spawners, photo-eyes (raycasts).
- **CNC machine-tending prop** with an animated door and vice.
- Imported static CAD.

All are library items with thumbnails, and all are drag-and-drop.

### 4.8 Browser viewer and gallery
- **Tier 1 (v1)**: one self-contained HTML file with:
  - every body's poses baked per frame, plus meshes and UR colours;
  - orbit, scrubber, speed and camera presets;
  - a cycle-time HUD and a multi-robot Gantt.

  It generalises the old `web_export.py`.
- **Gallery**: a static site listing published demos with thumbnails, titles and descriptions.
  - **Publish** in the app (or `publish_gallery` from Claude) uploads the HTML and a thumbnail and returns a shareable link.
  - Links are unlisted by default.
  - Publishing is always an explicit action, never automatic.
- **Tier 2 (v1.1)**: the same MJCF in MuJoCo WASM, with live physics. Customers can change the carton weight or pattern and rerun it.

### 4.9 Learned picking: train an AI model in the app (added 2026-11-11)

**Goal:** build, train and evaluate an AI model that picks and grasps parts, all inside the app.
The model can be:
- a VLM that decides *what* to pick and *where* to grasp, or
- a vision-language-action (VLA) / visuomotor policy that drives the arm itself.

The data, the training runs and the evaluation rollouts all happen in simulation, in a new
**Train** mode. A trained model then becomes a program card ("AI pick: *the blue bottle*") that
any cell can use, in demos or with Claude.

**Prerequisite: real contact grasping.** Today every grasp is a force-limited weld. "Physical"
mode only measures the load; it doesn't simulate fingers or cups holding a part. A model can't
learn to grasp from that. This feature therefore needs a third grasp mode, **Contact**:
- jaws hold by collision and friction (the Menagerie 2F-85 already has pad geometry);
- vacuum holds by a seal model: suction force only while the cup is flat on a face and fully
  covered, with leaks on edges and on sacks.

Contact mode is also worth having on its own: it makes "will this grip slip?" fully physical.

**Pieces** (headless core + MCP tool + UI, as for every phase):

| Piece | What it is |
|---|---|
| **Sensors** | MuJoCo cameras placed like real ones: a wrist camera on the flange, overhead and side cameras (drag them in from the library like any object). Each gives RGB, depth and segmentation, plus joint states and gripper state. |
| **Scene randomiser** | Task templates ("pick {part} → {target}", bin picking, "pick the {colour} one"). Each randomises which parts, how many, their poses (including piles in a bin), colours and textures, lighting, camera jitter, mass and friction, from a seed. Every episode can be reproduced. |
| **Expert demonstrations** | The existing planner is the "teacher": a grasp sampler picks a grasp that physics confirms in Contact mode, then IK and motion run as today. This generates thousands of labelled episodes headless (several processes). Demos can also be taught by hand in the app (drag the tool), and failures are kept as negative examples. |
| **Dataset** | Written in the **LeRobot** format (parquet + mp4 + metadata), so it works directly with open-source trainers. The app shows a browser of episodes (scrub a recording, keep or reject it) and dataset stats. |
| **Model tiers** | 1. **VLM planner (no training):** a VLM (Claude through the API, or a local open VLM) sees the camera image and the instruction, and returns the part, grasp point, angle and width; the motion stack carries it out. Fastest to a demo. 2. **Grasp network:** a small CNN that maps depth/RGB to a grasp pose and width, trained on physics-verified sim grasps. Trains locally. 3. **Visuomotor policy / VLA:** ACT or Diffusion Policy (small, trains locally), SmolVLA (~450M, local and tight on 6 GB), or OpenVLA / π0 (cloud GPU: the dataset is exported, trained remotely and the checkpoint pulled back). 4. **RL fine-tuning (optional):** PPO on grasping in many parallel sims. CPU MuJoCo works on Windows; GPU MJX / MuJoCo Warp need Linux / WSL2. |
| **Train mode (UI)** | Tabs: **Data** (template, randomisation sliders, number of episodes → generate, progress, episode browser) · **Train** (model type, settings, start / stop, live loss curves, GPU use, checkpoints) · **Evaluate** (N held-out random scenes, played in the viewport). Training runs in a **separate worker process** with its own Python 3.12 + PyTorch-CUDA environment, so the app (Python 3.14) stays light; the app starts it, streams its progress and loads its checkpoints. |
| **Evaluation** | Success rate, grasp success, grip load %, time per pick, collisions. Failures are grouped by kind (missed, slipped, collided, timed out) with a short video of each. Models can be compared side by side; results are saved with the model card. |
| **Use it** | An **AI pick** program card ("pick *the red can* and place it on Table 1") runs a chosen model in closed loop inside any cell, with the same report as other runs. **Claude** gets the same pipeline as tools: `add_camera`, `generate_dataset`, `train_model`, `evaluate_model`, `list_models`, plus an AI pick step. Claude can also *be* the VLM planner. |

**This PC:** an RTX 2060 (6 GB) and 16 GB RAM.
- **Fits locally:** dataset generation, the grasp network, ACT / Diffusion Policy, and SmolVLA (tight).
- **Needs a cloud GPU (24–80 GB):** fine-tuning OpenVLA / π0 / any 7B-class VLA. Plan on a
  rented GPU, or a later machine.
- **Rough times:** about 1,000 pick episodes take ~1–3 h of CPU at 3–10× real time; an ACT run
  takes a few hours on the 2060.

**Sim-to-real (honest scope):** domain randomisation and real camera intrinsics and placement make a
policy *likely* to transfer, but running a model on a real UR (RTDE + a real camera) is outside
v1. This feature is first for demos, model development and grasp R&D.

---

## 5. Phases (reordered for rev 3)

Changes from rev 2:
- **UX foundation and the command/MCP layer come first.**
- **Every phase's "done" includes "Claude can do it too".**
- **Palletizing moves earlier** (straight after grippers), so a sales-ready demo exists sooner.
- Rail, multi-robot and machine tending move after it.

| # | Phase | Deliverable | Done when (UI **and** Claude) |
|---|---|---|---|
| **0** | **Spikes + UX design** (≈1–2 wk) | venv; MuJoCo in Qt; MuJoCo WASM in a browser; **clickable UI mockups** of the 4 modes for your sign-off; theme + icon set; command-layer skeleton; local API + MCP "hello" (`new_cell`, `render_view`) | 60 fps in Qt; a box drops on desktop and in the browser; **you approve the mockups**; Claude creates an empty cell and sees a screenshot |
| **1** | **Robots + Build mode** (≈2–3 wk) | MJCF for batch 1 (UR10e/UR20/UR30), library panel, drag from library to scene, snapping and guides, Inspector, undo/redo, `.cell` save/open, model swap | Place a UR10e on a pedestal in < 30 s by dragging; Claude does the same via `add_robot`; FK within 0.1 mm |
| **2** | **Easy programming** (≈3 wk) | Drag-the-tool with ghost preview and reach colours, waypoint markers, program strip + blocks, **3-click pick & place**, run/step/timeline, cycle time, URScript export | Someone new builds and runs a pick-and-place in < 2 min; Claude does it with `generate_pick_place` |
| **3** | **Parts** (≈2 wk) | Carton/bottle/tray/bag generators, CAD import dialog (drag from Explorer), weight → inertia, collision fitting, grasp-point clicking, part library | A STEP part at 2.5 kg reads 2.5 kg in MuJoCo; a 6-layer stack is stable; Claude imports a part by path |
| **4** | **Grippers** (≈2 wk) | Library (vacuum zoned, jaw, Robotiq 2F-85, bag fork/clamp), drag-onto-flange mounting, custom gripper wizard, assisted/physical grasp | Pick & place works with every gripper; Claude mounts and configures one |
| **5** | **Palletizing + conveyors** (≈3 wk) | Conveyor, spawner, photo-eye; wizard + drag-and-drop layer editor; cartons/bags/packs; multi-pick; diagnostics | A 5-layer EUR interlock pallet built in < 10 min by hand **and** from one prompt to Claude; runs at ≥1× real time |
| **6** | **AI picking: build + train a model in the app** (≈6–8 wk, §4.9) — 6a cameras + VLM planner + AI pick card (demo first) · 6b contact grasping + scene randomiser + expert demos + LeRobot datasets · 6c Train mode: grasp network, ACT / SmolVLA training on the RTX 2060, evaluation · 6e depalletizing that recovers from a knocked-over stack (§18) · 6f picking parts that move — off a running belt, falling, or thrown — from a static depth camera (§19) · 6d (later) cloud VLA fine-tune export / import + optional RL | Contact grasp mode, sim cameras, task templates, expert demos, dataset browser, training worker, evaluation, AI pick card, MCP tools | From the app (and from one prompt to Claude): generate 1,000 randomised bin-picking episodes, train a policy on the RTX 2060, and evaluate it at ≥ 80 % success on unseen scenes; the "pick the red can" demo works with the VLM planner |
| **7** | **Rail, multi-robot, machine tending** (≈3 wk) | Lift/track (generic + presets), RailMove, robot models batch 2 (UR5e/UR3e), signals, shared zones, scheduler + Gantt, CNC prop, templates | A UR20 on a lift builds an 8-layer pallet; two robots share an infeed with no collisions; Claude builds both cells |
| **8** | **Browser viewer + gallery** (≈2 wk) | HTML replay export, gallery site, one-click Publish, `export_web`/`publish_gallery` tools | A recorded two-robot run plays smoothly on a phone; publishing gives a link in one click |
| **9** | **Demo polish** (≈2 wk) | Present mode, camera fly-throughs, MP4/GIF, logo, spec-sheet PDF, onboarding/empty states, model batches 3–4 (UR7e/UR12e/UR16e, UR15/newest) | All usability targets in §2.5 are met by a first-time user |
| **10** | **v1.1** | Live MuJoCo WASM in the browser, flexcomp bags, physical-grasp tuning library | A customer changes carton weight in the browser and the run replays live |

Rough total for v1 (phases 0–8): **about 20–24 weeks** part-time. About 4
weeks were added over rev 2 for the design pass, overlay/drag system and command layer.

**Working rule for every phase:**
- New UI ships with its command and MCP tool, its undo, and a headless test.
- At the end of each phase, someone who hasn't seen it tries the targets.

---

## 6. What we reuse from UR GUI Simulator

| From | Use |
|---|---|
| `robot/ur_models.py`, `ur_kinematics_data.py` | Model registry; correct payload/reach values (WP-2 fixes) |
| `robot/kinematics.py`, `posture.py`, `singularity.py` | IK, posture choice, singularity margins for live drag colouring. Don't reintroduce the `[0,-90,0,-90,0,0]` start pose. |
| `robot/rail.py` | 7th-axis station planning |
| `robot/program.py`, `urscript_export.py` | Program model (re-skinned as cards) and URScript |
| `robot/palletizer.py`, `scene_planner.py`, `cycle_time.py`, `density.py` | Patterns, planning, cycle time |
| `robot/gripper.py` | GripperSpec data model |
| `robot/web_export.py`, `mesh_color.py`, `assets/meshes/*` + `.col` | Browser replay, authentic UR colours |
| `cad/cad_importer.py` | CAD import starting point |
| `mcp_server.py` | Tool design and unit conventions (transport changes to the local API) |
| `robot/spec_sheet.py`, `anim_export.py` | PDF and GIF/MP4 |

The old UI (`ui/`, `gui/`) is **not** reused; the new UX is built fresh.

---

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| **"Easy" is subjective** | Mockup sign-off in phase 0; timed first-user tests every phase against §2.5 |
| **Drag/overlay system in a MuJoCo GL view** is custom work | Phase 0 spike includes a ghost robot + one draggable handle; fallback is drawing overlays as extra MuJoCo visual geoms (`mjvScene` user geoms) |
| Real-time IK during drag is too slow | DLS IK warm-started from the last pose (sub-ms); full posture search only on drop |
| Friction grasps slip | Assisted (weld) grasp is the default; tune contacts |
| Bags look fake | Tier-1 soft rounded box in v1; flexcomp in v1.1 |
| Concave CAD parts | Primitive fit → CoACD with a hull cap; cache |
| Big pallets / two robots run slowly | Primitives, freeze settled layers, show the real-time factor; browser replay is baked |
| Multi-robot scope creep | Signals + shared zones only; contacts catch the rest |
| Local API security | Localhost only, off by default, token in the MCP config |
| Gallery hosting / accounts | Static hosting on your account; publishing is an explicit action; unlisted links |
| Wheels for Python 3.14 | Resolved in Phase 0: everything installs on 3.14 |
| iGPU frame rate (sales laptops) | Phase 0 measured ~36 fps in-app on Intel UHD. Next: shadow quality setting, render only on change when paused, consider three.js-style renderer if needed (browser drew the same cell in 5 ms) |
| Newer UR model data | Official `ur_description`; flag models without official data |
| Gripper brand assets | Menagerie or user-supplied CAD |

---

## 8. Remaining open decisions
1. **Rail product presets**: which lift/track products should be presets?
2. **Gallery host**: which account/service (Vercel is suggested), and should a password option exist for customer-specific demos?
3. **Branding**: company logo and colours for the theme, Present mode and the gallery?
4. **Extra features**: rev 3 adds the UX work and MCP-first design. List any other features you had in mind and they'll be slotted into a phase.
5. ~~AI picking: when / what for / compute~~ — **decided 2026-11-11**:
   - it comes **next, as Phase 6**, before rail / multi-robot (the later phases move down one);
   - **both purposes, demo first** (VLM planner first, then contact grasping, datasets and trained policies);
   - **local first** on the RTX 2060, with cloud-GPU export / import for big VLAs added later.

---

## 9. Phase 0 results (2026-11-09)

Everything in Phase 0 was built and verified on this laptop (Intel UHD iGPU,
Windows 11, Python 3.14, MuJoCo 4.0.0).

| Spike | Result |
|---|---|
| **Core** | `Cell` data model, command layer with undo/redo (one drag = one undo step), `.cell` save/open, MuJoCo scene builder with namespaced multi-robot support. 11 tests pass. |
| **Desktop viewport** | MuJoCo renders in a `QOpenGLWidget`; Qt toolbars/HUD float over the 3D view. Orbit, pan, zoom, click-to-select, drag-on-floor with 10 mm snap, ghost-robot preview all work. **~36 fps** in-app with shadows, physics at real time. |
| **Browser** | The same compiled cell (`.mjb`) runs in DeepMind's `@mujoco/mujoco` 4.0.0 WebAssembly + three.js. Physics **21× faster than real time**, render **5 ms/frame**. Box resting positions match the desktop exactly. Load 7.6 s (19 MB) — needs compression. |
| **Claude / MCP** | `mcp_server.py` (17 tools). Verified end-to-end with a real MCP client: against the running app (live, undoable) **and** headless. Bad input returns a clear reason. |
| **UX mockups** | `web/mockups/index.html`: clickable Build / Program / Run / Present, library drag-and-drop, grab-the-tool dragging with green/amber/red reach feedback, 3-click pick & place, program cards, timeline, presenter mode, "Ask Claude". **Approved 2026-11-09.** |

**Lessons that shape later phases (don't re-learn these):**
1. MuJoCo 4.0 only initialises its GL loader through its own context. Warm it once (`ensure_mujoco_gl_loader`) before making an `MjrContext` in Qt's context.
2. Don't request a GL version from Qt: "3.3 compatibility" on Intel gives a context without display lists. The unversioned default gives 4.6 compatibility.
3. Clear the alpha channel after blitting, or Qt composites translucent geoms as red/magenta.
4. Menagerie UR meshes are triangle soup (122k tris). Weld vertices **before** decimating, otherwise the decimator tears them. Welded and decimated: 35k tris, 2.5 MB, visually identical.
5. Render cost on the iGPU was dominated by an infinite floor plane with a 5 cm render grid (≈11 ms) and floor reflection (another full pass). Use a finite floor with 1 m spacing and no reflectance.
6. MuJoCo 4 API changes: `mjv_moveCamera` no longer takes the scene; MjSpec `attach` renames the child's elements in place (read names first); lights use `type` rather than `directional` in MjSpec.
7. mcp 2.x renamed FastMCP → `MCPServer`. Raise `ToolError` so Claude sees the real reason.

**Code layout differs slightly from §3.4**: everything lives in one package,
`cellsim/` (`core/`, `sim/`, `api/`, `ui/`, `export/`); `core/` holds the
UR GUI Simulator modules ported in Phase 1.

---

## 10. Phase 1 results (2026-11-09)

| Target | Result |
|---|---|
| **MJCF for batch 1** | Generated from UR's official description data for UR10e, **UR20, UR30** — and also UR3e, UR5e, UR16e, since their meshes were already in hand (batch 2's robots are done early). `scripts/build_ur_mjcf.py`: UR shell colours split per material, welded + decimated (~43k tris/arm), convex-hull collision, hull-based inertia scaled to UR link masses, position actuators with UR-like torque limits. |
| **FK within 0.1 mm** | MuJoCo `tool0` = `cellsim.core.kinematics` (ported from UR GUI Simulator) for all 6 models, 25 random poses each; every arm holds its home pose under gravity (< 0.5°). |
| **Place a UR10e on a pedestal by dragging** | Two drags: pedestal tile → floor, UR10e tile → anywhere on the pedestal. It snaps to the pedestal's top centre (verified with real drop/mouse events in `--selftest`). |
| **Claude does the same** | `add_robot(model="UR10e", on="pedestal1")` — identical placement, verified headless and live against the app. |
| **Build mode** | Library (search, category chips, rendered thumbnails, drag or double-click), drop preview (translucent block + footprint + robot reach ring), surface snapping (pedestal/table/pallet/carton tops), 10 mm grid, centre snap, alignment guides, Alt = free; objects carry what stands on them (drag/rotate/resize); Inspector (name, model swap, size, weight, X/Y, ⟲/⟳ 90°, duplicate, delete, Advanced Z/yaw); R / Ctrl+D / Delete / F keys; undo/redo; New/Open/Save `.cell`; Claude on/off toggle in the top bar. |
| **Modes** | Build (full), Program (placeholder card — Phase 2), Run (locked editing, play/reset/speed), Present (full screen, title, clock, slow orbit, Esc). |
| **MCP** | 24 tools; new: `list_library`, `add_item`, `add_pallet`, `rotate_object`, `duplicate_object`, `set_object`, `rename_cell`, `on=` for robots/boxes. |
| Tests | 34 pass (`tests/test_robots.py`, `tests/test_build.py` added). App self-test: ~49 fps mean on the iGPU. |

**Lessons:**
1. After a structural rebuild the new `MjvScene` has no camera until the next paint — refresh it immediately, or picking/projection right after a drop returns nothing.
2. Qt shows widgets added to a visible layout on the *next* event-loop pass; hide + unparent replaced widgets so stale ones never paint.
3. `QDoubleSpinBox` collapses its editor to 1 px under the flat QSS; a plain `QLineEdit` number field is simpler and looks right.
4. Qt 6 `quit()` sends close events — an "unsaved changes" dialog will block scripted runs; clear the dirty flag first.
5. UR20/UR30 meshes have no material colours; they render link-grey until we get coloured sources.

---

## 11. Phase 2 results (2026-11-09)

| Target | Result |
|---|---|
| **Drag the tool with a ghost** | Program mode: grab the blue handle on the TCP and drag (horizontal plane, Shift = vertical, keeps orientation). A ghost robot previews the pose in green / amber / red with a one-line reason next to the cursor ("Out of reach — 120 mm too far for the UR10e", "Close to a singularity — the tool is right above the base…"). A reach circle at tool height shows the envelope; the tool snaps onto part tops (Alt = free). Let go = one undoable move; red = nothing changes. R turns the tool 90°. |
| **Waypoint markers** | Numbered badges on the planned TCP path, coloured by step type / status. Click = select its card; drag = move the waypoint, which re-ties itself to whatever it now sits over. |
| **Program strip + blocks** | Bottom strip of cards (title, subtitle, status, number). Drag to reorder, drop Move / Pick / Place / Wait blocks exactly where they land, click to select (3D highlights it). Cards turn amber / red with the reason. The Inspector shows step fields (motion, speed, tied-to, "Move robot here", Advanced X/Y/Z/turn) or, with no step selected, the robot (tool X/Y/Z, joint sliders, Home, Add waypoint). |
| **3-click pick & place** | Click a part, click where it goes (or drag it there, or use the ✨ button). Six cards appear — move above, pick, lift, move above target, place, retract — tied to the part and the target, so moving either keeps the program right. Pick / Place blocks run the half flows. |
| **Run / step / timeline / cycle time** | Play (from any mode) switches to Run and runs every program with physics: Pause, Reset, Next step, speed ¼–4×, Loop, and a timeline with one lane per robot (click / drag to scrub; it re-simulates deterministically). Shows cycle time, places / hour, missed picks and knocked parts. Present mode loops the cycle and shows cycle time + throughput. |
| **URScript export** | Panel button and `export_urscript`: movej / movel in the controller base frame, `set_tcp`, vacuum on DO 0, unreachable steps commented out with the reason. |
| **Claude does it** | 39 MCP tools (+15): `generate_pick_place`, `get_program` (status + plain reason per step), `run_program` (cycle time, grips, missed picks, knocked parts, part positions), `jog_tool`, `check_reach`, `add_waypoint`, `add_wait`, `edit_step`, `move_step`, `remove_step`, `clear_program`, `set_program_settings`, `set_robot_joints`, `get_report`, `export_urscript`. Verified with a real MCP client, headless **and** live against the app. |
| Tests | 46 pass (`tests/test_program.py`: physics pick & place, undo / redo, tied waypoints follow objects, red reasons, jog + waypoint, step edits, missed pick, URScript, save / open, step / seek, API, travel-height regression). The app self-test drives everything with real mouse events: 3 clicks → 6 reachable steps, and the run stacks the carton on another one within 0.1 mm; ~46 fps mean. |

How it works: programs are plain JSON on the Cell (`cell.programs[robot]`). Every
motion step is one waypoint tied to an object frame (`sim/program.py`). `sim/planner.py`
turns them into a joint trajectory sampled every 20 ms: synchronised trapezoidal joint
moves, Cartesian straight lines with chained IK, fast-then-slow pick / place descents
and a grip dwell. It explains every step it can't do. `sim/runner.py` drives the arms
along it inside the physics, and switches the assisted-grasp weld on only if a part
is really under the cup. Headless physics runs at ~40× real time.

**Lessons:**
1. A free (joint-space) move from a high pick to a low place dips diagonally and drags the carried part through neighbours. Physics hides scrapes against static things (the table). So the generator uses **one safe travel height** that clears both ends, and the planner sweeps the carried part's box along every move and warns ("Carton 4 would hit Table on the way").
2. Driving the arm through the position actuators lags ~0.15 rad at 1.5 rad/s with UR-like gains. Writing qpos / qvel along the plan each physics step gives exact paths and cycle times, and the parts stay fully dynamic.
3. MuJoCo weld `eq_data` = anchor(3), relative position(3), relative quaternion(4), torque scale. Set them from the live poses at grip time and the part doesn't jump.
4. Window-level `QShortcut`s (Space, Esc) fire before the 3D view's key handler, so route them by mode in the main window.
5. `np.cross` on 3-vectors is ~10× slower than writing it out. Doing that (and reusing the FK frames for the Jacobian) made IK fast enough for live ghost colouring (~1.5 ms).
6. After `setParent(None)` a layout item's `widget()` is gone, so take the widget first.

**Not yet / known limits:**
- Planning a 6-step program takes ~0.13 s. That's fine now; palletizing needs incremental planning.
- Only the carried part is sweep-checked, not the arm itself. The collision-aware posture optimizer is still to port.
- No blend radii or "smooth" moves yet.
- Rotation is the R key, not a ring gizmo.
- The URScript base frame (ROS base_link turned 180°) should be confirmed on a real controller.
- The < 2 min first-time-user test needs a real person.

---

## 12. Phase 3 results (2026-11-09)

| Target | Result |
|---|---|
| **Part generators** | Library tiles and `add_part`: carton, small box, bottle (1.5 L PET), can, bottle tray (N×M in a tray), shrink pack (film-wrapped), 25 kg sack. Each has a material (cardboard, plastic, PET, glass, aluminium, steel, wood, rubber, woven / paper sack) that sets friction, bounce and colour. Trays rebuild from rows / columns / bottle size; sacks use soft contacts and look like a rounded, slightly domed bag. Trays and sacks can be stacked on. |
| **CAD import dialog** | Library button "Import CAD part…" or drag a STEP / STL / OBJ from Explorer onto the scene. The dialog has a shaded preview, the size (units auto-detected, changeable), orientation (Z / Y up), weight (suggested from the material's density), material, collision mode, and a top view where you click the grasp point. The part becomes a library tile with its own thumbnail; dropped files are placed where they were dropped. |
| **Weight → inertia** | Inertia comes from the mesh at uniform density and is stored per kg, so MuJoCo gets exactly the typed weight. **A STEP part at 2.5 kg reads 2.5 kg in MuJoCo**, and its inertia matches the textbook cylinder formula within 2 %. |
| **Collision fitting** | Automatic and cached: a box or cylinder primitive if the part is one, else its convex hull if it's nearly convex, else CoACD convex pieces (an L-bracket → 2+ pieces, stands still). Any mode can be forced. |
| **Grasp points** | Per part (`grasp`, part frame). Default: the top above the footprint centre, found by a vertical ray cast. The planner, pick & place generator, runner and tool snapping all use it, so a flanged hub can be picked by its flange. |
| **6-layer stack stable** | 24 cartons, 6 layers on an EUR pallet: max drift 0.35 mm after 5 s. |
| **Claude** | 42 MCP tools (+3): `import_part(path, mass_kg, material, units, up, collision, on/x/y)`, `add_part`, `set_grasp_point`; `set_object` takes material / diameter / rows / cols; `list_library` lists imported parts and materials. Verified with a real MCP client: a STEP file imported by path weighs 2.5 kg in MuJoCo and gets picked and placed. |
| Tests | 52 pass (+6 in `tests/test_parts.py`). Every part kind was picked and placed under physics to within ~2 mm. The app self-test imports a STEP part through the dialog with a clicked grasp point (3.2 kg in MuJoCo, 2 convex pieces, stands within 0.03 mm). |

Imported parts live in `%APPDATA%/CellSim/parts/<key>/` (part.json, visual / collision
STL, thumbnail; `$CELLSIM_PARTS` overrides). Cells refer to them by key; on a PC
without that part the cell still opens and the part shows as a red box.

**Lessons:**
1. trimesh's ray casting needs `rtree`; a vertical ray cast in numpy (barycentric over all triangles) is a few lines and fast enough for 40k faces.
2. The OCP build here names it `TopoDS.Face`, not `TopoDS.Face_s` — look up both.
3. With an explicit `<inertial>` on the body, every geom can be massless, so collision pieces never distort the mass the user typed. Mesh assets use `inertia="convex"` so open meshes still compile.
4. Qt dialogs don't inherit the main window's background, so style `QDialog` explicitly or Windows dark mode bleeds through.

**Not yet / known limits:**
- Sacks are a soft box with a sack look; real bag deformation (`flexcomp`) is v1.1.
- Parts are always upright: no tipped or rotated CAD orientation beyond Z / Y up.
- Imported parts aren't embedded in the `.cell` file, so a cell shared to another PC needs the part folder too.
- The import dialog fits collision when you press "Add" (CoACD can take ~5 s on a complex part).


---

## 13. Phase 4 results (2026-11-09)

| Target | Result |
|---|---|
| **Gripper library** | Six built-in grippers, each with a library tile, thumbnail, weight, TCP and rated load: **vacuum cup** (Ø76, 0.6 kg — the old default), **4-cup vacuum** (300×200 frame), **2-zone foam pad** (500×340), **parallel jaw** (0–120 mm), **Robotiq 2F-85** (Menagerie's model, linkage and all; ctrl→gap calibrated, 0–85 mm), **bag clamp** (side plates + tines for sacks). The jaw, 2F-85 and clamp fingers close to the part's width. |
| **Mounting** | Drag a gripper tile onto a robot (green halo on the flange it will go to), double-click it with a robot selected, or pick it in the Inspector's new Gripper section. The Inspector shows grasp mode, weight, TCP, stroke / pad, rated load and the payload left for the part. One `mount_gripper` command does all of it, with undo. |
| **What fits what** | Plain reasons instead of silent failures: "Bottle is 90 mm wide — the Robotiq 2F-85 opens to 85 mm", "Vacuum leaks through a woven sack — use the Foam pad or the Bag clamp", "made for sacks and cartons, not a bottle", "too small for the 4-cup vacuum". A jaw grips below the top and turns 90° when the part only fits across its length. The gripper's weight counts against the robot's payload ("Sack (25 kg) + the Bag clamp (4.5 kg) = 29.5 kg"). |
| **Gripper swap keeps the program** | Changing the gripper re-fits every pick (and its approach / lift) to the new grasp, and every place so the part still lands on the same spot. It works from where each pick actually *is*, so hand-taught offsets on a carton's face survive. Picks the new gripper can't do come back as warnings. |
| **Assisted / physical grasp** | Both hold the part with a weld, so carries are stable. The weld's force and torque are measured every step (30 ms low-pass), against what the gripper can hold: vacuum force for pull-off, × friction for sliding, × pad size for peeling; or squeeze × friction on two fingers. **Physical** mode lets go when the load passes 100 %, and the report says why ("Carton tipped out: needed 6.5 N·m, the Vacuum cup holds 5.2 N·m"). Every run reports each carry's **peak grip load %** and which limit. |
| **Custom CAD gripper** | Inspector → "Custom gripper from CAD…": a wizard with a 3D preview of it hanging under the flange, tool direction (±X/Y/Z), units, type (vacuum / jaw / clamp), weight (estimated from volume), stroke and rated load, and a side view where you **click the TCP**. It becomes a Grippers tile (thumbnail included) and is mounted. A cell that uses one opens on another PC with a red stand-in. |
| **URScript** | `set_tcp` with the gripper's full TCP, `set_payload` with the gripper alone and with the gripper + part after each pick, and gripper-named I/O comments ("Robotiq 2F-85: close"). |
| **Claude** | 45 MCP tools (+3): `mount_gripper(gripper, robot, grasp_mode, tcp_*_mm, mass_kg)`, `get_gripper`, `import_gripper(path, type, axis, tcp_*_mm, mass_kg, stroke_mm, mount_on)`. `list_library` lists grippers with weight / stroke / rated load, `get_state` shows each robot's gripper, `run_program` reports grip loads and drops. Verified with a real MCP client, headless **and** live against the app. |
| Tests | 75 pass (+23 in `tests/test_grippers.py`): every gripper builds in both modes with TCP = kinematics; every gripper picks and places a suitable part in both modes (lands within 6 mm, load < 100 %); refusals; payload; swap + re-fit + undo; physical drop; legacy `tool_length`; URScript; custom CAD gripper by path; the API. The app self-test drops the 2F-85 on the robot, makes a custom gripper in the wizard (TCP clicked) and runs it in physical mode. |

**Lessons:**
1. Adhesion-based vacuum was fragile: one contact patch lets a carton pivot and peel off while the arm is teleported along its path. A **force-limited weld** is stable, deterministic, and still honest. It answers the real question, "is this gripper strong enough for this part at this speed?", and it gives a number to show.
2. The planned path's 20 ms samples give one-step acceleration spikes in the weld force, so the load must be filtered (30 ms here) or every carry reads as overloaded.
3. Read a robot's joint and actuator names **before** adding the gripper to its spec: finger joints and the 2F-85's linkage would otherwise be driven as arm joints.
4. Attaching Menagerie's 2F-85 warns about `impratio` / `cone`; set the child spec's options to the cell's before `attach`.
5. Re-fit from where a pick actually is, not from where the old gripper would have put it. A pick left behind by a gripper that couldn't do it otherwise gets shifted into thin air.

**Not yet / known limits:**
- Gripper geoms don't collide (as before: the weld holds, fingers are animated). A gripper sweeping through a neighbouring part isn't caught; the planner's carried-part check still is.
- Foam-pad zones are drawn and kept as separate pad bodies, but always switch together; zone-by-zone picking comes with multi-pick in Phase 5.
- Custom CAD grippers are one rigid mesh: a CAD jaw's fingers don't move.
- Grip capacity uses the part material's friction against the pad, and simple pad-size lever arms. Good for "comfortable / marginal / too weak", not a vendor sizing tool.
- The planner still doesn't check the arm itself against tables (Phase 2 limit). A short tool can sweep a part off a table that sits too close to the robot.


---

## 14. Phase 5 results (2026-11-11)

| Target | Result |
|---|---|
| **Conveyor, spawner, photo-eye** | One library item, the **conveyor** (2 m / 3 m / empty), carries all three. **Feed:** a part key, set by dropping a part tile on the belt; parts are pre-built in a pool parked under the floor and dropped at the entry whenever it is clear. **Belt:** a friction-limited drive, with **zero-pressure accumulation** (queued parts wait 30 mm apart, so nothing pushes on the pick), parts centred and squared like guide rails would. **Photo-eye:** at the end stop; robots wait above it until a part is there (20 s timeout, then a missed pick with the reason). |
| **Patterns** | `pallet_pattern.py`. **Column** (densest grid), **interlock** (best two-orientation layout whose even layer really bridges the seams: 7 / layer for 400×300 on EUR against 8 in column, 19 against 18 for 250×200), **pinwheel**, **custom**. Gap and overhang allowance. Stack order is farthest from the robot first, and each box **slides in from its open side**. Checks before running: overlaps, overhang > 30 mm, < 60 % support on the layer below, seams lining up, no gap. |
| **Wizard + drag-and-drop layer editor** | Pallet Inspector → "Palletize this pallet…", Program → "Palletize…" or the Palletize block. A top view of the layer: drag boxes (they snap to edges, neighbours and a 5 mm grid), double-click / R turns one, Delete removes it, "+ Box" adds one. Odd and even layers are edited separately ("same / turned 180° / mirrored"). Bad boxes turn red, and the numbers show the place order. Live summary: boxes, height, load, warnings. |
| **One Palletize card** | The planner expands it per box: above the end stop, wait for the photo-eye, pick, lift clear of the queue, above the box's spot, tuck in, release, retract. A box the robot can't do is **skipped with the reason** ("3 of 8 boxes can't be placed — Box 1: Out of reach — 200 mm too far"). Program mode shows the planned stack as ghost boxes (amber / red where there's a problem), the timeline has a tick per box, and Run mode counts boxes on the pallet. URScript writes every box out, with `get_standard_digital_in(0)` for the photo-eye and the slow last 80 mm as its own movel. |
| **Diagnostics after a run** | Per box: shifted / tipped / fell / dropped (nothing under it), with a fix ("isn't well supported by the layer below — use interlock or column, less overhang"). Also boxes placed, boxes per hour, time waiting for the conveyor, and parts fed. |
| **5-layer EUR interlock pallet** | 35 cartons (8 kg) from a conveyor onto a EUR pallet, with a UR20 and 4-cup vacuum: **35 / 35 placed, stable, no misses**, ~310 boxes/h at 70 % speed. In the app: 4 tile drops, the wizard, Write program. **From one prompt:** `add_conveyor`, `add_pallet`, `palletize(pattern="interlock", layers=5)`. |
| **≥ 1× real time** | MuJoCo 4 **sleeping** is on: settled boxes cost nothing until touched. A 35-box run simulates at 2.4–13× real time (1.3–2.9× without sleeping). Planning a 35-box card takes ~1.5 s cold, < 1 s warm (FK 2× faster, IK every 3rd sample of straight moves, repeated moves cached, free moves seeded from the previous box). |
| **Claude** | 49 MCP tools (+4): `add_conveyor`, `set_conveyor`, `palletize`, `preview_pallet`. `generate_pick_place(part=<conveyor id>)` picks "the next part it brings". `get_program` shows seconds per box and per-box problems; `run_program` gives the pallet report. |
| Tests | 87 pass (+12 in `tests/test_palletizing.py`): patterns + checks, feed / queue / photo-eye, palletize plans every box with one posture, a physics run where every box lands within 15 mm, a box hanging off the edge is reported, out-of-reach boxes are skipped, edit + undo + URScript, picking from a conveyor, Claude's tools. The app self-test drops a conveyor and a carton on it, uses the wizard (a box turned in the layer editor), runs 14 boxes (14 / 14, 3.4× real time) and screenshots it. |

**Lessons:**
1. A belt that drives parts by friction against a static belt geom can't move anything. The belt geom needs ~0 friction (with contact priority), and the "belt" is a friction-limited force towards belt speed.
2. An accumulating belt with full back-pressure pushes the whole queue's force into the part being picked. Zero-pressure accumulation fixed grip loads of 400 %+.
3. Parts that only exist during a run (the conveyor's queue) must still be **obstacles for the planner**. The lift height and the carried-part check now include the queue.
4. IK continuity alone flipped the arm into a "reach back over the shoulder" posture, sweeping the upper arm through the conveyor. Postures outside the normal shoulder band are now penalised and reported.
5. Park pooled bodies near the cell, not far away: the model extent sets the camera fit and the shadow map, which went jagged.
6. With MuJoCo sleeping on, a static body moved by editing keeps its cached pose until a forward pass with sleeping off; moved parts must be woken.

**Not yet / known limits:**
- **Multi-pick** (2 boxes per grip), slip sheets and label-out aren't in yet.
- The planner still doesn't check the arm against the cell (only the carried part). The posture rule and the per-box report catch the common cases.
- Picks come only from a conveyor's end stop (a fixed pick station is a conveyor with no belt run).
- A Palletize card plans every box (~1.5 s for 35); very tall or multi-pallet cells will make edits feel slower.
- Layouts are rectangles on a flat pallet; bags are treated as boxes for patterns.


---

## 15. Phase 6a results (2026-11-11): cameras + VLM planner + AI pick card

| Target | Result |
|---|---|
| **Cameras** | A new **camera** object: overhead (looks straight down from 2 m) or side (aims at the middle of the cell, or at any object you pick, and re-aims when things move), with height and field of view in the Inspector. A **wrist camera** is a tick box on the robot: it sits beside the gripper and looks along the tool. The Inspector shows each camera's live view, marked as the AI sees it. Cameras are looks only; the planner never treats them as obstacles. |
| **What the camera sees** | `vision.py`: MuJoCo's off-screen renderer gives colour, **depth** and **segmentation**, the same headless and inside the app. Every pixel maps to its cell object, and depth deprojects to a world point (checked: a can's top within 1 cm). **Set-of-marks:** blue numbers on visible parts, orange letters on places (pallets, tables, conveyors). Only what is actually visible gets a mark. |
| **Planners** | **Claude** (VLM, `claude-opus-5-5`): the marked image + the instruction, structured JSON output (part mark, place mark, reason), server-side refusal fallback, and every API failure turned into a plain reason. **Offline** (no network): colour, kind and name words, "left / right / front / back / nearest / farthest / biggest / smallest / heaviest", "the other table", names like "table 2". **Claude over MCP** is a planner too: it looks with `get_camera_image` and passes `part` / `target`. Answers are checked against what the camera saw, so a made-up mark is refused. |
| **AI pick card** | 🤖 "AI: pick the red can and put it on table 2". It stores the decision (part, place, a free spot on the place, reason, planner, camera) and is expanded at plan time into the normal six-move pick & place, so it is checked, timed, run and exported like one. Several AI picks onto one table get separate free spots. Ask again (re-look), Change…, undo. If the part is gone, the card says "press Ask again". |
| **Dialog** | Program → **AI pick…** or the AI pick block: type the instruction, choose the camera and planner, **Look & decide**. The marked image shows the choice outlined in green with the AI's reason; then Add to program. Without an API key it says how to set Claude up, and Auto falls back to the offline planner. |
| **Claude (MCP)** | 53 tools (+4): `add_camera`, `set_wrist_camera`, `get_camera_image` (returns the image and the mark legend), `ai_pick`. `set_object` gained `color_hex`. Verified with a real MCP client: camera, marks, an offline AI pick, an AI pick Claude decided itself, and the run. |
| Tests | 97 pass (+10 in `tests/test_ai_pick.py`): camera placement / aiming / naming, marks + depth, the offline planner on four instructions, its refusals, the **Claude planner with a fake client** (request shape: model, image, schema, fallback; refusal, bad mark and connection errors), three AI picks sharing a table run without knocks, undo, and the API. The app self-test drops a camera, checks its Inspector preview, uses the dialog and runs the card. |

**Not yet / known limits:**
- **The Claude planner hasn't been run against the live API.** There is no API key on this PC; it is tested with a fake client. Set `ANTHROPIC_API_KEY` (or `ant auth login`) and the dialog's Auto uses it.
- Decisions are made on the cell's **start state** (like every planned pick): a second card can't pick a part an earlier card moved. Deciding during the run from live images is Phase 6c (closed loop).
- The VLM chooses *which* part and *where*; the grasp itself is still the gripper's standard grasp. Grasp points from the image (depth deprojection is in place) come with Contact grasping in 6b.
- Each look takes ~0.1–0.7 s (renderer warm-up); a Claude call adds a few seconds.

## 16. Phase 6b results (2026-11-13): contact grasping, random scenes, expert demos, LeRobot datasets

| Target | Result |
|---|---|
| **Contact grasp mode** | A third grasp mode, **Contact**: nothing is welded. Finger pads collide with the part and squeeze at the gripper's rated force (force-limited actuators; slide fingers geared by a joint equality). Vacuum works by a **seal model**: rays from each cup's rim must all land flat on one part, foam pulls in proportion to how much of it is covered, and sacks leak. A grip that never takes hold is reported as **missed**; a part that slips on the way as **dropped**. All six grippers pick and place their parts on physics alone (peak loads 8–65 %). A 30 kg box pulls off a single cup, and a cup over an edge doesn't seal. |
| **Fixes on the way** (these affect every cell) | **Arm joints get armature**, so contact can't make a position-driven arm creep. **Arm links no longer collide with furniture.** They only touch movable parts: an upper arm passing 22 mm into a table made the solver shake the arm inside each step, which dragged friction-held parts out of the gripper, but only at some poses. Assisted mode hid it. **`Engine.reset` only switches off grip welds**; it used to disable the Robotiq's own linkage. Robotiq contact mode uses its pads only. `impratio = 10`, as Menagerie's 2F-85 asks. |
| **Scene randomiser** | `sim/scenes.py`. Templates are **Pick & place** (1–3 parts) and **Pick by colour** (3–5 parts, the named colour is always unique). Part families: cans + Robotiq, bottles + parallel jaw, boxes + vacuum cup, or mixed. A seed varies the number of parts, their poses, colours, sizes, mass and friction, where the tables stand, the table colour, the **lighting** (key / fill / ambient, key direction, tint — stored on the cell, so a saved scene looks the same), the table camera's position and field of view, and the place spot. The same template + seed always rebuilds the same scene. 28 of 30 random scenes run on physics alone; the other 2 are out of reach and are skipped. |
| **Expert demonstrations** | `sim/datasets.record`: the planner is the teacher, contact mode decides the outcome (success / missed / dropped / misplaced; failures kept as negatives by default). **Grasp noise** (σ mm) moves grasps off-centre for variety and real failures. Recorded at 5–30 fps: table camera + wrist camera RGB, `observation.state` = 6 joints + gripper closure (measured), `action` = the next joint target + the gripper command. **Worker processes** record in parallel (results kept in seed order). About 3–4 s per episode per process at 320×240, two cameras. |
| **Datasets** | **LeRobot v2.1** layout: `meta/info.json`, `episodes.jsonl`, `episodes_stats.jsonl`, `tasks.jsonl`, per-episode parquet, and per-camera **AV1** mp4 (SVT-AV1, yuv420p, as LeRobot writes). Tasks are the instructions. `next.reward` / `next.done` are filled in. Each episode also records seed, template, outcome, why, grasp offset and peak grip load. Recording into an existing name adds episodes (new seeds, indices carry on). Episodes can be deleted, with later ones re-indexed. Datasets live in `%APPDATA%/CellSim/datasets`. |
| **Train mode (UI)** | A new **Train** mode with a Data panel and two tabs. **Record:** scene, parts, number of episodes, "Save to", and More settings (first seed, grasp noise, fps, image size, processes, cameras, keep failures). **Preview scene** loads the next random scene into the 3D view (undoable; ▶ plays the teacher in place). **Record** runs in the background with a progress bar and outcome counts, and becomes **Stop** while running. **Datasets:** success rate per dataset, the episode list (✓ / ✗ and the instruction), a video player (Table / Wrist, scrub, play), what happened, Delete episode, Open folder. Checkboxes got a proper themed box and tick everywhere. |
| **Claude (MCP)** | 61 tools (+8): `list_scene_templates`, `load_random_scene` (undoable command `random_scene`), `generate_dataset` (background job, the same one the app shows), `dataset_job` (progress / stop), `list_datasets`, `get_dataset`, `look_at_episode` (a frame strip as an image), `delete_episode`. Verified with a real MCP stdio client: a scene runs, 3 episodes are recorded with 2 processes, the strip is returned, and undo works. |
| Tests | 117 pass (+8 in `test_grippers.py` for contact grasping, +11 in `tests/test_datasets.py`): reproducible scenes with a unique named colour, lighting in the model and the file, the undoable command, a regression for the arm/table shake at many poses, one recorded episode (action = next state, gripper closes and opens, video frame count), the LeRobot layout and indices, appending, keeping or dropping failures, delete + re-index, worker processes, and the API. The app self-test previews a scene, records 2 episodes through the panel with 2 processes, and browses them. |

**Not yet / known limits:**
- **Piles in a bin** and hand-taught demos (drag the tool) aren't templates yet; scenes are parts spread on a table.
- The teacher's grasp is the gripper's standard grasp (plus optional noise). A physics-verified **grasp sampler** that tries several grasps per part and keeps the ones that hold is still to come.
- In contact mode the runner still uses its geometric pre-check to choose which part a grip is on (physics then decides if it holds).
- LeRobot **v2.1**, not v3.0: LeRobot's own converter upgrades it. Loading with LeRobot itself hasn't been tried on this PC; the layout follows the v2.1 spec.
- Dataset files aren't part of the cell undo stack. Deleting an episode asks first and can't be undone.
- Next, **6c**: train a grasp network / ACT on these datasets in a separate PyTorch worker, evaluate on held-out seeds, and run the model from an AI pick card.

## 17. Phase 6c results (2026-11-16): training environment, models, evaluation

| Target | Result |
|---|---|
| **Training environment** | A separate `.venv-train` (Python + PyTorch 2.11 + CUDA 12.8, set up by `scripts/setup_training.py`) runs every training, evaluation and inference job as a **worker process** (`cellsim/train/worker.py`) that talks JSON lines. The app stays on Python 3.14 without PyTorch. One GPU job at a time; the app and Claude watch the same job. |
| **Pick-point model** (grasp network tier) | `PickPointNet`: ResNet-18 to stride 16, the instruction as a bag of words that modulates the features (FiLM), a heat map over the image; the answer is the peak, refined to sub-cell accuracy. Trained on the table-camera frames before the grasp, with shift + colour jitter. **`colour-cans-pickpoint`**: 270 training episodes, 12 min on the RTX 2060 (0.65 GB), validation error 2.8 px median, 93 % within 8 px. |
| **Closed-loop evaluation** | `sim/rollout.py` runs a model in **unseen** random scenes (seeds from 100000) with contact grasping and judges it like a recorded episode (success / missed / dropped / misplaced / wrong part / timeout). **Pick-point model: 98 % (49 / 50)** "pick the {colour} can" scenes, 2.6 s per scene; the one failure picked the wrong can. Failure videos are kept. |
| **AI pick card with a model** | The AI pick planner `model:<name>` keeps a trained pick-point model loaded in a serve worker: it points at the part, the words still say where it goes. Choosing an ACT model there is refused with a plain reason (it drives the arm itself). |
| **Visuomotor policy (ACT)** | `ActPolicy`: ResNet-18 features from the table and wrist cameras, joints + gripper and the instruction through a transformer; one query per future frame predicts 20 actions; temporal ensembling and a speed limit in the rollout. **`colour-cans-act`** (301 episodes, 6 954 steps, 104 min): **0 / 20** unseen scenes, every one a timeout. Validation loss stalled at 0.17 from step 4 000 while training loss kept falling. The trace shows why: it mostly copies the current joints (the shoulder never goes down to the can). **`colour-cans-act2`**: all 1 001 episodes, joint noise 0.05 rad and the joints hidden in 30 % of samples so it has to use the cameras; stopped at step 15 397 (118 min) once validation loss had sat at about 0.25–0.29 since step 4 000 (training loss 0.08). **Also 0 / 20**, all timeouts: hiding the joints didn't make it act on the cameras. |
| **Train mode (UI)** | Train tab (dataset, model kind, steps, live loss curve, GPU, stop keeps the model so far) and Evaluate tab (scenes, success rate, outcome counts, per-scene detail, failure videos). |
| **Claude (MCP)** | +6 tools: `train_model`, `model_job`, `evaluate_model`, `list_models`, `get_model`, `delete_model`. |
| **Datasets** | `colour-cans` grew to **1 001** pick-by-colour episodes (all successes) for the policy. A model card now records the template and parts its episodes really are: a dataset's metadata kept the first recording's template, which would have evaluated a model on the wrong task. |

**Not yet / known limits:**
- **The ≥ 80 % policy target isn't met.** The pick-point route meets it (98 %); an end-to-end ACT policy doesn't yet. v2 (above) didn't help either. Next options: more varied data (grasp noise, recovery demos), delta actions, a CVAE, or Diffusion Policy.
- SmolVLA and cloud VLA fine-tuning are 6d.
- Bin piles are still not a template for pick-and-place. Depalletizing (§18) covers knocked-over stacks.

## 18. Phase 6e (added 2026-11-16): depalletizing that recovers when the stack is knocked over

**Goal:** the robot clears a box stack onto an outfeed conveyor, and when the stack gets knocked over partway, it carries on. Either it sends the fallen boxes on (**keep going**), or it puts the ones lying flat back on the stack first (**restack**). The choice is a setting on the card.

**Design (agreed):** not one end-to-end policy (ACT can't yet do a single pick, §17). Instead:
1. **Closed loop:** before every pick the robot **looks** at the cell as it is now, chooses one box and a spot on whichever face points up, plans that one pick from the live state, does it, and looks again. A stack that fell is just a messier scene at the next look, so recovery needs nothing special.
2. **The learned part is perception:** a pick-point model (the same network as §17) points at the next box in the overhead camera image; **depth** gives the 3-D spot and a plane fit gives the face's normal. The planner moves, and contact grasping (vacuum seal model) decides if the cup holds.
3. **The teacher** knows where every box is. It takes the highest box whose up face is free, tries the face centre, then off-centre spots, and only picks what it can also lift and put down. A box that failed twice is left alone until it moves.

| Piece | What it is |
|---|---|
| **Scene** (`sim/depal.py`, template `depalletize`) | A UR20 on a low pedestal with a vacuum cup (contact mode), a EUR pallet 2–3 layers high (column or interlock), **one box size per scene** (320–450 × 240–320 × 160–260 mm, 3–10 kg, varied per seed), an outfeed conveyor, an overhead camera, random lighting, and a **knock**: none, a bump (top layer) or a topple (upper layers onto the pallet and the floor). It happens before the first pick or partway through, sideways to the robot (shoved away from the arm, a box is out of reach for good). |
| **Outfeed** | New library item **Outfeed conveyor** (`sink`): boxes that reach its end are taken out of the cell. Conveyors now carry parts lying on a side too: what rests on a belt is judged by a part's lowest corner. |
| **Depalletize card** | One program card: pallet, outfeed, mode (keep going / restack fallen boxes), who decides (teacher or `model:<name>`). It is checked when planned (boxes of one size, a vacuum gripper, a camera for a model). In **Run** mode it plays live, at wall-clock speed. The Run bar shows what it's doing ("Box 7 to the outfeed"), boxes cleared / restacked and failed picks, and has a **💥 Knock over** button. `random_scene` / Preview builds a ready cell with the card. |
| **Recording** | `generate_dataset(template="depalletize")` records episodes like any other (LeRobot, the overhead camera at 5 fps). Each pick is a **look** label: the frame, where the cup went in the image, the face normal, and what physics made of it. Picks that worked are training samples for the pick-point model. An episode stops after 10 picks, since clearing the rest of a big stack adds little. |
| **Evaluation** | `rollout.run_depal`: a trained model clears unseen scenes closed loop (knocks included). Success = every box the arm can reach went to the outfeed (or back on the stack); also reported: pick success rate and boxes cleared. Shown in the Evaluate tab. |
| **Claude (MCP)** | +3 tools: `depalletize` (add / change the card), `knock_stack` (speed, direction, from which layer), `depal_status`; `run_program` runs the card headless; `load_random_scene(template="depalletize")`. 70 tools. |

**Results: the model (2026-11-17).** **`depal-pickpoint`** was trained on the `depal` dataset: 212 episodes, 156 of them reaching the 10-pick cap with every pick good; the 44 that ended early still give their good picks. That's 4 000 steps at 320 × 240. On held-out frames it points a median 3.4 px from the teacher's spot, with 70 % within 8 px. It was evaluated on 20 unseen scenes (seeds 100000–100019). The seed sets the mode, a mix of keep going and restack, and the knock: none, a bump or a topple.

| | Scenes cleared | Picks that worked | Boxes cleared |
|---|---|---|---|
| Model, cup exactly where the network points | 8 / 20 (40 %) | 72 % | 181 / 329 |
| **Model + face centre** (the default) | **16 / 20 (80 %)** | **93 %** | **275 / 329** |
| Teacher (knows every box) | 16 / 20 (80 %) | 94 % | 270 / 329 |

- **Why the first row is low.** The network nearly always picks the same box as the teacher. But a spot a few centimetres off puts the 76 mm cup near the box's edge, and heavy boxes (up to 10 kg) slip. The teacher holds the same box 5 cm off-centre, so the failures come from the spot near the edge, not from the offset itself.
- **The fix (`face_centre`).** The network says *which* box. The segmentation and depth images give that box's visible face: the pixels of the same object on the plane through the network's spot. The cup goes to the middle of that face. A real cell would use an instance-segmentation step for this.
- **That meets the ≥ 80 % target on unseen scenes,** on a long-horizon task with knocks, as well as the teacher does.
- **All 4 model failures are restack scenes.**
  - 3 of them beat the teacher as well: the upper layers topple before the first pick and jam, tilted.
  - Two ended with "Below the floor": the network pointed at a spot the arm can't reach.
  - The teacher failed one scene the model cleared.

**Results with the teacher before the model:**
- A neat 12-box stack is cleared 12 / 12 with no failed picks.
- A toppled 12-box stack, keep going: 12 / 12 cleared, no failed picks.
- A toppled 18-box stack, restack: 17 / 18 cleared, 3 boxes put back on the stack; the 18th lies where the teacher had given up on it.
- Live in the app: a knock mid-run, and it carries on.
- 9 tests (`tests/test_depal.py`). The model chooser test also checks the face centre.
- Three bugs found on the way:
  - The pick-point network's peak refinement crashed when the peak was on the right or bottom edge of the heat map. The colour-cans model never pointed there.
  - The first outfeed position overlapped the pallet's near corner, so lifted boxes hit it (they looked like slips).
  - A belt only moved parts standing upright.

**Not yet / known limits:**
- **A box lying on its side** goes to the outfeed even in restack mode: one cup can't stand it up.
- **Tilted faces** steeper than 40° aren't picked; boxes leaning on each other can fail to seal.
- Boxes **out of reach** (shoved far, or tight against the pedestal) are left and reported.
- With a model, *which* box and *where* come from the camera. *Where a restacked box goes* still comes from the cell's state (a real cell tracks its pattern).
- The arm itself isn't checked against boxes when planning (contact physics shows any knock).

## 19. Phase 6f (added 2026-11-24): picking parts that move — off a belt, falling, thrown

**Goal:** the robot picks a part that is **moving**: riding a running belt at whatever angle it landed, dropping out of a chute, or thrown across the cell. The camera is **static**. The robot must work out each part's **position, orientation, velocity and spin** from the camera alone, intercept it within the arm's real limits, and let **MuJoCo contact physics** decide whether it holds.

**Design** (`sim/tracking.py`):
1. **Perception, depth only.** A static overhead depth camera (30 fps over a belt, 60 fps for flight), with Gaussian depth noise (1.5 mm) and 20 ms latency. The empty cell is the background. The robot is masked out using its own known pose (self-filtering, as real cells do). Whatever stands out by more than 10 mm becomes a blob, deprojected into 3-D points.
   - The **top face** is found by RANSAC: the plane facing up that most upper points lie on. This leaves out the side-face strips an off-axis camera also sees.
   - In the face's plane, a **minimum-area rectangle** gives the centre and yaw. A **corner test** tells boxes from cylinders: a circle leaves its square's corners empty.
   - The **product** comes from the cell's catalogue (the line knows its SKUs), matched on footprint and shape. That gives the height, hence the centre.
   - A small face's tilt is mostly noise, so the fitted normal is trusted only as far as the face is large enough.
   - The simulator's truth is **only used to score** the estimates.
2. **Tracking.** A Kalman filter per part for position and velocity: **ballistic** (known g) in the air, constant velocity when resting on a support (floor, table or belt, each only over its own footprint). A second filter holds yaw and spin, wrapped at the product's symmetry (180°, 90° for square, none for a cylinder). The product is a majority vote over frames. A track is "locked on" after 5 frames with σ < 6 mm and < 80 mm/s.
3. **Interception.** The arm is a **servo**: inverse kinematics of the moving target every 8 ms, a joint controller limited to the UR's joint speeds, and 15–30 rad/s² acceleration. Ordinary moves are synchronised trapezoidal `movej`s.
   - **Belt:** pick the most downstream part. Find the earliest time the arm can be above it inside the pick window. Wait there, then **ride along** (conveyor tracking), come down with the jaw turned to the predicted yaw, close, and lift off while still moving. Place it squared on the table.
   - **In the air:** search the predicted path for the highest catch height the arm can reach in time, re-aimed at every new frame. Wait there with the **Catch gripper** facing back along the incoming velocity, like a **glove** (straight up for a drop, at most 45° over for a throw).
     - The jaw is turned to the part's predicted yaw at the catch: across a box's short side, across a cylinder's line of flight. The tilt is reduced until the box fits the opening.
     - In the last 0.22 s the arm **moves with the part** (45 % of its speed) to soften the catch. The jaw closes when its **through-beam sensor** breaks.
     - Then the arm brakes, turns the part over, and sets it down squared. Its place in the jaw is taken from the gripper's geometry: on the palm.
4. **The Catch gripper** (`catch_jaw`, new): a fast pneumatic parallel jaw (0–160 mm, about 35 ms to close, 220 N) with 110 mm pads and a **foam palm** the part lands on. It catches from below and picks from above.
5. **Free-running belt** (`conveyor.params["free"]`, new): no end stop, no guides squaring or centring the parts, no accumulation. Parts keep their angle and offset. What nobody picks runs off the end into the reject bin (taken away, reported missed).

| Piece | What it is |
|---|---|
| **Scene** (template `moving`, family `belt` / `fall` / `throw` / `mixed`) | A UR10e on a low pedestal; the jaw (belt) or the Catch gripper (air); a place table; a part buffer; the tracking camera; random lighting; a 3-product catalogue (a box, a can, a square block, sizes varied per seed); 6–8 parts with a launch schedule paced to the robot's cycle. Belt 0.15–0.32 m/s with random angle and offset; drops from 2.3–2.5 m, some tossed up first, spinning up to 4 rad/s; throws from 2.35 m away with a flight of 0.75–0.95 s. |
| **Card** (`track_pick`, 🎯) | One card runs it all, live in Run mode (the Run bar shows what the robot is doing, parts placed, parts tracked and parts not caught). It is checked when planned: a jaw gripper, the Catch gripper for parts in the air, a free-running belt, parts that fit the jaw. |
| **Claude (MCP)** | `load_random_scene(template='moving', family=…)`, `run_program`, and new `moving_status`: what the robot believes about each tracked part right now (position, velocity, yaw, spin, in flight, locked on). After a run, every part's outcome and the estimate errors against the truth. 71 tools. |
| **Evaluation** | `scripts/track_eval.py --motion … --seeds … [--video]`: per-seed JSON (outcome per part with the reason, estimate errors at commit and at grasp, tracking error statistics) and an mp4 (side view, status line, depth-foreground inset with the tracks). `scripts/track_frames.py` pulls stills. |
| **Monitoring** | An independent monitor agent ran the scenes with video, looked at the frames and reported problems while this was built (see results). |

**Bugs found on the way** (they affect other parts of the app too):
- The Catch gripper first had **no fingers**: `add_gripper` only built slide fingers for `jaw` and `clamp`, so it fell through to a vacuum cup.
- **MuJoCo sleeping:** writing the state of a sleeping body is lost. On waking, MuJoCo restored a stale velocity, so a can launched with a gentle spin came out tumbling at 12 rad/s. Launched parts now never sleep.
- **Half-pixel offset** in deprojection: 2–3 mm of bias. (`vision.Frame.deproject` still has it.)
- A **min-jerk profile** timed like a trapezoid is 1.9× over the speed limit at its peak. The servo saturated and moves dragged on; a UR-style trapezoid fixed it.

**Results (2026-11-25).** 6 unseen seeds per motion, judged at the **end** of each run: a part counts only if it stands upright on the table then.

| | Placed | Estimate error when the robot commits (median) | Main failures |
|---|---|---|---|
| **Belt** (0.15–0.32 m/s, random angle) | **40 / 48 (83 %)** | 2.2 mm; yaw ≈ 0.3° | 3 "never in the jaw", 3 slipped, 1 not held, 1 left the window while the robot was busy |
| **Falling** (from 2.3–2.5 m, spinning) | **25 / 36 (69 %)** | 1.2 mm, 12 mm/s | 6 knocked over later (cause still open), 2 too far off for the arm in time |
| **Thrown** (~1.6 m, 0.75–0.95 s flight) | **17 / 36 (47 %)** | 7.5 mm, 25 mm/s | 8 not standing when set down (cans caught in a tilted glove), 5 slipped, 2 knocked over |

- The squared placements are within 1.5° on the belt.
- Over whole flights, tracking is about 2–6 mm and 2–30 mm/s; yaw is under 1°; spin is within 1–18°/s.
- A simulated run takes about 1–2× real time on an idle machine.

**What the monitor agent found and how each was fixed:**
- The catch gripper had no fingers: it was built as a vacuum cup.
- Parts were ripped out by the table edge during the flip after a catch. Fixed by rising to 0.40 m above the table first.
- The returning wrist swept parts off the table. Fixed by retreating high before turning over.
- The arm reached over parts already standing there. Fixed by filling spots farthest-first, and only spots the arm can reach.
- Fingers went into the table and belt. Fixed with more clearance and by opening only 25 mm to let go.
- A can was taken for a square block on the belt. Fixed by using the height above the belt.
- Several scoring bugs: outcomes were overwritten, "placed" was given to parts lying on their side, and reasons were stale.

**Known limits / next:**
- Thrown cans caught in a tilted glove are held tilted and often fall over when set down. Tilting the place pose to stand them upright was tried and caused unreachable poses. A re-grip station or placing into a tote would fix it.
- Caught parts are placed upside down: they're caught from below and flipped.
- Belt cans are sometimes knocked by the jaw. A slower final approach, or a slimmer jaw, would help.
- The UR10e model caps every joint at 120°/s; the real wrists do 180°/s. Catches are limited by wrist turn time.
- `vision.Frame.deproject` still has the half-pixel offset.
- Not yet: training a perception model on these scenes (perception is classical: RANSAC + Kalman), a rotary table, tumbling parts.

**Also fixed on the way:** `depal.Live.tick` and `tracking.Live.tick` could stall forever when asked for the last few ms (`run_program` hung).

**Rolling parts set by hand (2026-12-08).** `tracking.build(roll_speed=, roll_decel=, roll_distance=)` (also `load_random_scene`, the `random_scene` command and `track_eval.py --roll-speed/--roll-decel/--roll-distance`) replaces the random launch of the roll motion. Values are speed in m/s (0.05–3), deceleration in m/s² on a level table (0.02–2) and distance in m (0.2–3). Give at most two: v² = 2·a·d fixes the third. The deceleration is turned into each part's rolling resistance (`roll_mu_for`), so the robot still has to estimate it. With a tilted table, a deceleration too weak to hold the ball on the slope is refused. Left unset, the scene and its random draws are as before.
On the card: a rolling card has **Speed / Slowing / Distance** fields under "How they're rolled in". Blank means random. With two set, the third shows the worked-out value greyed out; typing a third lets go of the one edited longest ago. The command `set_roll_launch` (MCP tool `set_roll_launch`, undoable, rebuilds the physics) draws the card's scene again from its seed with the new values, so only speed and slowing change. It refuses if the card's parts were changed since.
