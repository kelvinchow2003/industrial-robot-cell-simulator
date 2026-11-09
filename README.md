# Industrial Robot Cell Simulator

A MuJoCo-based simulator for building UR robot cells for sales demos. The full
plan is in [PLAN.md](PLAN.md). **Status: Phase 1 (robots + Build mode) done.**

## Setup (Windows, Python 3.14)

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

The robot models in `assets/robots/` (UR3e, UR5e, UR10e, UR16e, UR20, UR30) and
the library thumbnails are committed. To regenerate them from UR's meshes (as kept
in the UR GUI Simulator repo):

```bash
.venv/Scripts/python.exe scripts/build_ur_mjcf.py --src "<UR GUI Simulator>/assets"
.venv/Scripts/python.exe scripts/build_thumbnails.py
```

## Run

| What | Command |
|---|---|
| Desktop app | `.venv/Scripts/python.exe -m cellsim.app [file.cell]` |
| …with Claude connected at start (or click the Claude pill) | `.venv/Scripts/python.exe -m cellsim.app --api` |
| Scripted self-test (drag & drop build, modes, screenshots) | `.venv/Scripts/python.exe -m cellsim.app --selftest out_dir` |
| Tests | `.venv/Scripts/python.exe -m pytest -q` |
| Export a cell for the browser | `.venv/Scripts/python.exe -m cellsim.export.web_bundle` |
| Serve browser spike + UI mockups | `.venv/Scripts/python.exe -m http.server 8710 --directory web` then open `/spike/` and `/mockups/` |
| MCP end-to-end check | `.venv/Scripts/python.exe scripts/mcp_smoke.py out_dir` |

Build mode: drag a tile from the library into the scene (it lands on whatever is
under it — pedestal, table, pallet or floor — with a live preview; Alt = no
snapping), or double-click a tile. Drag objects to move them (things on top come
along), R / Shift+R rotate 90°, Ctrl+D duplicate, Delete, F frame, Ctrl+Z / Ctrl+Y.
Orbit by dragging empty space, right-drag to pan, wheel to zoom. Space plays,
F5 presents, Esc leaves Present.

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
undoable. Otherwise the tools run the same engine headless.

## Layout

```
cellsim/
  core/     UR kinematics + models (ported from UR GUI Simulator)
  sim/      cell.py (data model) · commands.py (every action, undo/redo)
            snapping.py (placement rules) · scene_builder.py (Cell → MuJoCo)
            engine.py · library.py (robots + library items)
  session.py   Cell + commands + engine, shared by app and headless
  api/      dispatch.py (one method table) · server.py (localhost WebSocket)
            backends.py (app vs headless)
  ui/       viewport.py (3D view, drag & drop, snapping overlays) · library_panel.py
            inspector.py · theme.py
  export/   web_bundle.py (.mjb + init.json for the browser)
  app.py    desktop entry point
mcp_server.py   MCP tools for Claude (mm / deg / kg)
web/spike/      MuJoCo WebAssembly + three.js browser spike
web/mockups/    clickable UI mockup of the four modes (for sign-off)
```
