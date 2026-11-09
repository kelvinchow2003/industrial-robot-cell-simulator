"""
Export a cell for the browser.

The compiled MuJoCo model is saved as a binary ``.mjb`` (meshes included) so
the browser loads *exactly* the model the desktop simulated — no XML or mesh
path re-resolution. ``.mjb`` is tied to the MuJoCo version, so the page pins
the same ``@mujoco/mujoco`` version as the Python package.

    python -m cellsim.export.web_bundle [cell.cell] [--out web/spike]
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import mujoco

from ..session import Session
from ..sim.cell import Cell


def export_bundle(session: Session, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    eng = session.engine
    eng.reset()
    # mj_saveModel wants a path; write via a temp file to keep it portable.
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "cell.mjb"
        mujoco.mj_saveModel(eng.model, str(tmp), None)
        (out / "cell.mjb").write_bytes(tmp.read_bytes())
    init = {
        "mujoco_version": mujoco.__version__,
        "cell": session.cell.name,
        "qpos": eng.data.qpos.tolist(),
        "ctrl": eng.data.ctrl.tolist(),
        "robots": list(eng.info.robot_joints),
    }
    (out / "init.json").write_text(json.dumps(init), encoding="utf-8")
    return {"dir": str(out), "mjb_bytes": (out / "cell.mjb").stat().st_size}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cell", nargs="?")
    ap.add_argument("--out", default="web/spike")
    a = ap.parse_args()
    if a.cell:
        cell = Cell.load(a.cell)
    else:
        from ..app import demo_cell
        cell = demo_cell()
    print(export_bundle(Session(cell), a.out))


if __name__ == "__main__":
    main()
