"""
Install the training environment ``.venv-train`` (Phase 6c): PyTorch with CUDA plus what the
simulator core needs to evaluate models (MuJoCo, numpy, Pillow, pyarrow, PyAV). The app stays
light; it starts training / evaluation / inference in this environment as worker processes.

    .venv/Scripts/python.exe scripts/setup_training.py [--cpu]

About 3 GB to download. ``--cpu`` installs the CPU-only PyTorch (no NVIDIA GPU; training is slow).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv-train"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"     # CUDA 12.8 builds (RTX 20xx and newer)
CORE = ["mujoco==4.0.0", "numpy==2.5.4", "pillow==13.0.0", "pyarrow==26.0.1", "av==19.0.2"]


def run(*cmd) -> None:
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True)


def main() -> None:
    py = VENV / "Scripts" / "python.exe" if sys.platform == "win32" else VENV / "bin" / "python"
    if not py.exists():
        run(sys.executable, "-m", "venv", VENV)
    run(py, "-m", "pip", "install", "--upgrade", "pip")
    torch = ["torch", "torchvision"]
    if "--cpu" in sys.argv:
        run(py, "-m", "pip", "install", *torch)
    else:
        run(py, "-m", "pip", "install", *torch, "--index-url", TORCH_INDEX)
    run(py, "-m", "pip", "install", *CORE)
    run(py, "-c", "import torch; print('PyTorch', torch.__version__, '| CUDA:', torch.cuda.is_available(), "
                  "torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')")


if __name__ == "__main__":
    main()
