"""Pilot fine-tuning, source 1 (titles as queries), on Kaggle (GPU T4 x2).

It clones paper-radar from GitHub (main), loads kaggle/train_pilot/train_pilot.py from the
clone and runs it with SOURCE = "source1", so both sources run the same code.
"""

import importlib.util
import subprocess
import tempfile
from pathlib import Path

REPO = "https://github.com/N-Mehdi/paper-radar.git"


def main():
    clone_dir = Path(tempfile.mkdtemp()) / "paper-radar"
    subprocess.run(["git", "clone", "--depth", "1", REPO, str(clone_dir)], check=True)
    path = clone_dir / "kaggle" / "train_pilot" / "train_pilot.py"
    spec = importlib.util.spec_from_file_location("train_pilot", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.SOURCE = "source1"
    module.main()


if __name__ == "__main__":
    main()
