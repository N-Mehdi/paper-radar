"""Trial of kaggle/gen_pairs on Kaggle (GPU T4 x2): one chunk of 5,000 papers, no A2.

It clones paper-radar from GitHub (main), loads kaggle/gen_pairs/gen_pairs.py from the clone
and runs it with TRAINING_CHUNK_LIMIT = 1 and RUN_A2 = False, so the code is the one of the
full run. The output (/kaggle/working/gen_pairs) is attached to the full run, which reuses
the finished chunk instead of generating it again.
"""

import importlib.util
import subprocess
import tempfile
from pathlib import Path

REPO = "https://github.com/N-Mehdi/paper-radar.git"


def main():
    clone_dir = Path(tempfile.mkdtemp()) / "paper-radar"
    subprocess.run(["git", "clone", "--depth", "1", REPO, str(clone_dir)], check=True)
    path = clone_dir / "kaggle" / "gen_pairs" / "gen_pairs.py"
    spec = importlib.util.spec_from_file_location("gen_pairs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.TRAINING_CHUNK_LIMIT = 1
    module.RUN_A2 = False
    module.main()


if __name__ == "__main__":
    main()
