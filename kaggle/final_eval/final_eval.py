"""Final measure of phase 7 on Kaggle (one T4): SCIDOCS and LitSearch, final model and base.

The script clones paper-radar from GitHub (main), finds the retained model of the source 2
pilot in the attached output of the kernel paper-radar-train-pilot-source2, and runs
paper_radar.eval.final_eval.run_all: both benchmarks are downloaded from the Hub at pinned
commits and checked by sha256, then encoded and ranked by both models. Outputs in
/kaggle/working/final_eval: runs.json (top 100 document ids per query, no text) and
manifest.json, written last.
"""

import glob
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = "https://github.com/N-Mehdi/paper-radar.git"
OUTPUT_DIR = Path("/kaggle/working/final_eval")


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def clone_repository():
    clone_dir = Path(tempfile.mkdtemp()) / "paper-radar"
    subprocess.run(["git", "clone", "--depth", "1", REPO, str(clone_dir)], check=True)
    sys.path.insert(0, str(clone_dir / "src"))
    commit = subprocess.run(
        ["git", "-C", str(clone_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return clone_dir, commit


def final_model_dir():
    pattern = "/kaggle/input/**/train_pilot/source2/best/model.safetensors"
    matches = glob.glob(pattern, recursive=True)
    if len(matches) != 1:
        raise RuntimeError(f"expected one final model, found {matches}")
    return Path(matches[0]).parent


def main():
    import torch

    _clone_dir, commit = clone_repository()
    if not torch.cuda.is_available():
        raise RuntimeError("no GPU")
    from importlib.metadata import version

    from paper_radar.embed import shards
    from paper_radar.eval import final_eval

    manifest = final_eval.run_all(final_model_dir(), OUTPUT_DIR, "cuda:0", Path(tempfile.mkdtemp()))
    manifest["commit"] = commit
    manifest["device"] = torch.cuda.get_device_name(0)
    manifest["max_allocated_mib"] = round(torch.cuda.max_memory_allocated(0) / 2**20)
    manifest["versions"] = {"torch": version("torch"), "transformers": version("transformers")}
    shards.write_manifest(OUTPUT_DIR / final_eval.MANIFEST_FILE, manifest)
    log(manifest)


if __name__ == "__main__":
    main()
