"""Pilot fine-tuning of phase 7b on Kaggle (GPU T4 x2), one run per source of queries.

The script clones paper-radar from GitHub (main), installs the pinned training packages,
checks the sha256 of the frozen pairs (version 2, input dataset paper-radar-pairs-v2), writes
the training pairs and the validation sets (corpus from the input paper-radar-corpus), then
starts paper_radar.finetune.pilot_train with torchrun, one process per GPU. SOURCE is set by
the kernels kaggle/train_pilot_source1 and kaggle/train_pilot_source2, which load this file.
kaggle/train_final loads it with FINAL = True for the last run (7d): pairs of source 2 with
the frozen hard negatives (output of the kernel paper-radar-mine-negatives), one pass,
validation A2 and A only, outputs in /kaggle/working/train_pilot/final.

Outputs in /kaggle/working/train_pilot/<source>: best/ (retained model), history.json,
base_scores.json, best_scores.json, run_state.json and manifest.json with settings,
versions, GPU memory and time by stage, and the sha256 of every file. checkpoints/ holds the
last trainer checkpoint while the run is incomplete; it is deleted once the run is complete.

To resume after a stop, attach the output of the same kernel as an input and run it again:
the checkpoint, the history and the best model are copied and training goes on from there.
"""

import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = "https://github.com/N-Mehdi/paper-radar.git"
OUTPUT_ROOT = Path("/kaggle/working/train_pilot")
# Set by the wrapper kernels: "source1" (titles) or "source2" (generated queries).
SOURCE = None
# Set by kaggle/train_final: the last run with hard negatives.
FINAL = False
# Kaggle stops a session at 12 hours; training stops at an evaluation that would end later.
TRAINING_HOURS = 11.0
MONITOR_SECONDS = 2.0


class GpuMonitor(threading.Thread):
    """Peak memory used on each GPU (nvidia-smi, every 2 s), by stage, and time per stage."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stage = "setup"
        self.peaks = {}
        self.seconds = {}
        self.stage_started = time.time()
        self.lock = threading.Lock()

    def set_stage(self, stage):
        with self.lock:
            now = time.time()
            self.seconds[self.stage] = self.seconds.get(self.stage, 0.0) + now - self.stage_started
            self.stage = stage
            self.stage_started = now

    def run(self):
        while True:
            query = ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"]
            try:
                text = subprocess.run(query, capture_output=True, text=True, timeout=30).stdout
            except (OSError, subprocess.SubprocessError):
                # The measure is a report, never a reason to stop the run.
                return
            with self.lock:
                peaks = self.peaks.setdefault(self.stage, {})
                for line in text.strip().splitlines():
                    index, used = line.split(",")
                    key = f"cuda:{index.strip()}"
                    peaks[key] = max(peaks.get(key, 0), int(used))
            time.sleep(MONITOR_SECONDS)

    def report(self):
        self.set_stage("done")
        with self.lock:
            rounded = {}
            for stage, value in self.seconds.items():
                rounded[stage] = round(value, 1)
            return {"peak_memory_used_mib": dict(self.peaks), "stage_seconds": rounded}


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


def find_one(pattern):
    matches = glob.glob(pattern, recursive=True)
    if len(matches) != 1:
        raise RuntimeError(f"expected one match for {pattern}, found {matches}")
    return Path(matches[0])


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def install_packages():
    from paper_radar.finetune import pilot

    pins = []
    for name, version in pilot.PACKAGES.items():
        pins.append(f"{name}=={version}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pins], check=True)


def package_versions():
    from importlib.metadata import version

    found = {}
    names = ["torch", "transformers", "accelerate", "datasets", "sentence-transformers"]
    for name in names:
        found[name] = version(name)
    return found


def run_name():
    return "final" if FINAL else SOURCE


def copy_previous_run(output_dir):
    """Checkpoint, history and best model of a previous run of this kernel, if attached."""
    copied = []
    pattern = f"/kaggle/input/**/train_pilot/{run_name()}/run_state.json"
    for state_path in sorted(glob.glob(pattern, recursive=True)):
        source_dir = Path(state_path).parent
        for path in sorted(source_dir.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(source_dir)
            if relative.parts[0] not in ("checkpoints", "best") and len(relative.parts) > 1:
                continue
            target = output_dir / relative
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                copied.append(str(relative))
    return copied


def gpu_total():
    query = ["nvidia-smi", "--query-gpu=index,memory.total", "--format=csv,noheader,nounits"]
    totals = {}
    for line in subprocess.run(query, capture_output=True, text=True).stdout.strip().splitlines():
        index, total = line.split(",")
        totals[f"cuda:{index.strip()}"] = int(total)
    return totals


def output_files(output_dir):
    """sha256 and size of every output file except the trainer checkpoint."""
    files = {}
    for path in sorted(output_dir.rglob("*")):
        relative = path.relative_to(output_dir)
        if not path.is_file() or relative.parts[0] == "checkpoints" or path.name == "manifest.json":
            continue
        files[str(relative)] = {"sha256": file_sha256(path), "bytes": path.stat().st_size}
    return files


def main():
    global SOURCE
    started = time.time()
    if FINAL:
        SOURCE = "source2"
    if SOURCE not in ("source1", "source2"):
        raise RuntimeError("SOURCE must be set by the wrapper kernel")
    clone_dir, commit = clone_repository()
    import torch

    if torch.cuda.device_count() < 2:
        raise RuntimeError("expected 2 GPUs")
    monitor = GpuMonitor()
    monitor.start()
    install_packages()
    from paper_radar.finetune import pilot, pilot_train

    output_dir = OUTPUT_ROOT / run_name()
    output_dir.mkdir(parents=True, exist_ok=True)
    copied = copy_previous_run(output_dir)
    pairs_path = find_one(f"/kaggle/input/**/{pilot.SOURCES[SOURCE]}")
    a2_path = find_one(f"/kaggle/input/**/{pilot.A2_FILE}")
    inputs = {}
    for path in (pairs_path, a2_path):
        digest = file_sha256(path)
        expected = pilot.FROZEN_SHA256.get(path.name)
        if digest != expected:
            raise RuntimeError(f"{path.name}: sha256 {digest}, expected {expected}")
        inputs[path.name] = digest
    corpus = find_one("/kaggle/input/**/arxiv_corpus.parquet")
    work_dir = Path(tempfile.mkdtemp())
    monitor.set_stage("prepare")
    worker_options = []
    if FINAL:
        from paper_radar.finetune import negatives

        negatives_path = find_one(f"/kaggle/input/**/negatives/{negatives.OUTPUT_FILE}")
        digest = file_sha256(negatives_path)
        if negatives.FROZEN_SHA256 is None or digest != negatives.FROZEN_SHA256:
            raise RuntimeError(f"{negatives_path.name}: sha256 {digest} is not the frozen one")
        inputs[negatives_path.name] = digest
        counts = pilot.prepare_final(
            corpus, pairs_path, a2_path, negatives_path, clone_dir / "splits", work_dir
        )
        worker_options = [
            "--epochs",
            str(pilot.FINAL_EPOCHS),
            "--evals-per-epoch",
            str(pilot.FINAL_EVALS_PER_EPOCH),
        ]
    else:
        counts = pilot.prepare(corpus, pairs_path, a2_path, clone_dir / "splits", work_dir)
    log(f"commit {commit}, {run_name()}, {counts}, {len(copied)} files copied from a previous run")

    monitor.set_stage("train_and_evaluate")
    deadline = started + TRAINING_HOURS * 3600
    env = dict(os.environ, PYTHONPATH=str(clone_dir / "src"), TOKENIZERS_PARALLELISM="false")
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={pilot.WORLD_SIZE}",
        "-m",
        "paper_radar.finetune.pilot_train",
        "--work-dir",
        str(work_dir),
        "--output-dir",
        str(output_dir),
        "--deadline",
        str(deadline),
        *worker_options,
    ]
    subprocess.run(command, env=env, check=True)
    monitor.set_stage("outputs")

    state = json.loads((output_dir / pilot_train.RUN_STATE).read_text(encoding="utf-8"))
    if state["best_step"] != state["best_saved_step"]:
        state["status"] = "inconsistent: best model is not the best evaluation"
    if state["status"] == "complete":
        checkpoints = output_dir / pilot_train.CHECKPOINTS
        if checkpoints.exists():
            for child in sorted(checkpoints.iterdir()):
                pilot.remove_run_dir(child)
            checkpoints.rmdir()
    history = json.loads((output_dir / pilot_train.HISTORY).read_text(encoding="utf-8"))
    manifest = {
        "status": state["status"],
        "source": SOURCE,
        "run": run_name(),
        "commit": commit,
        "inputs_sha256": inputs,
        "counts": counts,
        "run_state": state,
        "history": history,
        "copied_from_previous_run": len(copied),
        "versions": package_versions(),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_mib": gpu_total(),
        "monitor": monitor.report(),
        "files": output_files(output_dir),
        "wall_seconds": round(time.time() - started, 1),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
