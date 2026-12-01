"""Hard negatives of the last run (7d) on Kaggle (GPU T4 x2).

The script clones paper-radar from GitHub (main), checks the sha256 of the source 2 pairs
(version 2, input dataset paper-radar-pairs-v2), loads the corpus vectors of phase 4 (output
of the kernel paper-radar-encode-corpus) in float16, half on each GPU, and runs
paper_radar.finetune.negatives.mine with the base model over the training set of the final
framing (SCIDOCS papers allowed, LitSearch leaks still reserved).

Outputs in /kaggle/working/negatives: negatives.jsonl (ids and scores only) and
manifest.json, written last, with the counts of the filter, time, GPU memory and sha256.
"""

import glob
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = "https://github.com/N-Mehdi/paper-radar.git"
OUTPUT_DIR = Path("/kaggle/working/negatives")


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


def main():
    import torch

    started = time.time()
    clone_dir, commit = clone_repository()
    if torch.cuda.device_count() < 2:
        raise RuntimeError("expected 2 GPUs")
    from paper_radar.embed import encoder
    from paper_radar.embedding_model import MODEL_ID, MODEL_REVISION
    from paper_radar.finetune import generation, negatives, pilot, splits

    pairs_path = find_one(f"/kaggle/input/**/{pilot.SOURCES[pilot.FINAL_SOURCE]}")
    digest = file_sha256(pairs_path)
    if digest != pilot.FROZEN_SHA256[pairs_path.name]:
        raise RuntimeError(f"{pairs_path.name}: sha256 {digest} is not the frozen one")
    corpus = find_one("/kaggle/input/**/arxiv_corpus.parquet")
    vectors_dir = find_one("/kaggle/input/**/embeddings/shard_00000.npy").parent
    pairs = generation.read_jsonl(pairs_path)
    training = splits.training_ids(corpus, clone_dir / "splits", splits.FINAL_LEAK_DIRS)
    seconds = {"setup": round(time.time() - started, 1)}

    stage = time.time()
    ids, matrices = generation.load_corpus_vectors(vectors_dir)
    encoder_parts = encoder.load_model(MODEL_ID, MODEL_REVISION, "cuda:0")
    seconds["load"] = round(time.time() - stage, 1)
    log(f"commit {commit}, {len(pairs)} pairs, {len(training)} training papers, {len(ids)} vectors")

    stage = time.time()
    rows = negatives.mine(pairs, training, ids, matrices, encoder_parts, "cuda:0")
    seconds["mine"] = round(time.time() - stage, 1)
    pair_ids = set()
    for pair in pairs:
        pair_ids.add(pair["arxiv_id"])
    counts = negatives.summarize(rows, pair_ids)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / negatives.OUTPUT_FILE
    generation.write_jsonl(output, rows)
    allocated = {}
    for device in range(torch.cuda.device_count()):
        allocated[f"cuda:{device}"] = round(torch.cuda.max_memory_allocated(device) / 2**20)
    manifest = {
        "status": "complete",
        "commit": commit,
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION},
        "pairs_sha256": digest,
        "training_papers": len(training),
        "corpus_vectors": len(ids),
        "rule": {
            "top_candidates": negatives.TOP_CANDIDATES,
            "ratio": negatives.RATIO,
            "negatives": negatives.NEGATIVES,
            "seed": negatives.SEED,
        },
        "counts": counts,
        "max_allocated_mib": allocated,
        "seconds": seconds,
        "files": {negatives.OUTPUT_FILE: file_sha256(output)},
        "wall_seconds": round(time.time() - started, 1),
    }
    (OUTPUT_DIR / negatives.MANIFEST_FILE).write_text(json.dumps(manifest, indent=2))
    log(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
