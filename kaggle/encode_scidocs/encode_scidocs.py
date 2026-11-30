"""Encode SCIDOCS (BEIR) with bge-base-en-v1.5 on Kaggle (one T4).

The script clones paper-radar from GitHub (main), downloads SCIDOCS from the Hub at the
commits pinned in paper_radar.eval.scidocs and checks their sha256. Documents are the
normalized title and abstract (512 tokens), queries the normalized title with the bge
instruction (64 tokens). It writes /kaggle/working/scidocs/{corpus,queries}.{npy,ids.txt,json}
in file order, then run.json last. SCIDOCS texts are not written to the output.

MODEL_DIR None encodes with the pinned base model. To encode with other weights, set it to
a directory of an attached input that holds a transformers model.
"""

import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO = "https://github.com/N-Mehdi/paper-radar.git"
OUTPUT_DIR = Path("/kaggle/working/scidocs")
MODEL_DIR = None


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


def model_reference():
    from paper_radar.embedding_model import MODEL_ID, MODEL_REVISION

    if MODEL_DIR is None:
        return MODEL_ID, MODEL_REVISION
    return str(MODEL_DIR), None


def write_part(output_dir, name, ids, vectors, run, extra):
    from paper_radar.embed import shards

    vectors_path = output_dir / (name + ".npy")
    ids_path = output_dir / (name + ".ids.txt")
    temporary = vectors_path.with_name(vectors_path.name + ".tmp")
    with open(temporary, "wb") as handle:
        np.save(handle, vectors)
    temporary.replace(vectors_path)
    shards.write_ids(ids_path, ids)
    norms = np.linalg.norm(vectors, axis=1)
    if np.abs(norms - 1.0).max() > shards.NORM_TOLERANCE:
        raise RuntimeError(f"{name} vectors are not unit length")
    manifest = dict(run)
    manifest.update(extra)
    manifest.update(
        {
            "kind": name,
            "rows": len(ids),
            "npy_sha256": shards.file_sha256(vectors_path),
            "ids_sha256": shards.file_sha256(ids_path),
            "norm_min": float(norms.min()),
            "norm_max": float(norms.max()),
            "dtype": "float32",
        }
    )
    shards.write_manifest(output_dir / (name + ".json"), manifest)


def encode_all(clone_dir, commit, device, output_dir, limit=None):
    """Encode documents then queries and write run.json last. limit is for local tests."""
    from paper_radar.embed import encoder, shards
    from paper_radar.eval import scidocs

    started = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = scidocs.download(Path(tempfile.mkdtemp()) / "scidocs")
    corpus = scidocs.read_corpus(paths["corpus"])[:limit]
    queries = scidocs.read_queries(paths["queries"])[:limit]
    model_name, revision = model_reference()
    run = {
        "model": model_name,
        "revision": revision,
        "text_code_sha256": shards.text_code_sha256(clone_dir / "src"),
        "dim": shards.EMBEDDING_DIM,
        "sources": scidocs.source_record(),
        "commit": commit,
        "compute_dtype": encoder.compute_dtype(device),
        "device": torch.cuda.get_device_name(device) if device.startswith("cuda") else device,
    }
    log(f"commit {commit}, {len(corpus)} documents, {len(queries)} queries, model {model_name}")
    tokenizer, model = encoder.load_model(model_name, revision, device)
    parts = []
    texts = []
    ids = []
    for doc_id, title, text in corpus:
        ids.append(doc_id)
        texts.append(scidocs.scidocs_document_text(title, text))
    parts.append(("corpus", ids, texts, scidocs.DOCUMENT_MAX_TOKENS))
    texts = []
    ids = []
    for query_id, text in queries:
        ids.append(query_id)
        texts.append(scidocs.scidocs_query_text(text))
    parts.append(("queries", ids, texts, scidocs.QUERY_MAX_TOKENS))
    for name, ids, texts, max_length in parts:
        part_started = time.time()
        vectors = encoder.encode(model, tokenizer, texts, max_length, device)
        extra = {"max_length": max_length, "seconds": round(time.time() - part_started, 1)}
        write_part(output_dir, name, ids, vectors, run, extra)
        log(f"{name}: {len(ids)} rows in {extra['seconds']} s")
    summary = dict(run)
    summary.update({"status": "complete", "wall_seconds": round(time.time() - started, 1)})
    shards.write_manifest(output_dir / "run.json", summary)
    log(f"status complete, wall time {summary['wall_seconds']} s")
    return summary


def main():
    clone_dir, commit = clone_repository()
    if not torch.cuda.is_available():
        raise RuntimeError("no GPU")
    encode_all(clone_dir, commit, "cuda:0", OUTPUT_DIR)


if __name__ == "__main__":
    main()
