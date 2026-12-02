"""Encode the paper-radar corpus with the index model on Kaggle (GPU T4 x2).

The script clones paper-radar from GitHub (main) and reads the corpus export from the
private dataset paper-radar-corpus. MODEL_SOURCE picks a source of
paper_radar.embedding_model: finetuned reads the weights in the attached output of
paper-radar-train-pilot-source2 and checks their sha256; base loads bge-base from the Hub
at its pinned commit (version 1 of this kernel, phase 4).
Each GPU runs one process and encodes the shards i % 2 == rank, one Parquet row group per
shard. Vectors are float32 and L2-normalized, written as
embeddings/shard_XXXXX.{npy,ids.txt,json}, and the manifest is written last.

On a rerun, a shard whose manifest and checksums match is not recomputed. It is looked up
in /kaggle/working first, then in the attached inputs, where a previous output can be
mounted.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

REPO = "https://github.com/N-Mehdi/paper-radar.git"
DATASET = "paper-radar-corpus, version 1"
CORPUS_FILE = "arxiv_corpus.parquet"
EXPORT_FILE = "export.json"
TOKEN_BUDGET = 65536
MAX_BATCH = 512
QUERY_BATCH = 512
MODEL_SOURCE = "finetuned"


@dataclass
class Settings:
    corpus: Path
    export: dict
    output_dir: Path
    input_roots: list
    devices: list
    commit: str
    src_dir: Path
    model_dir: Path | None
    time_budget_seconds: float = 10 * 3600
    query_limit: int | None = None
    min_devices: int = 2
    started: float = field(default_factory=time.time)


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


def run_values(settings):
    from paper_radar.embed import shards
    from paper_radar.embedding_model import identity
    from paper_radar.eval import arxiv_dev

    model, revision = identity(MODEL_SOURCE)
    return {
        "corpus_sha256": settings.export["sha256"],
        "model": model,
        "revision": revision,
        "max_length": arxiv_dev.DOCUMENT_MAX_TOKENS,
        "text_code_sha256": shards.text_code_sha256(settings.src_dir),
        "dim": shards.EMBEDDING_DIM,
    }


def copy_shard(source_dir, target_dir, index):
    from paper_radar.embed import shards

    for path_of in (shards.npy_path, shards.ids_path):
        temporary = path_of(target_dir, index).with_suffix(".copy")
        shutil.copyfile(path_of(source_dir, index), temporary)
        os.replace(temporary, path_of(target_dir, index))
    shutil.copyfile(
        shards.manifest_path(source_dir, index), shards.manifest_path(target_dir, index)
    )


def resolve_shards(settings, run, rows_per_shard):
    """Indexes still to encode, after reusing valid shards from output or inputs."""
    from paper_radar.embed import shards

    todo = []
    for index, rows in enumerate(rows_per_shard):
        if not shards.check_shard(settings.output_dir, index, run, rows):
            continue
        reused = False
        for root in settings.input_roots:
            if not shards.check_shard(root, index, run, rows):
                copy_shard(root, settings.output_dir, index)
                log(f"shard {index} reused from {root}")
                reused = True
                break
        if not reused:
            todo.append(index)
    return todo


def encode(model, tokenizer, texts, max_length, device):
    from paper_radar.embed.shards import batches_by_tokens

    lengths = []
    for ids in tokenizer(texts, truncation=True, max_length=max_length)["input_ids"]:
        lengths.append(len(ids))
    order = sorted(range(len(texts)), key=lambda position: lengths[position])
    vectors = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    for positions in batches_by_tokens(lengths, order, TOKEN_BUDGET, MAX_BATCH):
        batch_texts = []
        for position in positions:
            batch_texts.append(texts[position])
        batch = tokenizer(
            batch_texts,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            hidden = model(**batch).last_hidden_state[:, 0]
        vectors[positions] = F.normalize(hidden.float(), dim=-1).cpu().numpy()
    return vectors


def save_vectors(path, vectors):
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as handle:
        np.save(handle, vectors)
    os.replace(temporary, path)


def write_output(settings, run, prefix_paths, ids, vectors, extra, device):
    from paper_radar.embed import shards

    vectors_path, ids_path, manifest_path = prefix_paths
    save_vectors(vectors_path, vectors)
    shards.write_ids(ids_path, ids)
    norms = np.linalg.norm(vectors, axis=1)
    if np.abs(norms - 1.0).max() > shards.NORM_TOLERANCE:
        raise RuntimeError(f"vectors in {vectors_path.name} are not unit length")
    manifest = dict(run)
    manifest.update(extra)
    manifest.update(
        {
            "rows": len(ids),
            "first_id": ids[0],
            "last_id": ids[-1],
            "npy_sha256": shards.file_sha256(vectors_path),
            "ids_sha256": shards.file_sha256(ids_path),
            "norm_min": float(norms.min()),
            "norm_max": float(norms.max()),
            "dtype": "float32",
            "compute_dtype": "float16" if device.startswith("cuda") else "float32",
            "device": torch.cuda.get_device_name(device) if device.startswith("cuda") else device,
            "commit": settings.commit,
            "dataset": DATASET,
        }
    )
    shards.write_manifest(manifest_path, manifest)


def load_model(model_dir, device):
    from paper_radar.embed import encoder

    if MODEL_SOURCE == "finetuned":
        return encoder.load_source(MODEL_SOURCE, device, model_dir)
    return encoder.load_source(MODEL_SOURCE, device)


def encode_queries(settings, run, tokenizer, model, device):
    from paper_radar.eval import arxiv_dev

    out = settings.output_dir
    paths = (out / "dev_queries.npy", out / "dev_queries.ids.txt", out / "dev_queries.json")
    if paths[2].exists():
        return
    query_ids, _ = arxiv_dev.load_split(settings.src_dir.parent / arxiv_dev.SPLIT_DIR)
    if settings.query_limit is not None:
        query_ids = query_ids[: settings.query_limit]
    wanted = set(query_ids)
    titles = {}
    table = pq.read_table(settings.corpus, columns=["arxiv_id", "title"])
    for arxiv_id, title in zip(
        table.column("arxiv_id").to_pylist(), table.column("title").to_pylist(), strict=True
    ):
        if arxiv_id in wanted:
            titles[arxiv_id] = title
    found = []
    texts = []
    for arxiv_id in query_ids:
        if arxiv_id in titles:
            found.append(arxiv_id)
            texts.append(arxiv_dev.query_text(titles[arxiv_id], "norm"))
    started = time.time()
    vectors = encode(model, tokenizer, texts, arxiv_dev.QUERY_MAX_TOKENS, device)
    extra = {
        "kind": "dev_queries",
        "max_length": arxiv_dev.QUERY_MAX_TOKENS,
        "missing": len(query_ids) - len(found),
        "seconds": round(time.time() - started, 1),
    }
    write_output(settings, run, paths, found, vectors, extra, device)
    log(f"{len(found)} dev queries encoded, {extra['missing']} missing")


def worker(rank, settings, run, assignments):
    from paper_radar.embed import shards
    from paper_radar.text.normalize import document_text

    device = settings.devices[rank]
    tokenizer, model = load_model(settings.model_dir, device)
    if rank == 0:
        encode_queries(settings, run, tokenizer, model, device)
    parquet = pq.ParquetFile(settings.corpus)
    for index in assignments[rank]:
        elapsed = time.time() - settings.started
        if elapsed > settings.time_budget_seconds:
            log(f"rank {rank}: time budget reached, shard {index} left for a rerun")
            return
        started = time.time()
        group = parquet.read_row_group(index, columns=["arxiv_id", "title", "abstract"])
        ids = group.column("arxiv_id").to_pylist()
        texts = []
        for title, abstract in zip(
            group.column("title").to_pylist(), group.column("abstract").to_pylist(), strict=True
        ):
            texts.append(document_text(title, abstract))
        vectors = encode(model, tokenizer, texts, run["max_length"], device)
        paths = (
            shards.npy_path(settings.output_dir, index),
            shards.ids_path(settings.output_dir, index),
            shards.manifest_path(settings.output_dir, index),
        )
        extra = {"kind": "corpus_shard", "shard": index, "seconds": round(time.time() - started, 1)}
        write_output(settings, run, paths, ids, vectors, extra, device)
        log(f"rank {rank}: shard {index} done, {len(ids)} rows in {extra['seconds']} s")


def summarize(settings, run, rows_per_shard):
    from paper_radar.embed import shards

    complete = []
    missing = []
    seconds = 0.0
    rows = 0
    for index in range(len(rows_per_shard)):
        manifest = shards.read_manifest(shards.manifest_path(settings.output_dir, index))
        if manifest is None:
            missing.append(index)
            continue
        complete.append(index)
        rows += rows_per_shard[index]
        seconds += manifest.get("seconds", 0.0)
    summary = dict(run)
    summary.update(
        {
            "commit": settings.commit,
            "dataset": DATASET,
            "export": settings.export,
            "shards_total": len(rows_per_shard),
            "shards_complete": len(complete),
            "shards_missing": missing,
            "rows_complete": rows,
            "encode_seconds_sum": round(seconds, 1),
            "wall_seconds": round(time.time() - settings.started, 1),
            "devices": settings.devices,
            "status": "complete" if not missing else "incomplete",
            "settings": {
                "token_budget": TOKEN_BUDGET,
                "max_batch": MAX_BATCH,
                "time_budget_seconds": settings.time_budget_seconds,
            },
        }
    )
    shards.write_manifest(settings.output_dir / "run.json", summary)
    return summary


def run(settings):
    from paper_radar.embed import shards

    settings.output_dir.mkdir(parents=True, exist_ok=True)
    if shards.file_sha256(settings.corpus) != settings.export["sha256"]:
        raise RuntimeError("corpus checksum differs from export.json")
    values = run_values(settings)
    rows_per_shard = shards.shard_rows(settings.export["rows"], settings.export["shard_size"])
    if pq.ParquetFile(settings.corpus).metadata.num_row_groups != len(rows_per_shard):
        raise RuntimeError("row groups do not match the shard plan")
    todo = resolve_shards(settings, values, rows_per_shard)
    log(f"{len(rows_per_shard)} shards, {len(todo)} to encode on {settings.devices}")
    assignments = shards.round_robin(todo, len(settings.devices))
    if len(settings.devices) == 1:
        worker(0, settings, values, assignments)
    else:
        torch.multiprocessing.spawn(
            worker, args=(settings, values, assignments), nprocs=len(settings.devices)
        )
    summary = summarize(settings, values, rows_per_shard)
    log(f"status {summary['status']}, {summary['shards_complete']} shards")
    log(f"wall time {summary['wall_seconds']} s")
    return summary


def find_one(pattern):
    matches = glob.glob(pattern, recursive=True)
    if len(matches) != 1:
        raise RuntimeError(f"expected one match for {pattern}, found {matches}")
    return Path(matches[0])


def finetuned_model_dir():
    return find_one("/kaggle/input/**/train_pilot/source2/best/model.safetensors").parent


def main():
    clone_dir, commit = clone_repository()
    count = torch.cuda.device_count()
    devices = []
    for index in range(count):
        devices.append(f"cuda:{index}")
    corpus = find_one(f"/kaggle/input/**/{CORPUS_FILE}")
    export = json.loads(find_one(f"/kaggle/input/**/{EXPORT_FILE}").read_text())
    input_roots = []
    for manifest in sorted(glob.glob("/kaggle/input/**/shard_*.json", recursive=True)):
        root = Path(manifest).parent
        if root not in input_roots:
            input_roots.append(root)
    settings = Settings(
        corpus=corpus,
        export=export,
        output_dir=Path("/kaggle/working/embeddings"),
        input_roots=input_roots,
        devices=devices,
        commit=commit,
        src_dir=clone_dir / "src",
        model_dir=finetuned_model_dir() if MODEL_SOURCE == "finetuned" else None,
    )
    if len(devices) < settings.min_devices:
        raise RuntimeError(f"expected {settings.min_devices} GPUs, found {len(devices)}")
    log(f"commit {commit}, {DATASET}, {export['rows']} rows, devices {devices}")
    log(f"model source {MODEL_SOURCE}, {settings.model_dir}")
    run(settings)


if __name__ == "__main__":
    main()
