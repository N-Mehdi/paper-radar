"""CPU against Kaggle GPU: 200 corpus documents, drawn with a fixed seed, encoded again on
the local CPU in float32 and compared with the Kaggle vectors (float16 compute).

The model is the one named in the run.json of the Kaggle output (a source of
paper_radar.embedding_model; the fine-tuned weights are read from --model-dir and checked by
sha256). Each cosine similarity must exceed 0.999. Needs the encode
group (torch CPU, transformers).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from paper_radar.embed import shards
from paper_radar.embed.export import CORPUS_FILE, DEFAULT_DIR, EXPORT_FILE
from paper_radar.embedding_model import INDEX_MODEL_DIR, source_of
from paper_radar.eval import arxiv_dev
from paper_radar.text.normalize import document_text

SEED = 20261130
COUNT = 200
THRESHOLD = 0.999
BATCH = 8
# Phase 4 (base model): reports/embedding_consistency.json and data/embeddings.
REPORT = Path("reports/embedding_consistency_finetuned.json")
EMBEDDINGS_DIR = Path("data/encode_index/embeddings")


def sample_positions(total: int, count: int = COUNT, seed: int = SEED) -> list[int]:
    return sorted(random.Random(seed).sample(range(total), count))  # noqa: S311, seeded draw


def read_documents(
    corpus: Path, positions: list[int], shard_size: int
) -> tuple[list[str], list[str]]:
    """(ids, document texts) at the given global row positions of the export."""
    parquet = pq.ParquetFile(corpus)
    groups: dict[int, Any] = {}
    ids = []
    texts = []
    for position in positions:
        index = position // shard_size
        if index not in groups:
            groups[index] = parquet.read_row_group(index, columns=["arxiv_id", "title", "abstract"])
        group = groups[index]
        offset = position % shard_size
        ids.append(group.column("arxiv_id")[offset].as_py())
        title = group.column("title")[offset].as_py()
        abstract = group.column("abstract")[offset].as_py()
        texts.append(document_text(title, abstract))
    return ids, texts


def kaggle_vectors(
    directory: Path, positions: list[int], shard_size: int
) -> tuple[list[str], np.ndarray]:
    ids = []
    rows = []
    loaded: dict[int, tuple[list[str], np.ndarray]] = {}
    for position in positions:
        index = position // shard_size
        if index not in loaded:
            loaded[index] = (
                shards.read_ids(shards.ids_path(directory, index)),
                np.load(shards.npy_path(directory, index), mmap_mode="r"),
            )
        shard_ids, vectors = loaded[index]
        offset = position % shard_size
        ids.append(shard_ids[offset])
        rows.append(np.array(vectors[offset], dtype=np.float32))
    return ids, np.stack(rows)


def gpu_settings(directory: Path, positions: list[int], shard_size: int) -> dict[str, list[str]]:
    """Compute dtypes and devices read from the manifests of the sampled shards."""
    indexes = set()
    for position in positions:
        indexes.add(position // shard_size)
    dtypes = set()
    devices = set()
    for index in sorted(indexes):
        manifest = shards.read_manifest(shards.manifest_path(directory, index)) or {}
        dtypes.add(str(manifest.get("compute_dtype")))
        devices.add(str(manifest.get("device")))
    return {"gpu_compute_dtype": sorted(dtypes), "gpu_device": sorted(devices)}


def cpu_vectors(texts: list[str], source: str, model_dir: Path) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    from paper_radar.embed import encoder

    tokenizer, model = encoder.load_source(source, "cpu", model_dir)
    parts = []
    for start in range(0, len(texts), BATCH):
        batch = tokenizer(
            texts[start : start + BATCH],
            truncation=True,
            max_length=arxiv_dev.DOCUMENT_MAX_TOKENS,
            padding=True,
            return_tensors="pt",
        )
        with torch.inference_mode():
            hidden = model(**batch).last_hidden_state[:, 0]
        parts.append(F.normalize(hidden.float(), dim=-1).numpy())
    return np.concatenate(parts)


def compare(gpu: np.ndarray, cpu: np.ndarray) -> dict[str, Any]:
    cosines = []
    for value in (gpu * cpu).sum(axis=1):
        cosines.append(float(value))
    below = 0
    for value in cosines:
        if value <= THRESHOLD:
            below += 1
    return {
        "count": len(cosines),
        "min": min(cosines),
        "median": statistics.median(cosines),
        "max": max(cosines),
        "below_threshold": below,
        "passed": below == 0,
    }


def main(argv: list[str] | None = None) -> None:
    import torch

    parser = argparse.ArgumentParser(description="Compare CPU and Kaggle GPU embeddings.")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--embeddings", type=Path, default=EMBEDDINGS_DIR)
    parser.add_argument("--model-dir", type=Path, default=INDEX_MODEL_DIR)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)

    run = shards.read_manifest(args.embeddings / "run.json") or {}
    source = source_of(run.get("model"), run.get("revision"))
    if source is None:
        raise RuntimeError("run.json model is not a known source")
    export = json.loads((args.corpus_dir / EXPORT_FILE).read_text(encoding="utf-8"))
    positions = sample_positions(export["rows"])
    ids, texts = read_documents(args.corpus_dir / CORPUS_FILE, positions, export["shard_size"])
    gpu_ids, gpu = kaggle_vectors(args.embeddings, positions, export["shard_size"])
    if ids != gpu_ids:
        raise RuntimeError("corpus and shard ids differ at the sampled positions")
    started = time.time()
    cpu = cpu_vectors(texts, source, args.model_dir)
    result = compare(gpu, cpu)
    result.update(
        {
            "source": source,
            "model": run["model"],
            "revision": run["revision"],
            "seed": SEED,
            "threshold": THRESHOLD,
            "corpus_sha256": export["sha256"],
            "cpu_dtype": "float32",
            "cpu_seconds": round(time.time() - started, 1),
            "torch": version("torch"),
            "transformers": version("transformers"),
            "torch_threads": torch.get_num_threads(),
            "first_ids": ids[:5],
        }
    )
    result.update(gpu_settings(args.embeddings, positions, export["shard_size"]))
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
