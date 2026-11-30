"""Checks and reads the embedding shards written by kaggle/encode_corpus."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from paper_radar.embed import shards
from paper_radar.embedding_model import MODEL_ID, MODEL_REVISION
from paper_radar.eval import arxiv_dev

RUN_FILE = "run.json"
DEV_QUERIES = "dev_queries"


def expected_run(export: dict[str, Any], src_dir: Path) -> dict[str, Any]:
    """Values every manifest must carry, computed from the local code and export."""
    return {
        "corpus_sha256": export["sha256"],
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "max_length": arxiv_dev.DOCUMENT_MAX_TOKENS,
        "text_code_sha256": shards.text_code_sha256(src_dir),
        "dim": shards.EMBEDDING_DIM,
    }


def load_vectors(directory: Path, index: int) -> np.ndarray:
    return np.load(shards.npy_path(directory, index), mmap_mode="r")


def verify(directory: Path, corpus: Path, export: dict[str, Any], src_dir: Path) -> dict[str, Any]:
    """Every check on the downloaded output. problems is empty when all pass."""
    problems = []
    run = shards.read_manifest(directory / RUN_FILE)
    if run is None:
        return {"problems": ["no run.json"]}
    expected = expected_run(export, src_dir)
    if run.get("status") != "complete":
        problems.append("run status is " + str(run.get("status")))
    for key in shards.RUN_KEYS:
        if run.get(key) != expected[key]:
            problems.append(f"run.json {key} differs")
    rows_per_shard = shards.shard_rows(export["rows"], export["shard_size"])
    parquet = pq.ParquetFile(corpus)
    norm_min = 2.0
    norm_max = 0.0
    rows = 0
    commits = set()
    for index, count in enumerate(rows_per_shard):
        for reason in shards.check_shard(directory, index, expected, count):
            problems.append(f"shard {index}: {reason}")
        manifest = shards.read_manifest(shards.manifest_path(directory, index)) or {}
        commits.add(manifest.get("commit"))
        ids = shards.read_ids(shards.ids_path(directory, index))
        corpus_ids = parquet.read_row_group(index, columns=["arxiv_id"]).column(0).to_pylist()
        if ids != corpus_ids:
            problems.append(f"shard {index}: ids differ from the corpus row group")
        vectors = load_vectors(directory, index)
        if vectors.shape != (count, shards.EMBEDDING_DIM) or vectors.dtype != np.float32:
            problems.append(f"shard {index}: shape {vectors.shape} or dtype {vectors.dtype}")
            continue
        norms = np.linalg.norm(vectors, axis=1)
        norm_min = min(norm_min, float(norms.min()))
        norm_max = max(norm_max, float(norms.max()))
        rows += count
    if abs(norm_min - 1.0) > shards.NORM_TOLERANCE or abs(norm_max - 1.0) > shards.NORM_TOLERANCE:
        problems.append("vectors are not unit length")
    if len(commits) != 1:
        problems.append("shards come from several commits")
    queries = shards.read_manifest(directory / (DEV_QUERIES + ".json"))
    if queries is None:
        problems.append("no dev query vectors")
    return {
        "problems": problems,
        "shards": len(rows_per_shard),
        "rows": rows,
        "norm_min": norm_min,
        "norm_max": norm_max,
        "commit": run.get("commit"),
        "dataset": run.get("dataset"),
        "devices": run.get("devices"),
        "wall_seconds": run.get("wall_seconds"),
        "encode_seconds_sum": run.get("encode_seconds_sum"),
        "dev_queries": None if queries is None else queries.get("rows"),
    }


def dev_queries(directory: Path) -> tuple[list[str], np.ndarray]:
    ids = shards.read_ids(directory / (DEV_QUERIES + ".ids.txt"))
    vectors = np.load(directory / (DEV_QUERIES + ".npy"))
    if len(ids) != vectors.shape[0]:
        raise ValueError("dev query ids and vectors differ in length")
    return ids, vectors
