"""Embedding shard files and manifests, shared by the Kaggle run and the local loader.

Shard i holds row group i of the corpus export: shard_XXXXX.npy (float32, L2-normalized,
one row per paper), shard_XXXXX.ids.txt (arxiv_id per line, same order) and
shard_XXXXX.json, the manifest. The manifest is written last, so its presence marks a
finished shard. A shard is reused only if its manifest matches the run settings and both
files match their checksums.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

EMBEDDING_DIM = 768
FLOAT32_BYTES = 4
NORM_TOLERANCE = 1e-3
# A manifest must carry the same values as the run for these keys to be reused.
RUN_KEYS = (
    "corpus_sha256",
    "model",
    "revision",
    "max_length",
    "text_code_sha256",
    "dim",
)
TEXT_CODE_FILES = ("paper_radar/text/latex.py", "paper_radar/text/normalize.py")


def shard_name(index: int) -> str:
    return f"shard_{index:05d}"


def npy_path(directory: Path, index: int) -> Path:
    return directory / (shard_name(index) + ".npy")


def ids_path(directory: Path, index: int) -> Path:
    return directory / (shard_name(index) + ".ids.txt")


def manifest_path(directory: Path, index: int) -> Path:
    return directory / (shard_name(index) + ".json")


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                return digest.hexdigest()
            digest.update(block)


def text_code_sha256(src_dir: Path) -> str:
    """One hash over the normalization code, so a change forces new embeddings."""
    digest = hashlib.sha256()
    for relative in TEXT_CODE_FILES:
        digest.update(relative.encode("utf-8"))
        digest.update((src_dir / relative).read_bytes())
    return digest.hexdigest()


def write_ids(path: Path, ids: list[str]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("\n".join(ids) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_ids(path: Path) -> list[str]:
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line:
            ids.append(line)
    return ids


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_manifest(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def expected_npy_bytes(count: int, dim: int = EMBEDDING_DIM) -> int:
    """Raw float32 payload; the .npy header adds at most a few hundred bytes."""
    return count * dim * FLOAT32_BYTES


def check_shard(directory: Path, index: int, run: dict[str, Any], expected_rows: int) -> list[str]:
    """Reasons why the shard cannot be reused. Empty when it is complete and matching."""
    manifest = read_manifest(manifest_path(directory, index))
    if manifest is None:
        return ["no manifest"]
    problems = []
    for key in RUN_KEYS:
        if manifest.get(key) != run.get(key):
            problems.append(f"{key} differs")
    if manifest.get("shard") != index:
        problems.append("shard index differs")
    if manifest.get("rows") != expected_rows:
        problems.append("row count differs")
    if problems:
        return problems
    vectors = npy_path(directory, index)
    ids = ids_path(directory, index)
    if not vectors.exists() or not ids.exists():
        return ["missing file"]
    if file_sha256(vectors) != manifest.get("npy_sha256"):
        problems.append("npy checksum differs")
    if file_sha256(ids) != manifest.get("ids_sha256"):
        problems.append("ids checksum differs")
    if len(read_ids(ids)) != expected_rows:
        problems.append("ids count differs")
    return problems


def shard_rows(total_rows: int, shard_size: int) -> list[int]:
    rows = []
    start = 0
    while start < total_rows:
        rows.append(min(shard_size, total_rows - start))
        start += shard_size
    return rows


def round_robin(items: list[int], workers: int) -> list[list[int]]:
    """items[k] goes to worker k % workers, order kept."""
    plan = []
    for _ in range(workers):
        plan.append([])
    for position, item in enumerate(items):
        plan[position % workers].append(item)
    return plan


def batches_by_tokens(
    lengths: list[int], order: list[int], token_budget: int, max_batch: int
) -> list[list[int]]:
    """Consecutive positions from order whose padded size stays within token_budget."""
    batches = []
    batch: list[int] = []
    longest = 0
    for position in order:
        longest_if_added = max(longest, lengths[position])
        too_big = longest_if_added * (len(batch) + 1) > token_budget
        if batch and (too_big or len(batch) >= max_batch):
            batches.append(batch)
            batch = []
            longest_if_added = lengths[position]
        batch.append(position)
        longest = longest_if_added
    if batch:
        batches.append(batch)
    return batches
