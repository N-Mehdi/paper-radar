"""Full query generation for the phase 7 pilot, shared by the Kaggle script kaggle/gen_pairs.

Training papers are taken in one seeded order and cut into chunks of 5,000. Granite writes a
query for every paper of a chunk (vLLM, greedy decoding), then the shape checks and the
top-20 filter decide which pairs are kept. Chunks are added until 100,000 pairs are kept;
the kept pairs are the first 100,000 in chunk order. Source 1 uses exactly the same papers,
with the title as query. A2 takes 2,500 papers of the validation pool, 1,250 per format in
one seeded order, written by SmolLM3 and checked for shape only.

Every chunk file is written atomically, so a stopped run starts again from the first missing
chunk, with the chunks of a previous output attached as input.
"""

from __future__ import annotations

import json
import math
import os
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from paper_radar.finetune import query_gen

SEED = 20261204
A2_SEED = 20261205
CHUNK = 5000
TARGET = 100000
A2_PER_FORMAT = 1250
# Retention of Granite measured on the second benchmark (questions and keywords together).
RETENTION_ESTIMATE = 0.8125
MARGIN = 1.05
TRAINING_GENERATOR = "granite"
A2_GENERATOR = "smollm3"
VLLM_VERSION = "0.33.0"
UV_VERSION = "0.12.21"
TOP_N = query_gen.TOP_N
NOT_IN_TOP = "not in top 20"


def training_order(training_ids: list[str]) -> list[str]:
    order = sorted(training_ids)
    random.Random(SEED).shuffle(order)  # noqa: S311, seeded draw
    return order


def chunk_count_for(kept: int, generated: int, target: int = TARGET) -> int:
    """Chunks still to generate to reach target, from the retention seen so far (or the
    benchmark estimate before any chunk)."""
    if kept >= target:
        return 0
    retention = kept / generated if generated else RETENTION_ESTIMATE
    missing = math.ceil((target - kept) / max(retention, 0.05) * MARGIN)
    return math.ceil(missing / CHUNK)


def chunk_ids(order: list[str], index: int) -> list[str]:
    return order[index * CHUNK : (index + 1) * CHUNK]


def a2_papers(pool_ids: list[str]) -> list[tuple[str, str]]:
    """(arxiv_id, format): the first 1,250 pool papers of each format in a seeded order."""
    order = sorted(pool_ids)
    random.Random(A2_SEED).shuffle(order)  # noqa: S311, seeded draw
    picked = []
    counts = {}
    for kind in query_gen.FORMATS:
        counts[kind] = 0
    for arxiv_id in order:
        kind = query_gen.format_of(arxiv_id)
        if counts[kind] < A2_PER_FORMAT:
            picked.append((arxiv_id, kind))
            counts[kind] += 1
        if len(picked) == A2_PER_FORMAT * len(query_gen.FORMATS):
            break
    return picked


def judge(raw: str, kind: str, title: str, abstract: str) -> tuple[str, list[str]]:
    """(cleaned query, shape problems)."""
    query = query_gen.clean_output(raw)
    return query, query_gen.shape_problems(query, kind, title, abstract)


def select_kept(rows: Iterable[dict[str, Any]], target: int = TARGET) -> list[dict[str, Any]]:
    """The first target kept rows, in the given order."""
    kept = []
    for row in rows:
        if row["kept"]:
            kept.append(row)
            if len(kept) == target:
                break
    return kept


def format_shares(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {}
    for kind in query_gen.FORMATS:
        counts[kind] = 0
    for row in rows:
        counts[row["format"]] += 1
    shares = {}
    for kind, count in counts.items():
        shares[kind] = {"pairs": count, "share": round(count / len(rows), 4) if rows else None}
    return shares


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write then rename, so a file that exists is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


# Run by the Python of the vLLM environment, one process per GPU. It loads the model once and
# writes one raw output file per prompt file, skipping the files already written.
VLLM_WORKER = """
import json, os, sys, time
from vllm import LLM, SamplingParams
model_id, revision, deadline = sys.argv[1], sys.argv[2], float(sys.argv[3])
jobs = sys.argv[4:]
llm = LLM(model=model_id, revision=revision, dtype="float16", gpu_memory_utilization=0.85,
          max_model_len=1024, seed=0)
for job in jobs:
    prompts_path, out_path = job.split("::")
    if os.path.exists(out_path):
        continue
    if time.time() > deadline:
        print("deadline reached before", prompts_path, flush=True)
        break
    data = json.load(open(prompts_path))
    params = []
    for limit in data["max_tokens"]:
        params.append(SamplingParams(temperature=0, max_tokens=limit))
    prompts = []
    for ids in data["token_ids"]:
        prompts.append({"prompt_token_ids": ids})
    started = time.time()
    outputs = llm.generate(prompts, params)
    rows = []
    for arxiv_id, kind, output in zip(data["arxiv_ids"], data["formats"], outputs):
        rows.append({"arxiv_id": arxiv_id, "format": kind, "raw": output.outputs[0].text})
    tmp = out_path + ".tmp"
    with open(tmp, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\\n")
    os.replace(tmp, out_path)
    print(out_path, len(rows), round(time.time() - started, 1), flush=True)
"""


def load_corpus_vectors(vectors_dir: Path) -> tuple[list[str], list[Any]]:
    """(ids, float16 matrices) of the Kaggle corpus vectors, the first half of the shards on
    cuda:0 and the second half on cuda:1."""
    import numpy as np
    import torch

    from paper_radar.embed import shards

    total = 0
    while shards.npy_path(vectors_dir, total).exists():
        total += 1
    ids: list[str] = []
    halves: list[list[Any]] = [[], []]
    for index in range(total):
        ids.extend(shards.read_ids(shards.ids_path(vectors_dir, index)))
        half = 0 if index < total // 2 else 1
        halves[half].append(np.load(shards.npy_path(vectors_dir, index)).astype(np.float16))
    matrices = []
    for half in range(2):
        matrices.append(torch.from_numpy(np.concatenate(halves[half])).to(f"cuda:{half}"))
    return ids, matrices


def in_top_n(
    queries: list[str],
    targets: list[str],
    ids: list[str],
    matrices: list[Any],
    encoder_parts: tuple[Any, Any],
) -> list[bool]:
    """True when the base model ranks the target paper in the top TOP_N for its query,
    by exact search over the whole corpus."""
    import torch

    from paper_radar.embed import encoder
    from paper_radar.embedding_model import QUERY_INSTRUCTION
    from paper_radar.text.normalize import normalize_text

    tokenizer, model = encoder_parts
    texts = []
    for query in queries:
        texts.append(QUERY_INSTRUCTION + normalize_text(query))
    vectors = encoder.encode(model, tokenizer, texts, 64, "cuda:0")
    offset = matrices[0].shape[0]
    hits = []
    for start in range(0, len(vectors), 256):
        block = torch.from_numpy(vectors[start : start + 256]).half()
        scores = []
        positions = []
        for half in range(2):
            part = block.to(f"cuda:{half}") @ matrices[half].T
            top = torch.topk(part.float(), TOP_N, dim=1)
            scores.append(top.values.cpu())
            positions.append(top.indices.cpu() + (0 if half == 0 else offset))
        merged_scores = torch.cat(scores, dim=1)
        merged_positions = torch.cat(positions, dim=1)
        best = torch.topk(merged_scores, TOP_N, dim=1).indices
        for row in range(block.shape[0]):
            found = set()
            for column in best[row].tolist():
                found.add(ids[int(merged_positions[row, column])])
            hits.append(targets[start + row] in found)
    return hits
