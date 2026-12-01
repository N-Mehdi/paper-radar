"""Pilot fine-tuning of phase 7b, shared by kaggle/train_pilot and its worker.

Two runs differ only by the source of the queries: titles (source 1) or the Granite queries
(source 2), on the same 96,821 papers (pairs version 2, paper_radar.finetune.pairs_v2) in the
same order, with the same seed. The positive
of every pair is the normalized abstract, without the title, cut at 384 tokens: a title query
must not find its own words in the document. Queries carry the bge instruction.

Full fine-tuning of bge-base with CachedMultipleNegativesRankingLoss (in-batch negatives,
512 pairs per step over the two GPUs, temperature 0.02), fp16 mixed precision. Validation A,
A2 and C are evaluated before training and twice per pass, with the documents of each set
as in the base measurement (title and abstract, 512 tokens; queries 64 tokens). The retained
checkpoint of a run is the one with the best mean of the nDCG@10 of A and A2.

The last run (7d, prepare_final) keeps the pairs of source 2 and every setting, for one pass:
the positive becomes the title and abstract (document_text, as in the index) and each query
gets 2 hard negatives in the same form (paper_radar.finetune.negatives). It is evaluated on
A2 and A only, before training and at the end of the pass.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from paper_radar.embedding_model import QUERY_INSTRUCTION
from paper_radar.eval import metrics
from paper_radar.text.normalize import document_text, normalize_text

SEED = 20261206
SOURCES = {"source1": "pairs_source1_v2.jsonl", "source2": "pairs_source2_v2.jsonl"}
A2_FILE = "a2_v2.jsonl"
# Frozen pairs version 2 (dataset paper-radar-pairs-v2); a run stops if its inputs differ.
FROZEN_SHA256 = {
    "pairs_source1_v2.jsonl": "64c709545552421fecd68b9c5f69106d27f784ece02d4b3c576c3ea615ed0550",
    "pairs_source2_v2.jsonl": "6be19ff2ae69d601072e3d6b22cc05b1667e6fc2c98900bd402b0f3e63097936",
    "a2_v2.jsonl": "dcec1d787025804d008c28f30740e2267240a72ae18c2a063e1f82ff9c92dcb2",
}
PACKAGES = {"accelerate": "1.16.0", "datasets": "5.2.0", "sentence-transformers": "6.3.0"}

EPOCHS = 2
WORLD_SIZE = 2
PER_DEVICE_BATCH = 256
MINI_BATCH = 32
TEMPERATURE = 0.02
LEARNING_RATE = 2e-5
WARMUP_SHARE = 0.1
WEIGHT_DECAY = 0.01
DOCUMENT_MAX_TOKENS = 384
EVALS_PER_EPOCH = 2
EVAL_QUERY_MAX_TOKENS = 64
EVAL_DOCUMENT_MAX_TOKENS = 512
TOP_K = 100
SETS = ("a", "a2", "c")
SELECTION_SETS = ("a", "a2")
FINAL_SOURCE = "source2"
FINAL_EPOCHS = 1
FINAL_EVALS_PER_EPOCH = 1
FINAL_SETS = ("a", "a2")


def query_text(text: str | None) -> str:
    return QUERY_INSTRUCTION + normalize_text(text)


def training_pairs(
    pairs: list[dict[str, Any]], papers: dict[str, dict[str, Any]]
) -> dict[str, list[str]]:
    """Columns of the training set, in the order of the pairs file: query then positive."""
    queries = []
    documents = []
    for pair in pairs:
        queries.append(query_text(pair["query"]))
        documents.append(normalize_text(papers[pair["arxiv_id"]]["abstract"]))
    return {"query": queries, "document": documents}


def final_training_columns(
    pairs: list[dict[str, Any]],
    papers: dict[str, dict[str, Any]],
    negative_rows: list[dict[str, Any]],
) -> dict[str, list[str]]:
    """Columns of the last run: query, positive, then one column per hard negative; every
    document is the normalized title and abstract."""
    if len(pairs) != len(negative_rows):
        raise ValueError("one row of negatives is needed per pair")
    columns: dict[str, list[str]] = {"query": [], "document": []}
    width = len(negative_rows[0]["negatives"]) if negative_rows else 0
    for number in range(1, width + 1):
        columns[f"negative_{number}"] = []
    for pair, row in zip(pairs, negative_rows, strict=True):
        if row["arxiv_id"] != pair["arxiv_id"] or len(row["negatives"]) != width:
            raise ValueError(f"negatives of {pair['arxiv_id']} do not match its pair")
        paper = papers[pair["arxiv_id"]]
        columns["query"].append(query_text(pair["query"]))
        columns["document"].append(document_text(paper["title"], paper["abstract"]))
        for number, negative in enumerate(row["negatives"], start=1):
            other = papers[negative["arxiv_id"]]
            columns[f"negative_{number}"].append(document_text(other["title"], other["abstract"]))
    return columns


def ordered_columns(train: dict[str, list[str]]) -> dict[str, list[str]]:
    """Query, positive, then the negatives in order: the loss reads columns by position."""
    ordered = {"query": train["query"], "document": train["document"]}
    number = 1
    while f"negative_{number}" in train:
        ordered[f"negative_{number}"] = train[f"negative_{number}"]
        number += 1
    if len(ordered) != len(train):
        raise ValueError("unexpected training columns")
    return ordered


def steps_per_epoch(pairs: int, per_device: int, world: int) -> int:
    """Optimizer steps per pass: incomplete batches are dropped."""
    return (pairs // per_device) // world


def evaluation_steps(per_epoch: int, epochs: int, evals_per_epoch: int) -> list[int]:
    """Steps after which the model is evaluated: evals_per_epoch times per pass, the last one
    at the end of the pass."""
    steps: list[int] = []
    for epoch in range(epochs):
        for part in range(1, evals_per_epoch + 1):
            step = epoch * per_epoch + round(part * per_epoch / evals_per_epoch)
            # Short runs (tests) would repeat a step or give step 0.
            if step >= 1 and (not steps or step > steps[-1]):
                steps.append(step)
    return steps


def warmup_steps(total: int) -> int:
    return math.ceil(total * WARMUP_SHARE)


def validation_data(
    rows: dict[str, dict[str, Any]],
    a_items: list[tuple[str, str, str]],
    c_qrels: list[tuple[str, str]],
    pool: list[str],
    a2_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Documents and queries of A, A2 and C.

    a_items: (arxiv_id, query sentence, document without that sentence). Documents are the
    pool, then the A documents, then the C papers, each once. Each set ranks a union of index
    ranges of that list; C leaves out the query paper.
    """
    doc_ids = []
    doc_texts = []
    for arxiv_id in pool:
        doc_ids.append(arxiv_id)
        doc_texts.append(document_text(rows[arxiv_id]["title"], rows[arxiv_id]["abstract"]))
    pool_end = len(doc_ids)
    a_queries = []
    a_gold = []
    a_ids = []
    for arxiv_id, sentence, document in a_items:
        doc_ids.append(arxiv_id)
        doc_texts.append(document)
        a_ids.append(arxiv_id)
        a_queries.append(QUERY_INSTRUCTION + sentence)
        a_gold.append({arxiv_id: 1})
    a_end = len(doc_ids)
    c_relevant: dict[str, dict[str, int]] = {}
    c_papers = set()
    for query_id, relevant_id in c_qrels:
        c_relevant.setdefault(query_id, {})[relevant_id] = 1
        c_papers.add(query_id)
        c_papers.add(relevant_id)
    for arxiv_id in sorted(c_papers):
        doc_ids.append(arxiv_id)
        doc_texts.append(document_text(rows[arxiv_id]["title"], rows[arxiv_id]["abstract"]))
    position = {}
    for index in range(a_end, len(doc_ids)):
        position[doc_ids[index]] = index
    c_ids = sorted(c_relevant)
    c_queries = []
    c_gold = []
    c_exclude = []
    for arxiv_id in c_ids:
        c_queries.append(query_text(rows[arxiv_id]["title"]))
        c_gold.append(c_relevant[arxiv_id])
        c_exclude.append(position[arxiv_id])
    a2_ids = []
    a2_queries = []
    a2_gold = []
    dropped = 0
    pool_set = set(pool)
    for row in a2_rows:
        if not row["kept"]:
            dropped += 1
            continue
        if row["arxiv_id"] not in pool_set:
            raise ValueError(f"A2 paper {row['arxiv_id']} is not in the pool")
        a2_ids.append(row["arxiv_id"])
        a2_queries.append(query_text(row["query"]))
        a2_gold.append({row["arxiv_id"]: 1})
    return {
        "doc_ids": doc_ids,
        "doc_texts": doc_texts,
        "sets": {
            "a": {
                "ids": a_ids,
                "queries": a_queries,
                "gold": a_gold,
                "ranges": [[0, a_end]],
                "exclude": None,
            },
            "a2": {
                "ids": a2_ids,
                "queries": a2_queries,
                "gold": a2_gold,
                "ranges": [[0, pool_end]],
                "exclude": None,
                "dropped": dropped,
            },
            "c": {
                "ids": c_ids,
                "queries": c_queries,
                "gold": c_gold,
                "ranges": [[0, pool_end], [a_end, len(doc_ids)]],
                "exclude": c_exclude,
            },
        },
    }


def prepare(
    corpus: Path, pairs_path: Path, a2_path: Path, split_root: Path, work_dir: Path
) -> dict[str, Any]:
    """Write train.json and validation.json for the worker; return their counts."""
    from paper_radar.eval import arxiv_dev
    from paper_radar.finetune import generation, splits, validation

    pairs = generation.read_jsonl(pairs_path)
    a2_rows = generation.read_jsonl(a2_path)
    directory = split_root / splits.VALIDATION_DIR
    a_pairs = splits.read_pairs(directory / splits.A_QUERIES_FILE)
    c_qrels = splits.read_pairs(directory / splits.C_QRELS_FILE)
    pool = arxiv_dev.read_ids(directory / splits.POOL_FILE)
    reserved = splits.validation_ids(split_root)
    needed = set(pool)
    for arxiv_id, _ in a_pairs:
        needed.add(arxiv_id)
    for query_id, relevant_id in c_qrels:
        needed.add(query_id)
        needed.add(relevant_id)
    for pair in pairs:
        if pair["arxiv_id"] in reserved:
            raise ValueError(f"training paper {pair['arxiv_id']} is in a validation set")
        needed.add(pair["arxiv_id"])
    rows = validation.read_rows(corpus, needed)
    a_items = []
    for arxiv_id, index_text in a_pairs:
        parts = validation.abstract_sentences(rows[arxiv_id]["abstract"])
        index = int(index_text)
        a_items.append(
            (
                arxiv_id,
                validation.a_query(parts, index),
                validation.a_document(rows[arxiv_id]["title"], parts, index),
            )
        )
    train = training_pairs(pairs, rows)
    data = validation_data(rows, a_items, c_qrels, pool, a2_rows)
    write_json(work_dir / "train.json", train)
    write_json(work_dir / "validation.json", data)
    counts = {"pairs": len(pairs), "documents": len(data["doc_ids"])}
    for name in SETS:
        counts[f"{name}_queries"] = len(data["sets"][name]["queries"])
    counts["a2_dropped"] = data["sets"]["a2"]["dropped"]
    return counts


def exact_top(
    query_vectors: Any,
    doc_vectors: Any,
    ranges: list[list[int]],
    exclude: list[int] | None,
    k: int = TOP_K,
    block: int = 256,
) -> list[list[int]]:
    """Document indexes of the k best cosines per query among the ranges (torch tensors of
    unit vectors on one device); exclude[i] is a document index left out for query i."""
    import torch

    parts = []
    for start, end in ranges:
        parts.append(torch.arange(start, end, device=doc_vectors.device))
    candidates = torch.cat(parts)
    matrix = doc_vectors[candidates]
    slot = None
    if exclude is not None:
        slot = torch.full((doc_vectors.shape[0],), -1, dtype=torch.long, device=doc_vectors.device)
        slot[candidates] = torch.arange(candidates.shape[0], device=doc_vectors.device)
    ranked = []
    for begin in range(0, query_vectors.shape[0], block):
        scores = (query_vectors[begin : begin + block] @ matrix.T).float()
        if slot is not None:
            for offset in range(scores.shape[0]):
                column = int(slot[exclude[begin + offset]])
                if column >= 0:
                    scores[offset, column] = -math.inf
        top = torch.topk(scores, min(k, matrix.shape[0]), dim=1).indices
        chosen = candidates[top].cpu().tolist()
        for row in chosen:
            ranked.append(row)
    return ranked


def set_scores(
    rankings: list[list[int]], doc_ids: list[str], gold: list[dict[str, int]]
) -> dict[str, list[float]]:
    found: dict[str, list[float]] = {"ndcg@10": [], "recall@100": []}
    for ranked, relevant in zip(rankings, gold, strict=True):
        ids = []
        for index in ranked:
            ids.append(doc_ids[index])
        found["ndcg@10"].append(metrics.graded_ndcg(ids, relevant, 10))
        found["recall@100"].append(metrics.recall_at_k(ids, relevant, 100))
    return found


def summarize(per_query: dict[str, dict[str, list[float]]]) -> dict[str, dict[str, float]]:
    summary = {}
    for name, values in per_query.items():
        summary[name] = {}
        for metric, scores in values.items():
            summary[name][metric] = round(metrics.mean(scores), 5)
    return summary


def checkpoint_score(summary: dict[str, dict[str, float]]) -> float:
    """Selection criterion, the same for both sources: mean nDCG@10 of A and A2."""
    total = 0.0
    for name in SELECTION_SETS:
        total += summary[name]["ndcg@10"]
    return round(total / len(SELECTION_SETS), 5)


def best_entry(history: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Evaluation with the best checkpoint score after training started (step 0, the base
    model, is a reference and never retained); the earliest one on a tie."""
    best = None
    for entry in sorted(history, key=lambda item: item["step"]):
        if entry["step"] == 0:
            continue
        if best is None or entry["score"] > best["score"]:
            best = entry
    return best


def write_json(path: Path, value: Any) -> None:
    """Write then rename, so a file that exists is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


REMOVABLE_PREFIXES = ("checkpoint-", "best")


def remove_run_dir(path: Path) -> None:
    """Delete a trainer checkpoint or a replaced best model written by this run, file by
    file. Only these directories, at most one level of subdirectories (1_Pooling,
    2_Normalize); anything else raises instead of being deleted."""
    if not path.name.startswith(REMOVABLE_PREFIXES):
        raise ValueError(f"not a directory of this run: {path}")
    if not path.exists():
        return
    for child in sorted(path.iterdir()):
        if child.is_symlink() or child.is_file():
            child.unlink()
            continue
        for grandchild in sorted(child.iterdir()):
            if grandchild.is_dir() and not grandchild.is_symlink():
                raise ValueError(f"unexpected nested directory: {grandchild}")
            grandchild.unlink()
        child.rmdir()
    path.rmdir()


def prepare_final(
    corpus: Path,
    pairs_path: Path,
    a2_path: Path,
    negatives_path: Path,
    split_root: Path,
    work_dir: Path,
) -> dict[str, Any]:
    """train.json and validation.json of the last run; return their counts."""
    from paper_radar.eval import arxiv_dev
    from paper_radar.finetune import generation, splits, validation

    pairs = generation.read_jsonl(pairs_path)
    a2_rows = generation.read_jsonl(a2_path)
    negative_rows = generation.read_jsonl(negatives_path)
    directory = split_root / splits.VALIDATION_DIR
    a_pairs = splits.read_pairs(directory / splits.A_QUERIES_FILE)
    pool = arxiv_dev.read_ids(directory / splits.POOL_FILE)
    reserved = (
        splits.dev_ids(split_root)
        | splits.leak_ids(split_root, splits.FINAL_LEAK_DIRS)
        | splits.validation_ids(split_root)
    )
    needed = set(pool)
    for arxiv_id, _ in a_pairs:
        needed.add(arxiv_id)
    for pair in pairs:
        if pair["arxiv_id"] in reserved:
            raise ValueError(f"training paper {pair['arxiv_id']} is reserved")
        needed.add(pair["arxiv_id"])
    for row in negative_rows:
        for negative in row["negatives"]:
            if negative["arxiv_id"] in reserved:
                raise ValueError(f"negative {negative['arxiv_id']} is reserved")
            needed.add(negative["arxiv_id"])
    rows = validation.read_rows(corpus, needed)
    a_items = []
    for arxiv_id, index_text in a_pairs:
        parts = validation.abstract_sentences(rows[arxiv_id]["abstract"])
        index = int(index_text)
        a_items.append(
            (
                arxiv_id,
                validation.a_query(parts, index),
                validation.a_document(rows[arxiv_id]["title"], parts, index),
            )
        )
    train = final_training_columns(pairs, rows, negative_rows)
    data = validation_data(rows, a_items, [], pool, a2_rows)
    kept_sets = {}
    for name in FINAL_SETS:
        kept_sets[name] = data["sets"][name]
    data["sets"] = kept_sets
    write_json(work_dir / "train.json", train)
    write_json(work_dir / "validation.json", data)
    counts = {
        "pairs": len(pairs),
        "negatives_per_query": len(train) - 2,
        "documents": len(data["doc_ids"]),
    }
    for name in FINAL_SETS:
        counts[f"{name}_queries"] = len(data["sets"][name]["queries"])
    counts["a2_dropped"] = data["sets"]["a2"]["dropped"]
    return counts
