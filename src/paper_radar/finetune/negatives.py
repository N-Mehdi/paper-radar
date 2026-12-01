"""Hard negatives of the last run (7d), mined with the base model.

For every pair of source 2 (version 2), the query is encoded as in training (normalized,
with the bge instruction, 64 tokens) and searched exactly among the corpus vectors of
phase 4 (base model, title and abstract), restricted to the training set of the final
framing (paper_radar.finetune.splits.FINAL_LEAK_DIRS). The positive paper is removed from
the top 100, then every candidate whose cosine exceeds RATIO times the cosine of the
positive is set aside as a likely false negative. The 2 best ranked candidates left are the
hard negatives. A query left with fewer than 2 gets papers drawn at random from the training
set (seeded, never the positive); they are counted apart.

Output rows (negatives.jsonl, in the order of the pairs file): arxiv_id, positive_score,
negatives (arxiv_id, score, rank among the candidates, or rank null when drawn at random),
discarded (candidates set aside) and above_positive (those ranked above the positive).
"""

from __future__ import annotations

import random
from typing import Any

from paper_radar.embedding_model import QUERY_INSTRUCTION
from paper_radar.text.normalize import normalize_text

TOP_CANDIDATES = 100
RATIO = 0.95
NEGATIVES = 2
SEED = 20261208
QUERY_MAX_TOKENS = 64
BLOCK = 256
OUTPUT_FILE = "negatives.jsonl"
MANIFEST_FILE = "manifest.json"
# Frozen output of the mining kernel; set once the output has been checked.
FROZEN_SHA256 = None


def choose(
    candidates: list[tuple[str, float]], positive_id: str, positive_score: float
) -> dict[str, Any]:
    """Hard negatives among the ranked candidates (best first, positive possibly included)."""
    ranked = []
    for arxiv_id, score in candidates:
        if arxiv_id != positive_id:
            ranked.append((arxiv_id, score))
    ranked = ranked[:TOP_CANDIDATES]
    limit = RATIO * positive_score
    chosen = []
    discarded = 0
    above = 0
    for rank, (arxiv_id, score) in enumerate(ranked, start=1):
        if score > positive_score:
            above += 1
        if score > limit:
            discarded += 1
            continue
        if len(chosen) < NEGATIVES:
            chosen.append({"arxiv_id": arxiv_id, "score": round(score, 5), "rank": rank})
    return {
        "positive_score": round(positive_score, 5),
        "negatives": chosen,
        "discarded": discarded,
        "above_positive": above,
    }


def fill(row: dict[str, Any], training: list[str], generator: random.Random) -> int:
    """Complete the negatives of a row with random training papers; return how many."""
    taken = {row["arxiv_id"]}
    for negative in row["negatives"]:
        taken.add(negative["arxiv_id"])
    added = 0
    while len(row["negatives"]) < NEGATIVES:
        arxiv_id = training[generator.randrange(len(training))]
        if arxiv_id in taken:
            continue
        taken.add(arxiv_id)
        row["negatives"].append({"arxiv_id": arxiv_id, "score": None, "rank": None})
        added += 1
    return added


def query_texts(pairs: list[dict[str, Any]]) -> list[str]:
    texts = []
    for pair in pairs:
        texts.append(QUERY_INSTRUCTION + normalize_text(pair["query"]))
    return texts


def search(
    query_vectors: Any, ids: list[str], matrices: list[Any], masks: list[Any], depth: int
) -> list[list[tuple[str, float]]]:
    """Exact top depth over the corpus halves (one per GPU), papers outside the masks left
    out; float32 scores of float16 products."""
    import torch

    offsets = [0]
    for matrix in matrices[:-1]:
        offsets.append(offsets[-1] + matrix.shape[0])
    found = []
    for start in range(0, len(query_vectors), BLOCK):
        block = torch.from_numpy(query_vectors[start : start + BLOCK]).half()
        scores = []
        positions = []
        for part, matrix in enumerate(matrices):
            device = matrix.device
            values = (block.to(device) @ matrix.T).float()
            values.masked_fill_(~masks[part], float("-inf"))
            top = torch.topk(values, min(depth, values.shape[1]), dim=1)
            scores.append(top.values.cpu())
            positions.append(top.indices.cpu() + offsets[part])
        merged_scores = torch.cat(scores, dim=1)
        merged_positions = torch.cat(positions, dim=1)
        best = torch.topk(merged_scores, min(depth, merged_scores.shape[1]), dim=1)
        for row in range(block.shape[0]):
            ranked = []
            columns = best.indices[row].tolist()
            values = best.values[row].tolist()
            for column, score in zip(columns, values, strict=True):
                ranked.append((ids[int(merged_positions[row, column])], score))
            found.append(ranked)
    return found


def positive_scores(
    query_vectors: Any, positives: list[str], ids: list[str], matrices: list[Any]
) -> list[float]:
    """Cosine of each query with the corpus vector of its positive paper."""
    import torch

    where = {}
    offset = 0
    for part, matrix in enumerate(matrices):
        for row in range(matrix.shape[0]):
            where[ids[offset + row]] = (part, row)
        offset += matrix.shape[0]
    scores = []
    for index, arxiv_id in enumerate(positives):
        part, row = where[arxiv_id]
        query = torch.from_numpy(query_vectors[index]).half().to(matrices[part].device)
        scores.append(float((matrices[part][row] @ query).float()))
    return scores


def mine(
    pairs: list[dict[str, Any]],
    training: list[str],
    ids: list[str],
    matrices: list[Any],
    encoder_parts: tuple[Any, Any],
    device: str,
) -> list[dict[str, Any]]:
    """Rows of negatives.jsonl for every pair, in order."""
    import torch

    from paper_radar.embed import encoder

    allowed = set(training)
    masks = []
    offset = 0
    for matrix in matrices:
        flags = []
        for row in range(matrix.shape[0]):
            flags.append(ids[offset + row] in allowed)
        masks.append(torch.tensor(flags, dtype=torch.bool, device=matrix.device))
        offset += matrix.shape[0]
    positives = []
    for pair in pairs:
        if pair["arxiv_id"] not in allowed:
            raise ValueError(f"positive {pair['arxiv_id']} is not a training paper")
        positives.append(pair["arxiv_id"])
    tokenizer, model = encoder_parts
    vectors = encoder.encode(model, tokenizer, query_texts(pairs), QUERY_MAX_TOKENS, device)
    candidates = search(vectors, ids, matrices, masks, TOP_CANDIDATES + 1)
    scores = positive_scores(vectors, positives, ids, matrices)
    generator = random.Random(SEED)  # noqa: S311, seeded draw
    rows = []
    for index, pair in enumerate(pairs):
        row = {"arxiv_id": pair["arxiv_id"]}
        row.update(choose(candidates[index], pair["arxiv_id"], scores[index]))
        fill(row, training, generator)
        rows.append(row)
    return rows


def summarize(rows: list[dict[str, Any]], pair_ids: set[str]) -> dict[str, Any]:
    """Counts reported for the mining."""
    discarded = 0
    above = 0
    short: dict[str, int] = {}
    for count in range(NEGATIVES):
        short[str(count)] = 0
    random_slots = 0
    pair_negatives = 0
    for row in rows:
        discarded += row["discarded"]
        above += row["above_positive"]
        hard = 0
        for negative in row["negatives"]:
            if negative["rank"] is None:
                random_slots += 1
            else:
                hard += 1
            pair_negatives += negative["arxiv_id"] in pair_ids
        if hard < NEGATIVES:
            short[str(hard)] += 1
    queries_short = 0
    for count in short.values():
        queries_short += count
    return {
        "queries": len(rows),
        "candidates": len(rows) * TOP_CANDIDATES,
        "discarded": discarded,
        "discarded_above_positive": above,
        "discarded_within_ratio": discarded - above,
        "queries_short_of_negatives": queries_short,
        "queries_by_hard_negatives": short,
        "random_negatives": random_slots,
        "negatives_that_are_training_positives": pair_negatives,
    }
