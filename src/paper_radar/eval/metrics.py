"""Ranking metrics for queries with a single relevant document, from its 1-based rank."""

from __future__ import annotations

import math
import random


def ndcg_at(rank: int, k: int = 10) -> float:
    if rank > k:
        return 0.0
    return 1.0 / math.log2(rank + 1)


def reciprocal_rank(rank: int, k: int | None = None) -> float:
    if k is not None and rank > k:
        return 0.0
    return 1.0 / rank


def hit_at(rank: int, k: int) -> float:
    return 1.0 if rank <= k else 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile: the smallest value with at least that fraction at or below."""
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    position = max(1, math.ceil(fraction * len(ordered)))
    return ordered[position - 1]


def per_query(ranks: list[int]) -> dict[str, list[float]]:
    scores: dict[str, list[float]] = {
        "ndcg@10": [],
        "mrr@10": [],
        "mrr": [],
        "recall@10": [],
        "recall@100": [],
    }
    for rank in ranks:
        if rank < 1:
            raise ValueError("ranks start at 1")
        scores["ndcg@10"].append(ndcg_at(rank, 10))
        scores["mrr@10"].append(reciprocal_rank(rank, 10))
        scores["mrr"].append(reciprocal_rank(rank))
        scores["recall@10"].append(hit_at(rank, 10))
        scores["recall@100"].append(hit_at(rank, 100))
    return scores


def summarize(ranks: list[int]) -> dict[str, float]:
    summary = {}
    for name, values in per_query(ranks).items():
        summary[name] = round(mean(values), 5)
    return summary


def paired_bootstrap(
    first: list[float], second: list[float], resamples: int = 2000, seed: int = 0
) -> dict[str, float]:
    """Mean of second - first and its 95% percentile interval over query resamples."""
    if len(first) != len(second) or not first:
        raise ValueError("paired scores of equal, non-zero length are required")
    deltas = []
    for index in range(len(first)):
        deltas.append(second[index] - first[index])
    size = len(deltas)
    generator = random.Random(seed)  # noqa: S311, seeded resampling
    means = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(size):
            total += deltas[generator.randrange(size)]
        means.append(total / size)
    means.sort()
    return {
        "delta": round(mean(deltas), 5),
        "ci_low": round(means[int(0.025 * resamples)], 5),
        "ci_high": round(means[int(0.975 * resamples) - 1], 5),
    }
