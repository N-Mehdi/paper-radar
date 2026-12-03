"""Fusion with BM25 on A2 (phase 8): dense only against RRF with three BM25 weights.

Rule in reports/serving.md. The 1,995 A2 queries search the collection behind the search
alias with paper_radar.search, the code of the API; the dense side uses the settings chosen
by the Qdrant grid (paper_radar.serving.production). Dense query vectors are the torch
vectors cached by paper_radar.serving.encoder_eval; BM25 queries are the normalized query
texts, without the bge instruction.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from paper_radar import search
from paper_radar.eval import metrics
from paper_radar.index import bm25, state, store
from paper_radar.serving import encoder_eval, production, qdrant_grid, sets

REPORT = Path("reports/serving_fusion.json")
PER_QUERY = Path("data/serving/fusion_per_query.json")
# (name, mode, BM25 weight); the dense weight is 1.
MODES = (
    ("dense", "dense", None),
    ("rrf_1", "hybrid", 1.0),
    ("rrf_0.5", "hybrid", 0.5),
    ("rrf_0.25", "hybrid", 0.25),
)
REFERENCE = "dense"


def run(
    client: Any,
    collection: str,
    mode: str,
    settings: search.SearchSettings,
    vectors: Any,
    sparse: list[Any],
    timed: bool,
) -> tuple[list[list[str]], list[float]]:
    rankings = []
    timings = []
    for position, row in enumerate(vectors):
        started = time.perf_counter()
        points = search.search(
            client,
            collection,
            mode,
            qdrant_grid.LIMIT,
            settings,
            vector=row.tolist(),
            sparse=sparse[position],
        )
        if timed:
            timings.append(time.perf_counter() - started)
        ranked = []
        for point in points:
            ranked.append(str(point.id))
        rankings.append(ranked)
    return rankings, timings


def choose(results: dict[str, Any]) -> str:
    """Fusion with the best mean nDCG@10 among those significantly above dense only."""
    best = REFERENCE
    best_score = None
    for name, mode, _ in MODES:
        if mode != "hybrid":
            continue
        entry = results[name]
        if entry["difference"]["ndcg@10"]["ci_low"] <= 0:
            continue
        if best_score is None or entry["ndcg@10"] > best_score:
            best = name
            best_score = entry["ndcg@10"]
    return best


def main(argv: list[str] | None = None) -> None:
    from paper_radar.config import load_settings

    parser = argparse.ArgumentParser(description="Dense only against RRF on A2.")
    parser.add_argument("--collection", default=store.COLLECTION)
    parser.add_argument("--work-dir", type=Path, default=encoder_eval.WORK_DIR)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)

    client = store.connect(load_settings().qdrant_url, timeout=600)
    gold_ids, _ = sets.read_a2()
    texts = sets.read_a2_texts()
    vectors = qdrant_grid.query_vectors(args.work_dir)
    current = state.read(client, args.collection)
    model = bm25.load_sparse_model(current["avg_len"])
    sparse = []
    for text in texts:
        sparse.append(search.sparse_query(model, text))

    per_query: dict[str, Any] = {"ids": gold_ids}
    results: dict[str, Any] = {}
    for name, mode, weight in MODES:
        settings = production.SEARCH
        if weight is not None:
            settings = replace(settings, dense_weight=1.0, bm25_weight=weight)
        run(client, args.collection, mode, settings, vectors, sparse, False)
        rankings, timings = run(client, args.collection, mode, settings, vectors, sparse, True)
        per_query[name] = qdrant_grid.scores(rankings, gold_ids)
        results[name] = {
            "ndcg@10": round(metrics.mean(per_query[name]["ndcg@10"]), 5),
            "recall@100": round(metrics.mean(per_query[name]["recall@100"]), 5),
            "latency": encoder_eval.percentiles(timings),
        }
        print(name, json.dumps(results[name]), flush=True)
    for name, _, _ in MODES:
        if name == REFERENCE:
            continue
        differences = {}
        for metric in qdrant_grid.METRIC_NAMES:
            differences[metric] = metrics.paired_bootstrap(
                per_query[REFERENCE][metric], per_query[name][metric]
            )
        results[name]["difference"] = differences
    chosen = choose(results)
    report = {
        "collection": args.collection,
        "collection_behind_alias": store.alias_names(client).get(args.collection),
        "points": client.count(args.collection, exact=True).count,
        "queries": len(gold_ids),
        "dense_settings": {
            "hnsw_ef": production.SEARCH.hnsw_ef,
            "oversampling": production.SEARCH.oversampling,
        },
        "rrf_k": production.SEARCH.rrf_k,
        "prefetch_limit": production.SEARCH.prefetch_limit,
        "results": results,
        "chosen": chosen,
    }
    PER_QUERY.parent.mkdir(parents=True, exist_ok=True)
    PER_QUERY.write_text(json.dumps(per_query) + "\n", encoding="utf-8")
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"chosen": chosen}))


if __name__ == "__main__":
    main()
