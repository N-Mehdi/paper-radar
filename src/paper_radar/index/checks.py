"""Checks on the built collection: point count, id set and self-retrieval of dev titles.

Self-retrieval: each of the 5,000 dev titles (as a query, with the bge instruction for dense)
should find its own paper in the top 10. Documents hold title and abstract, so this is a
sanity check of the index, not a quality measure; quality is measured on SCIDOCS (phase 5).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from paper_radar.embed.export import CORPUS_FILE, DEFAULT_DIR
from paper_radar.eval import arxiv_dev, metrics
from paper_radar.index import bm25, build, embeddings, store

# Phase 4 (base model, collection arxiv): reports/indexing_checks.json.
REPORT = Path("reports/indexing_checks_finetuned.json")
SCROLL_PAGE = 10000
TOP_K = 10


def id_check(client: Any, name: str, corpus: Path) -> dict[str, Any]:
    expected = set(pq.read_table(corpus, columns=["arxiv_id"]).column(0).to_pylist())
    seen = set()
    wrong_point_ids = 0
    offset = None
    while True:
        points, offset = client.scroll(
            name, limit=SCROLL_PAGE, offset=offset, with_payload=["arxiv_id"], with_vectors=False
        )
        for point in points:
            arxiv_id = point.payload["arxiv_id"]
            seen.add(arxiv_id)
            if str(point.id) != store.point_id(arxiv_id):
                wrong_point_ids += 1
        if offset is None:
            break
    return {
        "count_exact": client.count(name, exact=True).count,
        "corpus_rows": len(expected),
        "missing": len(expected - seen),
        "unexpected": len(seen - expected),
        "wrong_point_ids": wrong_point_ids,
        "passed": seen == expected and wrong_point_ids == 0,
    }


def rank_in(hits: Any, target: str) -> int:
    for position, hit in enumerate(hits.points):
        if str(hit.id) == target:
            return position + 1
    return arxiv_dev.DOCUMENT_COUNT + 1


def self_retrieval(
    client: Any, name: str, option: str, embeddings_dir: Path, corpus: Path, avg_len: float
) -> dict[str, Any]:
    query_ids, vectors = embeddings.dev_queries(embeddings_dir)
    wanted = set(query_ids)
    table = pq.read_table(corpus, columns=["arxiv_id", "title"])
    titles = {}
    for arxiv_id, title in zip(
        table.column("arxiv_id").to_pylist(), table.column("title").to_pylist(), strict=True
    ):
        if arxiv_id in wanted:
            titles[arxiv_id] = title
    model = bm25.load_sparse_model(avg_len) if option == "sparse" else None
    found: dict[str, list[int]] = {"dense": [], "bm25": [], "hybrid": []}
    for position, arxiv_id in enumerate(query_ids):
        target = store.point_id(arxiv_id)
        vector = vectors[position].tolist()
        text = arxiv_dev.variant_text(titles[arxiv_id], "norm")
        query, using = store.bm25_request(option, text, model)
        found["dense"].append(rank_in(store.dense_query(client, name, vector, TOP_K), target))
        found["bm25"].append(rank_in(store.bm25_search(client, name, query, using, TOP_K), target))
        hybrid = store.hybrid_search(client, name, vector, query, using, TOP_K)
        found["hybrid"].append(rank_in(hybrid, target))
    result: dict[str, Any] = {"queries": len(query_ids)}
    for mode, ranks in found.items():
        summary = metrics.summarize(ranks)
        result[mode] = {"hit@10": summary["recall@10"], "mrr@10": summary["mrr@10"]}
    return result


def main(argv: list[str] | None = None) -> None:
    from paper_radar.config import load_settings

    parser = argparse.ArgumentParser(description="Check a Qdrant collection after its build.")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--embeddings", type=Path, default=embeddings.DEFAULT_DIR)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--build-report", type=Path, default=build.REPORT)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)

    built = json.loads(args.build_report.read_text(encoding="utf-8"))
    corpus = args.corpus_dir / CORPUS_FILE
    client = store.connect(load_settings().qdrant_url)
    report = {
        "collection": args.collection,
        "ids": id_check(client, args.collection, corpus),
        "self_retrieval": self_retrieval(
            client,
            args.collection,
            built["bm25"],
            args.embeddings,
            corpus,
            built.get("avg_len") or 256.0,
        ),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
