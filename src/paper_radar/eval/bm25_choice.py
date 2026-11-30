"""Choose the BM25 option on the arXiv dev set, by nDCG@10 only (never SCIDOCS).

Both options index the 100,000 dev abstracts and answer the 5,000 dev titles, with the same
normalized text (paper_radar.text.normalize), in two throwaway collections. The option with
the higher nDCG@10 is kept; the paired bootstrap interval is reported with it.
"""

from __future__ import annotations

import argparse
import json
import time
from importlib.metadata import version
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from paper_radar.embed.export import CORPUS_FILE, DEFAULT_DIR
from paper_radar.eval import arxiv_dev, metrics
from paper_radar.index import bm25, store

COLLECTIONS = {"sparse": "arxiv_dev_bm25_sparse", "fulltext": "arxiv_dev_bm25_fulltext"}
TOP_K = 100
# Rank given to a relevant document missing from the top 100: counts as a miss everywhere.
MISSED_RANK = arxiv_dev.DOCUMENT_COUNT + 1
REPORTED = ("ndcg@10", "mrr@10", "recall@10", "recall@100")
REPORT = Path("reports/bm25_choice.json")
WORKERS = 8


def dev_rows(corpus: Path, document_ids: list[str]) -> dict[str, tuple[str, str]]:
    """arxiv_id -> (title, abstract) for the dev documents."""
    table = pq.read_table(corpus, columns=["arxiv_id", "title", "abstract"])
    table = table.filter(pc.is_in(table.column("arxiv_id"), value_set=pa.array(document_ids)))
    rows = {}
    for arxiv_id, title, abstract in zip(
        table.column("arxiv_id").to_pylist(),
        table.column("title").to_pylist(),
        table.column("abstract").to_pylist(),
        strict=True,
    ):
        rows[arxiv_id] = (title, abstract)
    return rows


def chunks(items: list[Any], count: int) -> list[list[Any]]:
    size = max(1, (len(items) + count - 1) // count)
    parts = []
    for start in range(0, len(items), size):
        parts.append(items[start : start + size])
    return parts


def measure_avg_len(texts: list[str]) -> float:
    with Pool(WORKERS) as pool:
        results = pool.map(bm25.length_sum, chunks(texts, WORKERS))
    total = 0
    count = 0
    for part_total, part_count in results:
        total += part_total
        count += part_count
    return total / count


def build(client: Any, option: str, ids: list[str], texts: list[str], avg_len: float) -> float:
    from qdrant_client import models

    name = COLLECTIONS[option]
    started = time.time()
    if client.collection_exists(name):
        client.delete_collection(name)
    store.create_collection(client, name, dense=False, bm25_option=option)
    if option == "sparse":
        model = bm25.load_sparse_model(avg_len)
        vectors = bm25.sparse_documents(model, texts, parallel=WORKERS)
    points = []
    for position, arxiv_id in enumerate(ids):
        if option == "sparse":
            point = models.PointStruct(
                id=store.point_id(arxiv_id),
                vector={store.SPARSE: vectors[position]},
                payload={"arxiv_id": arxiv_id},
            )
        else:
            point = models.PointStruct(
                id=store.point_id(arxiv_id),
                vector={},
                payload={"arxiv_id": arxiv_id, store.TEXT_FIELD: texts[position]},
            )
        points.append(point)
    client.upload_points(name, points=points, batch_size=256, parallel=4, wait=True)
    store.start_indexing(client, name)
    store.wait_until_green(client, name, poll_seconds=2.0)
    return time.time() - started


def ranks(
    client: Any, option: str, query_ids: list[str], queries: list[str], avg_len: float
) -> tuple[list[int], list[float]]:
    model = bm25.load_sparse_model(avg_len) if option == "sparse" else None
    name = COLLECTIONS[option]
    found = []
    seconds = []
    for arxiv_id, text in zip(query_ids, queries, strict=True):
        started = time.perf_counter()
        query, using = store.bm25_request(option, text, model)
        hits = store.bm25_search(client, name, query, using, TOP_K)
        seconds.append(time.perf_counter() - started)
        target = store.point_id(arxiv_id)
        rank = MISSED_RANK
        for position, hit in enumerate(hits.points):
            if str(hit.id) == target:
                rank = position + 1
                break
        found.append(rank)
    return found, seconds


def choose(results: dict[str, dict[str, float]]) -> str:
    """Higher nDCG@10 wins. An exact tie keeps sparse, the option planned first."""
    if results["fulltext"]["ndcg@10"] > results["sparse"]["ndcg@10"]:
        return "fulltext"
    return "sparse"


def main(argv: list[str] | None = None) -> None:
    from paper_radar.config import load_settings

    parser = argparse.ArgumentParser(description="Compare the two BM25 options on arXiv dev.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_DIR / CORPUS_FILE)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--keep", action="store_true", help="keep the dev collections")
    args = parser.parse_args(argv)

    query_ids, document_ids = arxiv_dev.load_split()
    rows = dev_rows(args.corpus, document_ids)
    missing = len(document_ids) - len(rows)
    if missing:
        raise RuntimeError(f"{missing} dev documents are not in the corpus export")
    texts = []
    for arxiv_id in document_ids:
        texts.append(arxiv_dev.document_text(rows[arxiv_id][1], "norm"))
    queries = []
    for arxiv_id in query_ids:
        queries.append(arxiv_dev.variant_text(rows[arxiv_id][0], "norm"))

    avg_len = measure_avg_len(texts)
    print(f"avg_len {avg_len:.2f} over {len(texts)} dev abstracts", flush=True)
    client = store.connect(load_settings().qdrant_url)
    report: dict[str, Any] = {
        "rule": "higher nDCG@10 on the arXiv dev set wins, an exact tie keeps sparse",
        "queries": len(query_ids),
        "documents": len(document_ids),
        "text": "normalized title as query, normalized abstract as document",
        "k": bm25.K,
        "b": bm25.B,
        "top_k": TOP_K,
        "sparse_avg_len": round(avg_len, 3),
        "qdrant_server": client.info().version,
        "qdrant_client": version("qdrant-client"),
        "fastembed": version("fastembed"),
        "options": {},
        "metrics": {},
    }
    per_option = {}
    for option in bm25.OPTIONS:
        build_seconds = build(client, option, document_ids, texts, avg_len)
        found, seconds = ranks(client, option, query_ids, queries, avg_len)
        per_option[option] = metrics.per_query(found)
        report["metrics"][option] = metrics.summarize(found)
        report["options"][option] = {
            "collection": COLLECTIONS[option],
            "build_seconds": round(build_seconds, 1),
            "no_hit_in_top_100": found.count(MISSED_RANK),
            "query_ms_p50": round(1000 * metrics.percentile(seconds, 0.5), 2),
            "query_ms_p95": round(1000 * metrics.percentile(seconds, 0.95), 2),
        }
        print(option, report["metrics"][option], report["options"][option], flush=True)
        if not args.keep:
            client.delete_collection(COLLECTIONS[option])
    delta = {}
    for name in REPORTED:
        delta[name] = metrics.paired_bootstrap(
            per_option["sparse"][name], per_option["fulltext"][name]
        )
    report["fulltext_minus_sparse"] = delta
    report["choice"] = choose(report["metrics"])
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("choice", report["choice"], delta["ndcg@10"])


if __name__ == "__main__":
    main()
