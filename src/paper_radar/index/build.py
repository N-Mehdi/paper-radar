"""Load the corpus and its Kaggle embeddings into a new Qdrant collection.

The embedding output is checked first (manifests, checksums, ids against the export). Points
are streamed shard by shard; --start-shard resumes after an interruption, since point ids are
stable and an upsert overwrites. HNSW is built once every shard is in. The collection is
named explicitly and must not exist; its dense vectors are stored as production sets them
(paper_radar.serving.production.STORAGE). Searches and the daily sync reach it through the alias
store.COLLECTION once it has passed its checks (paper_radar.index.switch).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from paper_radar.embed import shards
from paper_radar.embed.export import CORPUS_FILE, DEFAULT_DIR, EXPORT_FILE
from paper_radar.index import bm25, embeddings, state, store
from paper_radar.serving import production
from paper_radar.text.normalize import document_text

# Phase 4 (base model, collection arxiv): reports/indexing_build.json.
REPORT = Path("reports/indexing_build_finetuned.json")
CHOICE = Path("reports/bm25_choice.json")
COLUMNS = (
    "arxiv_id",
    "version",
    "title",
    "abstract",
    "primary_category",
    "categories",
    "first_submitted_at",
    "update_date",
)
WORKERS = 8
UPLOAD_BATCH = 256
UPLOAD_PARALLEL = 4


def shard_texts(corpus: Path, index: int) -> tuple[list[dict[str, Any]], list[str]]:
    group = pq.ParquetFile(corpus).read_row_group(index, columns=list(COLUMNS))
    rows = group.to_pylist()
    texts = []
    for row in rows:
        texts.append(document_text(row["title"], row["abstract"]))
    return rows, texts


def shard_length_sum(arguments: tuple[Path, int]) -> tuple[int, int]:
    corpus, index = arguments
    _, texts = shard_texts(corpus, index)
    return bm25.length_sum(texts)


def corpus_avg_len(corpus: Path, shard_total: int) -> float:
    tasks = []
    for index in range(shard_total):
        tasks.append((corpus, index))
    with Pool(WORKERS) as pool:
        results = pool.map(shard_length_sum, tasks)
    total = 0
    count = 0
    for part_total, part_count in results:
        total += part_total
        count += part_count
    return total / count


def shard_points(
    rows: list[dict[str, Any]],
    texts: list[str],
    vectors: Any,
    option: str,
    sparse: list[Any] | None,
) -> Iterator[Any]:
    from qdrant_client import models

    for position, row in enumerate(rows):
        named: dict[str, Any] = {store.DENSE: vectors[position].tolist()}
        text = None
        if option == "sparse":
            named[store.SPARSE] = sparse[position]
        else:
            text = texts[position]
        yield models.PointStruct(
            id=store.point_id(row["arxiv_id"]), vector=named, payload=store.payload(row, text)
        )


def main(argv: list[str] | None = None) -> None:
    from paper_radar.config import load_settings

    parser = argparse.ArgumentParser(description="Build a new Qdrant collection.")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--embeddings", type=Path, default=embeddings.DEFAULT_DIR)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--bm25", choices=bm25.OPTIONS, default=None)
    parser.add_argument("--start-shard", type=int, default=0)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)

    corpus = args.corpus_dir / CORPUS_FILE
    export = json.loads((args.corpus_dir / EXPORT_FILE).read_text(encoding="utf-8"))
    src_dir = Path(__file__).resolve().parents[2]
    started = time.time()
    check = embeddings.verify(args.embeddings, corpus, export, src_dir)
    if check["problems"]:
        raise SystemExit("embedding output rejected: " + "; ".join(check["problems"]))
    print(f"embeddings verified: {check['rows']} rows, commit {check['commit']}", flush=True)
    verify_seconds = time.time() - started

    option = args.bm25
    if option is None:
        option = json.loads(CHOICE.read_text(encoding="utf-8"))["choice"]
    shard_total = check["shards"]
    report: dict[str, Any] = {
        "collection": args.collection,
        "bm25": option,
        "verification": check,
        "verify_seconds": round(verify_seconds, 1),
        "shards": {},
    }
    if args.start_shard:
        previous = json.loads(args.report.read_text(encoding="utf-8"))
        report["shards"] = previous.get("shards", {})
        report["avg_len"] = previous.get("avg_len")
    avg_len = report.get("avg_len")
    if option == "sparse" and avg_len is None:
        stamp = time.time()
        avg_len = corpus_avg_len(corpus, shard_total)
        # Not rounded: a resumed build and the daily sync must use the exact same value.
        report["avg_len"] = avg_len
        report["avg_len_seconds"] = round(time.time() - stamp, 1)
        print(f"avg_len {avg_len:.3f}", flush=True)

    client = store.connect(load_settings().qdrant_url)
    if args.collection in store.alias_names(client):
        raise SystemExit(f"{args.collection} is an alias; build into a collection name")
    if args.start_shard == 0:
        if client.collection_exists(args.collection):
            raise SystemExit(f"collection {args.collection} exists; resume with --start-shard")
        store.create_collection(
            client, args.collection, dense=True, bm25_option=option, storage=production.STORAGE
        )
    model = bm25.load_sparse_model(avg_len) if option == "sparse" else None
    upload_started = time.time()
    for index in range(args.start_shard, shard_total):
        stamp = time.time()
        rows, texts = shard_texts(corpus, index)
        vectors = embeddings.load_vectors(args.embeddings, index)
        ids = shards.read_ids(shards.ids_path(args.embeddings, index))
        sparse = None
        if option == "sparse":
            sparse = bm25.sparse_documents(model, texts, parallel=WORKERS)
        sparse_seconds = time.time() - stamp
        first = []
        for row in rows:
            first.append(row["arxiv_id"])
        if first != ids:
            raise SystemExit(f"shard {index}: ids differ from the corpus")
        client.upload_points(
            args.collection,
            points=shard_points(rows, texts, vectors, option, sparse),
            batch_size=UPLOAD_BATCH,
            parallel=UPLOAD_PARALLEL,
            wait=True,
        )
        report["shards"][str(index)] = {
            "rows": len(rows),
            "prepare_seconds": round(sparse_seconds, 1),
            "seconds": round(time.time() - stamp, 1),
        }
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"shard {index}: {len(rows)} points in {time.time() - stamp:.0f} s", flush=True)
    report["upload_seconds"] = round(time.time() - upload_started, 1)
    store.start_indexing(client, args.collection)
    report["index_seconds"] = round(store.wait_until_green(client, args.collection), 1)
    report["points"] = client.count(args.collection, exact=True).count
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if option == "sparse":
        state.write(client, args.collection, state.initial_state(report, export, check["source"]))
    print(f"done: {report['points']} points, HNSW in {report['index_seconds']} s")


if __name__ == "__main__":
    main()
