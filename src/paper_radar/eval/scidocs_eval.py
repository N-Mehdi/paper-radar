"""SCIDOCS evaluation of dense, BM25 and hybrid search, on all queries and leak-free ones.

The Kaggle vectors (kaggle/encode_scidocs) are checked against the local code and the pinned
SCIDOCS files, loaded into the Qdrant collection scidocs with BM25 sparse vectors (avg_len
measured on SCIDOCS, IDF from SCIDOCS), then every query retrieves its top 100:

- dense: HNSW, as in production, and an exact scan as reference;
- bm25: fastembed sparse query on the normalized title;
- hybrid: RRF (k=60) over the top 100 of dense (HNSW) and BM25.

Metrics are nDCG@10 and Recall@100 (trec_eval definitions, score 0 is not relevant), on the
1,000 queries and on the leak-free ones: queries whose title matches none of the arXiv papers
listed in splits/scidocs_leak/. Runs (top 100 ids per query) go to data/scidocs/runs, which is
not versioned.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from paper_radar.embed import shards
from paper_radar.embed.export import CORPUS_FILE, DEFAULT_DIR
from paper_radar.embedding_model import MODEL_ID, MODEL_REVISION
from paper_radar.eval import metrics, scidocs, scidocs_leaks
from paper_radar.index import bm25, store

COLLECTION = "scidocs"
TOP_K = 100
MODES = ("dense", "dense_exact", "bm25", "hybrid")
COMPARISONS = (
    ("dense", "bm25"),
    ("dense", "hybrid"),
    ("bm25", "hybrid"),
    ("dense", "dense_exact"),
)
PARTS = {"corpus": scidocs.DOCUMENT_MAX_TOKENS, "queries": scidocs.QUERY_MAX_TOKENS}
REPORT = Path("reports/scidocs_eval.json")
EMBEDDINGS_DIR = Path("data/kaggle_scidocs/scidocs")
RUNS_DIR = scidocs.DEFAULT_DIR / "runs"
UPLOAD_BATCH = 256
# BAAI/bge-base-en-v1.5 model card, model-index entry "MTEB SCIDOCS" (values in percent).
PUBLISHED = {"ndcg@10": 0.21731, "recall@100": 0.49563}


def verify_output(
    directory: Path, expected_ids: dict[str, list[str]], src_dir: Path
) -> dict[str, Any]:
    """Every check on the downloaded Kaggle output. problems is empty when all pass."""
    problems = []
    run = shards.read_manifest(directory / "run.json")
    if run is None:
        return {"problems": ["no run.json"]}
    expected = {
        "status": "complete",
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "text_code_sha256": shards.text_code_sha256(src_dir),
        "dim": shards.EMBEDDING_DIM,
        "sources": scidocs.source_record(),
    }
    for key, value in expected.items():
        if run.get(key) != value:
            problems.append(f"run.json {key} differs")
    parts = {}
    for name, max_length in PARTS.items():
        manifest = shards.read_manifest(directory / (name + ".json"))
        if manifest is None:
            problems.append(f"{name}: no manifest")
            continue
        vectors_path = directory / (name + ".npy")
        ids_path = directory / (name + ".ids.txt")
        if manifest.get("max_length") != max_length:
            problems.append(f"{name}: max_length differs")
        if manifest.get("commit") != run.get("commit"):
            problems.append(f"{name}: commit differs from run.json")
        if shards.file_sha256(vectors_path) != manifest.get("npy_sha256"):
            problems.append(f"{name}: npy checksum differs")
        if shards.file_sha256(ids_path) != manifest.get("ids_sha256"):
            problems.append(f"{name}: ids checksum differs")
        if shards.read_ids(ids_path) != expected_ids[name]:
            problems.append(f"{name}: ids differ from the SCIDOCS file order")
        vectors = np.load(vectors_path, mmap_mode="r")
        if vectors.shape != (len(expected_ids[name]), shards.EMBEDDING_DIM):
            problems.append(f"{name}: shape {vectors.shape}")
            continue
        if vectors.dtype != np.float32:
            problems.append(f"{name}: dtype {vectors.dtype}")
        norms = np.linalg.norm(vectors, axis=1)
        if np.abs(norms - 1.0).max() > shards.NORM_TOLERANCE:
            problems.append(f"{name}: vectors are not unit length")
        parts[name] = {
            "rows": int(vectors.shape[0]),
            "seconds": manifest.get("seconds"),
            "norm_min": float(norms.min()),
            "norm_max": float(norms.max()),
        }
    return {
        "problems": problems,
        "commit": run.get("commit"),
        "device": run.get("device"),
        "compute_dtype": run.get("compute_dtype"),
        "wall_seconds": run.get("wall_seconds"),
        "parts": parts,
    }


def leak_free_ids(queries: list[tuple[str, str]], corpus: Path, split_dir: Path) -> list[str]:
    """Ids of the queries whose title matches none of the leaked arXiv papers."""
    leak_titles = scidocs_leaks.arxiv_titles(corpus, scidocs_leaks.read_leak_ids(split_dir))
    titles = []
    for _, text in queries:
        titles.append(text)
    flags = scidocs_leaks.leaked_titles(titles, leak_titles)
    kept = []
    for position, (query_id, _) in enumerate(queries):
        if not flags[position]:
            kept.append(query_id)
    return kept


def ids_sha256(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def build_collection(
    client: Any, corpus: list[tuple[str, str, str]], vectors: np.ndarray, name: str = COLLECTION
) -> dict[str, Any]:
    from qdrant_client import models

    started = time.time()
    if client.collection_exists(name):
        client.delete_collection(name)
    store.create_collection(client, name, dense=True, bm25_option="sparse")
    texts = []
    for _, title, text in corpus:
        texts.append(scidocs.scidocs_document_text(title, text))
    total, count = bm25.length_sum(texts)
    avg_len = total / count
    model = bm25.load_sparse_model(avg_len)
    sparse = bm25.sparse_documents(model, texts)
    points = []
    for position, (doc_id, _, _) in enumerate(corpus):
        points.append(
            models.PointStruct(
                id=store.point_id(doc_id),
                vector={store.DENSE: vectors[position].tolist(), store.SPARSE: sparse[position]},
                payload={"doc_id": doc_id},
            )
        )
    client.upload_points(name, points=points, batch_size=UPLOAD_BATCH, wait=True)
    upload_seconds = time.time() - started
    store.start_indexing(client, name)
    index_seconds = store.wait_until_green(client, name, poll_seconds=2)
    return {
        "name": name,
        "points": client.count(name, exact=True).count,
        "avg_len": round(avg_len, 3),
        "upload_seconds": round(upload_seconds, 1),
        "index_seconds": round(index_seconds, 1),
        "model": model,
    }


def retrieve(
    client: Any,
    queries: list[tuple[str, str]],
    vectors: np.ndarray,
    model: Any,
    doc_of_point: dict[str, str],
    name: str = COLLECTION,
) -> dict[str, dict[str, list[str]]]:
    """mode -> query id -> top 100 document ids."""
    runs: dict[str, dict[str, list[str]]] = {}
    for mode in MODES:
        runs[mode] = {}
    for position, (query_id, text) in enumerate(queries):
        vector = vectors[position].tolist()
        query, using = store.bm25_request(
            "sparse", scidocs.scidocs_query_text(text, instruction=False), model
        )
        results = {
            "dense": store.dense_query(client, name, vector, TOP_K),
            "dense_exact": store.dense_query(client, name, vector, TOP_K, exact=True),
            "bm25": store.bm25_search(client, name, query, using, TOP_K),
            "hybrid": store.hybrid_search(client, name, vector, query, using, TOP_K),
        }
        for mode, hits in results.items():
            ranked = []
            for hit in hits.points:
                ranked.append(doc_of_point[str(hit.id)])
            runs[mode][query_id] = ranked
    return runs


def per_query_scores(
    run: dict[str, list[str]], relevant: dict[str, dict[str, int]], query_ids: list[str]
) -> dict[str, list[float]]:
    scores: dict[str, list[float]] = {"ndcg@10": [], "recall@100": []}
    for query_id in query_ids:
        ranked = run[query_id]
        scores["ndcg@10"].append(metrics.graded_ndcg(ranked, relevant[query_id], 10))
        scores["recall@100"].append(metrics.recall_at_k(ranked, relevant[query_id], 100))
    return scores


def evaluate(
    runs: dict[str, dict[str, list[str]]],
    relevant: dict[str, dict[str, int]],
    subsets: dict[str, list[str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(means by subset and mode, paired bootstrap differences by subset)."""
    means: dict[str, Any] = {}
    differences: dict[str, Any] = {}
    for subset, query_ids in subsets.items():
        scores = {}
        means[subset] = {}
        for mode in MODES:
            scores[mode] = per_query_scores(runs[mode], relevant, query_ids)
            means[subset][mode] = {}
            for name, values in scores[mode].items():
                means[subset][mode][name] = round(metrics.mean(values), 5)
        differences[subset] = {}
        for first, second in COMPARISONS:
            label = f"{second} - {first}"
            differences[subset][label] = {}
            for name in ("ndcg@10", "recall@100"):
                differences[subset][label][name] = metrics.paired_bootstrap(
                    scores[first][name], scores[second][name]
                )
    return means, differences


def main(argv: list[str] | None = None) -> None:
    from paper_radar.config import load_settings

    parser = argparse.ArgumentParser(description="Evaluate dense, BM25 and hybrid on SCIDOCS.")
    parser.add_argument("--embeddings", type=Path, default=EMBEDDINGS_DIR)
    parser.add_argument("--scidocs-dir", type=Path, default=scidocs.DEFAULT_DIR)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--split-dir", type=Path, default=scidocs_leaks.SPLIT_DIR)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)

    started = time.time()
    paths = scidocs.download(args.scidocs_dir)
    corpus = scidocs.read_corpus(paths["corpus"])
    queries = scidocs.read_queries(paths["queries"])
    relevant = scidocs.relevant(scidocs.read_qrels(paths["qrels"]))
    corpus_ids = []
    for doc_id, _, _ in corpus:
        corpus_ids.append(doc_id)
    query_ids = []
    for query_id, _ in queries:
        query_ids.append(query_id)
    src_dir = Path(__file__).resolve().parents[2]
    verification = verify_output(
        args.embeddings, {"corpus": corpus_ids, "queries": query_ids}, src_dir
    )
    if verification["problems"]:
        raise SystemExit("output check failed: " + "; ".join(verification["problems"]))
    print("Kaggle output verified", flush=True)
    missing = set(query_ids).difference(relevant)
    if missing:
        raise SystemExit(f"{len(missing)} queries have no relevant document")

    leak_free = leak_free_ids(queries, args.corpus_dir / CORPUS_FILE, args.split_dir)
    leaks = json.loads(scidocs_leaks.REPORT.read_text(encoding="utf-8"))
    leaked_queries = leaks["counts_by_role"]["query"]["any"]
    if len(query_ids) - len(leak_free) != leaked_queries:
        raise SystemExit(f"leak-free split differs from {scidocs_leaks.REPORT}")
    subsets = {"all": query_ids, "leak_free": leak_free}
    print(f"queries: {len(query_ids)} in all, {len(leak_free)} leak-free", flush=True)

    client = store.connect(load_settings().qdrant_url)
    corpus_vectors = np.load(args.embeddings / "corpus.npy")
    query_vectors = np.load(args.embeddings / "queries.npy")
    collection = build_collection(client, corpus, corpus_vectors)
    model = collection.pop("model")
    print(f"collection {COLLECTION}: {collection['points']} points", flush=True)
    doc_of_point = {}
    for doc_id in corpus_ids:
        doc_of_point[store.point_id(doc_id)] = doc_id
    search_started = time.time()
    runs = retrieve(client, queries, query_vectors, model, doc_of_point)
    search_seconds = time.time() - search_started
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    for mode, run in runs.items():
        (RUNS_DIR / (mode + ".json")).write_text(json.dumps(run) + "\n", encoding="utf-8")

    means, differences = evaluate(runs, relevant, subsets)
    report = {
        "sources": scidocs.source_record(),
        "kaggle": verification,
        "collection": collection,
        "queries": {
            "all": len(query_ids),
            "leak_free": len(leak_free),
            "leak_free_ids_sha256": ids_sha256(leak_free),
        },
        "top_k": TOP_K,
        "rrf_k": store.RRF_K,
        "prefetch_limit": store.PREFETCH_LIMIT,
        "published_dense": PUBLISHED,
        "metrics": means,
        "differences": differences,
        "bootstrap": "paired, 2000 resamples of queries, seed 0, 95% percentile interval",
        "seconds": {
            "search": round(search_seconds, 1),
            "total": round(time.time() - started, 1),
        },
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
