"""Base model on validation A and C: exact dense search and BM25, nDCG@10 and Recall@100.

Dense candidates use the Kaggle vectors of phase 4 (float16 compute) for every unchanged
paper; the A documents (a sentence removed) and all queries are encoded here on CPU in
float32 with the shared encoder, queries with the bge instruction and 64 tokens. The two
agree to a cosine of 0.9999995 (phase 4 check). BM25 is the sparse option of the
collection, in throwaway Qdrant collections, as a measure of lexical difficulty. Intervals
are 95% bootstrap intervals of the mean over queries.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from paper_radar.embed import encoder, shards
from paper_radar.embed.export import CORPUS_FILE, DEFAULT_DIR
from paper_radar.embedding_model import MODEL_ID, MODEL_REVISION, QUERY_INSTRUCTION
from paper_radar.eval import arxiv_dev, metrics
from paper_radar.finetune import splits, validation
from paper_radar.index import bm25, store
from paper_radar.text.normalize import document_text, normalize_text

REPORT = Path("reports/validation_base.json")
EMBEDDINGS_DIR = Path("data/embeddings")
CACHE_DIR = Path("data/validation")
TOP_K = 100
CHUNK = 256
CPU_TOKEN_BUDGET = 8192
CPU_MAX_BATCH = 64
QUERY_MAX_TOKENS = 64
DOCUMENT_MAX_TOKENS = 512


def kaggle_lookup(directory: Path) -> dict[str, tuple[int, int]]:
    """arxiv_id -> (shard, row) over the Kaggle shards."""
    lookup = {}
    index = 0
    while shards.ids_path(directory, index).exists():
        for row, arxiv_id in enumerate(shards.read_ids(shards.ids_path(directory, index))):
            lookup[arxiv_id] = (index, row)
        index += 1
    return lookup


def gather(directory: Path, ids: list[str], lookup: dict[str, tuple[int, int]]) -> np.ndarray:
    """Kaggle vectors of ids, in the order of ids."""
    vectors = np.empty((len(ids), shards.EMBEDDING_DIM), dtype=np.float32)
    by_shard: dict[int, list[tuple[int, int]]] = {}
    for position, arxiv_id in enumerate(ids):
        shard, row = lookup[arxiv_id]
        by_shard.setdefault(shard, []).append((position, row))
    for shard, pairs in by_shard.items():
        stored = np.load(shards.npy_path(directory, shard), mmap_mode="r")
        positions = []
        rows = []
        for position, row in pairs:
            positions.append(position)
            rows.append(row)
        vectors[positions] = stored[rows]
    return vectors


def exact_top(
    queries: np.ndarray, candidates: np.ndarray, exclude: list[int] | None = None, k: int = TOP_K
) -> list[list[int]]:
    """Candidate indexes of the k best cosines per query; exclude[i] is left out for query i."""
    ranked = []
    for start in range(0, len(queries), CHUNK):
        scores = queries[start : start + CHUNK] @ candidates.T
        if exclude is not None:
            for offset in range(scores.shape[0]):
                if exclude[start + offset] >= 0:
                    scores[offset, exclude[start + offset]] = -np.inf
        top = np.argpartition(-scores, k, axis=1)[:, :k]
        for offset in range(scores.shape[0]):
            order = top[offset][np.argsort(-scores[offset, top[offset]])]
            ranked.append(order.tolist())
    return ranked


def scores_of(rankings: list[list[str]], relevant: list[dict[str, int]]) -> dict[str, list[float]]:
    found: dict[str, list[float]] = {"ndcg@10": [], "recall@100": []}
    for ranked, gold in zip(rankings, relevant, strict=True):
        found["ndcg@10"].append(metrics.graded_ndcg(ranked, gold, 10))
        found["recall@100"].append(metrics.recall_at_k(ranked, gold, 100))
    return found


def interval(values: list[float]) -> dict[str, float]:
    """Mean and its 95% bootstrap interval (paired with zeros, so the delta is the mean)."""
    zeros = []
    for _ in values:
        zeros.append(0.0)
    summary = metrics.paired_bootstrap(zeros, values)
    return {
        "mean": summary["delta"],
        "ci_low": summary["ci_low"],
        "ci_high": summary["ci_high"],
        "half_width": round((summary["ci_high"] - summary["ci_low"]) / 2, 5),
    }


_MODEL: dict[str, Any] = {}


def cpu_model() -> tuple[Any, Any]:
    if "loaded" not in _MODEL:
        _MODEL["loaded"] = encoder.load_model(MODEL_ID, MODEL_REVISION, "cpu")
    return _MODEL["loaded"]


def encode_cached(name: str, texts: list[str], max_length: int) -> np.ndarray:
    """CPU vectors, kept in data/validation keyed by a hash of the texts."""
    import hashlib

    digest = hashlib.sha256(
        json.dumps([MODEL_ID, MODEL_REVISION, max_length, texts]).encode("utf-8")
    ).hexdigest()
    path = CACHE_DIR / f"{name}_{digest[:16]}.npy"
    if path.exists():
        return np.load(path)
    tokenizer, network = cpu_model()
    vectors = encoder.encode(
        network,
        tokenizer,
        texts,
        max_length,
        "cpu",
        token_budget=CPU_TOKEN_BUDGET,
        max_batch=CPU_MAX_BATCH,
    )
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def bm25_rankings(
    client: Any, name: str, doc_ids: list[str], doc_texts: list[str], queries: list[str]
) -> list[list[str]]:
    from qdrant_client import models

    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config={},
        sparse_vectors_config={
            store.SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )
    try:
        total, count = bm25.length_sum(doc_texts)
        model = bm25.load_sparse_model(total / count)
        sparse = bm25.sparse_documents(model, doc_texts, parallel=8)
        points = []
        for position, arxiv_id in enumerate(doc_ids):
            points.append(
                models.PointStruct(
                    id=store.point_id(arxiv_id),
                    vector={store.SPARSE: sparse[position]},
                    payload={"arxiv_id": arxiv_id},
                )
            )
        client.upload_points(name, points=points, batch_size=1024, parallel=4, wait=True)
        rankings = []
        for text in queries:
            query, using = store.bm25_request("sparse", text, model)
            hits = store.bm25_search(client, name, query, using, TOP_K, with_payload=["arxiv_id"])
            ranked = []
            for hit in hits.points:
                ranked.append(hit.payload["arxiv_id"])
            rankings.append(ranked)
        return rankings
    finally:
        client.delete_collection(name)


def summarize(dense: dict[str, list[float]], lexical: dict[str, list[float]]) -> dict[str, Any]:
    result: dict[str, Any] = {"dense": {}, "bm25": {}}
    for metric in ("ndcg@10", "recall@100"):
        result["dense"][metric] = interval(dense[metric])
        result["bm25"][metric] = interval(lexical[metric])
    return result


def main(argv: list[str] | None = None) -> None:
    from paper_radar.config import load_settings

    parser = argparse.ArgumentParser(description="Measure the base model on validation A and C.")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--embeddings", type=Path, default=EMBEDDINGS_DIR)
    parser.add_argument("--split-root", type=Path, default=splits.SPLIT_ROOT)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)

    started = time.time()
    directory = args.split_root / splits.VALIDATION_DIR
    a_pairs = splits.read_pairs(directory / splits.A_QUERIES_FILE)
    c_qrels = splits.read_pairs(directory / splits.C_QRELS_FILE)
    pool = arxiv_dev.read_ids(directory / splits.POOL_FILE)
    c_relevant: dict[str, dict[str, int]] = {}
    c_papers = set()
    for query_id, relevant_id in c_qrels:
        c_relevant.setdefault(query_id, {})[relevant_id] = 1
        c_papers.add(query_id)
        c_papers.add(relevant_id)
    c_queries = sorted(c_relevant)
    c_docs = sorted(c_papers)
    a_ids = []
    for arxiv_id, _ in a_pairs:
        a_ids.append(arxiv_id)
    needed = set(pool) | set(a_ids) | c_papers
    rows = validation.read_rows(args.corpus_dir / CORPUS_FILE, needed)

    a_queries = []
    a_documents = []
    for arxiv_id, index_text in a_pairs:
        parts = validation.abstract_sentences(rows[arxiv_id]["abstract"])
        index = int(index_text)
        a_queries.append(validation.a_query(parts, index))
        a_documents.append(validation.a_document(rows[arxiv_id]["title"], parts, index))
    c_query_texts = []
    for arxiv_id in c_queries:
        c_query_texts.append(normalize_text(rows[arxiv_id]["title"]))

    with_instruction = []
    for text in a_queries:
        with_instruction.append(QUERY_INSTRUCTION + text)
    a_query_vectors = encode_cached("a_queries", with_instruction, QUERY_MAX_TOKENS)
    a_doc_vectors = encode_cached("a_documents", a_documents, DOCUMENT_MAX_TOKENS)
    with_instruction = []
    for text in c_query_texts:
        with_instruction.append(QUERY_INSTRUCTION + text)
    c_query_vectors = encode_cached("c_queries", with_instruction, QUERY_MAX_TOKENS)
    encode_seconds = time.time() - started

    lookup = kaggle_lookup(args.embeddings)
    pool_vectors = gather(args.embeddings, pool, lookup)
    c_doc_vectors = gather(args.embeddings, c_docs, lookup)

    a_candidates = pool + a_ids
    a_top = exact_top(a_query_vectors, np.concatenate([pool_vectors, a_doc_vectors]))
    c_candidates = pool + c_docs
    c_position = {}
    for position, arxiv_id in enumerate(c_candidates):
        c_position[arxiv_id] = position
    exclude = []
    for arxiv_id in c_queries:
        exclude.append(c_position[arxiv_id])
    c_top = exact_top(c_query_vectors, np.concatenate([pool_vectors, c_doc_vectors]), exclude)

    a_rankings = []
    for ranked in a_top:
        ids = []
        for index in ranked:
            ids.append(a_candidates[index])
        a_rankings.append(ids)
    c_rankings = []
    for ranked in c_top:
        ids = []
        for index in ranked:
            ids.append(c_candidates[index])
        c_rankings.append(ids)
    a_gold = []
    for arxiv_id in a_ids:
        a_gold.append({arxiv_id: 1})
    c_gold = []
    for arxiv_id in c_queries:
        c_gold.append(c_relevant[arxiv_id])

    client = store.connect(load_settings().qdrant_url)
    pool_texts = []
    for arxiv_id in pool:
        pool_texts.append(document_text(rows[arxiv_id]["title"], rows[arxiv_id]["abstract"]))
    c_doc_texts = []
    for arxiv_id in c_docs:
        c_doc_texts.append(document_text(rows[arxiv_id]["title"], rows[arxiv_id]["abstract"]))
    a_bm25 = bm25_rankings(
        client, "validation_bm25_a", a_candidates, pool_texts + a_documents, a_queries
    )
    c_bm25 = []
    c_bm25_all = bm25_rankings(
        client, "validation_bm25_c", c_candidates, pool_texts + c_doc_texts, c_query_texts
    )
    for position, ranked in enumerate(c_bm25_all):
        kept = []
        for arxiv_id in ranked:
            if arxiv_id != c_queries[position]:
                kept.append(arxiv_id)
        c_bm25.append(kept)

    relevant_counts = []
    for gold in c_gold:
        relevant_counts.append(len(gold))
    report = {
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "manifest": json.loads((directory / "manifest.json").read_text(encoding="utf-8")),
        "a": {
            "queries": len(a_ids),
            "candidates": len(a_candidates),
            "relevant_per_query": 1,
            **summarize(scores_of(a_rankings, a_gold), scores_of(a_bm25, a_gold)),
        },
        "c": {
            "queries": len(c_queries),
            "candidates": len(c_candidates) - 1,
            "relevant_per_query": round(metrics.mean(relevant_counts), 2),
            **summarize(scores_of(c_rankings, c_gold), scores_of(c_bm25, c_gold)),
        },
        "notes": "dense: exact cosine; C excludes the query paper from its candidates",
        "seconds": {"encode": round(encode_seconds, 1), "total": round(time.time() - started, 1)},
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
