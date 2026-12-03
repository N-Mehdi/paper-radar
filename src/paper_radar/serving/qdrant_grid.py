"""Vector storage and search depth in Qdrant, on A2 (phase 8).

Rule and setting in reports/serving.md. Three dense-only collections are built from the
corpus encoding (data/encode_index), identical except for the storage of the vectors:
float32 only, scalar int8 in RAM, binary in RAM; the original vectors stay on disk in all
three. Each is searched with hnsw_ef 64 and 128 by the 1,995 A2 queries (torch vectors from
paper_radar.serving.encoder_eval), against exact search over the same float32 vectors
(exact_rankings). Points carry no payload: a result is matched to its paper by the point id
(paper_radar.index.store.point_id).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from paper_radar.embed import shards
from paper_radar.embed.export import CORPUS_FILE, DEFAULT_DIR
from paper_radar.embedding_model import INDEX_MODEL_SHA256
from paper_radar.eval import metrics
from paper_radar.index import embeddings, store
from paper_radar.serving import encoder_eval, sets

REPORT = Path("reports/serving_qdrant.json")
PER_QUERY = Path("data/serving/qdrant_per_query.json")
PREFIX = "serving_"
STORAGES = ("float32", "int8", "binary")
HNSW_EF = (64, 128)
OVERSAMPLING = {"int8": 2.0, "binary": 3.0}
INT8_QUANTILE = 0.99
LIMIT = 100
UPLOAD_BATCH = 256
UPLOAD_PARALLEL = 4
# Bytes per vector of the representation searched in RAM (768 dimensions).
RAM_BYTES = {
    "float32": shards.EMBEDDING_DIM * 4,
    "int8": shards.EMBEDDING_DIM,
    "binary": shards.EMBEDDING_DIM // 8,
}
METRIC_NAMES = ("ndcg@10", "recall@100")
# Smallest vectors in RAM first, then the smaller hnsw_ef.
PREFERENCE = (
    ("binary", 64),
    ("binary", 128),
    ("int8", 64),
    ("int8", 128),
    ("float32", 64),
    ("float32", 128),
)
FALLBACK = ("float32", 128)


def collection_name(storage: str) -> str:
    return PREFIX + storage


def quantization_config(storage: str) -> Any:
    from qdrant_client import models

    if storage == "float32":
        return None
    if storage == "int8":
        return models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8,
                quantile=INT8_QUANTILE,
                memory=models.Memory.PINNED,
            )
        )
    if storage == "binary":
        return models.BinaryQuantization(
            binary=models.BinaryQuantizationConfig(
                encoding=models.BinaryQuantizationEncoding.ONE_BIT,
                memory=models.Memory.PINNED,
            )
        )
    raise ValueError(f"unknown storage {storage}")


def search_params(storage: str | None, hnsw_ef: int | None) -> Any:
    """Exact search over float32 when storage is None."""
    from qdrant_client import models

    if storage is None:
        return models.SearchParams(exact=True)
    if storage == "float32":
        return models.SearchParams(hnsw_ef=hnsw_ef)
    return models.SearchParams(
        hnsw_ef=hnsw_ef,
        quantization=models.QuantizationSearchParams(
            rescore=True, oversampling=OVERSAMPLING[storage]
        ),
    )


def create(client: Any, name: str, storage: str) -> None:
    from qdrant_client import models

    client.create_collection(
        name,
        vectors_config={
            store.DENSE: models.VectorParams(
                size=shards.EMBEDDING_DIM,
                distance=models.Distance.COSINE,
                datatype=models.Datatype.FLOAT32,
                memory=models.Memory.COLD,
            )
        },
        hnsw_config=models.HnswConfigDiff(m=store.HNSW_M, ef_construct=store.HNSW_EF_CONSTRUCT),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),
        quantization_config=quantization_config(storage),
    )


def build(client: Any, storage: str, directory: Path, start_shard: int = 0) -> dict[str, Any]:
    """Upload every shard into a new dense-only collection, then build HNSW."""
    from qdrant_client import models

    name = collection_name(storage)
    if start_shard == 0:
        if client.collection_exists(name):
            raise SystemExit(f"collection {name} exists; resume with --start-shard")
        create(client, name, storage)
    total = len(sorted(directory.glob("shard_*.json")))
    started = time.time()
    for index in range(start_shard, total):
        ids = shards.read_ids(shards.ids_path(directory, index))
        vectors = embeddings.load_vectors(directory, index)
        points = []
        for position, arxiv_id in enumerate(ids):
            points.append(
                models.PointStruct(
                    id=store.point_id(arxiv_id),
                    vector={store.DENSE: vectors[position].tolist()},
                )
            )
        client.upload_points(
            name, points=points, batch_size=UPLOAD_BATCH, parallel=UPLOAD_PARALLEL, wait=True
        )
        print(f"{name} shard {index}: {len(ids)} points", flush=True)
    upload_seconds = time.time() - started
    store.start_indexing(client, name)
    index_seconds = store.wait_until_green(client, name)
    return {
        "collection": name,
        "points": client.count(name, exact=True).count,
        "upload_seconds": round(upload_seconds, 1),
        "index_seconds": round(index_seconds, 1),
    }


def run_queries(
    client: Any, name: str, vectors: np.ndarray, params: Any, timed: bool
) -> tuple[list[list[str]], list[float]]:
    """Point ids of the top LIMIT per query, and the seconds of each request when timed."""
    rankings = []
    timings = []
    for row in vectors:
        started = time.perf_counter()
        response = client.query_points(
            name,
            query=row.tolist(),
            using=store.DENSE,
            limit=LIMIT,
            with_payload=False,
            search_params=params,
        )
        if timed:
            timings.append(time.perf_counter() - started)
        ranked = []
        for point in response.points:
            ranked.append(str(point.id))
        rankings.append(ranked)
    return rankings, timings


def exact_rankings(directory: Path, vectors: np.ndarray, block: int = 512) -> list[list[str]]:
    """Point ids of the exact top LIMIT per query over the float32 vectors of the shards.

    Same vectors and same cosine as an exact search in Qdrant, computed shard by shard with
    numpy: a full scan in Qdrant reads the 10 GB of the cold vectors for each query.
    """
    queries = np.ascontiguousarray(vectors, dtype=np.float32)
    best_scores = np.full((len(queries), 0), -np.inf, dtype=np.float32)
    best_ids = np.empty((len(queries), 0), dtype=object)
    total = len(sorted(directory.glob("shard_*.json")))
    for index in range(total):
        point_ids = []
        for arxiv_id in shards.read_ids(shards.ids_path(directory, index)):
            point_ids.append(store.point_id(arxiv_id))
        point_ids = np.array(point_ids, dtype=object)
        documents = np.asarray(embeddings.load_vectors(directory, index), dtype=np.float32)
        merged_scores = []
        merged_ids = []
        for begin in range(0, len(queries), block):
            found = queries[begin : begin + block] @ documents.T
            keep = min(LIMIT, found.shape[1])
            top = np.argpartition(-found, keep - 1, axis=1)[:, :keep]
            scores_part = np.concatenate(
                [best_scores[begin : begin + block], np.take_along_axis(found, top, axis=1)],
                axis=1,
            )
            ids_part = np.concatenate([best_ids[begin : begin + block], point_ids[top]], axis=1)
            order = np.argsort(-scores_part, axis=1, kind="stable")[:, :LIMIT]
            merged_scores.append(np.take_along_axis(scores_part, order, axis=1))
            merged_ids.append(np.take_along_axis(ids_part, order, axis=1))
        best_scores = np.concatenate(merged_scores, axis=0)
        best_ids = np.concatenate(merged_ids, axis=0)
    rankings = []
    for row in best_ids:
        ranked = []
        for point_id in row:
            ranked.append(str(point_id))
        rankings.append(ranked)
    return rankings


def scores(rankings: list[list[str]], gold_ids: list[str]) -> dict[str, list[float]]:
    found: dict[str, list[float]] = {"ndcg@10": [], "recall@100": []}
    for ranked, arxiv_id in zip(rankings, gold_ids, strict=True):
        relevant = {store.point_id(arxiv_id): 1}
        found["ndcg@10"].append(metrics.graded_ndcg(ranked, relevant, 10))
        found["recall@100"].append(metrics.recall_at_k(ranked, relevant, 100))
    return found


def admissible(differences: dict[str, Any]) -> bool:
    for name in METRIC_NAMES:
        if differences[name]["ci_high"] < 0:
            return False
    return True


def choose(results: dict[str, Any]) -> tuple[str, int]:
    for storage, hnsw_ef in PREFERENCE:
        if results[f"{storage}_ef{hnsw_ef}"]["admissible"]:
            return storage, hnsw_ef
    return FALLBACK


def query_vectors(work_dir: Path) -> np.ndarray:
    """torch vectors of the A2 queries, cached by encoder_eval for the retained weights."""
    key_path = work_dir / "torch_a2_queries.json"
    key = json.loads(key_path.read_text(encoding="utf-8"))
    if key.get("weights") != INDEX_MODEL_SHA256:
        raise RuntimeError("cached A2 query vectors are not those of the retained model")
    return np.load(work_dir / "torch_a2_queries.npy")


def collection_sizes(client: Any, name: str) -> dict[str, Any]:
    info = client.get_collection(name)
    return {
        "points": info.points_count,
        "segments": info.segments_count,
        "status": str(info.status),
    }


def measure(
    client: Any, gold_ids: list[str], vectors: np.ndarray, directory: Path
) -> dict[str, Any]:
    print("exact search", flush=True)
    exact = exact_rankings(directory, vectors)
    reference = scores(exact, gold_ids)
    per_query: dict[str, Any] = {"ids": gold_ids, "exact": reference}
    results: dict[str, Any] = {
        "exact": {
            "ndcg@10": round(metrics.mean(reference["ndcg@10"]), 5),
            "recall@100": round(metrics.mean(reference["recall@100"]), 5),
        }
    }
    for storage in STORAGES:
        name = collection_name(storage)
        for hnsw_ef in HNSW_EF:
            key = f"{storage}_ef{hnsw_ef}"
            params = search_params(storage, hnsw_ef)
            run_queries(client, name, vectors, params, False)
            rankings, timings = run_queries(client, name, vectors, params, True)
            found = scores(rankings, gold_ids)
            per_query[key] = found
            differences = {}
            for metric in METRIC_NAMES:
                differences[metric] = metrics.paired_bootstrap(reference[metric], found[metric])
            entry = {
                "ndcg@10": round(metrics.mean(found["ndcg@10"]), 5),
                "recall@100": round(metrics.mean(found["recall@100"]), 5),
                "difference": differences,
                "admissible": admissible(differences),
                "latency": encoder_eval.percentiles(timings),
            }
            results[key] = entry
            print(key, json.dumps(entry), flush=True)
    return {"results": results, "per_query": per_query}


def main(argv: list[str] | None = None) -> None:
    from paper_radar.config import load_settings

    parser = argparse.ArgumentParser(description="Qdrant storage and hnsw_ef grid on A2.")
    parser.add_argument("--build", choices=STORAGES, default=None)
    parser.add_argument("--start-shard", type=int, default=0)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--embeddings", type=Path, default=embeddings.DEFAULT_DIR)
    parser.add_argument("--work-dir", type=Path, default=encoder_eval.WORK_DIR)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)

    client = store.connect(load_settings().qdrant_url, timeout=600)
    report: dict[str, Any] = {}
    if args.report.exists():
        report = json.loads(args.report.read_text(encoding="utf-8"))
    if args.build is not None:
        built = build(client, args.build, args.embeddings, args.start_shard)
        report.setdefault("builds", {})[args.build] = built
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(built, indent=2))
        return

    gold_ids, _ = sets.read_a2()
    vectors = query_vectors(args.work_dir)
    if len(vectors) != len(gold_ids):
        raise RuntimeError("A2 query vectors and ids differ in number")
    found = measure(client, gold_ids, vectors, args.embeddings)
    storage, hnsw_ef = choose(found["results"])
    points = client.count(collection_name("float32"), exact=True).count
    ram = {}
    for name in STORAGES:
        ram[name] = RAM_BYTES[name] * points
    collections = {}
    for name in STORAGES:
        collections[name] = collection_sizes(client, collection_name(name))
    report.update(
        {
            "queries": len(gold_ids),
            "corpus": str(args.corpus_dir / CORPUS_FILE),
            "oversampling": OVERSAMPLING,
            "int8_quantile": INT8_QUANTILE,
            "limit": LIMIT,
            "vectors_in_ram_bytes": ram,
            "collections": collections,
            "results": found["results"],
            "chosen": {"storage": storage, "hnsw_ef": hnsw_ef},
        }
    )
    PER_QUERY.parent.mkdir(parents=True, exist_ok=True)
    PER_QUERY.write_text(json.dumps(found["per_query"]) + "\n", encoding="utf-8")
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["chosen"]))


if __name__ == "__main__":
    main()
