"""Search latency on a collection (named, not the alias): dense, BM25 and hybrid RRF (k=60), top 10.

For each mode, Qdrant is stopped, the page cache of its storage files is dropped from a
throwaway container on the same volume (dd iflag=nocache, which calls posix_fadvise
DONTNEED), and Qdrant is started again. Then pass 1 is measured cold, pass 2 is a warm-up
that is not measured, and pass 3 is measured warm. The queries are 1,000 dev titles drawn
with a fixed seed, sent one at a time over gRPC; times are client-side wall times. Dense
query vectors come from the Kaggle run, so the query encoder is not timed here (it is
measured with the ONNX encoder in phase 8). fastembed query encoding for the sparse
BM25 option is timed apart.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from paper_radar.embed.export import CORPUS_FILE, DEFAULT_DIR
from paper_radar.eval import arxiv_dev, metrics
from paper_radar.index import bm25, build, embeddings, store

SEED = 20261201
SAMPLE = 1000
TOP_K = 10
MODES = ("dense", "bm25", "hybrid")
REPORT = Path("reports/latency.json")
STORAGE = "/qdrant/storage"
EVICT = (
    "shopt -s globstar; for f in " + STORAGE + "/**; do"
    ' [ -f "$f" ] && dd if="$f" iflag=nocache count=0 status=none; done'
)


def compose(*arguments: str) -> str:
    completed = subprocess.run(  # noqa: S603, fixed docker compose arguments
        ["docker", "compose", *arguments],  # noqa: S607, docker from PATH
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def storage_bytes(collection: str) -> dict[str, int]:
    """Allocated and apparent bytes of the collection directory inside the container."""
    script = (
        "shopt -s globstar; used=0; size=0; for f in "
        + STORAGE
        + "/collections/"
        + collection
        + '/**; do [ -f "$f" ] || continue; used=$((used + $(stat -c "%b*%B" "$f")));'
        ' size=$((size + $(stat -c "%s" "$f"))); done; echo "$used $size"'
    )
    used, size = compose("exec", "-T", "qdrant", "bash", "-c", script).split()
    return {"allocated": int(used), "apparent": int(size)}


def machine() -> dict[str, Any]:
    memory_kb = 0
    with open("/proc/meminfo", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("MemTotal:"):
                memory_kb = int(line.split()[1])
    cpu = platform.processor()
    with open("/proc/cpuinfo", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return {"ram_bytes": memory_kb * 1024, "cpu": cpu, "logical_cpus": os.cpu_count()}


def container_memory() -> str:
    container = compose("ps", "-q", "qdrant")
    completed = subprocess.run(  # noqa: S603, fixed docker arguments
        ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", container],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def cold_restart(url: str, collection: str) -> Any:
    from qdrant_client import models

    # fadvise does not drop pages that Qdrant still maps, so evict while it is stopped.
    compose("stop", "qdrant")
    compose("run", "--rm", "--no-deps", "-T", "--entrypoint", "bash", "qdrant", "-c", EVICT)
    compose("start", "qdrant")
    while True:
        try:
            client = store.connect(url)
            if client.get_collection(collection).status == models.CollectionStatus.GREEN:
                return client
        except Exception:  # noqa: S110, the server is still starting
            pass
        time.sleep(1)


def one_pass(
    client: Any, collection: str, mode: str, requests: list[dict[str, Any]]
) -> list[float]:
    seconds = []
    for request in requests:
        started = time.perf_counter()
        if mode == "dense":
            store.dense_query(client, collection, request["vector"], TOP_K)
        elif mode == "bm25":
            store.bm25_search(client, collection, request["query"], request["using"], TOP_K)
        else:
            store.hybrid_search(
                client, collection, request["vector"], request["query"], request["using"], TOP_K
            )
        seconds.append(time.perf_counter() - started)
    return seconds


def summary(seconds: list[float]) -> dict[str, float]:
    return {
        "p50_ms": round(1000 * metrics.percentile(seconds, 0.50), 2),
        "p95_ms": round(1000 * metrics.percentile(seconds, 0.95), 2),
        "mean_ms": round(1000 * metrics.mean(seconds), 2),
    }


def build_requests(
    embeddings_dir: Path, corpus: Path, option: str, avg_len: float
) -> tuple[list[dict[str, Any]], list[float]]:
    query_ids, vectors = embeddings.dev_queries(embeddings_dir)
    picked = sorted(random.Random(SEED).sample(range(len(query_ids)), SAMPLE))  # noqa: S311
    wanted = set()
    for position in picked:
        wanted.add(query_ids[position])
    table = pq.read_table(corpus, columns=["arxiv_id", "title"])
    titles = {}
    for arxiv_id, title in zip(
        table.column("arxiv_id").to_pylist(), table.column("title").to_pylist(), strict=True
    ):
        if arxiv_id in wanted:
            titles[arxiv_id] = title
    model = bm25.load_sparse_model(avg_len) if option == "sparse" else None
    requests = []
    encode_seconds = []
    for position in picked:
        text = arxiv_dev.variant_text(titles[query_ids[position]], "norm")
        started = time.perf_counter()
        query, using = store.bm25_request(option, text, model)
        encode_seconds.append(time.perf_counter() - started)
        requests.append({"vector": vectors[position].tolist(), "query": query, "using": using})
    return requests, encode_seconds


def main(argv: list[str] | None = None) -> None:
    from paper_radar.config import load_settings

    parser = argparse.ArgumentParser(description="Measure search latency on a collection.")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--embeddings", type=Path, default=embeddings.DEFAULT_DIR)
    # The storage directory is named after the collection, not after an alias.
    parser.add_argument("--collection", required=True)
    parser.add_argument("--build-report", type=Path, default=build.REPORT)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)

    built = json.loads(args.build_report.read_text(encoding="utf-8"))
    option = built["bm25"]
    url = load_settings().qdrant_url
    requests, encode_seconds = build_requests(
        args.embeddings, args.corpus_dir / CORPUS_FILE, option, built.get("avg_len") or 256.0
    )
    report: dict[str, Any] = {
        "machine": machine(),
        "qdrant_storage_bytes": storage_bytes(args.collection),
        "bm25": option,
        "queries": len(requests),
        "top_k": TOP_K,
        "rrf_k": store.RRF_K,
        "prefetch_limit": store.PREFETCH_LIMIT,
        "transport": "gRPC, one query at a time, client-side wall time",
        "qdrant_client": version("qdrant-client"),
        "modes": {},
    }
    if option == "sparse":
        report["bm25_query_encoding"] = summary(encode_seconds)
    for mode in MODES:
        client = cold_restart(url, args.collection)
        cold = one_pass(client, args.collection, mode, requests)
        one_pass(client, args.collection, mode, requests)
        warm = one_pass(client, args.collection, mode, requests)
        report["modes"][mode] = {"cold": summary(cold), "warm": summary(warm)}
        report["modes"][mode]["qdrant_memory_after"] = container_memory()
        print(mode, report["modes"][mode], flush=True)
    report["qdrant_server"] = client.info().version
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
