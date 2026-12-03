"""Encoder runtime: ONNX int8 against torch float32 on CPU, on A2 and A (phase 8).

Rule and setting in reports/serving.md. The pool vectors are read from the corpus encoding
(data/encode_index), the vectors of the index. The A documents are encoded on CPU by torch;
the queries, the A2 papers and the A documents are encoded by both runtimes. Exact cosine
search as in phase 7 (paper_radar.finetune.pilot.exact_top). Encodings are cached in
data/serving, keyed by the sha256 of the weights and of the ONNX file.
Needs the encode and onnx groups.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from paper_radar.embed import consistency, onnx_encoder, shards
from paper_radar.embed.export import CORPUS_FILE, DEFAULT_DIR, EXPORT_FILE
from paper_radar.embedding_model import INDEX_MODEL_DIR, INDEX_MODEL_SHA256
from paper_radar.eval import arxiv_dev, metrics
from paper_radar.finetune import pilot
from paper_radar.index import embeddings
from paper_radar.serving import sets

WORK_DIR = Path("data/serving")
REPORT = Path("reports/serving_encoder.json")
PHASE7_SCORES = Path("data/train_pilot_source2/train_pilot/source2/best_scores.json")
SET_NAMES = ("a2", "a")
CASES = ("queries", "queries_and_new_documents")
METRIC_NAMES = ("ndcg@10", "recall@100")
THROUGHPUT_SEED = 778
THROUGHPUT_DOCUMENTS = 1000
WARMUP = 20


def index_vectors(directory: Path, wanted: list[str]) -> np.ndarray:
    """Rows of the corpus encoding for the wanted ids, in their order."""
    position = {}
    for index, arxiv_id in enumerate(wanted):
        position[arxiv_id] = index
    found = np.empty((len(wanted), shards.EMBEDDING_DIM), dtype=np.float32)
    filled = 0
    for manifest in sorted(directory.glob("shard_*.json")):
        index = int(manifest.name[len("shard_") : -len(".json")])
        ids = shards.read_ids(shards.ids_path(directory, index))
        vectors = np.load(shards.npy_path(directory, index), mmap_mode="r")
        for offset, arxiv_id in enumerate(ids):
            if arxiv_id in position:
                found[position[arxiv_id]] = vectors[offset]
                filled += 1
    if filled != len(wanted):
        raise RuntimeError(f"{len(wanted) - filled} papers are missing from {directory}")
    return found


class Encoders:
    """torch (float32) and ONNX int8 on CPU, with the same number of threads."""

    def __init__(self, model_dir: Path, onnx_dir: Path) -> None:
        import torch

        from paper_radar.embed import encoder

        self.tokenizer, self.model = encoder.load_source("finetuned", "cpu", model_dir)
        self.threads = torch.get_num_threads()
        self.onnx_path = onnx_dir / onnx_encoder.INT8_FILE
        self.onnx_sha256 = shards.file_sha256(self.onnx_path)
        self.session = onnx_encoder.session(self.onnx_path, self.threads)

    def encode(self, runtime: str, texts: list[str], max_length: int) -> np.ndarray:
        from paper_radar.embed import encoder
        from paper_radar.encoder_service import MAX_BATCH, TOKEN_BUDGET

        if runtime == "torch":
            return encoder.encode(
                self.model,
                self.tokenizer,
                texts,
                max_length,
                "cpu",
                token_budget=TOKEN_BUDGET,
                max_batch=MAX_BATCH,
            )
        if runtime == "int8":
            return onnx_encoder.encode(
                self.session,
                self.tokenizer,
                texts,
                max_length,
                token_budget=TOKEN_BUDGET,
                max_batch=MAX_BATCH,
            )
        raise ValueError(f"unknown runtime {runtime}")


def cached(
    work_dir: Path, name: str, key: dict[str, str], compute: Any
) -> tuple[np.ndarray, float | None]:
    """(vectors, seconds or None when read from the cache)."""
    vectors_path = work_dir / f"{name}.npy"
    key_path = work_dir / f"{name}.json"
    if vectors_path.exists() and key_path.exists():
        if json.loads(key_path.read_text(encoding="utf-8")) == key:
            return np.load(vectors_path), None
    started = time.time()
    vectors = compute()
    seconds = time.time() - started
    np.save(vectors_path, vectors)
    key_path.write_text(json.dumps(key) + "\n", encoding="utf-8")
    return vectors, seconds


def rank(queries: np.ndarray, documents: np.ndarray, end: int) -> list[list[int]]:
    import torch

    return pilot.exact_top(torch.from_numpy(queries), torch.from_numpy(documents), [[0, end]], None)


def scores(rankings: list[list[int]], doc_ids: list[str], gold_ids: list[str]) -> dict:
    gold = []
    for arxiv_id in gold_ids:
        gold.append({arxiv_id: 1})
    return pilot.set_scores(rankings, doc_ids, gold)


def compare(reference: dict[str, list[float]], candidate: dict[str, list[float]]) -> dict:
    found = {}
    for name in METRIC_NAMES:
        found[name] = {
            "torch": round(metrics.mean(reference[name]), 5),
            "int8": round(metrics.mean(candidate[name]), 5),
            "difference": metrics.paired_bootstrap(reference[name], candidate[name]),
        }
    return found


def decide(comparisons: dict[str, Any]) -> bool:
    """ONNX int8 if, in both cases, the interval of d on A2 nDCG@10 is not entirely below 0."""
    for case in CASES:
        if comparisons[case]["a2"]["ndcg@10"]["difference"]["ci_high"] < 0:
            return False
    return True


def quality(encoders: Encoders, data: dict[str, Any], args: argparse.Namespace) -> dict:
    key = {"weights": INDEX_MODEL_SHA256, "onnx": encoders.onnx_sha256}
    seconds = {}
    vectors = {}
    jobs = [
        ("torch_a_documents", "torch", data["a"]["documents"], arxiv_dev.DOCUMENT_MAX_TOKENS),
        ("int8_a_documents", "int8", data["a"]["documents"], arxiv_dev.DOCUMENT_MAX_TOKENS),
        ("int8_a2_documents", "int8", data["a2"]["documents"], arxiv_dev.DOCUMENT_MAX_TOKENS),
    ]
    for runtime in ("torch", "int8"):
        for name in SET_NAMES:
            jobs.append(
                (
                    f"{runtime}_{name}_queries",
                    runtime,
                    data[name]["queries"],
                    arxiv_dev.QUERY_MAX_TOKENS,
                )
            )
    for name, runtime, texts, max_length in jobs:

        def compute(runtime: str = runtime, texts: list[str] = texts, length: int = max_length):
            return encoders.encode(runtime, texts, length)

        vectors[name], spent = cached(args.work_dir, name, key, compute)
        if spent is not None:
            seconds[name] = round(spent, 1)
        print(name, vectors[name].shape, seconds.get(name, "cached"), flush=True)

    pool = data["pool"]
    pool_vectors = index_vectors(args.embeddings, pool)
    pool_position = {}
    for index, arxiv_id in enumerate(pool):
        pool_position[arxiv_id] = index
    doc_ids = list(pool) + data["a"]["ids"]
    torch_docs = np.concatenate([pool_vectors, vectors["torch_a_documents"]])
    new_docs = np.concatenate([pool_vectors, vectors["int8_a_documents"]])
    for offset, arxiv_id in enumerate(data["a2"]["ids"]):
        new_docs[pool_position[arxiv_id]] = vectors["int8_a2_documents"][offset]
    ends = {"a2": len(pool), "a": len(doc_ids)}

    per_query: dict[str, Any] = {}
    comparisons: dict[str, Any] = {}
    for case in CASES:
        comparisons[case] = {}
    for name in SET_NAMES:
        reference = scores(
            rank(vectors[f"torch_{name}_queries"], torch_docs, ends[name]),
            doc_ids,
            data[name]["ids"],
        )
        int8_queries = scores(
            rank(vectors[f"int8_{name}_queries"], torch_docs, ends[name]),
            doc_ids,
            data[name]["ids"],
        )
        int8_both = scores(
            rank(vectors[f"int8_{name}_queries"], new_docs, ends[name]),
            doc_ids,
            data[name]["ids"],
        )
        per_query[name] = {
            "ids": data[name]["ids"],
            "torch": reference,
            "queries": int8_queries,
            "queries_and_new_documents": int8_both,
        }
        comparisons["queries"][name] = compare(reference, int8_queries)
        comparisons["queries_and_new_documents"][name] = compare(reference, int8_both)
    return {
        "comparisons": comparisons,
        "per_query": per_query,
        "encode_seconds": seconds,
        "cosine_to_torch": cosine_summary(vectors),
    }


def cosine_summary(vectors: dict[str, np.ndarray]) -> dict[str, Any]:
    found = {}
    for torch_name, int8_name in (
        ("torch_a_documents", "int8_a_documents"),
        ("torch_a2_queries", "int8_a2_queries"),
        ("torch_a_queries", "int8_a_queries"),
    ):
        values = (vectors[torch_name] * vectors[int8_name]).sum(axis=1)
        found[int8_name] = {
            "min": round(float(values.min()), 5),
            "median": round(float(np.median(values)), 5),
            "mean": round(float(values.mean()), 5),
        }
    return found


def percentiles(values: list[float]) -> dict[str, float]:
    return {
        "p50_ms": round(1000 * metrics.percentile(values, 0.5), 2),
        "p95_ms": round(1000 * metrics.percentile(values, 0.95), 2),
        "mean_ms": round(1000 * statistics.mean(values), 2),
    }


def speed(encoders: Encoders, queries: list[str], corpus_dir: Path) -> dict[str, Any]:
    export = json.loads((corpus_dir / EXPORT_FILE).read_text(encoding="utf-8"))
    positions = consistency.sample_positions(export["rows"], THROUGHPUT_DOCUMENTS, THROUGHPUT_SEED)
    _, documents = consistency.read_documents(
        corpus_dir / CORPUS_FILE, positions, export["shard_size"]
    )
    found: dict[str, Any] = {}
    for runtime in ("torch", "int8"):
        for query in queries[:WARMUP]:
            encoders.encode(runtime, [query], arxiv_dev.QUERY_MAX_TOKENS)
        timings = []
        for query in queries:
            started = time.perf_counter()
            encoders.encode(runtime, [query], arxiv_dev.QUERY_MAX_TOKENS)
            timings.append(time.perf_counter() - started)
        started = time.perf_counter()
        encoders.encode(runtime, documents, arxiv_dev.DOCUMENT_MAX_TOKENS)
        spent = time.perf_counter() - started
        found[runtime] = {
            "query": percentiles(timings),
            "documents_per_second": round(len(documents) / spent, 2),
        }
        print(runtime, found[runtime], flush=True)
    return found


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ONNX int8 against torch on A2 and A.")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--embeddings", type=Path, default=embeddings.DEFAULT_DIR)
    parser.add_argument("--model-dir", type=Path, default=INDEX_MODEL_DIR)
    parser.add_argument("--onnx-dir", type=Path, default=onnx_encoder.DEFAULT_DIR)
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--speed-only", action="store_true")
    parser.add_argument("--quality-only", action="store_true")
    args = parser.parse_args(argv)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    encoders = Encoders(args.model_dir, args.onnx_dir)
    data = sets.load(args.corpus_dir / CORPUS_FILE)
    report: dict[str, Any] = {}
    if args.report.exists():
        report = json.loads(args.report.read_text(encoding="utf-8"))
    report.update(
        {
            "model_sha256": INDEX_MODEL_SHA256,
            "onnx_sha256": encoders.onnx_sha256,
            "threads": encoders.threads,
            "counts": {
                "pool": len(data["pool"]),
                "a2": len(data["a2"]["ids"]),
                "a": len(data["a"]["ids"]),
            },
            "sizes_bytes": {
                "torch_safetensors": (args.model_dir / "model.safetensors").stat().st_size,
                "onnx_int8": encoders.onnx_path.stat().st_size,
            },
            "versions": {
                "torch": version("torch"),
                "transformers": version("transformers"),
                "onnxruntime": version("onnxruntime"),
            },
        }
    )
    if not args.quality_only:
        report["speed"] = speed(encoders, data["a2"]["queries"], args.corpus_dir)
    if not args.speed_only:
        found = quality(encoders, data, args)
        report["comparisons"] = found["comparisons"]
        report["cosine_to_torch"] = found["cosine_to_torch"]
        report["encode_seconds"] = found["encode_seconds"]
        report["onnx_int8_retained"] = decide(found["comparisons"])
        if PHASE7_SCORES.exists():
            phase7 = json.loads(PHASE7_SCORES.read_text(encoding="utf-8"))
            report["phase7_ndcg@10"] = {}
            for name in SET_NAMES:
                report["phase7_ndcg@10"][name] = round(metrics.mean(phase7[name]["ndcg@10"]), 5)
        (args.work_dir / "encoder_per_query.json").write_text(
            json.dumps(found["per_query"]) + "\n", encoding="utf-8"
        )
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
