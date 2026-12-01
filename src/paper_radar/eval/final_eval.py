"""Final measure of phase 7: SCIDOCS and LitSearch, final model against the base model.

The final model is the retained checkpoint of the source 2 pilot (step 189), designated by
the rules of reports/finetune.md; its weights are checked by sha256. Both models encode
both benchmarks in the same Kaggle session with the same code (kaggle/final_eval):
documents are the normalized title and abstract (512 tokens), queries the normalized text
with the bge instruction (64 tokens), and each query keeps its top 100 by exact cosine.
The output holds document ids only, no text of either benchmark.

The local analysis computes per-query scores and paired bootstrap differences (final
minus base):

- SCIDOCS: nDCG@10 and Recall@100, on the 1,000 queries and the 846 leak-free ones;
- LitSearch: nDCG@10, Recall@5, Recall@20 and Recall@100, on the questions written by the
  authors (manual_*), those written by GPT-4 (inline_*) and all 597.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from paper_radar.embed import encoder, shards
from paper_radar.embed.export import CORPUS_FILE, DEFAULT_DIR
from paper_radar.embedding_model import MODEL_ID, MODEL_REVISION
from paper_radar.eval import litsearch, metrics, scidocs, scidocs_eval, scidocs_leaks
from paper_radar.finetune import pilot

FINAL_SOURCE = "source2"
FINAL_STEP = 189
FINAL_MODEL_FILE = "model.safetensors"
FINAL_MODEL_SHA256 = "40ffd31f34e20c35ec0a98583df9bdd5b09c04859bc627759bf7327e50ae123b"
MODELS = ("base", "final")
BENCHMARKS = ("scidocs", "litsearch")
TOP_K = 100
RUNS_FILE = "runs.json"
MANIFEST_FILE = "manifest.json"
OUTPUT_DIR = Path("data/final_eval/final_eval")
REPORT = Path("reports/final_eval.json")
METRICS = {
    "scidocs": ("ndcg@10", "recall@100"),
    "litsearch": ("ndcg@10", "recall@5", "recall@20", "recall@100"),
}
LITSEARCH_SUBSETS = ("authors", "gpt4")


def scidocs_items(paths: dict[str, Path]) -> dict[str, Any]:
    """Texts to encode and relevant documents of every SCIDOCS query, in file order."""
    items: dict[str, Any] = {"doc_ids": [], "doc_texts": [], "query_ids": [], "query_texts": []}
    for doc_id, title, text in scidocs.read_corpus(paths["corpus"]):
        items["doc_ids"].append(doc_id)
        items["doc_texts"].append(scidocs.scidocs_document_text(title, text))
    relevant = scidocs.relevant(scidocs.read_qrels(paths["qrels"]))
    items["relevant"] = {}
    for query_id, text in scidocs.read_queries(paths["queries"]):
        items["query_ids"].append(query_id)
        items["query_texts"].append(scidocs.scidocs_query_text(text))
        items["relevant"][query_id] = relevant[query_id]
    return items


def litsearch_items(paths: dict[str, Path]) -> dict[str, Any]:
    """Same for LitSearch; a query id is its position in the pinned query file."""
    items: dict[str, Any] = {"doc_ids": [], "doc_texts": [], "query_ids": [], "query_texts": []}
    for corpus_id, title, abstract in litsearch.read_corpus(paths):
        items["doc_ids"].append(str(corpus_id))
        items["doc_texts"].append(scidocs.scidocs_document_text(title, abstract))
    items["relevant"] = {}
    items["source"] = {}
    for position, row in enumerate(litsearch.read_queries(paths["query"])):
        query_id = str(position)
        items["query_ids"].append(query_id)
        items["query_texts"].append(scidocs.scidocs_query_text(row["query"]))
        gold = {}
        for corpus_id in row["corpusids"]:
            gold[str(corpus_id)] = 1
        items["relevant"][query_id] = gold
        items["source"][query_id] = row["source"]
    return items


def load_benchmarks(directory: Path, limit: int | None = None) -> dict[str, dict[str, Any]]:
    """Both benchmarks from the pinned Hub files. limit cuts each list, for local tests."""
    found = {
        "scidocs": scidocs_items(scidocs.download(directory / "scidocs")),
        "litsearch": litsearch_items(litsearch.download(directory / "litsearch")),
    }
    if limit is not None:
        for items in found.values():
            for key in ("doc_ids", "doc_texts", "query_ids", "query_texts"):
                items[key] = items[key][:limit]
    return found


def truncated(tokenizer: Any, texts: list[str], max_length: int) -> int:
    """Number of texts longer than max_length tokens."""
    count = 0
    for ids in tokenizer(texts)["input_ids"]:
        count += len(ids) > max_length
    return count


def rank(model: Any, tokenizer: Any, items: dict[str, Any], device: str) -> dict[str, list[str]]:
    """Top TOP_K document ids of every query by exact cosine."""
    import torch

    doc_vectors = encoder.encode(
        model, tokenizer, items["doc_texts"], scidocs.DOCUMENT_MAX_TOKENS, device
    )
    query_vectors = encoder.encode(
        model, tokenizer, items["query_texts"], scidocs.QUERY_MAX_TOKENS, device
    )
    ranked = pilot.exact_top(
        torch.from_numpy(query_vectors).to(device),
        torch.from_numpy(doc_vectors).to(device),
        [[0, len(items["doc_ids"])]],
        None,
        TOP_K,
    )
    run = {}
    for query_id, indexes in zip(items["query_ids"], ranked, strict=True):
        ids = []
        for index in indexes:
            ids.append(items["doc_ids"][index])
        run[query_id] = ids
    return run


def model_reference(name: str, final_dir: Path) -> tuple[str, str | None]:
    if name == "base":
        return MODEL_ID, MODEL_REVISION
    return str(final_dir), None


def run_all(
    final_dir: Path, output_dir: Path, device: str, work_dir: Path, limit: int | None = None
) -> dict[str, Any]:
    """Encode and rank both benchmarks with both models; write runs.json, then the manifest."""
    started = time.time()
    final_sha256 = shards.file_sha256(final_dir / FINAL_MODEL_FILE)
    if limit is None and final_sha256 != FINAL_MODEL_SHA256:
        raise RuntimeError(f"final model sha256 {final_sha256}, expected {FINAL_MODEL_SHA256}")
    benchmarks = load_benchmarks(work_dir, limit)
    runs: dict[str, dict[str, Any]] = {}
    seconds: dict[str, dict[str, float]] = {}
    truncation: dict[str, dict[str, int]] = {}
    for name in MODELS:
        model_name, revision = model_reference(name, final_dir)
        tokenizer, model = encoder.load_model(model_name, revision, device)
        runs[name] = {}
        seconds[name] = {}
        for benchmark in BENCHMARKS:
            items = benchmarks[benchmark]
            if name == "base":
                truncation[benchmark] = {
                    "documents": truncated(
                        tokenizer, items["doc_texts"], scidocs.DOCUMENT_MAX_TOKENS
                    ),
                    "queries": truncated(tokenizer, items["query_texts"], scidocs.QUERY_MAX_TOKENS),
                }
            part_started = time.time()
            runs[name][benchmark] = rank(model, tokenizer, items, device)
            seconds[name][benchmark] = round(time.time() - part_started, 1)
        del model
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_path = output_dir / RUNS_FILE
    temporary = runs_path.with_name(runs_path.name + ".tmp")
    temporary.write_text(json.dumps(runs), encoding="utf-8")
    temporary.replace(runs_path)
    counts = {}
    for benchmark in BENCHMARKS:
        counts[benchmark] = {
            "documents": len(benchmarks[benchmark]["doc_ids"]),
            "queries": len(benchmarks[benchmark]["query_ids"]),
        }
    manifest = {
        "status": "complete",
        "base": {"model": MODEL_ID, "revision": MODEL_REVISION},
        "final": {
            "source": FINAL_SOURCE,
            "step": FINAL_STEP,
            "model_sha256": final_sha256,
        },
        "sources": {
            "scidocs": scidocs.source_record(),
            "litsearch": scidocs.source_record(litsearch.sources()),
        },
        "counts": counts,
        "truncated": truncation,
        "top_k": TOP_K,
        "compute_dtype": encoder.compute_dtype(device),
        "seconds": seconds,
        "runs_sha256": shards.file_sha256(runs_path),
        "wall_seconds": round(time.time() - started, 1),
    }
    shards.write_manifest(output_dir / MANIFEST_FILE, manifest)
    return manifest


def query_scores(
    run: dict[str, list[str]],
    relevant: dict[str, dict[str, int]],
    query_ids: list[str],
    names: tuple[str, ...],
) -> dict[str, list[float]]:
    """Per-query values of each metric, in the order of query_ids."""
    found: dict[str, list[float]] = {}
    for name in names:
        found[name] = []
    for query_id in query_ids:
        ranked = run[query_id]
        for name in names:
            kind, cutoff = name.split("@")
            if kind == "ndcg":
                value = metrics.graded_ndcg(ranked, relevant[query_id], int(cutoff))
            else:
                value = metrics.recall_at_k(ranked, relevant[query_id], int(cutoff))
            found[name].append(value)
    return found


def compare_subset(
    runs: dict[str, dict[str, Any]],
    benchmark: str,
    relevant: dict[str, dict[str, int]],
    query_ids: list[str],
) -> dict[str, Any]:
    """Mean of each model and the paired difference final minus base, per metric."""
    names = METRICS[benchmark]
    base = query_scores(runs["base"][benchmark], relevant, query_ids, names)
    final = query_scores(runs["final"][benchmark], relevant, query_ids, names)
    result: dict[str, Any] = {"queries": len(query_ids)}
    for name in names:
        result[name] = {
            "base": round(metrics.mean(base[name]), 5),
            "final": round(metrics.mean(final[name]), 5),
            "difference": metrics.paired_bootstrap(base[name], final[name]),
        }
    return result


def litsearch_subsets(items: dict[str, Any]) -> dict[str, list[str]]:
    subsets: dict[str, list[str]] = {}
    for source in LITSEARCH_SUBSETS:
        subsets[source] = []
    for query_id in items["query_ids"]:
        subsets[items["source"][query_id]].append(query_id)
    subsets["all"] = list(items["query_ids"])
    return subsets


def verify_output(output_dir: Path) -> dict[str, Any]:
    """Manifest of the downloaded output; raises if a check fails."""
    manifest = shards.read_manifest(output_dir / MANIFEST_FILE)
    if manifest is None or manifest.get("status") != "complete":
        raise ValueError("the final evaluation output is not complete")
    if manifest["final"]["model_sha256"] != FINAL_MODEL_SHA256:
        raise ValueError("the output was not made with the final model")
    if shards.file_sha256(output_dir / RUNS_FILE) != manifest["runs_sha256"]:
        raise ValueError("runs.json differs from its manifest")
    if manifest["base"] != {"model": MODEL_ID, "revision": MODEL_REVISION}:
        raise ValueError("the base model differs")
    expected = {
        "scidocs": scidocs.source_record(),
        "litsearch": scidocs.source_record(litsearch.sources()),
    }
    if manifest["sources"] != expected:
        raise ValueError("benchmark files differ from the pinned ones")
    return manifest


def analyse(output_dir: Path, benchmark_dir: Path, corpus: Path, split_dir: Path) -> dict[str, Any]:
    manifest = verify_output(output_dir)
    runs = json.loads((output_dir / RUNS_FILE).read_text(encoding="utf-8"))
    scidocs_paths = scidocs.download(benchmark_dir / "scidocs")
    sci = scidocs_items(scidocs_paths)
    queries = scidocs.read_queries(scidocs_paths["queries"])
    leak_free = scidocs_eval.leak_free_ids(queries, corpus, split_dir)
    expected = json.loads(scidocs_eval.REPORT.read_text(encoding="utf-8"))
    if scidocs_eval.ids_sha256(leak_free) != expected["queries"]["leak_free_ids_sha256"]:
        raise ValueError("leak-free SCIDOCS queries differ from phase 5")
    lit = litsearch_items(litsearch.download(benchmark_dir / "litsearch"))
    results: dict[str, Any] = {"scidocs": {}, "litsearch": {}}
    for name, query_ids in (("all", sci["query_ids"]), ("leak_free", leak_free)):
        results["scidocs"][name] = compare_subset(runs, "scidocs", sci["relevant"], query_ids)
    for name, query_ids in litsearch_subsets(lit).items():
        results["litsearch"][name] = compare_subset(runs, "litsearch", lit["relevant"], query_ids)
    return {
        "final_model": manifest["final"],
        "base_model": manifest["base"],
        "sources": manifest["sources"],
        "counts": manifest["counts"],
        "truncated": manifest["truncated"],
        "search": f"exact cosine, top {TOP_K}, {manifest['compute_dtype']} encoding",
        "bootstrap": "paired, 2000 resamples of queries, seed 0, 95% percentile interval",
        "runs_sha256": manifest["runs_sha256"],
        "leak_free_ids_sha256": scidocs_eval.ids_sha256(leak_free),
        "seconds": manifest["seconds"],
        "wall_seconds": manifest["wall_seconds"],
        "results": results,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Final model against base on SCIDOCS and LitSearch."
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--benchmark-dir", type=Path, default=Path("data"))
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--split-dir", type=Path, default=scidocs_leaks.SPLIT_DIR)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)
    report = analyse(
        args.output_dir, args.benchmark_dir, args.corpus_dir / CORPUS_FILE, args.split_dir
    )
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["results"], indent=2))


if __name__ == "__main__":
    main()
