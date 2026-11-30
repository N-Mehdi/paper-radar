"""Measure the two query generators on Kaggle (GPU T4 x2) before the full generation.

The script clones paper-radar from GitHub (main), draws 2,000 training papers with a fixed
seed (paper_radar.finetune.splits.training_ids on the export of the dataset
paper-radar-corpus), gives each one its format (question or keywords, from a hash of the
arXiv id) and, for each generator (Granite 4.1 3B and SmolLM3 3B, pinned revisions):

1. generates with transformers in float16 on both T4, one process per GPU, greedy decoding,
   batches sorted by prompt length, and counts non-finite logits;
2. applies the shape checks of paper_radar.finetune.query_gen;
3. keeps a query if the base model (bge-base-en-v1.5, float16) finds its paper in the top 20
   of an exact search over the 3,269,967 Kaggle vectors of phase 4 (input
   paper-radar-encode-corpus).

Then, if the GPU driver supports CUDA 13, vLLM 0.33.0 is installed once in a separate
virtual environment created by uv and times the same prompts; a failure there is recorded,
not retried, and does not stop the run. Outputs: /kaggle/working/gen_benchmark/summary.json
and one JSONL file per generator.
"""

import glob
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO = "https://github.com/N-Mehdi/paper-radar.git"
OUTPUT_DIR = Path("/kaggle/working/gen_benchmark")
SEED = 20261203
SAMPLE = 2000
BATCH = 32
# vLLM 0.33 and later are built for CUDA 13 only; the Kaggle T4 driver reports CUDA 13.0.
VLLM_VERSION = "0.33.0"
VLLM_MIN_CUDA = (13, 0)
UV_VERSION = "0.12.21"


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def clone_repository():
    clone_dir = Path(tempfile.mkdtemp()) / "paper-radar"
    subprocess.run(["git", "clone", "--depth", "1", REPO, str(clone_dir)], check=True)
    sys.path.insert(0, str(clone_dir / "src"))
    commit = subprocess.run(
        ["git", "-C", str(clone_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return clone_dir, commit


def find_one(pattern):
    matches = glob.glob(pattern, recursive=True)
    if len(matches) != 1:
        raise RuntimeError(f"expected one match for {pattern}, found {matches}")
    return Path(matches[0])


def sample_papers(clone_dir, corpus):
    import pyarrow.parquet as pq

    from paper_radar.finetune import query_gen, splits

    training = splits.training_ids(corpus, clone_dir / "splits")
    picked = set(random.Random(SEED).sample(training, SAMPLE))  # noqa: S311, seeded draw
    papers = []
    table = pq.read_table(corpus, columns=["arxiv_id", "title", "abstract"])
    for row in table.to_pylist():
        if row["arxiv_id"] in picked:
            row["format"] = query_gen.format_of(row["arxiv_id"])
            papers.append(row)
    return papers, len(training)


def render_prompts(name, papers):
    """Chat-formatted prompts, with the fixed template date of query_gen."""
    from transformers import AutoTokenizer

    from paper_radar.finetune import query_gen

    model_id, revision = query_gen.GENERATORS[name]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    query_gen.prepare_tokenizer(name, tokenizer)
    prompts = []
    for paper in papers:
        prompts.append(query_gen.render_prompt(name, tokenizer, paper["abstract"], paper["format"]))
    return prompts


def generate_worker(rank, name, prompts, formats, out_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor

    from paper_radar.finetune import query_gen

    class FiniteCheck(LogitsProcessor):
        def __init__(self):
            self.bad_steps = 0

        def __call__(self, input_ids, scores):
            if not torch.isfinite(scores).all():
                self.bad_steps += 1
            return scores

    device = f"cuda:{rank}"
    model_id, revision = query_gen.GENERATORS[name]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.float16, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    mine = []
    for position in range(rank, len(prompts), 2):
        mine.append(position)
    results = {}
    check = FiniteCheck()
    tokens_in = 0
    tokens_out = 0
    started = time.time()
    for kind in query_gen.FORMATS:
        group = []
        for position in mine:
            if formats[position] == kind:
                group.append(position)
        lengths = {}
        for position in group:
            lengths[position] = len(
                tokenizer(prompts[position], add_special_tokens=False)["input_ids"]
            )
        group.sort(key=lambda position: lengths[position])
        for start in range(0, len(group), BATCH):
            batch = group[start : start + BATCH]
            texts = []
            for position in batch:
                texts.append(prompts[position])
            inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
            inputs = inputs.to(device)
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=query_gen.MAX_NEW_TOKENS[kind],
                    do_sample=False,
                    logits_processor=[check],
                    pad_token_id=tokenizer.pad_token_id,
                )
            new = output[:, inputs["input_ids"].shape[1] :]
            for offset, position in enumerate(batch):
                text = tokenizer.decode(new[offset], skip_special_tokens=True)
                results[position] = text
                tokens_out += int((new[offset] != tokenizer.pad_token_id).sum())
                tokens_in += lengths[position]
    seconds = time.time() - started
    record = {
        "results": results,
        "seconds": seconds,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "nonfinite_steps": check.bad_steps,
    }
    (out_dir / f"{name}_{rank}.json").write_text(json.dumps(record))


def run_generator(name, papers, work_dir):
    from paper_radar.finetune import query_gen

    prompts = render_prompts(name, papers)
    formats = []
    for paper in papers:
        formats.append(paper["format"])
    started = time.time()
    torch.multiprocessing.spawn(
        generate_worker, args=(name, prompts, formats, work_dir), nprocs=2, join=True
    )
    wall = time.time() - started
    raw = {}
    nonfinite = 0
    tokens_in = 0
    tokens_out = 0
    for rank in range(2):
        record = json.loads((work_dir / f"{name}_{rank}.json").read_text())
        for position, text in record["results"].items():
            raw[int(position)] = text
        nonfinite += record["nonfinite_steps"]
        tokens_in += record["tokens_in"]
        tokens_out += record["tokens_out"]
    rows = []
    for position, paper in enumerate(papers):
        query = query_gen.clean_output(raw[position])
        problems = query_gen.shape_problems(
            query, paper["format"], paper["title"], paper["abstract"]
        )
        rows.append(
            {
                "arxiv_id": paper["arxiv_id"],
                "format": paper["format"],
                "raw": raw[position],
                "query": query,
                "shape_problems": problems,
                "thinking_marker": bool(re.search(r"</?think>", raw[position])),
            }
        )
    timing = {
        "wall_seconds": round(wall, 1),
        "papers_per_second": round(len(papers) / wall, 2),
        "prompt_tokens": tokens_in,
        "generated_tokens": tokens_out,
        "nonfinite_logit_steps": nonfinite,
    }
    return prompts, rows, timing


def corpus_search(vectors_dir):
    """(ids, GPU matrices) of the Kaggle corpus vectors, half on each GPU, in float16."""
    from paper_radar.embed import shards

    ids = []
    halves = [[], []]
    index = 0
    total = len(glob.glob(str(vectors_dir / "shard_*.npy")))
    while index < total:
        ids.extend(shards.read_ids(shards.ids_path(vectors_dir, index)))
        half = 0 if index < total // 2 else 1
        halves[half].append(np.load(shards.npy_path(vectors_dir, index)).astype(np.float16))
        index += 1
    matrices = []
    for half in range(2):
        matrices.append(torch.from_numpy(np.concatenate(halves[half])).to(f"cuda:{half}"))
    return ids, matrices


def top_n_hits(queries, papers, ids, matrices, encoder_parts):
    """True when each query's paper is in the base top 20 over the whole corpus."""
    from paper_radar.embed import encoder
    from paper_radar.embedding_model import QUERY_INSTRUCTION
    from paper_radar.finetune import query_gen
    from paper_radar.text.normalize import normalize_text

    tokenizer, model = encoder_parts
    texts = []
    for query in queries:
        texts.append(QUERY_INSTRUCTION + normalize_text(query))
    vectors = encoder.encode(model, tokenizer, texts, 64, "cuda:0")
    offset = matrices[0].shape[0]
    hits = []
    for start in range(0, len(vectors), 256):
        block = torch.from_numpy(vectors[start : start + 256]).half()
        scores = []
        positions = []
        for half in range(2):
            part = block.to(f"cuda:{half}") @ matrices[half].T
            top = torch.topk(part.float(), query_gen.TOP_N, dim=1)
            scores.append(top.values.cpu())
            positions.append(top.indices.cpu() + (0 if half == 0 else offset))
        merged_scores = torch.cat(scores, dim=1)
        merged_positions = torch.cat(positions, dim=1)
        best = torch.topk(merged_scores, query_gen.TOP_N, dim=1).indices
        for row in range(block.shape[0]):
            found = set()
            for column in best[row].tolist():
                found.add(ids[int(merged_positions[row, column])])
            hits.append(papers[start + row]["arxiv_id"] in found)
    return hits


def cuda_version():
    text = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", text)
    return None if match is None else (int(match.group(1)), int(match.group(2)))


VLLM_SCRIPT = """
import json, sys, time
from vllm import LLM, SamplingParams
model_id, revision, prompts_path, out_path = sys.argv[1:5]
data = json.load(open(prompts_path))
llm = LLM(model=model_id, revision=revision, dtype="float16", gpu_memory_utilization=0.85,
          max_model_len=1024, seed=0)
started = time.time()
outputs = llm.generate(data["prompts"], [SamplingParams(temperature=0, max_tokens=m)
                                         for m in data["max_tokens"]])
seconds = time.time() - started
json.dump({"seconds": seconds, "texts": [o.outputs[0].text for o in outputs]}, open(out_path, "w"))
"""


def run_vllm(prompts_by_model, max_tokens, work_dir, reference):
    """Timing of vLLM on the same prompts, one process per GPU. Errors are returned."""
    from paper_radar.finetune import query_gen

    version = cuda_version()
    if version is None or version < VLLM_MIN_CUDA:
        return {"skipped": f"driver CUDA {version}, vLLM {VLLM_VERSION} needs 13.0"}
    env_dir = Path(tempfile.mkdtemp()) / "vllm-env"
    python = env_dir / "bin" / "python"
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", f"uv=={UV_VERSION}"], check=True
        )
        subprocess.run(
            [sys.executable, "-m", "uv", "venv", str(env_dir), "--python", sys.executable],
            check=True,
        )
        install = [sys.executable, "-m", "uv", "pip", "install", "--python", str(python)]
        subprocess.run([*install, f"vllm=={VLLM_VERSION}"], check=True, timeout=1800)
    except Exception as exc:  # one attempt only: record and go on
        return {"error": f"install: {type(exc).__name__}: {exc}"}
    script = work_dir / "vllm_run.py"
    script.write_text(VLLM_SCRIPT)
    report = {"version": VLLM_VERSION, "driver_cuda": version}
    for name, prompts in prompts_by_model.items():
        model_id, revision = query_gen.GENERATORS[name]
        processes = []
        for rank in range(2):
            part = {"prompts": prompts[rank::2], "max_tokens": max_tokens[rank::2]}
            path = work_dir / f"vllm_{name}_{rank}_in.json"
            path.write_text(json.dumps(part))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank))
            command = [
                str(python),
                str(script),
                model_id,
                revision,
                str(path),
                str(work_dir / f"vllm_{name}_{rank}_out.json"),
            ]
            processes.append(subprocess.Popen(command, env=env))
        started = time.time()
        codes = []
        for process in processes:
            try:
                codes.append(process.wait(timeout=3600))
            except subprocess.TimeoutExpired:
                process.kill()
                codes.append("timeout")
        wall = time.time() - started
        if codes != [0, 0]:
            report[name] = {"error": f"exit codes {codes}"}
            continue
        generate_seconds = []
        texts = [None] * len(prompts)
        for rank in range(2):
            out = json.loads((work_dir / f"vllm_{name}_{rank}_out.json").read_text())
            generate_seconds.append(out["seconds"])
            for offset, text in enumerate(out["texts"]):
                texts[rank + 2 * offset] = text
        same = 0
        copies = 0
        for position, text in enumerate(texts):
            query = query_gen.clean_output(text)
            same += query == query_gen.clean_output(reference[name][position])
            copies += query_gen.copies_example(query)
        report[name] = {
            "wall_seconds_with_load": round(wall, 1),
            "generate_seconds_max": round(max(generate_seconds), 1),
            "papers_per_second": round(len(prompts) / max(generate_seconds), 2),
            "same_query_as_transformers": round(same / len(prompts), 4),
            "example_copies": copies,
        }
    return report


def main():
    started = time.time()
    clone_dir, commit = clone_repository()
    if torch.cuda.device_count() < 2:
        raise RuntimeError("expected 2 GPUs")
    from importlib.metadata import version

    from paper_radar.embed import encoder
    from paper_radar.embedding_model import MODEL_ID, MODEL_REVISION
    from paper_radar.finetune import query_gen

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp())
    corpus = find_one("/kaggle/input/**/arxiv_corpus.parquet")
    vectors_dir = find_one("/kaggle/input/**/shard_00000.npy").parent
    papers, training_size = sample_papers(clone_dir, corpus)
    log(f"commit {commit}, {len(papers)} papers drawn from {training_size} training papers")

    summary = {
        "commit": commit,
        "seed": SEED,
        "sample": len(papers),
        "training_papers": training_size,
        "torch": torch.__version__,
        "transformers": version("transformers"),
        "gpu": torch.cuda.get_device_name(0),
        "driver_cuda": cuda_version(),
        "generators": {},
    }
    prompts_by_model = {}
    rows_by_model = {}
    for name in query_gen.GENERATORS:
        prompts, rows, timing = run_generator(name, papers, work_dir)
        prompts_by_model[name] = prompts
        rows_by_model[name] = rows
        summary["generators"][name] = {"timing": timing}
        log(f"{name}: {timing}")

    ids, matrices = corpus_search(vectors_dir)
    encoder_parts = encoder.load_model(MODEL_ID, MODEL_REVISION, "cuda:0")
    for name, rows in rows_by_model.items():
        kept = []
        for row in rows:
            if not row["shape_problems"]:
                kept.append(row)
        queries = []
        for row in kept:
            queries.append(row["query"])
        hits = top_n_hits(queries, kept, ids, matrices, encoder_parts) if kept else []
        for row, hit in zip(kept, hits, strict=True):
            row["top20"] = hit
        by_format = {}
        for kind in query_gen.FORMATS:
            total = 0
            shaped = 0
            retained = 0
            reasons = {}
            for row in rows:
                if row["format"] != kind:
                    continue
                total += 1
                for reason in row["shape_problems"]:
                    reasons[reason] = reasons.get(reason, 0) + 1
                if not row["shape_problems"]:
                    shaped += 1
                    if row.get("top20"):
                        retained += 1
            by_format[kind] = {
                "papers": total,
                "shape_ok": shaped,
                "top20_ok": retained,
                "retention": round(retained / total, 4) if total else None,
                "shape_reasons": reasons,
            }
        thinking = 0
        copies = {}
        for kind in query_gen.FORMATS:
            copies[kind] = 0
        for row in rows:
            thinking += row["thinking_marker"]
            row["example_copy"] = query_gen.copies_example(row["query"])
            copies[row["format"]] += row["example_copy"]
        summary["generators"][name]["example_copies"] = copies
        summary["generators"][name]["formats"] = by_format
        summary["generators"][name]["thinking_markers"] = thinking
        with open(OUTPUT_DIR / f"{name}.jsonl", "w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    del matrices
    torch.cuda.empty_cache()

    max_tokens = []
    for paper in papers:
        max_tokens.append(query_gen.MAX_NEW_TOKENS[paper["format"]])
    reference = {}
    for name, rows in rows_by_model.items():
        raw = []
        for row in rows:
            raw.append(row["raw"])
        reference[name] = raw
    summary["vllm"] = run_vllm(prompts_by_model, max_tokens, work_dir, reference)
    summary["wall_seconds"] = round(time.time() - started, 1)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    log(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
