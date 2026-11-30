"""Full query generation for the phase 7 pilot on Kaggle (GPU T4 x2), with vLLM 0.33.0.

The script clones paper-radar from GitHub (main) and follows paper_radar.finetune.generation:
Granite 4.1 3B writes one query per training paper, chunk after chunk in a seeded order,
until 100,000 pairs pass the shape checks and the top-20 filter (exact search over the
Kaggle vectors of phase 4, input paper-radar-encode-corpus); then SmolLM3 3B writes the
2,500 queries of validation A2, checked for shape only.

Outputs in /kaggle/working/gen_pairs: raw/ and checked/ (one file per chunk, for a resumed
run), generated.jsonl (every generated query: arxiv_id, format, query, kept, reasons),
pairs_source2.jsonl and pairs_source1.jsonl (the same 100,000 papers, with the generated
query or the title), a2.jsonl, and manifest.json with counts and sha256 of the files.

To resume after a stop, attach the output of this kernel as an input and run it again:
finished chunks are copied and not generated twice.
"""

import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import torch

REPO = "https://github.com/N-Mehdi/paper-radar.git"
OUTPUT_DIR = Path("/kaggle/working/gen_pairs")
# Kaggle stops a session at 12 hours; generation stops starting chunks after 10.5 hours.
GENERATION_HOURS = 10.5
MAX_CHUNKS = 40
# Overridden by kaggle/gen_pairs_trial (one chunk, no A2). None: chunks until 100,000 kept.
TRAINING_CHUNK_LIMIT = None
RUN_A2 = True
MONITOR_SECONDS = 2.0


class GpuMonitor(threading.Thread):
    """Peak memory used on each GPU (nvidia-smi, every 2 s), by stage, and time per stage.
    vLLM runs in subprocesses, so the device-wide reading is the one that counts."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stage = "setup"
        self.peaks = {}
        self.seconds = {}
        self.stage_started = time.time()
        self.lock = threading.Lock()

    def set_stage(self, stage):
        with self.lock:
            now = time.time()
            self.seconds[self.stage] = self.seconds.get(self.stage, 0.0) + now - self.stage_started
            self.stage = stage
            self.stage_started = now

    def run(self):
        while True:
            query = ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"]
            try:
                text = subprocess.run(query, capture_output=True, text=True, timeout=30).stdout
            except (OSError, subprocess.SubprocessError):
                # The measure is a report, never a reason to stop the run.
                return
            with self.lock:
                peaks = self.peaks.setdefault(self.stage, {})
                for line in text.strip().splitlines():
                    index, used = line.split(",")
                    key = f"cuda:{index.strip()}"
                    peaks[key] = max(peaks.get(key, 0), int(used))
            time.sleep(MONITOR_SECONDS)

    def report(self):
        self.set_stage("done")
        with self.lock:
            rounded = {}
            for stage, value in self.seconds.items():
                rounded[stage] = round(value, 1)
            return {"peak_memory_used_mib": dict(self.peaks), "stage_seconds": rounded}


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


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_previous_chunks():
    """Chunk files of a previous run attached as input, copied when missing here."""
    copied = 0
    for folder in ("raw", "checked"):
        pattern = f"/kaggle/input/**/gen_pairs/{folder}/*.jsonl"
        for source in sorted(glob.glob(pattern, recursive=True)):
            target = OUTPUT_DIR / folder / Path(source).name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                copied += 1
    return copied


def read_papers(corpus, wanted):
    import pyarrow.parquet as pq

    papers = {}
    parquet = pq.ParquetFile(corpus)
    for index in range(parquet.metadata.num_row_groups):
        table = parquet.read_row_group(index, columns=["arxiv_id", "title", "abstract"])
        for row in table.to_pylist():
            if row["arxiv_id"] in wanted:
                papers[row["arxiv_id"]] = row
    return papers


def install_vllm():
    from paper_radar.finetune import generation

    env_dir = Path(tempfile.mkdtemp()) / "vllm-env"
    python = env_dir / "bin" / "python"
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", f"uv=={generation.UV_VERSION}"], check=True
    )
    subprocess.run(
        [sys.executable, "-m", "uv", "venv", str(env_dir), "--python", sys.executable], check=True
    )
    install = [sys.executable, "-m", "uv", "pip", "install", "--python", str(python)]
    subprocess.run([*install, f"vllm=={generation.VLLM_VERSION}"], check=True, timeout=1800)
    return python


def write_prompts(name, items, papers, path):
    """Token ids of the chat prompts (no special tokens added: the template has them)."""
    from transformers import AutoTokenizer

    from paper_radar.finetune import query_gen

    model_id, revision = query_gen.GENERATORS[name]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    query_gen.prepare_tokenizer(name, tokenizer)
    data = {"arxiv_ids": [], "formats": [], "token_ids": [], "max_tokens": []}
    for arxiv_id, kind in items:
        text = query_gen.render_prompt(name, tokenizer, papers[arxiv_id]["abstract"], kind)
        data["arxiv_ids"].append(arxiv_id)
        data["formats"].append(kind)
        data["token_ids"].append(tokenizer(text, add_special_tokens=False)["input_ids"])
        data["max_tokens"].append(query_gen.MAX_NEW_TOKENS[kind])
    path.write_text(json.dumps(data))


def run_vllm(python, name, jobs, deadline, work_dir):
    """jobs: (prompts path, raw output path); job k runs on GPU k % 2."""
    from paper_radar.finetune import generation, query_gen

    model_id, revision = query_gen.GENERATORS[name]
    script = work_dir / "vllm_worker.py"
    script.write_text(generation.VLLM_WORKER)
    processes = []
    for rank in range(2):
        mine = []
        for position, (prompts_path, out_path) in enumerate(jobs):
            if position % 2 == rank:
                mine.append(f"{prompts_path}::{out_path}")
        if not mine:
            continue
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank))
        command = [str(python), str(script), model_id, revision, str(deadline), *mine]
        processes.append(subprocess.Popen(command, env=env))
    codes = []
    for process in processes:
        codes.append(process.wait())
    for code in codes:
        if code != 0:
            raise RuntimeError(f"vLLM workers exited with {codes}")


def check_chunk(raw_path, papers, search):
    """Shape checks, then the top-20 filter for the queries that pass them."""
    from paper_radar.finetune import generation

    ids, matrices, encoder_parts = search
    rows = []
    for record in generation.read_jsonl(raw_path):
        paper = papers[record["arxiv_id"]]
        query, problems = generation.judge(
            record["raw"], record["format"], paper["title"], paper["abstract"]
        )
        rows.append(
            {
                "arxiv_id": record["arxiv_id"],
                "format": record["format"],
                "query": query,
                "kept": not problems,
                "reasons": problems,
            }
        )
    shaped = []
    for row in rows:
        if row["kept"]:
            shaped.append(row)
    queries = []
    targets = []
    for row in shaped:
        queries.append(row["query"])
        targets.append(row["arxiv_id"])
    hits = generation.in_top_n(queries, targets, ids, matrices, encoder_parts) if shaped else []
    for row, hit in zip(shaped, hits, strict=True):
        if not hit:
            row["kept"] = False
            row["reasons"] = [generation.NOT_IN_TOP]
    return rows


def filter_chunks(indexes, papers, vectors_dir):
    """Load bge and the corpus vectors, check every generated chunk not checked yet, then let
    everything go out of scope so the GPU memory is free again for vLLM."""
    from paper_radar.embed import encoder
    from paper_radar.embedding_model import MODEL_ID, MODEL_REVISION
    from paper_radar.finetune import generation

    ids, matrices = generation.load_corpus_vectors(vectors_dir)
    encoder_parts = encoder.load_model(MODEL_ID, MODEL_REVISION, "cuda:0")
    search = (ids, matrices, encoder_parts)
    progressed = False
    for index in indexes:
        raw_path = OUTPUT_DIR / "raw" / f"granite_{index:05d}.jsonl"
        checked_path = OUTPUT_DIR / "checked" / f"granite_{index:05d}.jsonl"
        if not raw_path.exists():
            break
        if not checked_path.exists():
            generation.write_jsonl(checked_path, check_chunk(raw_path, papers, search))
        progressed = True
    allocated = {}
    for device in range(torch.cuda.device_count()):
        allocated[f"cuda:{device}"] = round(torch.cuda.max_memory_allocated(device) / 2**20)
    return progressed, allocated


def checked_rows(chunks):
    from paper_radar.finetune import generation

    rows = []
    for index in range(chunks):
        path = OUTPUT_DIR / "checked" / f"granite_{index:05d}.jsonl"
        if not path.exists():
            break
        rows.extend(generation.read_jsonl(path))
    return rows


def counts_by_format(rows):
    from paper_radar.finetune import query_gen

    counts = {}
    for kind in query_gen.FORMATS:
        counts[kind] = {"generated": 0, "shape_ok": 0, "kept": 0, "reasons": {}}
    for row in rows:
        entry = counts[row["format"]]
        entry["generated"] += 1
        if row["kept"]:
            entry["kept"] += 1
        if row["kept"] or row["reasons"] == ["not in top 20"]:
            entry["shape_ok"] += 1
        for reason in row["reasons"]:
            entry["reasons"][reason] = entry["reasons"].get(reason, 0) + 1
    return counts


def gpu_total():
    query = ["nvidia-smi", "--query-gpu=index,memory.total", "--format=csv,noheader,nounits"]
    totals = {}
    for line in subprocess.run(query, capture_output=True, text=True).stdout.strip().splitlines():
        index, total = line.split(",")
        totals[f"cuda:{index.strip()}"] = int(total)
    return totals


def main():
    started = time.time()
    clone_dir, commit = clone_repository()
    if torch.cuda.device_count() < 2:
        raise RuntimeError("expected 2 GPUs")
    from paper_radar.eval import arxiv_dev
    from paper_radar.finetune import generation, query_gen, splits

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    monitor = GpuMonitor()
    monitor.start()
    work_dir = Path(tempfile.mkdtemp())
    copied = copy_previous_chunks()
    corpus = find_one("/kaggle/input/**/arxiv_corpus.parquet")
    vectors_dir = find_one("/kaggle/input/**/embeddings/shard_00000.npy").parent
    order = generation.training_order(splits.training_ids(corpus, clone_dir / "splits"))
    pool = arxiv_dev.read_ids(clone_dir / "splits" / splits.VALIDATION_DIR / splits.POOL_FILE)
    a2_items = generation.a2_papers(pool)
    wanted = set(order[: MAX_CHUNKS * generation.CHUNK])
    for arxiv_id, _ in a2_items:
        wanted.add(arxiv_id)
    papers = read_papers(corpus, wanted)
    log(f"commit {commit}, {len(order)} training papers, {copied} chunk files copied")
    python = install_vllm()
    deadline = started + GENERATION_HOURS * 3600

    status = "complete"
    limit = MAX_CHUNKS if TRAINING_CHUNK_LIMIT is None else min(MAX_CHUNKS, TRAINING_CHUNK_LIMIT)
    filter_allocated = {}
    while True:
        rows = checked_rows(MAX_CHUNKS)
        done = len(rows) // generation.CHUNK
        kept = 0
        for row in rows:
            kept += row["kept"]
        more = generation.chunk_count_for(kept, len(rows))
        if more == 0:
            break
        last = min(limit, done + more)
        if done >= last:
            status = f"stopped: chunk limit {limit}"
            break
        monitor.set_stage("prompts")
        jobs = []
        for index in range(done, last):
            raw_path = OUTPUT_DIR / "raw" / f"granite_{index:05d}.jsonl"
            if raw_path.exists():
                continue
            prompts_path = work_dir / f"granite_{index:05d}.json"
            items = []
            for arxiv_id in generation.chunk_ids(order, index):
                items.append((arxiv_id, query_gen.format_of(arxiv_id)))
            write_prompts(generation.TRAINING_GENERATOR, items, papers, prompts_path)
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            jobs.append((prompts_path, raw_path))
        log(f"chunks {done} to {last - 1}: {len(jobs)} to generate, {kept} kept so far")
        if jobs:
            monitor.set_stage("vllm_granite")
            run_vllm(python, generation.TRAINING_GENERATOR, jobs, deadline, work_dir)
        # The vLLM workers have exited: their GPU memory is free before the filter loads.
        monitor.set_stage("filter_top20")
        progressed, filter_allocated = filter_chunks(range(done, last), papers, vectors_dir)
        torch.cuda.empty_cache()
        monitor.set_stage("between_stages")
        if not progressed or time.time() > deadline:
            status = "incomplete: deadline"
            break

    rows = checked_rows(MAX_CHUNKS)
    selected = generation.select_kept(rows)
    if len(selected) < generation.TARGET and status == "complete":
        status = "incomplete"
    generation.write_jsonl(OUTPUT_DIR / "generated.jsonl", rows)
    source2 = []
    source1 = []
    for row in selected:
        source2.append(
            {"arxiv_id": row["arxiv_id"], "format": row["format"], "query": row["query"]}
        )
        source1.append({"arxiv_id": row["arxiv_id"], "query": papers[row["arxiv_id"]]["title"]})
    generation.write_jsonl(OUTPUT_DIR / "pairs_source2.jsonl", source2)
    generation.write_jsonl(OUTPUT_DIR / "pairs_source1.jsonl", source1)

    a2_raw = OUTPUT_DIR / "raw" / "a2_smollm3.jsonl"
    if RUN_A2 and not a2_raw.exists():
        monitor.set_stage("vllm_smollm3_a2")
        jobs = []
        half = len(a2_items) // 2
        for part, items in enumerate((a2_items[:half], a2_items[half:])):
            prompts_path = work_dir / f"a2_{part}.json"
            write_prompts(generation.A2_GENERATOR, items, papers, prompts_path)
            jobs.append((prompts_path, work_dir / f"a2_{part}_raw.jsonl"))
        run_vllm(python, generation.A2_GENERATOR, jobs, float("inf"), work_dir)
        records = []
        for _, out_path in jobs:
            records.extend(generation.read_jsonl(out_path))
        generation.write_jsonl(a2_raw, records)
    monitor.set_stage("outputs")
    a2_rows = []
    a2_records = generation.read_jsonl(a2_raw) if RUN_A2 else []
    for record in a2_records:
        paper = papers[record["arxiv_id"]]
        query, problems = generation.judge(
            record["raw"], record["format"], paper["title"], paper["abstract"]
        )
        a2_rows.append(
            {
                "arxiv_id": record["arxiv_id"],
                "format": record["format"],
                "query": query,
                "kept": not problems,
                "reasons": problems,
            }
        )
    if RUN_A2:
        generation.write_jsonl(OUTPUT_DIR / "a2.jsonl", a2_rows)

    files = {}
    names = ["generated.jsonl", "pairs_source2.jsonl", "pairs_source1.jsonl"]
    if RUN_A2:
        names.append("a2.jsonl")
    for name in names:
        files[name] = {
            "sha256": file_sha256(OUTPUT_DIR / name),
            "rows": len(generation.read_jsonl(OUTPUT_DIR / name)),
        }
    manifest = {
        "status": status,
        "commit": commit,
        "seed": generation.SEED,
        "a2_seed": generation.A2_SEED,
        "generators": {
            "training": [generation.TRAINING_GENERATOR, *query_gen.GENERATORS["granite"]],
            "a2": [generation.A2_GENERATOR, *query_gen.GENERATORS["smollm3"]],
        },
        "vllm": generation.VLLM_VERSION,
        "chunks": len(rows) // generation.CHUNK,
        "training_counts": counts_by_format(rows),
        "selected": len(selected),
        "selected_formats": generation.format_shares(selected),
        "a2_counts": counts_by_format(a2_rows) if RUN_A2 else None,
        "settings": {"training_chunk_limit": TRAINING_CHUNK_LIMIT, "run_a2": RUN_A2},
        "filter_max_allocated_mib": filter_allocated,
        "gpu_total_mib": gpu_total(),
        "monitor": monitor.report(),
        "files": files,
        "gpu": torch.cuda.get_device_name(0),
        "wall_seconds": round(time.time() - started, 1),
    }
    (OUTPUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
