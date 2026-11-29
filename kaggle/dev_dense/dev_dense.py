"""Dense retrieval on the arXiv dev set: raw text against normalized text.

Kaggle script on a T4. It clones paper-radar from GitHub (main), reads titles and abstracts
from the Cornell-University/arxiv dataset, encodes with bge-base-en-v1.5 in fp16 (CLS
pooling, L2 norm) and writes /kaggle/working/dev_dense.json and dev_dense_ranks.csv.
Queries and documents go through the same text variant.
"""

import csv
import glob
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

REPO = "https://github.com/N-Mehdi/paper-radar.git"
OUTPUT_DIR = Path("/kaggle/working")
DATASET = "Cornell-University/arxiv/314"
QUERY_BATCH = 512
DOCUMENT_BATCH = 128
SCORE_CHUNK = 256


def clone_repository():
    """Clone main and make paper_radar importable. Returns the clone and its commit."""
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


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def read_papers(wanted, pattern="/kaggle/input/**/arxiv-metadata-oai-snapshot.json"):
    matches = glob.glob(pattern, recursive=True)
    if len(matches) != 1:
        raise RuntimeError(f"expected one snapshot file, found {matches}")
    papers = {}
    with open(matches[0], encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["id"] in wanted:
                papers[record["id"]] = (record["title"], record["abstract"])
    missing = wanted.difference(papers)
    if missing:
        raise RuntimeError(f"{len(missing)} dev ids missing from the snapshot")
    return papers


def unique_texts(texts):
    """Distinct texts and, for each input, the index of its text."""
    positions = {}
    distinct = []
    index_of = []
    for text in texts:
        if text not in positions:
            positions[text] = len(distinct)
            distinct.append(text)
        index_of.append(positions[text])
    return distinct, index_of


def encode(model, tokenizer, texts, max_length, batch_size, device):
    lengths = []
    for ids in tokenizer(texts, truncation=True, max_length=max_length)["input_ids"]:
        lengths.append(len(ids))
    order = sorted(range(len(texts)), key=lambda index: lengths[index])
    embeddings = torch.empty((len(texts), model.config.hidden_size), dtype=torch.float32)
    for start in range(0, len(order), batch_size):
        positions = order[start : start + batch_size]
        batch_texts = []
        for position in positions:
            batch_texts.append(texts[position])
        batch = tokenizer(
            batch_texts,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            hidden = model(**batch).last_hidden_state[:, 0]
        embeddings[torch.tensor(positions)] = F.normalize(hidden.float(), dim=-1).cpu()
    return embeddings


def relevant_ranks(query_embeddings, document_embeddings, relevant, device):
    """1-based rank of each query's relevant document; ties count in its favour."""
    documents = document_embeddings.to(device)
    target = torch.tensor(relevant, device=device)
    ranks = []
    for start in range(0, query_embeddings.shape[0], SCORE_CHUNK):
        queries = query_embeddings[start : start + SCORE_CHUNK].to(device)
        scores = queries @ documents.T
        rows = torch.arange(queries.shape[0], device=device)
        own = scores[rows, target[start : start + SCORE_CHUNK]]
        above = (scores > own.unsqueeze(1)).sum(dim=1) + 1
        for value in above.tolist():
            ranks.append(int(value))
    return ranks


def evaluate(query_ids, document_ids, papers, output_dir, device="cuda", commit=None):
    from paper_radar.embedding_model import MODEL_ID, MODEL_REVISION
    from paper_radar.eval import arxiv_dev, metrics

    started = time.monotonic()

    document_position = {}
    for position, arxiv_id in enumerate(document_ids):
        document_position[arxiv_id] = position
    relevant = []
    for arxiv_id in query_ids:
        relevant.append(document_position[arxiv_id])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    if device == "cuda":
        model = model.half()
    model = model.to(device).eval()

    query_texts = []
    document_texts = []
    for variant in arxiv_dev.VARIANTS:
        for arxiv_id in query_ids:
            query_texts.append(arxiv_dev.query_text(papers[arxiv_id][0], variant))
        for arxiv_id in document_ids:
            document_texts.append(arxiv_dev.document_text(papers[arxiv_id][1], variant))
    distinct_queries, query_index = unique_texts(query_texts)
    distinct_documents, document_index = unique_texts(document_texts)
    log(f"distinct texts: {len(distinct_queries)} queries, {len(distinct_documents)} documents")

    query_matrix = encode(
        model, tokenizer, distinct_queries, arxiv_dev.QUERY_MAX_TOKENS, QUERY_BATCH, device
    )
    log("queries encoded")
    encode_started = time.monotonic()
    document_matrix = encode(
        model,
        tokenizer,
        distinct_documents,
        arxiv_dev.DOCUMENT_MAX_TOKENS,
        DOCUMENT_BATCH,
        device,
    )
    encode_seconds = time.monotonic() - encode_started
    log(f"documents encoded in {encode_seconds:.0f} s")

    ranks = {}
    for number, variant in enumerate(arxiv_dev.VARIANTS):
        query_rows = query_index[number * len(query_ids) : (number + 1) * len(query_ids)]
        document_rows = document_index[
            number * len(document_ids) : (number + 1) * len(document_ids)
        ]
        ranks[variant] = relevant_ranks(
            query_matrix[torch.tensor(query_rows)],
            document_matrix[torch.tensor(document_rows)],
            relevant,
            device,
        )
        log(f"{variant}: {metrics.summarize(ranks[variant])}")

    changed = []
    for position in range(len(query_ids)):
        raw_query = query_texts[position]
        norm_query = query_texts[len(query_ids) + position]
        doc = relevant[position]
        if (
            raw_query != norm_query
            or document_texts[doc] != document_texts[len(document_ids) + doc]
        ):
            changed.append(position)

    result = {
        "commit": commit,
        "dataset": DATASET,
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else device,
        "queries": len(query_ids),
        "documents": len(document_ids),
        "distinct_query_texts": len(distinct_queries),
        "distinct_document_texts": len(distinct_documents),
        "document_encode_seconds": round(encode_seconds, 1),
        "total_seconds": round(time.monotonic() - started, 1),
        "metrics": {},
        "norm_minus_raw": {},
        "queries_with_changed_text": len(changed),
        "changed_subset": {},
    }
    scores = {}
    for variant in arxiv_dev.VARIANTS:
        result["metrics"][variant] = metrics.summarize(ranks[variant])
        scores[variant] = metrics.per_query(ranks[variant])
    for name in ("ndcg@10", "mrr@10", "mrr", "recall@100"):
        result["norm_minus_raw"][name] = metrics.paired_bootstrap(
            scores["raw"][name], scores["norm"][name]
        )
    if changed:
        for variant in arxiv_dev.VARIANTS:
            subset = []
            for position in changed:
                subset.append(ranks[variant][position])
            result["changed_subset"][variant] = metrics.summarize(subset)

    (output_dir / "dev_dense.json").write_text(json.dumps(result, indent=2) + "\n")
    with open(output_dir / "dev_dense_ranks.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arxiv_id", "rank_raw", "rank_norm"])
        for position, arxiv_id in enumerate(query_ids):
            writer.writerow([arxiv_id, ranks["raw"][position], ranks["norm"][position]])
    log(json.dumps(result["metrics"]))
    log(json.dumps(result["norm_minus_raw"]))
    return result


def main():
    clone_dir, commit = clone_repository()
    from paper_radar.eval import arxiv_dev

    query_ids, document_ids = arxiv_dev.load_split(clone_dir / arxiv_dev.SPLIT_DIR)
    log(f"commit {commit}, {len(query_ids)} queries, {len(document_ids)} documents")
    papers = read_papers(set(document_ids))
    log("texts read")
    evaluate(query_ids, document_ids, papers, OUTPUT_DIR, commit=commit)


if __name__ == "__main__":
    main()
