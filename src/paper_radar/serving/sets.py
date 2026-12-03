"""A2 and A for the serving choices, built from the frozen files of phase 7.

A2: the kept queries of a2_v2.jsonl (sha256 of pairs version 2), the relevant document is
the paper itself. A: one sentence of the abstract, the relevant document is the paper
without that sentence. Queries carry the bge instruction, as in phase 7.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from paper_radar.embed.shards import file_sha256
from paper_radar.embedding_model import QUERY_INSTRUCTION
from paper_radar.eval import arxiv_dev
from paper_radar.finetune import generation, pilot, splits, validation
from paper_radar.text.normalize import document_text, normalize_text

A2_PATH = Path("data/pairs_v2") / pilot.A2_FILE


def kept_a2(path: Path = A2_PATH) -> list[dict[str, Any]]:
    found = file_sha256(path)
    if found != pilot.FROZEN_SHA256[pilot.A2_FILE]:
        raise RuntimeError(f"{path} sha256 {found} differs from the frozen pairs")
    kept = []
    for row in generation.read_jsonl(path):
        if row["kept"]:
            kept.append(row)
    return kept


def read_a2(path: Path = A2_PATH) -> tuple[list[str], list[str]]:
    """(paper ids, query texts with the bge instruction) of the kept A2 queries, in file
    order."""
    ids = []
    queries = []
    for row in kept_a2(path):
        ids.append(row["arxiv_id"])
        queries.append(pilot.query_text(row["query"]))
    return ids, queries


def read_a2_texts(path: Path = A2_PATH) -> list[str]:
    """Normalized query texts of the kept A2 queries, without the instruction (BM25)."""
    texts = []
    for row in kept_a2(path):
        texts.append(normalize_text(row["query"]))
    return texts


def load(
    corpus: Path, a2_path: Path = A2_PATH, split_root: Path = splits.SPLIT_ROOT
) -> dict[str, Any]:
    """Pool ids, A2 and A queries, the texts of the A2 papers and of the A documents."""
    directory = split_root / splits.VALIDATION_DIR
    pool = arxiv_dev.read_ids(directory / splits.POOL_FILE)
    a_pairs = splits.read_pairs(directory / splits.A_QUERIES_FILE)
    a2_ids, a2_queries = read_a2(a2_path)
    needed = set(a2_ids)
    for arxiv_id, _ in a_pairs:
        needed.add(arxiv_id)
    rows = validation.read_rows(corpus, needed)
    a2_documents = []
    for arxiv_id in a2_ids:
        a2_documents.append(document_text(rows[arxiv_id]["title"], rows[arxiv_id]["abstract"]))
    a_ids = []
    a_queries = []
    a_documents = []
    for arxiv_id, index_text in a_pairs:
        parts = validation.abstract_sentences(rows[arxiv_id]["abstract"])
        index = int(index_text)
        a_ids.append(arxiv_id)
        # The sentence is already normalized; phase 7 adds only the instruction.
        a_queries.append(QUERY_INSTRUCTION + validation.a_query(parts, index))
        a_documents.append(validation.a_document(rows[arxiv_id]["title"], parts, index))
    return {
        "pool": pool,
        "a2": {"ids": a2_ids, "queries": a2_queries, "documents": a2_documents},
        "a": {"ids": a_ids, "queries": a_queries, "documents": a_documents},
    }
