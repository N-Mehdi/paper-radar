"""Validation sets of phase 7, harder than the saturated arXiv dev set.

Both are drawn with a fixed seed from the export of phase 4, among papers outside the dev set
and the SCIDOCS and LitSearch leak lists, in one shuffled order: A takes papers first, then C,
then the shared pool of 200,000 distractors.

- A, sentence to paper: the query is one sentence of the abstract (8 words or more, drawn
  per paper with a seed), the only relevant document is the same paper without that sentence
  (normalized title, then the other sentences). Candidates: the pool and the 5,000 A papers.
- C, related papers by author: the query is the title of a paper P, the relevant documents
  are the other eligible papers that share an author key with P, have the same primary
  category and were first submitted within 3 years (1 to 20 of them). Author keys held by
  more than 100 eligible papers are ambiguous and ignored. Candidates: the pool and every C
  paper, except P itself.

Only ids are versioned (splits/validation/); texts come from the export and this code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from paper_radar.embed.export import CORPUS_FILE, DEFAULT_DIR
from paper_radar.embed.shards import file_sha256
from paper_radar.eval import arxiv_dev
from paper_radar.finetune import authors, sentences, splits
from paper_radar.text.normalize import clean_spaces, normalize_text

SEED = 20261202
A_QUERIES = 5000
C_QUERIES = 5000
POOL = 200000
MIN_WORDS = 8
MAX_RELEVANT = 20
YEARS = 3
MAX_AUTHOR_PAPERS = 100
COLUMNS = ("arxiv_id", "title", "abstract", "primary_category", "first_submitted_at")
AUTHORS_SQL = "SELECT arxiv_id, authors FROM papers_latest"


def abstract_sentences(abstract: str | None) -> list[str]:
    return sentences.split_sentences(normalize_text(abstract))


def pick_sentence(arxiv_id: str, parts: list[str]) -> int | None:
    """Index of a sentence of 8 words or more, drawn with a per-paper seed; None if the
    abstract has fewer than 2 sentences or no long enough one."""
    if len(parts) < 2:
        return None
    eligible = []
    for index, sentence in enumerate(parts):
        if sentences.word_count(sentence) >= MIN_WORDS:
            eligible.append(index)
    if not eligible:
        return None
    return random.Random(f"{SEED}:{arxiv_id}").choice(eligible)  # noqa: S311, seeded draw


def a_query(parts: list[str], index: int) -> str:
    return parts[index]


def a_document(title: str | None, parts: list[str], index: int) -> str:
    """Normalized title then the other sentences, already normalized."""
    rest = []
    for position, sentence in enumerate(parts):
        if position != index:
            rest.append(sentence)
    return clean_spaces(normalize_text(title) + " " + " ".join(rest))


def eligible_ids(corpus: Path, root: Path = splits.SPLIT_ROOT) -> list[str]:
    reserved = splits.dev_ids(root) | splits.leak_ids(root)
    kept = []
    for arxiv_id in splits.export_ids(corpus):
        if arxiv_id not in reserved:
            kept.append(arxiv_id)
    return kept


def read_rows(corpus: Path, ids: set[str] | None = None) -> dict[str, dict[str, Any]]:
    rows = {}
    parquet = pq.ParquetFile(corpus)
    for index in range(parquet.metadata.num_row_groups):
        table = parquet.read_row_group(index, columns=list(COLUMNS))
        for row in table.to_pylist():
            if ids is None or row["arxiv_id"] in ids:
                rows[row["arxiv_id"]] = row
    return rows


def year_of(row: dict[str, Any]) -> int | None:
    when = row.get("first_submitted_at")
    return None if when is None else when.year


def author_index(
    keys_by_id: dict[str, list[str]], skip: set[str]
) -> tuple[dict[str, list[str]], set[str]]:
    """key -> ids, without the skipped papers, and the ambiguous keys."""
    index: dict[str, list[str]] = {}
    for arxiv_id, keys in keys_by_id.items():
        if arxiv_id in skip:
            continue
        for key in keys:
            index.setdefault(key, []).append(arxiv_id)
    ambiguous = set()
    for key, ids in index.items():
        if len(ids) > MAX_AUTHOR_PAPERS:
            ambiguous.add(key)
    return index, ambiguous


def related(
    arxiv_id: str,
    keys_by_id: dict[str, list[str]],
    index: dict[str, list[str]],
    ambiguous: set[str],
    rows: dict[str, dict[str, Any]],
) -> list[str]:
    row = rows[arxiv_id]
    year = year_of(row)
    if year is None:
        return []
    found = set()
    for key in keys_by_id.get(arxiv_id, []):
        if key in ambiguous:
            continue
        for other in index.get(key, []):
            if other == arxiv_id or other in found:
                continue
            other_row = rows[other]
            other_year = year_of(other_row)
            same_category = other_row["primary_category"] == row["primary_category"]
            if same_category and other_year is not None and abs(other_year - year) <= YEARS:
                found.add(other)
    return sorted(found)


def build(
    eligible: list[str], rows: dict[str, dict[str, Any]], keys_by_id: dict[str, list[str]]
) -> dict[str, Any]:
    order = list(eligible)
    random.Random(SEED).shuffle(order)  # noqa: S311, seeded draw
    a_pairs: list[tuple[str, str]] = []
    taken: set[str] = set()
    position = 0
    while len(a_pairs) < A_QUERIES:
        arxiv_id = order[position]
        position += 1
        index = pick_sentence(arxiv_id, abstract_sentences(rows[arxiv_id]["abstract"]))
        if index is not None:
            a_pairs.append((arxiv_id, str(index)))
            taken.add(arxiv_id)
    a_end = position
    by_key, ambiguous = author_index(keys_by_id, taken)
    c_qrels: list[tuple[str, str]] = []
    c_queries = 0
    while c_queries < C_QUERIES:
        arxiv_id = order[position]
        position += 1
        if arxiv_id in taken:
            continue
        relevant = related(arxiv_id, keys_by_id, by_key, ambiguous, rows)
        if not 1 <= len(relevant) <= MAX_RELEVANT:
            continue
        for other in relevant:
            c_qrels.append((arxiv_id, other))
        taken.add(arxiv_id)
        taken.update(relevant)
        c_queries += 1
    pool: list[str] = []
    while len(pool) < POOL:
        arxiv_id = order[position]
        position += 1
        if arxiv_id not in taken:
            pool.append(arxiv_id)
    return {
        "a_queries": a_pairs,
        "c_qrels": c_qrels,
        "pool": pool,
        "draws": {"a_scanned": a_end, "scanned": position},
        "ambiguous_author_keys": len(ambiguous),
    }


def main(argv: list[str] | None = None) -> None:
    import psycopg

    from paper_radar.config import load_settings

    parser = argparse.ArgumentParser(description="Draw validation sets A and C.")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--split-root", type=Path, default=splits.SPLIT_ROOT)
    args = parser.parse_args(argv)

    corpus = args.corpus_dir / CORPUS_FILE
    eligible = eligible_ids(corpus, args.split_root)
    eligible_set = set(eligible)
    rows = read_rows(corpus, eligible_set)
    keys_by_id: dict[str, list[str]] = {}
    with psycopg.connect(load_settings().postgres_dsn) as conn:
        for arxiv_id, field in conn.execute(AUTHORS_SQL):
            if arxiv_id in eligible_set:
                keys_by_id[arxiv_id] = authors.author_keys(field)
    result = build(eligible, rows, keys_by_id)
    directory = args.split_root / splits.VALIDATION_DIR
    splits.write_pairs(directory / splits.A_QUERIES_FILE, result["a_queries"])
    splits.write_pairs(directory / splits.C_QRELS_FILE, result["c_qrels"])
    arxiv_dev.write_ids(directory / splits.POOL_FILE, sorted(result["pool"]))
    manifest = {
        "seed": SEED,
        "export_sha256": file_sha256(corpus),
        "eligible": len(eligible),
        "a_queries": len(result["a_queries"]),
        "c_queries": C_QUERIES,
        "c_relevant_pairs": len(result["c_qrels"]),
        "pool": len(result["pool"]),
        "rules": {
            "min_words": MIN_WORDS,
            "max_relevant": MAX_RELEVANT,
            "years": YEARS,
            "max_author_papers": MAX_AUTHOR_PAPERS,
        },
        "ambiguous_author_keys": result["ambiguous_author_keys"],
        "draws": result["draws"],
        "files_sha256": {},
    }
    for name in (splits.A_QUERIES_FILE, splits.C_QRELS_FILE, splits.POOL_FILE):
        manifest["files_sha256"][name] = hashlib.sha256((directory / name).read_bytes()).hexdigest()
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
