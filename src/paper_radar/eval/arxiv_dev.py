"""arXiv dev set: each query is a paper title, its own abstract is the only relevant document.

5,000 queries and 100,000 documents (the 5,000 query papers plus 95,000 others), drawn with a
fixed seed among papers_latest rows that come from the Kaggle snapshot, so that a Kaggle
notebook finds every text in the Cornell-University/arxiv dataset. The id files under
splits/arxiv_dev/ are the reference. This set is excluded from training pairs and used as
validation; it is never SCIDOCS.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from paper_radar.embedding_model import QUERY_INSTRUCTION
from paper_radar.text.normalize import clean_spaces, normalize_text

SEED = 20261129
QUERY_COUNT = 5000
DOCUMENT_COUNT = 100000
SPLIT_DIR = Path("splits/arxiv_dev")
QUERY_IDS_FILE = "query_ids.txt"
DOCUMENT_IDS_FILE = "document_ids.txt"
VARIANTS = ("raw", "norm")
QUERY_MAX_TOKENS = 64
DOCUMENT_MAX_TOKENS = 512

ELIGIBLE_SQL = (
    "SELECT p.arxiv_id FROM papers_latest AS p"
    " WHERE EXISTS (SELECT 1 FROM paper_versions AS v"
    " WHERE v.arxiv_id = p.arxiv_id AND v.source = 'snapshot')"
    " ORDER BY p.arxiv_id"
)


def draw(eligible_ids: list[str], seed: int = SEED) -> tuple[list[str], list[str]]:
    """(query ids, document ids), both sorted. Query ids are a subset of document ids."""
    if len(eligible_ids) < DOCUMENT_COUNT:
        raise ValueError("not enough eligible papers")
    ordered = sorted(eligible_ids)
    picked = random.Random(seed).sample(ordered, DOCUMENT_COUNT)  # noqa: S311, seeded draw
    return sorted(picked[:QUERY_COUNT]), sorted(picked)


def write_ids(path: Path, ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(ids) + "\n", encoding="utf-8")


def read_ids(path: Path) -> list[str]:
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids.append(line.strip())
    return ids


def load_split(split_dir: Path = SPLIT_DIR) -> tuple[list[str], list[str]]:
    queries = read_ids(split_dir / QUERY_IDS_FILE)
    documents = read_ids(split_dir / DOCUMENT_IDS_FILE)
    missing = set(queries).difference(documents)
    if missing:
        raise ValueError(f"{len(missing)} query ids have no document")
    return queries, documents


def variant_text(text: str | None, variant: str) -> str:
    if variant == "raw":
        return clean_spaces(text or "")
    if variant == "norm":
        return normalize_text(text)
    raise ValueError("unknown variant: " + variant)


def query_text(title: str | None, variant: str) -> str:
    return QUERY_INSTRUCTION + variant_text(title, variant)


def document_text(abstract: str | None, variant: str) -> str:
    """The abstract alone: the title is the query, so it must not be in the document."""
    return variant_text(abstract, variant)


def main(argv: list[str] | None = None) -> None:
    import psycopg

    from paper_radar.config import load_settings

    parser = argparse.ArgumentParser(description="Draw the arXiv dev set ids.")
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    args = parser.parse_args(argv)
    with psycopg.connect(load_settings().postgres_dsn) as conn:
        eligible = []
        for (arxiv_id,) in conn.execute(ELIGIBLE_SQL):
            eligible.append(arxiv_id)
    queries, documents = draw(eligible)
    write_ids(args.split_dir / QUERY_IDS_FILE, queries)
    write_ids(args.split_dir / DOCUMENT_IDS_FILE, documents)
    print(f"eligible {len(eligible)}, queries {len(queries)}, documents {len(documents)}")


if __name__ == "__main__":
    main()
