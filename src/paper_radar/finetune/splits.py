"""Paper sets of phase 7, all drawn from the frozen export of phase 4.

Reserved papers never enter training: the 100,000 papers of the arXiv dev set, the SCIDOCS
and LitSearch leak lists, and every paper of the validation sets (queries, relevant papers
and the shared pool of distractors). Training is the rest of the export, so it is computed,
not stored.

Since the final framing (search from a free query only), SCIDOCS is no longer measured and
its papers may serve as hard negatives: the last run (7d) reserves only the LitSearch leak
list (FINAL_LEAK_DIRS). LEAK_DIRS stays the rule of the generation and of the validation
sets, which were built with it.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

from paper_radar.eval import arxiv_dev, scidocs_leaks

SPLIT_ROOT = Path("splits")
LEAK_DIRS = ("scidocs_leak", "litsearch_leak")
FINAL_LEAK_DIRS = ("litsearch_leak",)
VALIDATION_DIR = "validation"
A_QUERIES_FILE = "a_queries.tsv"
C_QRELS_FILE = "c_qrels.tsv"
POOL_FILE = "pool_ids.txt"


def export_ids(corpus: Path) -> list[str]:
    return pq.read_table(corpus, columns=["arxiv_id"]).column(0).to_pylist()


def read_pairs(path: Path) -> list[tuple[str, str]]:
    pairs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line:
            first, second = line.split("\t")
            pairs.append((first, second))
    return pairs


def write_pairs(path: Path, pairs: list[tuple[str, str]]) -> None:
    lines = []
    for first, second in pairs:
        lines.append(f"{first}\t{second}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def dev_ids(root: Path = SPLIT_ROOT) -> set[str]:
    _, documents = arxiv_dev.load_split(root / arxiv_dev.SPLIT_DIR.name)
    return set(documents)


def leak_ids(root: Path = SPLIT_ROOT, leak_dirs: tuple[str, ...] = LEAK_DIRS) -> set[str]:
    ids: set[str] = set()
    for name in leak_dirs:
        ids.update(scidocs_leaks.read_leak_ids(root / name))
    return ids


def validation_ids(root: Path = SPLIT_ROOT) -> set[str]:
    """Every paper of validation A and C: queries, relevant papers and the pool."""
    directory = root / VALIDATION_DIR
    ids: set[str] = set()
    for arxiv_id, _ in read_pairs(directory / A_QUERIES_FILE):
        ids.add(arxiv_id)
    for query_id, relevant_id in read_pairs(directory / C_QRELS_FILE):
        ids.add(query_id)
        ids.add(relevant_id)
    ids.update(arxiv_dev.read_ids(directory / POOL_FILE))
    return ids


def training_ids(
    corpus: Path, root: Path = SPLIT_ROOT, leak_dirs: tuple[str, ...] = LEAK_DIRS
) -> list[str]:
    """Export ids minus the dev set, the leak lists and the validation sets, in export order."""
    reserved = dev_ids(root) | leak_ids(root, leak_dirs) | validation_ids(root)
    kept = []
    for arxiv_id in export_ids(corpus):
        if arxiv_id not in reserved:
            kept.append(arxiv_id)
    return kept
