"""arXiv papers that are also in SCIDOCS, to keep them out of fine-tuning.

Every SCIDOCS title (the 1,000 query papers and the 25,657 documents) is compared with the
titles of the arXiv corpus export. Two kinds of match are counted apart:

- exact: same title key (normalize_text, accents removed, case folded, punctuation as spaces);
- fuzzy: difflib ratio of the title keys at least 0.95, among the 20 best BM25 candidates of
  the collection arxiv for that title.

Only arXiv ids are written (splits/scidocs_leak/), never SCIDOCS ids or texts.
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import re
import time
import unicodedata
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from paper_radar.embed.export import CORPUS_FILE, DEFAULT_DIR
from paper_radar.eval import arxiv_dev, scidocs
from paper_radar.index import bm25, store
from paper_radar.text.normalize import normalize_text

THRESHOLD = 0.95
CANDIDATES = 20
WORKERS = 8
SPLIT_DIR = Path("splits/scidocs_leak")
EXACT_FILE = "arxiv_ids_exact.txt"
FUZZY_FILE = "arxiv_ids_fuzzy.txt"
REPORT = Path("reports/scidocs_leaks.json")
ROLES = ("query", "relevant", "other")
SHORT_WORDS = 3
SAMPLE = 15
_NON_WORD = re.compile(r"[\W_]+")


def title_key(title: str | None) -> str:
    """Title reduced for comparison: normalized, no accents, case folded, words only."""
    decomposed = unicodedata.normalize("NFKD", normalize_text(title))
    letters = []
    for char in decomposed:
        if not unicodedata.combining(char):
            letters.append(char)
    return _NON_WORD.sub(" ", "".join(letters).casefold()).strip()


def similarity(first: str, second: str) -> float:
    return difflib.SequenceMatcher(None, first, second, autojunk=False).ratio()


def row_group_keys(arguments: tuple[Path, int]) -> list[tuple[str, str]]:
    corpus, index = arguments
    group = pq.ParquetFile(corpus).read_row_group(index, columns=["arxiv_id", "title"])
    pairs = []
    for arxiv_id, title in zip(
        group.column("arxiv_id").to_pylist(), group.column("title").to_pylist(), strict=True
    ):
        pairs.append((title_key(title), arxiv_id))
    return pairs


def arxiv_keys(corpus: Path) -> dict[str, list[str]]:
    """title key -> arXiv ids with that key, over the whole export."""
    tasks = []
    for index in range(pq.ParquetFile(corpus).metadata.num_row_groups):
        tasks.append((corpus, index))
    keys: dict[str, list[str]] = {}
    with Pool(WORKERS) as pool:
        for pairs in pool.imap(row_group_keys, tasks):
            for key, arxiv_id in pairs:
                if key:
                    keys.setdefault(key, []).append(arxiv_id)
    return keys


def scidocs_items(
    corpus: list[tuple[str, str, str]],
    queries: list[tuple[str, str]],
    qrels: dict[str, dict[str, int]],
) -> list[tuple[str, str]]:
    """(role, title) for every SCIDOCS paper. A document is relevant if any query marks it so."""
    relevant_ids = set()
    for judged in scidocs.relevant(qrels).values():
        for doc_id in judged:
            relevant_ids.add(doc_id)
    items = []
    for _, title in queries:
        items.append(("query", title))
    for doc_id, title, _ in corpus:
        items.append(("relevant" if doc_id in relevant_ids else "other", title))
    return items


def fuzzy_matches(
    key: str, candidates: list[tuple[str, str]], threshold: float = THRESHOLD
) -> list[tuple[str, float]]:
    """(arxiv_id, ratio) of the candidates whose title key is close enough but not equal."""
    found = []
    for arxiv_id, title in candidates:
        other = title_key(title)
        if other == key:
            continue
        ratio = similarity(key, other)
        if ratio >= threshold:
            found.append((arxiv_id, ratio))
    return found


def bm25_candidates(
    client: Any, collection: str, model: Any, title: str, limit: int = CANDIDATES
) -> list[tuple[str, str]]:
    query, using = store.bm25_request("sparse", normalize_text(title), model)
    hits = store.bm25_search(
        client, collection, query, using, limit, with_payload=["arxiv_id", "title"]
    )
    candidates = []
    for hit in hits.points:
        candidates.append((hit.payload["arxiv_id"], hit.payload["title"]))
    return candidates


def empty_counts() -> dict[str, dict[str, int]]:
    counts = {}
    for role in ROLES:
        counts[role] = {"papers": 0, "exact": 0, "fuzzy_only": 0, "any": 0}
    return counts


def match_all(
    items: list[tuple[str, str]],
    keys: dict[str, list[str]],
    candidates_of: Any,
) -> dict[str, Any]:
    """Counts by role, arXiv id sets, blocking recall and the fuzzy-only matches."""
    counts = empty_counts()
    exact_ids: set[str] = set()
    fuzzy_ids: set[str] = set()
    fuzzy_only: list[dict[str, Any]] = []
    exact_items = 0
    exact_in_candidates = 0
    short_exact = 0
    for role, title in items:
        key = title_key(title)
        counts[role]["papers"] += 1
        exact = keys.get(key, []) if key else []
        candidates = candidates_of(title)
        fuzzy = fuzzy_matches(key, candidates) if key else []
        for arxiv_id in exact:
            exact_ids.add(arxiv_id)
        for arxiv_id, _ in fuzzy:
            fuzzy_ids.add(arxiv_id)
        if exact:
            counts[role]["exact"] += 1
            exact_items += 1
            if len(key.split()) <= SHORT_WORDS:
                short_exact += 1
            candidate_ids = set()
            for arxiv_id, _ in candidates:
                candidate_ids.add(arxiv_id)
            if candidate_ids.intersection(exact):
                exact_in_candidates += 1
        elif fuzzy:
            counts[role]["fuzzy_only"] += 1
            for arxiv_id, ratio in fuzzy:
                fuzzy_only.append({"arxiv_id": arxiv_id, "ratio": ratio})
        if exact or fuzzy:
            counts[role]["any"] += 1
    return {
        "counts": counts,
        "exact_ids": exact_ids,
        "fuzzy_ids": fuzzy_ids.difference(exact_ids),
        "fuzzy_only_matches": fuzzy_only,
        "exact_items": exact_items,
        "exact_items_short_title": short_exact,
        "blocking_recall_on_exact": exact_in_candidates / exact_items if exact_items else None,
    }


def read_leak_ids(split_dir: Path = SPLIT_DIR) -> set[str]:
    ids = set()
    for name in (EXACT_FILE, FUZZY_FILE):
        for line in (split_dir / name).read_text(encoding="utf-8").splitlines():
            if line:
                ids.add(line)
    return ids


def close_enough(first: str, second: str, threshold: float = THRESHOLD) -> bool:
    """ratio >= threshold, after the cheaper upper bounds of difflib."""
    matcher = difflib.SequenceMatcher(None, first, second, autojunk=False)
    return (
        matcher.real_quick_ratio() >= threshold
        and matcher.quick_ratio() >= threshold
        and matcher.ratio() >= threshold
    )


def leaked_titles(titles: list[str], leak_titles: list[str]) -> list[bool]:
    """For each title: same key as a leaked arXiv title, or a ratio of at least THRESHOLD.

    Uses only the versioned arXiv ids, so the split of SCIDOCS queries can be rebuilt without
    the collection. On the 1,000 queries it gives the same 154 as the BM25 candidate search.
    """
    keys = set()
    for title in leak_titles:
        keys.add(title_key(title))
    flags = []
    for title in titles:
        key = title_key(title)
        leaked = key in keys
        if not leaked and key:
            for other in keys:
                if close_enough(key, other):
                    leaked = True
                    break
        flags.append(leaked)
    return flags


def arxiv_titles(corpus: Path, ids: set[str]) -> list[str]:
    table = pq.read_table(corpus, columns=["arxiv_id", "title"])
    titles = []
    for arxiv_id, title in zip(
        table.column("arxiv_id").to_pylist(), table.column("title").to_pylist(), strict=True
    ):
        if arxiv_id in ids:
            titles.append(title)
    if len(titles) != len(ids):
        raise ValueError("some leaked arXiv ids are not in the corpus export")
    return titles


def ratio_buckets(matches: list[dict[str, Any]]) -> dict[str, int]:
    buckets = {}
    for low in (0.95, 0.96, 0.97, 0.98, 0.99):
        buckets[f"[{low:.2f}, {low + 0.01:.2f})"] = 0
    for match in matches:
        low = min(0.99, max(0.95, math.floor(match["ratio"] * 100 + 1e-9) / 100))
        buckets[f"[{low:.2f}, {low + 0.01:.2f})"] += 1
    return buckets


def write_ids(path: Path, ids: set[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(sorted(ids)) + "\n", encoding="utf-8")


def detect(
    items: list[tuple[str, str]],
    corpus: Path,
    client: Any,
    collection: str,
    avg_len: float,
    split_dir: Path,
    sources: dict[str, Any],
) -> dict[str, Any]:
    """Match the titles, write the two id lists to split_dir and return the report."""
    started = time.time()
    keys = arxiv_keys(corpus)
    keys_seconds = round(time.time() - started, 1)
    model = bm25.load_sparse_model(avg_len)

    def candidates_of(title: str) -> list[tuple[str, str]]:
        return bm25_candidates(client, collection, model, title)

    result = match_all(items, keys, candidates_of)
    write_ids(split_dir / EXACT_FILE, result["exact_ids"])
    write_ids(split_dir / FUZZY_FILE, result["fuzzy_ids"])

    dev_queries, dev_documents = arxiv_dev.load_split()
    leaked = result["exact_ids"].union(result["fuzzy_ids"])
    nearest = sorted(result["fuzzy_only_matches"], key=lambda match: match["ratio"])[:SAMPLE]
    titles = {}
    table = pq.read_table(corpus, columns=["arxiv_id", "title"])
    wanted = set()
    for match in nearest:
        wanted.add(match["arxiv_id"])
    for arxiv_id, title in zip(
        table.column("arxiv_id").to_pylist(), table.column("title").to_pylist(), strict=True
    ):
        if arxiv_id in wanted:
            titles[arxiv_id] = title
    sample = []
    for match in nearest:
        sample.append(
            {
                "arxiv_id": match["arxiv_id"],
                "arxiv_title": titles[match["arxiv_id"]],
                "ratio": round(match["ratio"], 4),
            }
        )
    arxiv_papers = 0
    for ids in keys.values():
        arxiv_papers += len(ids)
    return {
        "sources": sources,
        "arxiv_papers": arxiv_papers,
        "threshold": THRESHOLD,
        "candidates": CANDIDATES,
        "collection": collection,
        "bm25_avg_len": avg_len,
        "counts_by_role": result["counts"],
        "arxiv_ids": {
            "exact": len(result["exact_ids"]),
            "fuzzy_only": len(result["fuzzy_ids"]),
            "total": len(leaked),
        },
        "exact_items_short_title": result["exact_items_short_title"],
        "short_title_words": SHORT_WORDS,
        "blocking_recall_on_exact": round(result["blocking_recall_on_exact"], 4),
        "fuzzy_only_ratio_buckets": ratio_buckets(result["fuzzy_only_matches"]),
        "fuzzy_only_nearest_threshold": sample,
        "arxiv_dev_overlap": {
            "queries": len(leaked.intersection(dev_queries)),
            "documents": len(leaked.intersection(dev_documents)),
        },
        "seconds": {"keys": keys_seconds, "total": round(time.time() - started, 1)},
    }


def main(argv: list[str] | None = None) -> None:
    from paper_radar.config import load_settings

    parser = argparse.ArgumentParser(description="Find SCIDOCS papers in the arXiv corpus.")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--scidocs-dir", type=Path, default=scidocs.DEFAULT_DIR)
    parser.add_argument("--collection", default=store.COLLECTION)
    parser.add_argument("--build-report", type=Path, default=Path("reports/indexing_build.json"))
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)

    paths = scidocs.download(args.scidocs_dir)
    items = scidocs_items(
        scidocs.read_corpus(paths["corpus"]),
        scidocs.read_queries(paths["queries"]),
        scidocs.read_qrels(paths["qrels"]),
    )
    build = json.loads(args.build_report.read_text(encoding="utf-8"))
    if build["bm25"] != "sparse":
        raise RuntimeError("candidate search expects the sparse BM25 option")
    report = detect(
        items,
        args.corpus_dir / CORPUS_FILE,
        store.connect(load_settings().qdrant_url),
        args.collection,
        build["avg_len"],
        args.split_dir,
        scidocs.source_record(),
    )
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
