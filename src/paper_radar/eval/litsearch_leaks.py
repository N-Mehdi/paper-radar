"""arXiv papers that are also in the LitSearch corpus, to keep them out of fine-tuning.

Same method as paper_radar.eval.scidocs_leaks: exact title key, then difflib ratio of at
least 0.95 among the 20 best BM25 candidates of the collection arxiv. A LitSearch paper is
relevant when it is the gold paper of a question. Only arXiv ids are written.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from paper_radar.embed.export import CORPUS_FILE, DEFAULT_DIR
from paper_radar.eval import litsearch, scidocs, scidocs_leaks
from paper_radar.index import state, store

SPLIT_DIR = Path("splits/litsearch_leak")
REPORT = Path("reports/litsearch_leaks.json")


def litsearch_items(
    corpus: list[tuple[int, str, str]], queries: list[dict]
) -> list[tuple[str, str]]:
    gold = set()
    for query in queries:
        for corpus_id in query["corpusids"]:
            gold.add(corpus_id)
    items = []
    for corpus_id, title, _ in corpus:
        items.append(("relevant" if corpus_id in gold else "other", title))
    return items


def main(argv: list[str] | None = None) -> None:
    from paper_radar.config import load_settings

    parser = argparse.ArgumentParser(description="Find LitSearch papers in the arXiv corpus.")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--litsearch-dir", type=Path, default=litsearch.DEFAULT_DIR)
    parser.add_argument("--collection", default=store.COLLECTION)
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)

    paths = litsearch.download(args.litsearch_dir)
    items = litsearch_items(litsearch.read_corpus(paths), litsearch.read_queries(paths["query"]))
    client = store.connect(load_settings().qdrant_url)
    avg_len = state.read(client, args.collection)["avg_len"]
    report = scidocs_leaks.detect(
        items,
        args.corpus_dir / CORPUS_FILE,
        client,
        args.collection,
        avg_len,
        args.split_dir,
        scidocs.source_record(litsearch.sources()),
    )
    scidocs_ids = scidocs_leaks.read_leak_ids(scidocs_leaks.SPLIT_DIR)
    report["scidocs_leak_overlap"] = len(
        scidocs_ids.intersection(scidocs_leaks.read_leak_ids(args.split_dir))
    )
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
