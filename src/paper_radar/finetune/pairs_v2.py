"""Version 2 of the pilot pairs: the version 1 generation without self-referring queries.

A query that points to the paper itself ("How does the proposed method ...", "What does the
study find ...") presumes the reader already holds the paper, which no search does. The
patterns below were chosen by reading the kept queries of version 1, not from any score;
they are matched on the query, ignoring case. Every kept row of generated.jsonl that
matches is set aside with its motives, the first 100,000 rows still kept in chunk order
become source 2 (fewer if the run does not hold enough), and source 1 takes the same papers
with their title. A2 goes through the same filter, so that training and validation share one
definition of a valid query, set before any pilot result.

Outputs in data/pairs_v2: generated_v2.jsonl, pairs_source1_v2.jsonl, pairs_source2_v2.jsonl,
a2_v2.jsonl and manifest.json; the folder is uploaded as the private Kaggle dataset
paper-radar-pairs-v2.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from paper_radar.embed.export import CORPUS_FILE, DEFAULT_DIR
from paper_radar.embed.shards import file_sha256
from paper_radar.finetune import generation, query_gen

SOURCE_DIR = Path("data/gen_pairs/gen_pairs")
OUTPUT_DIR = Path("data/pairs_v2")
GENERATED_V1_SHA256 = "a5b83355f2d4f1e7e6ed13428e1e2cb3b434d1b74e8f664e4a255dd9dd7081be"
A2_SHA256 = "f75abc3046948807f2f9f43cc5fe723be9f09727fdfca78169333683573deffa"
REASON = "refers to the paper"
PARTICIPLES = (
    "presented|introduced|described|developed|studied|given|considered|discussed|analyzed|"
    "analysed|reported|investigated|examined|obtained|constructed|designed|suggested|employed"
)
DOCUMENTS = (
    "paper|study|work|research|dissertation|thesis|notebook|survey|review|article|note|letter|"
    "report|contribution|investigation|talk|lecture|chapter|book|manuscript|preprint"
)
# (motive, pattern). "the study of" and "the research community" name an activity, not the
# paper; "the present" alone only appears as "the present day" or "the present epoch".
SELF_REFERENCE = (
    ("the proposed", r"\bthe proposed\b"),
    ("the new, the novel", r"\bthe (new|novel)\b"),
    ("the paper, the article", r"\bthe (paper|article)\b"),
    ("the study", r"\bthe study\b(?! of\b)"),
    ("the research", r"\bthe research\b(?!-| community\b)"),
    ("the researchers, the author", r"\bthe (researchers|authors?)\b"),
    ("the presented, the introduced and other participles", rf"\bthe ({PARTICIPLES})\b"),
    ("the present or current work", rf"\bthe (present|current) ({DOCUMENTS})\b"),
    ("this paper, this survey and other documents", rf"\bthis ({DOCUMENTS})\b"),
    ("in this model, framework or scenario", r"\bin this (model|framework|scenario)\b"),
    ("these results, these findings", r"\bthese (results|findings)\b"),
)
COMPILED = []
for _motive, _pattern in SELF_REFERENCE:
    COMPILED.append((_motive, re.compile(_pattern, re.IGNORECASE)))
FILES = {
    "generated": "generated_v2.jsonl",
    "source1": "pairs_source1_v2.jsonl",
    "source2": "pairs_source2_v2.jsonl",
    "a2": "a2_v2.jsonl",
}


def self_references(query: str) -> list[str]:
    """Motives of SELF_REFERENCE found in the query."""
    found = []
    for motive, pattern in COMPILED:
        if pattern.search(query):
            found.append(motive)
    return found


def refilter(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Rows of version 2 and the number of kept rows touched by each motive (a row can have
    several). Rows already rejected are left as they are."""
    counts = {}
    for motive, _ in SELF_REFERENCE:
        counts[motive] = 0
    result = []
    for row in rows:
        motives = self_references(row["query"]) if row["kept"] else []
        if not motives:
            result.append(row)
            continue
        for motive in motives:
            counts[motive] += 1
        changed = dict(row)
        changed["kept"] = False
        changed["reasons"] = [REASON]
        changed["self_references"] = motives
        result.append(changed)
    return result, counts


def build(
    rows: list[dict[str, Any]], titles: dict[str, str], target: int = generation.TARGET
) -> dict[str, Any]:
    """Version 2 rows, both sources and the counts."""
    version2, motive_counts = refilter(rows)
    selected = generation.select_kept(version2, target)
    source2 = []
    source1 = []
    for row in selected:
        source2.append(
            {"arxiv_id": row["arxiv_id"], "format": row["format"], "query": row["query"]}
        )
        source1.append({"arxiv_id": row["arxiv_id"], "query": titles[row["arxiv_id"]]})
    kept_v1 = 0
    removed = 0
    for row in rows:
        kept_v1 += row["kept"]
    for row in version2:
        removed += row["reasons"] == [REASON]
    return {
        "generated": version2,
        "source1": source1,
        "source2": source2,
        "counts": {
            "kept_version1": kept_v1,
            "removed": removed,
            "kept_version2": kept_v1 - removed,
            "pairs": len(selected),
            "by_motive": motive_counts,
            "selected_formats": generation.format_shares(selected),
        },
    }


def a2_version2(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """A2 rows with the same filter, and their counts."""
    version2, motive_counts = refilter(rows)
    kept_v1 = 0
    kept_by_format = {}
    for kind in query_gen.FORMATS:
        kept_by_format[kind] = 0
    for row in rows:
        kept_v1 += row["kept"]
    for row in version2:
        if row["kept"]:
            kept_by_format[row["format"]] += 1
    kept_v2 = 0
    for count in kept_by_format.values():
        kept_v2 += count
    counts = {
        "kept_version1": kept_v1,
        "removed": kept_v1 - kept_v2,
        "kept_version2": kept_v2,
        "kept_by_format": kept_by_format,
        "by_motive": motive_counts,
    }
    return version2, counts


def main(argv: list[str] | None = None) -> None:
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description="Build version 2 of the pilot pairs.")
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)

    generated_path = args.source_dir / "generated.jsonl"
    a2_path = args.source_dir / "a2.jsonl"
    if file_sha256(generated_path) != GENERATED_V1_SHA256:
        raise ValueError("generated.jsonl is not the frozen version 1")
    if file_sha256(a2_path) != A2_SHA256:
        raise ValueError("a2.jsonl is not the frozen one")
    rows = generation.read_jsonl(generated_path)
    wanted = set()
    for row in rows:
        wanted.add(row["arxiv_id"])
    titles = {}
    table = pq.read_table(args.corpus_dir / CORPUS_FILE, columns=["arxiv_id", "title"])
    for record in table.to_pylist():
        if record["arxiv_id"] in wanted:
            titles[record["arxiv_id"]] = record["title"]
    result = build(rows, titles)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for key in ("generated", "source1", "source2"):
        generation.write_jsonl(args.output_dir / FILES[key], result[key])
    a2_rows, a2_counts = a2_version2(generation.read_jsonl(a2_path))
    generation.write_jsonl(args.output_dir / FILES["a2"], a2_rows)
    files = {}
    for name in FILES.values():
        path = args.output_dir / name
        files[name] = {"sha256": file_sha256(path), "rows": len(generation.read_jsonl(path))}
    manifest = {
        "version": 2,
        "from": {"generated.jsonl": GENERATED_V1_SHA256, "a2.jsonl": A2_SHA256},
        "rule": REASON,
        "patterns": dict(SELF_REFERENCE),
        "counts": result["counts"],
        "a2_counts": a2_counts,
        "files": files,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
