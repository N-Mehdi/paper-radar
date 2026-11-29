"""Token lengths of arXiv titles and abstracts under the embedding model tokenizer.

Three texts per paper: raw (whitespace collapsed), norm (paper_radar.text, the text
the encoder will see) and nomath (raw without math spans, to weigh the math).
Titles and abstracts are counted apart, without special tokens: the BERT
pre-tokenizer splits on spaces, so title + " " + abstract has exactly their sum.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from paper_radar.embedding_model import MODEL_ID, MODEL_REVISION, QUERY_INSTRUCTION
from paper_radar.ingest.arxiv_id import id_year_month
from paper_radar.text.latex import has_latex, has_math, strip_math
from paper_radar.text.normalize import clean_spaces, document_text, normalize_text

VARIANTS = ("raw", "norm", "nomath")
SPECIAL_TOKENS = 2
DEFAULT_OUTPUT = Path("outputs/tokenization/lengths.parquet")
BATCH_ROWS = 20000

log = logging.getLogger(__name__)


def length_schema() -> pa.Schema:
    fields = [
        pa.field("arxiv_id", pa.string(), nullable=False),
        pa.field("year", pa.int16()),
        pa.field("archive", pa.string()),
        pa.field("primary_category", pa.string()),
        pa.field("has_math", pa.bool_()),
        pa.field("has_latex", pa.bool_()),
    ]
    for variant in VARIANTS:
        fields.append(pa.field("title_" + variant, pa.int32()))
        fields.append(pa.field("abstract_" + variant, pa.int32()))
        fields.append(pa.field("unk_" + variant, pa.int32()))
    return pa.schema(fields)


def load_tokenizer():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    path = hf_hub_download(MODEL_ID, "tokenizer.json", revision=MODEL_REVISION)
    tokenizer = Tokenizer.from_file(path)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def count_tokens(tokenizer, texts: list[str]) -> tuple[list[int], list[int]]:
    """Token count and [UNK] count of each text, without special tokens."""
    unk_id = tokenizer.token_to_id("[UNK]")
    lengths = []
    unknown = []
    for encoding in tokenizer.encode_batch(texts, add_special_tokens=False):
        lengths.append(len(encoding.ids))
        unknown.append(encoding.ids.count(unk_id))
    return lengths, unknown


def variant_text(variant: str, text: str | None) -> str:
    cleaned = clean_spaces(text or "")
    if variant == "raw":
        return cleaned
    if variant == "norm":
        return normalize_text(cleaned)
    if variant == "nomath":
        return strip_math(cleaned)
    raise ValueError("unknown variant: " + variant)


def archive_of(primary_category: str) -> str:
    return primary_category.split(".", 1)[0]


def measure_rows(tokenizer, rows: list[tuple[str, str, str, str]]) -> list[dict[str, Any]]:
    """rows hold (arxiv_id, primary_category, title, abstract)."""
    out = []
    for arxiv_id, primary_category, title, abstract in rows:
        year_month = id_year_month(arxiv_id)
        raw_text = clean_spaces((title or "") + " " + (abstract or ""))
        out.append(
            {
                "arxiv_id": arxiv_id,
                "year": None if year_month is None else year_month[0],
                "archive": archive_of(primary_category),
                "primary_category": primary_category,
                "has_math": has_math(raw_text),
                "has_latex": has_latex(raw_text),
            }
        )
    for variant in VARIANTS:
        titles = []
        abstracts = []
        for _, _, title, abstract in rows:
            titles.append(variant_text(variant, title))
            abstracts.append(variant_text(variant, abstract))
        title_lengths, title_unknown = count_tokens(tokenizer, titles)
        abstract_lengths, abstract_unknown = count_tokens(tokenizer, abstracts)
        for index, record in enumerate(out):
            record["title_" + variant] = title_lengths[index]
            record["abstract_" + variant] = abstract_lengths[index]
            record["unk_" + variant] = title_unknown[index] + abstract_unknown[index]
    return out


def check_additivity(tokenizer, rows: list[tuple[str, str, str, str]], measured) -> int:
    """Documents whose full encoding differs from title + abstract + 2. Expected 0."""
    texts = []
    for _, _, title, abstract in rows:
        texts.append(document_text(title, abstract))
    mismatches = 0
    for index, encoding in enumerate(tokenizer.encode_batch(texts)):
        expected = measured[index]["title_norm"] + measured[index]["abstract_norm"]
        if len(encoding.ids) != expected + SPECIAL_TOKENS:
            mismatches += 1
    return mismatches


def query_instruction_tokens(tokenizer) -> int:
    lengths, _ = count_tokens(tokenizer, [QUERY_INSTRUCTION])
    return lengths[0]


def stream_papers(
    dsn: str, limit: int | None = None, batch_rows: int = BATCH_ROWS
) -> Iterator[list[tuple]]:
    import psycopg

    query = (
        "SELECT arxiv_id, primary_category, title, abstract FROM papers_latest ORDER BY arxiv_id"
    )
    params: tuple = ()
    if limit is not None:
        query += " LIMIT %s"
        params = (limit,)
    with psycopg.connect(dsn) as conn, conn.cursor(name="tokenization") as cur:
        cur.itersize = batch_rows
        cur.execute(query, params)
        while True:
            batch = cur.fetchmany(batch_rows)
            if not batch:
                return
            yield batch


def measure(batches: Iterable[list[tuple]], tokenizer, output: Path) -> dict[str, int]:
    output.parent.mkdir(parents=True, exist_ok=True)
    schema = length_schema()
    papers = 0
    mismatches = 0
    with pq.ParquetWriter(output, schema) as writer:
        for number, batch in enumerate(batches):
            measured = measure_rows(tokenizer, batch)
            if number == 0:
                mismatches = check_additivity(tokenizer, batch, measured)
            writer.write_table(pa.Table.from_pylist(measured, schema=schema))
            papers += len(batch)
            log.info("measured %d papers", papers)
    return {"papers": papers, "additivity_mismatches_first_batch": mismatches}


def main(argv: list[str] | None = None) -> None:
    from paper_radar.config import load_settings

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=None, help="first papers only, for a trial")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    settings = load_settings()
    tokenizer = load_tokenizer()
    started = time.monotonic()
    result = measure(stream_papers(settings.postgres_dsn, args.limit), tokenizer, args.output)
    result["seconds"] = round(time.monotonic() - started, 1)
    result["model"] = MODEL_ID
    result["revision"] = MODEL_REVISION
    result["measured_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    run_file = args.output.with_suffix(".json")
    run_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    log.info("done: %s", result)


if __name__ == "__main__":
    main()
