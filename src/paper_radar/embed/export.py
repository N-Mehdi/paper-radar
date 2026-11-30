"""Export papers_latest to one Parquet file for the Kaggle encoding run.

Rows are sorted by arxiv_id and written in row groups of SHARD_SIZE rows, so row group i
is embedding shard i. The read runs in one REPEATABLE READ transaction: every row comes
from the same snapshot, whose time is recorded as the cut-off.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from paper_radar.embed.shards import file_sha256

SHARD_SIZE = 100000
DEFAULT_DIR = Path("outputs/corpus")
CORPUS_FILE = "arxiv_corpus.parquet"
EXPORT_FILE = "export.json"
FETCH_ROWS = 20000

TIMESTAMP = pa.timestamp("us", tz="UTC")
CORPUS_SCHEMA = pa.schema(
    [
        pa.field("arxiv_id", pa.string(), nullable=False),
        pa.field("version", pa.int32(), nullable=False),
        pa.field("title", pa.string(), nullable=False),
        pa.field("abstract", pa.string(), nullable=False),
        pa.field("primary_category", pa.string(), nullable=False),
        pa.field("categories", pa.list_(pa.string()), nullable=False),
        pa.field("first_submitted_at", TIMESTAMP),
        pa.field("update_date", pa.date32()),
    ]
)
COLUMNS = tuple(CORPUS_SCHEMA.names)

# Byte order, the same as Python string order whatever the database collation.
SELECT_SQL = (
    "SELECT "  # noqa: S608, constant column names
    + ", ".join(COLUMNS)
    + ' FROM papers_latest ORDER BY arxiv_id COLLATE "C"'
)


def rows_to_table(rows: list[tuple]) -> pa.Table:
    columns: dict[str, list[Any]] = {}
    for name in COLUMNS:
        columns[name] = []
    for row in rows:
        for index, name in enumerate(COLUMNS):
            columns[name].append(row[index])
    return pa.table(columns, schema=CORPUS_SCHEMA)


def write_corpus(
    batches: Iterator[list[tuple]], path: Path, shard_size: int = SHARD_SIZE
) -> dict[str, Any]:
    """Write row groups of exactly shard_size rows, the last one shorter."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending: list[tuple] = []
    rows = 0
    first_id = None
    last_id = None
    with pq.ParquetWriter(path, CORPUS_SCHEMA, compression="zstd") as writer:
        for batch in batches:
            for row in batch:
                if last_id is not None and row[0] <= last_id:
                    raise ValueError("rows must be sorted by arxiv_id without duplicates")
                if first_id is None:
                    first_id = row[0]
                last_id = row[0]
                pending.append(row)
                if len(pending) == shard_size:
                    writer.write_table(rows_to_table(pending), row_group_size=shard_size)
                    rows += len(pending)
                    pending = []
        if pending:
            writer.write_table(rows_to_table(pending), row_group_size=shard_size)
            rows += len(pending)
    return {"rows": rows, "first_id": first_id, "last_id": last_id}


def shard_count(rows: int, shard_size: int = SHARD_SIZE) -> int:
    return (rows + shard_size - 1) // shard_size


def export(dsn: str, out_dir: Path, shard_size: int = SHARD_SIZE) -> dict[str, Any]:
    import psycopg

    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = out_dir / CORPUS_FILE
    with psycopg.connect(dsn) as conn:
        conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        conn.read_only = True
        with conn.transaction():
            row = conn.execute(
                "SELECT now(), count(*), max(updated_at) FROM papers_latest"
            ).fetchone()
            cut_off, expected, last_update = row

            def batches() -> Iterator[list[tuple]]:
                with conn.cursor(name="corpus_export") as cur:
                    cur.itersize = FETCH_ROWS
                    cur.execute(SELECT_SQL)
                    while True:
                        batch = cur.fetchmany(FETCH_ROWS)
                        if not batch:
                            return
                        yield batch

            written = write_corpus(batches(), corpus_path, shard_size)
    if written["rows"] != expected:
        raise RuntimeError(f"exported {written['rows']} rows, expected {expected}")
    metadata = pq.ParquetFile(corpus_path).metadata
    info = {
        "cut_off": cut_off.isoformat(),
        "last_updated_at": last_update.isoformat() if last_update else None,
        "rows": written["rows"],
        "first_id": written["first_id"],
        "last_id": written["last_id"],
        "shard_size": shard_size,
        "shards": shard_count(written["rows"], shard_size),
        "row_groups": metadata.num_row_groups,
        "file": CORPUS_FILE,
        "bytes": corpus_path.stat().st_size,
        "sha256": file_sha256(corpus_path),
    }
    if info["row_groups"] != info["shards"]:
        raise RuntimeError("row groups do not match shards")
    (out_dir / EXPORT_FILE).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main(argv: list[str] | None = None) -> None:
    from paper_radar.config import load_settings

    parser = argparse.ArgumentParser(description="Export papers_latest for encoding.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--shard-size", type=int, default=SHARD_SIZE)
    args = parser.parse_args(argv)
    info = export(load_settings().postgres_dsn, args.out_dir, args.shard_size)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
