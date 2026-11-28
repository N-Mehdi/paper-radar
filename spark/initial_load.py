"""Initial load: Kaggle arXiv snapshot -> Parquet on S3 (year/month) -> PostgreSQL.

Usage:
    uv run --group spark python spark/initial_load.py \
        --input data/raw/arxiv-snapshot-2026-11-21/arxiv-metadata-oai-snapshot.json \
        --snapshot-date 2026-11-21
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import psycopg
from pyspark.sql import functions as F

from paper_radar.config import load_settings
from paper_radar.ingest.snapshot_schema import CORRUPT_COLUMN, SNAPSHOT_SCHEMA
from paper_radar.ingest.snapshot_transform import transform_snapshot, versions_rows
from paper_radar.ingest.spark_session import build_spark, jdbc_properties, jdbc_url
from paper_radar.storage import postgres

PAPER_PARQUET_COLUMNS = (
    "arxiv_id",
    "version",
    "versions",
    "title",
    "abstract",
    "authors",
    "submitter",
    "categories",
    "primary_category",
    "comments",
    "journal_ref",
    "doi",
    "report_no",
    "license",
    "first_submitted_at",
    "version_submitted_at",
    "update_date",
    "source",
    "year",
    "month",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--snapshot-date", required=True, type=date.fromisoformat)
    parser.add_argument("--prefix", default="arxiv/snapshot/papers")
    parser.add_argument("--driver-memory", default="12g")
    parser.add_argument("--jdbc-partitions", default=4, type=int)
    parser.add_argument("--report", default=Path("outputs/initial_load.json"), type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_settings()
    spark = build_spark(settings, "paper-radar-initial-load", args.driver_memory)
    target = f"s3a://{settings.s3_bucket}/{args.prefix}"
    report = {"input": str(args.input), "snapshot_date": args.snapshot_date.isoformat()}
    started = time.monotonic()

    raw = (
        spark.read.schema(SNAPSHOT_SCHEMA)
        .option("mode", "PERMISSIVE")
        .option("columnNameOfCorruptRecord", CORRUPT_COLUMN)
        .json(str(args.input))
        .cache()
    )
    report["input_rows"] = raw.count()
    report["corrupt_rows"] = raw.where(F.col(CORRUPT_COLUMN).isNotNull()).count()
    report["input_distinct_ids"] = raw.select("id").distinct().count()

    papers = transform_snapshot(raw).select(*PAPER_PARQUET_COLUMNS)
    # One file per month keeps the file count close to the number of partitions.
    # Static overwrite replaces the whole prefix, so stale partitions disappear.
    (
        papers.repartition("year", "month")
        .write.mode("overwrite")
        .option("partitionOverwriteMode", "static")
        .partitionBy("year", "month")
        .parquet(target)
    )
    raw.unpersist()
    report["seconds_parquet"] = round(time.monotonic() - started, 1)

    stored = spark.read.parquet(target).cache()
    report["parquet_rows"] = stored.count()
    report["parquet_distinct_ids"] = stored.select("arxiv_id").distinct().count()
    report["parquet_partitions"] = stored.select("year", "month").distinct().count()
    report["null_partition_rows"] = stored.where(F.col("year").isNull()).count()
    bounds = stored.agg(
        F.min(F.struct("year", "month")).alias("first"),
        F.max(F.struct("year", "month")).alias("last"),
    ).first()
    report["first_partition"] = f"{bounds['first']['year']}-{bounds['first']['month']:02d}"
    report["last_partition"] = f"{bounds['last']['year']}-{bounds['last']['month']:02d}"

    with psycopg.connect(settings.postgres_dsn) as conn:
        postgres.apply_schema(conn)
        postgres.truncate_staging(conn)

    url = jdbc_url(settings)
    props = jdbc_properties(settings)
    staging_papers = stored.select(*postgres.PAPER_COLUMNS).repartition(args.jdbc_partitions)
    staging_papers.write.option("batchsize", 10000).jdbc(
        url, "staging_papers", mode="append", properties=props
    )
    staging_versions = versions_rows(stored).repartition(args.jdbc_partitions)
    staging_versions.write.option("batchsize", 10000).jdbc(
        url, "staging_paper_versions", mode="append", properties=props
    )
    stored.unpersist()

    with psycopg.connect(settings.postgres_dsn) as conn:
        report["staging_papers"] = postgres.table_count(conn, "staging_papers")
        report.update(postgres.merge_staging(conn))
        postgres.truncate_staging(conn)
        report["postgres_papers"] = postgres.table_count(conn, "papers")
        report["postgres_versions"] = postgres.table_count(conn, "paper_versions")

    report["seconds_total"] = round(time.monotonic() - started, 1)
    spark.stop()

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
