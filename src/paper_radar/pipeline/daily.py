"""Daily pipeline steps, callable from Airflow or from a shell."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date
from typing import Any

import psycopg

from paper_radar.config import Settings
from paper_radar.ingest.oai_client import OaiClient
from paper_radar.quality.checks import CheckResult, raise_on_failure, run_checks
from paper_radar.storage import postgres
from paper_radar.storage.daily_parquet import read_daily, write_daily
from paper_radar.storage.s3 import make_client

log = logging.getLogger(__name__)


def default_client(settings: Settings) -> OaiClient:
    return OaiClient(settings.arxiv_user_agent)


def harvest_day(
    settings: Settings,
    day: date,
    client_factory: Callable[[Settings], OaiClient] = default_client,
    s3=None,
) -> dict[str, Any]:
    """Harvest every record with this datestamp and replace the day's Parquet object."""
    rows = []
    pages = 0
    with client_factory(settings) as client:
        for page in client.list_records(day):
            pages += 1
            for record in page.records:
                rows.append(record)
        requests = client.requests_sent
    if s3 is None:
        s3 = make_client(settings)
    key = write_daily(s3, settings.s3_bucket, day, rows)
    log.info("harvested %d records for %s in %d pages", len(rows), day, pages)
    return {
        "day": day.isoformat(),
        "key": key,
        "records": len(rows),
        "pages": pages,
        "requests": requests,
    }


def check_day(settings: Settings, day: date, s3=None) -> list[CheckResult]:
    if s3 is None:
        s3 = make_client(settings)
    results = run_checks(read_daily(s3, settings.s3_bucket, day), day)
    for result in results:
        log.info("check %s passed=%s %s", result.name, result.passed, result.detail)
    raise_on_failure(results)
    return results


def staging_rows(rows: list[dict[str, Any]]) -> tuple[list[tuple], list[tuple], list[tuple]]:
    """Rows for staging_papers, staging_paper_versions and staging_deletions."""
    papers = []
    versions = []
    deletions = []
    for row in rows:
        if row["deleted"]:
            deletions.append((row["arxiv_id"], row["datestamp"]))
            continue
        values = []
        for name in postgres.PAPER_COLUMNS:
            values.append(row[name])
        papers.append(tuple(values))
        for version in row["versions"]:
            versions.append(
                (row["arxiv_id"], version["version"], version["submitted_at"], row["source"])
            )
    return papers, versions, deletions


def load_day(settings: Settings, day: date, s3=None) -> dict[str, int]:
    if s3 is None:
        s3 = make_client(settings)
    rows = read_daily(s3, settings.s3_bucket, day).to_pylist()
    papers, versions, deletions = staging_rows(rows)
    with psycopg.connect(settings.postgres_dsn) as conn:
        postgres.apply_schema(conn)
        postgres.copy_staging(conn, papers, versions, deletions)
        counts = postgres.merge_staging(conn)
        postgres.truncate_staging(conn)
    counts["deletions_received"] = len(deletions)
    log.info("loaded %s: %s", day, counts)
    return counts


class IndexStateError(RuntimeError):
    """The collection, the encoder and the local code do not match; nothing was written."""


class IndexCheckError(RuntimeError):
    """The collection does not match papers_latest after the sync."""


def index_clients(settings: Settings) -> tuple[Any, Any, Any]:
    """(Qdrant client, encoder client, fastembed BM25 model with the collection avg_len)."""
    from paper_radar.encoder_client import EncoderClient
    from paper_radar.index import bm25, state, store

    qdrant = store.connect(settings.qdrant_url)
    encoder = EncoderClient(settings.encoder_url)
    current = state.read(qdrant, store.COLLECTION)
    problems = state.problems(current, encoder.health())
    if problems:
        encoder.close()
        raise IndexStateError("; ".join(problems))
    return qdrant, encoder, bm25.load_sparse_model(current["avg_len"])


def index_day(settings: Settings) -> dict[str, Any]:
    """Apply to Qdrant every papers change since the collection's synced_until."""
    from paper_radar.index import store, sync

    qdrant, encoder, sparse_model = index_clients(settings)
    try:
        with psycopg.connect(settings.postgres_dsn) as conn:
            result = sync.sync(conn, qdrant, store.COLLECTION, encoder, sparse_model)
    finally:
        encoder.close()
    log.info("indexed: %s", result)
    return result


def check_index_day(settings: Settings, day: date) -> dict[str, Any]:
    from paper_radar.index import store, sync

    qdrant, encoder, sparse_model = index_clients(settings)
    try:
        with psycopg.connect(settings.postgres_dsn) as conn:
            report = sync.check(
                conn, qdrant, store.COLLECTION, encoder, sparse_model, day.isoformat()
            )
    finally:
        encoder.close()
    log.info("index check: %s", report)
    if report["problems"]:
        shown = report["problems"][:20]
        raise IndexCheckError(f"{len(report['problems'])} problems: " + "; ".join(shown))
    return report
