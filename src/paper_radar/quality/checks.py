"""Quality checks on one daily OAI-PMH partition: schema, empty fields, duplicates, volume."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import date

import pyarrow as pa

from paper_radar.quality.arxiv_calendar import LAST_LISTED_YEAR, is_announcement_datestamp
from paper_radar.storage.daily_parquet import DAILY_SCHEMA

# Lowest record count accepted on a day with an announcement.
MIN_ANNOUNCEMENT_RECORDS = 500

REQUIRED_TEXT = ("arxiv_id", "title", "abstract", "primary_category")
REQUIRED_VALUES = ("version", "first_submitted_at", "update_date")


class QualityError(RuntimeError):
    """At least one check failed."""


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


def check_schema(table: pa.Table) -> CheckResult:
    if table.schema.equals(DAILY_SCHEMA):
        return CheckResult("schema", True, "matches DAILY_SCHEMA")
    return CheckResult("schema", False, f"unexpected schema: {table.schema}")


def check_datestamps(rows: list[dict], day: date) -> CheckResult:
    wrong = 0
    for row in rows:
        if row["datestamp"] != day:
            wrong += 1
    return CheckResult("datestamp", wrong == 0, f"{wrong} rows with another datestamp")


def check_empty_fields(rows: list[dict]) -> CheckResult:
    counts = Counter()
    for row in rows:
        if row["deleted"]:
            continue
        for name in REQUIRED_TEXT:
            value = row[name]
            if value is None or value.strip() == "":
                counts[name] += 1
        for name in REQUIRED_VALUES:
            if row[name] is None:
                counts[name] += 1
        if not row["categories"]:
            counts["categories"] += 1
    parts = []
    for name in sorted(counts):
        parts.append(f"{name}={counts[name]}")
    detail = "none" if not parts else ", ".join(parts)
    return CheckResult("empty_fields", not counts, detail)


def check_duplicates(rows: list[dict]) -> CheckResult:
    counts = Counter()
    for row in rows:
        counts[row["arxiv_id"]] += 1
    duplicated = []
    for arxiv_id in sorted(counts):
        if counts[arxiv_id] > 1:
            duplicated.append(arxiv_id)
    detail = f"{len(duplicated)} duplicated ids"
    if duplicated:
        detail += ": " + ", ".join(duplicated[:10])
    return CheckResult("duplicates", not duplicated, detail)


def check_volume(rows: list[dict], day: date) -> CheckResult:
    live = 0
    for row in rows:
        if not row["deleted"]:
            live += 1
    if day.year > LAST_LISTED_YEAR:
        return CheckResult("volume", False, f"holiday list ends in {LAST_LISTED_YEAR}, update it")
    if is_announcement_datestamp(day):
        passed = live >= MIN_ANNOUNCEMENT_RECORDS
        detail = f"{live} records, announcement day, minimum {MIN_ANNOUNCEMENT_RECORDS}"
        return CheckResult("volume", passed, detail)
    return CheckResult("volume", True, f"{live} records, no announcement expected")


def run_checks(table: pa.Table, day: date) -> list[CheckResult]:
    rows = table.to_pylist()
    results = [check_schema(table)]
    if not results[0].passed:
        return results
    results.append(check_datestamps(rows, day))
    results.append(check_empty_fields(rows))
    results.append(check_duplicates(rows))
    results.append(check_volume(rows, day))
    return results


def raise_on_failure(results: list[CheckResult]) -> None:
    failed = []
    for result in results:
        if not result.passed:
            failed.append(f"{result.name}: {result.detail}")
    if failed:
        raise QualityError("; ".join(failed))
