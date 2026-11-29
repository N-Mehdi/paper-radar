"""Daily OAI-PMH records as one Parquet object per day, under arxiv/daily/date=YYYY-MM-DD/.

The snapshot prefix is never written from here.
"""

from __future__ import annotations

import io
from datetime import date
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

DAILY_PREFIX = "arxiv/daily"
SNAPSHOT_PREFIX = "arxiv/snapshot"
FILE_NAME = "records.parquet"

TIMESTAMP = pa.timestamp("us", tz="UTC")
VERSION_TYPE = pa.struct([("version", pa.int32()), ("submitted_at", TIMESTAMP)])

DAILY_SCHEMA = pa.schema(
    [
        ("arxiv_id", pa.string()),
        ("version", pa.int32()),
        ("versions", pa.list_(VERSION_TYPE)),
        ("title", pa.string()),
        ("abstract", pa.string()),
        ("authors", pa.string()),
        ("submitter", pa.string()),
        ("categories", pa.list_(pa.string())),
        ("primary_category", pa.string()),
        ("comments", pa.string()),
        ("journal_ref", pa.string()),
        ("doi", pa.string()),
        ("report_no", pa.string()),
        ("license", pa.string()),
        ("first_submitted_at", TIMESTAMP),
        ("version_submitted_at", TIMESTAMP),
        ("update_date", pa.date32()),
        ("datestamp", pa.date32()),
        ("deleted", pa.bool_()),
        ("source", pa.string()),
    ]
)


class ForbiddenKeyError(ValueError):
    """Raised for any key outside the daily prefix."""


def daily_key(day: date) -> str:
    return f"{DAILY_PREFIX}/date={day.isoformat()}/{FILE_NAME}"


def check_daily_key(key: str) -> str:
    """Return the key if it is a daily partition object, raise otherwise."""
    if key.startswith(SNAPSHOT_PREFIX) or ".." in key:
        raise ForbiddenKeyError(f"refusing to touch {key!r}")
    if not key.startswith(DAILY_PREFIX + "/date="):
        raise ForbiddenKeyError(f"{key!r} is not under {DAILY_PREFIX}/date=")
    return key


def rows_to_table(rows: list[dict[str, Any]]) -> pa.Table:
    columns = {}
    for name in DAILY_SCHEMA.names:
        columns[name] = []
    for row in rows:
        for name in DAILY_SCHEMA.names:
            columns[name].append(row.get(name))
    arrays = []
    for item in DAILY_SCHEMA:
        arrays.append(pa.array(columns[item.name], type=item.type))
    return pa.Table.from_arrays(arrays, schema=DAILY_SCHEMA)


def table_to_bytes(table: pa.Table) -> bytes:
    buffer = io.BytesIO()
    pq.write_table(table, buffer, compression="zstd")
    return buffer.getvalue()


def write_daily(client, bucket: str, day: date, rows: list[dict[str, Any]]) -> str:
    """Replace the object of this day. One put, so readers never see a partial day."""
    key = check_daily_key(daily_key(day))
    client.put_object(Bucket=bucket, Key=key, Body=table_to_bytes(rows_to_table(rows)))
    return key


def read_daily(client, bucket: str, day: date) -> pa.Table:
    key = check_daily_key(daily_key(day))
    body = client.get_object(Bucket=bucket, Key=key)["Body"].read()
    return pq.read_table(io.BytesIO(body))
