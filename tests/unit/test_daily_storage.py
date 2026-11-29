import io
from datetime import UTC, date, datetime

import pyarrow.parquet as pq
import pytest

from paper_radar.storage.daily_parquet import (
    DAILY_SCHEMA,
    ForbiddenKeyError,
    check_daily_key,
    daily_key,
    read_daily,
    rows_to_table,
    write_daily,
)
from tests.unit.rows import sample_row


class FakeS3:
    def __init__(self):
        self.objects = {}
        self.puts = []

    def put_object(self, Bucket, Key, Body):  # noqa: N803 (boto3 names)
        self.puts.append(Key)
        self.objects[(Bucket, Key)] = Body

    def get_object(self, Bucket, Key):  # noqa: N803 (boto3 names)
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}


def test_daily_key_layout():
    assert daily_key(date(2026, 11, 25)) == "arxiv/daily/date=2026-11-25/records.parquet"


@pytest.mark.parametrize(
    "key",
    [
        "arxiv/snapshot/papers/year=2026/month=11/part-0.parquet",
        "arxiv/snapshot",
        "arxiv/daily/../snapshot/papers/x.parquet",
        "arxiv/other/date=2026-11-25/records.parquet",
        "records.parquet",
    ],
)
def test_keys_outside_daily_prefix_are_refused(key):
    with pytest.raises(ForbiddenKeyError):
        check_daily_key(key)


def test_write_only_touches_the_day_key():
    s3 = FakeS3()
    key = write_daily(s3, "bucket", date(2026, 11, 25), [sample_row()])
    assert s3.puts == ["arxiv/daily/date=2026-11-25/records.parquet"]
    assert key == s3.puts[0]
    for written in s3.puts:
        assert not written.startswith("arxiv/snapshot")


def test_round_trip_keeps_schema_and_values():
    s3 = FakeS3()
    write_daily(s3, "bucket", date(2026, 11, 25), [sample_row(), sample_row("2611.00002")])
    table = read_daily(s3, "bucket", date(2026, 11, 25))
    assert table.schema.equals(DAILY_SCHEMA)
    rows = table.to_pylist()
    assert rows[0]["arxiv_id"] == "2611.00001"
    assert rows[0]["versions"][0]["submitted_at"] == datetime(2026, 11, 9, 18, 6, 6, tzinfo=UTC)


def test_empty_day_still_has_a_typed_file():
    s3 = FakeS3()
    write_daily(s3, "bucket", date(2026, 11, 22), [])
    body = s3.objects[("bucket", "arxiv/daily/date=2026-11-22/records.parquet")]
    table = pq.read_table(io.BytesIO(body))
    assert table.num_rows == 0
    assert table.schema.equals(DAILY_SCHEMA)


def test_rewrite_replaces_the_day():
    s3 = FakeS3()
    write_daily(s3, "bucket", date(2026, 11, 25), [sample_row(), sample_row("2611.00002")])
    write_daily(s3, "bucket", date(2026, 11, 25), [sample_row()])
    assert len(s3.objects) == 1
    assert read_daily(s3, "bucket", date(2026, 11, 25)).num_rows == 1


def test_rows_to_table_rejects_bad_types():
    row = sample_row()
    row["version"] = "one"
    with pytest.raises((TypeError, ValueError)):
        rows_to_table([row])
