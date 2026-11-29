from datetime import date

import pyarrow as pa
import pytest

from paper_radar.quality.arxiv_calendar import is_announcement_datestamp
from paper_radar.quality.checks import (
    MIN_ANNOUNCEMENT_RECORDS,
    QualityError,
    check_duplicates,
    check_empty_fields,
    check_volume,
    raise_on_failure,
    run_checks,
)
from paper_radar.storage.daily_parquet import rows_to_table
from tests.unit.rows import sample_row

WEDNESDAY = date(2026, 11, 25)


def many_rows(count, day=WEDNESDAY):
    rows = []
    for index in range(count):
        row = sample_row(f"2611.{index:05d}")
        row["datestamp"] = day
        row["update_date"] = day
        rows.append(row)
    return rows


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2026, 11, 23), True),  # Monday: Sunday ET announcement
        (date(2026, 11, 25), True),  # Wednesday
        (date(2026, 11, 27), False),  # Friday after Thanksgiving (no Thursday mailing)
        (date(2026, 11, 28), False),  # Saturday: no Friday announcement
        (date(2026, 11, 22), False),  # Sunday: no Saturday announcement
        (date(2026, 11, 12), False),  # day after the 2026-11-11 holiday
        (date(2026, 11, 13), True),
    ],
)
def test_announcement_calendar(day, expected):
    assert is_announcement_datestamp(day) is expected


def test_clean_day_passes():
    table = rows_to_table(many_rows(MIN_ANNOUNCEMENT_RECORDS))
    results = run_checks(table, WEDNESDAY)
    raise_on_failure(results)
    names = []
    for result in results:
        names.append(result.name)
    assert names == ["schema", "datestamp", "empty_fields", "duplicates", "volume"]


def test_wrong_schema_stops_early():
    table = pa.table({"arxiv_id": ["2611.00001"]})
    results = run_checks(table, WEDNESDAY)
    assert len(results) == 1
    assert not results[0].passed


def test_empty_fields_are_reported_but_deleted_rows_ignored():
    rows = many_rows(3)
    rows[0]["title"] = ""
    rows[1]["abstract"] = "   "
    rows[2]["deleted"] = True
    rows[2]["title"] = None
    result = check_empty_fields(rows)
    assert not result.passed
    assert "title=1" in result.detail
    assert "abstract=1" in result.detail


def test_duplicates_fail():
    rows = many_rows(2)
    rows[1]["arxiv_id"] = rows[0]["arxiv_id"]
    assert not check_duplicates(rows).passed


def test_low_volume_fails_on_announcement_day_only():
    assert not check_volume(many_rows(10), WEDNESDAY).passed
    assert check_volume(many_rows(0, date(2026, 11, 22)), date(2026, 11, 22)).passed
    assert check_volume(many_rows(0, date(2026, 11, 27)), date(2026, 11, 27)).passed


def test_volume_fails_when_holiday_list_is_outdated():
    assert not check_volume([], date(2028, 1, 4)).passed


def test_wrong_datestamp_fails():
    rows = many_rows(MIN_ANNOUNCEMENT_RECORDS)
    rows[0]["datestamp"] = date(2026, 11, 24)
    with pytest.raises(QualityError):
        raise_on_failure(run_checks(rows_to_table(rows), WEDNESDAY))
