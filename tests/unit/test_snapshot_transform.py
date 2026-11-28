import json
from datetime import UTC, date, datetime

import pytest

pytest.importorskip("pyspark")

from pyspark.sql import SparkSession

from paper_radar.ingest.snapshot_schema import SNAPSHOT_SCHEMA
from paper_radar.ingest.snapshot_transform import (
    transform_snapshot,
    versions_rows,
)


def record(arxiv_id, versions, **extra):
    base = {
        "id": arxiv_id,
        "submitter": "A. Author",
        "authors": "A. Author and B. Author",
        "title": "A title",
        "comments": None,
        "journal-ref": None,
        "doi": None,
        "report-no": None,
        "categories": "cs.CL cs.LG",
        "license": None,
        "abstract": "  An abstract.\n",
        "versions": versions,
        "update_date": "2024-01-02",
        "authors_parsed": [["Author", "A.", ""], ["Author", "B.", ""]],
    }
    base.update(extra)
    return json.dumps(base)


@pytest.fixture(scope="module")
def spark():
    session = (
        SparkSession.builder.master("local[1]")
        .appName("tests")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    yield session
    session.stop()


@pytest.fixture(scope="module")
def rows(spark, tmp_path_factory):
    lines = [
        record(
            "0704.0001",
            [
                {"version": "v1", "created": "Mon, 2 Apr 2007 19:18:42 GMT"},
                {"version": "v2", "created": "Tue, 24 Jul 2007 20:10:27 GMT"},
            ],
            title="Calculation of prompt\n  diphoton production",
            doi="",
            categories="hep-ph",
        ),
        record(
            "hep-th/9901001",
            [{"version": "v1", "created": "Fri, 1 Jan 1999 00:00:01 GMT"}],
            comments="12 pages",
        ),
        # Same id twice: the higher version wins.
        record("2401.00001", [{"version": "v1", "created": "Sun, 31 Dec 2023 23:59:59 GMT"}]),
        record(
            "2401.00001",
            [
                {"version": "v1", "created": "Sun, 31 Dec 2023 23:59:59 GMT"},
                {"version": "v10", "created": "Mon, 1 Jan 2024 10:00:00 GMT"},
                {"version": "v2", "created": "Mon, 1 Jan 2024 09:00:00 GMT"},
            ],
        ),
        "{not valid json",
    ]
    path = tmp_path_factory.mktemp("snapshot") / "sample.json"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    raw = spark.read.schema(SNAPSHOT_SCHEMA).json(str(path))
    papers = transform_snapshot(raw)
    by_id = {}
    for row in papers.collect():
        by_id[row["arxiv_id"]] = row
    versions = []
    for row in versions_rows(papers).collect():
        versions.append((row["arxiv_id"], row["version"]))
    return by_id, sorted(versions)


def test_one_row_per_id_and_corrupt_line_dropped(rows):
    by_id, _ = rows
    assert sorted(by_id) == ["0704.0001", "2401.00001", "hep-th/9901001"]


def test_latest_version_and_dates(rows):
    by_id, _ = rows
    paper = by_id["0704.0001"]
    assert paper["version"] == 2
    # collect() returns naive local times; compare as epoch seconds.
    expected = datetime(2007, 4, 2, 19, 18, 42, tzinfo=UTC).timestamp()
    assert paper["first_submitted_at"].timestamp() == expected
    assert paper["version_submitted_at"].year == 2007
    assert paper["update_date"] == date(2024, 1, 2)
    assert (paper["year"], paper["month"]) == (2007, 4)


def test_versions_sorted_numerically(rows):
    by_id, versions = rows
    assert by_id["2401.00001"]["version"] == 10
    # Partition month comes from the identifier, not from the v1 date (2023-12-31).
    assert (by_id["2401.00001"]["year"], by_id["2401.00001"]["month"]) == (2024, 1)
    expected = [("2401.00001", 1), ("2401.00001", 2), ("2401.00001", 10)]
    found = []
    for item in versions:
        if item[0] == "2401.00001":
            found.append(item)
    assert found == expected


def test_text_cleaning_and_nulls(rows):
    by_id, _ = rows
    paper = by_id["0704.0001"]
    assert paper["title"] == "Calculation of prompt diphoton production"
    assert paper["abstract"] == "An abstract."
    assert paper["doi"] is None
    assert by_id["hep-th/9901001"]["comments"] == "12 pages"


def test_old_format_partition(rows):
    by_id, _ = rows
    assert (by_id["hep-th/9901001"]["year"], by_id["hep-th/9901001"]["month"]) == (1999, 1)


def test_categories_split(rows):
    by_id, _ = rows
    assert by_id["hep-th/9901001"]["categories"] == ["cs.CL", "cs.LG"]
    assert by_id["hep-th/9901001"]["primary_category"] == "cs.CL"
    assert by_id["0704.0001"]["primary_category"] == "hep-ph"
