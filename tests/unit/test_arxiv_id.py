import pytest

from paper_radar.ingest.arxiv_id import id_year_month

CASES = [
    # Old format, 9x years
    ("math/9201001", (1992, 1)),
    ("hep-th/9108028", (1991, 8)),
    ("physics/9403001", (1994, 3)),
    ("math.AG/9901001", (1999, 1)),
    # Old format, 0x years
    ("cond-mat/0001001", (2000, 1)),
    ("math/0703999", (2007, 3)),
    # New format, 4 and 5 digit numbers
    ("0704.0001", (2007, 4)),
    ("0912.1234", (2009, 12)),
    ("1501.00001", (2015, 1)),
    ("2311.12345", (2023, 11)),
]

INVALID = ["", "math/920100", "2313.12345", "hep-th/9100001", "abc", "2311.123", "2311.12345v2"]


@pytest.mark.parametrize(("arxiv_id", "expected"), CASES)
def test_known_formats(arxiv_id, expected):
    assert id_year_month(arxiv_id) == expected


@pytest.mark.parametrize("arxiv_id", INVALID)
def test_invalid_ids(arxiv_id):
    assert id_year_month(arxiv_id) is None


def test_spark_column_matches_python():
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession

    from paper_radar.ingest.snapshot_transform import id_year_month as id_year_month_col

    spark = (
        SparkSession.builder.master("local[1]")
        .appName("tests")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    ids = []
    for arxiv_id, _ in CASES:
        ids.append((arxiv_id,))
    for arxiv_id in INVALID:
        ids.append((arxiv_id,))
    frame = spark.createDataFrame(ids, ["arxiv_id"])
    year, month = id_year_month_col(frame["arxiv_id"])
    for row in frame.select("arxiv_id", year.alias("y"), month.alias("m")).collect():
        expected = id_year_month(row["arxiv_id"])
        if expected is None:
            assert (row["y"], row["m"]) == (None, None), row["arxiv_id"]
        else:
            assert (row["y"], row["m"]) == expected, row["arxiv_id"]
