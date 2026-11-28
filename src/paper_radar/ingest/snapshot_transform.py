"""Turn raw snapshot rows into the paper table layout."""

from __future__ import annotations

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F

from paper_radar.ingest.arxiv_id import FIRST_1900S_YEAR, NEW_FORMAT, OLD_FORMAT
from paper_radar.ingest.snapshot_schema import CORRUPT_COLUMN

# Snapshot dates look like "Mon, 2 Apr 2007 19:18:42 GMT".
# Spark cannot parse the day name, so it is removed first.
CREATED_PATTERN = "d MMM yyyy HH:mm:ss z"


def clean_text(col: Column) -> Column:
    """Collapse whitespace and trim."""
    return F.trim(F.regexp_replace(col, r"\s+", " "))


def empty_to_null(col: Column) -> Column:
    cleaned = clean_text(col)
    return F.when(cleaned == "", F.lit(None)).otherwise(cleaned)


def parse_created(col: Column) -> Column:
    without_day = F.regexp_replace(F.trim(col), r"^[A-Za-z]{3},\s*", "")
    return F.to_timestamp(without_day, CREATED_PATTERN)


def version_number(col: Column) -> Column:
    return F.regexp_extract(col, r"^v(\d+)$", 1).cast("int")


def id_year_month(arxiv_id: Column) -> tuple[Column, Column]:
    """Submission (year, month) from the identifier, as in arxiv_id.id_year_month."""
    new_yy = F.regexp_extract(arxiv_id, NEW_FORMAT, 1)
    new_mm = F.regexp_extract(arxiv_id, NEW_FORMAT, 2)
    old_yy = F.regexp_extract(arxiv_id, OLD_FORMAT, 2)
    old_mm = F.regexp_extract(arxiv_id, OLD_FORMAT, 3)
    yy = F.when(new_yy != "", new_yy).when(old_yy != "", old_yy).cast("int")
    mm = F.when(new_mm != "", new_mm).when(old_mm != "", old_mm).cast("int")
    year = F.when(yy >= FIRST_1900S_YEAR, yy + 1900).otherwise(yy + 2000)
    valid = mm.between(1, 12)
    return F.when(valid, year), F.when(valid, mm)


def parsed_versions(versions: Column) -> Column:
    """Array of (version int, submitted_at timestamp), sorted by version."""
    as_structs = F.transform(
        versions,
        lambda v: F.struct(
            version_number(v["version"]).alias("version"),
            parse_created(v["created"]).alias("submitted_at"),
        ),
    )
    return F.array_sort(as_structs)


def transform_snapshot(raw: DataFrame) -> DataFrame:
    """One row per arXiv id, latest version.

    Partition columns year and month come from the identifier, not from the v1 date,
    which predates arXiv for some backfilled papers.
    """
    valid = raw.where(F.col(CORRUPT_COLUMN).isNull() & F.col("id").isNotNull())

    versions = parsed_versions(F.col("versions"))
    categories = F.split(F.trim(F.col("categories")), r"\s+")

    shaped = valid.select(
        F.trim(F.col("id")).alias("arxiv_id"),
        versions.alias("versions"),
        clean_text(F.col("title")).alias("title"),
        clean_text(F.col("abstract")).alias("abstract"),
        empty_to_null(F.col("authors")).alias("authors"),
        empty_to_null(F.col("submitter")).alias("submitter"),
        categories.alias("categories"),
        empty_to_null(F.col("comments")).alias("comments"),
        empty_to_null(F.col("journal-ref")).alias("journal_ref"),
        empty_to_null(F.col("doi")).alias("doi"),
        empty_to_null(F.col("report-no")).alias("report_no"),
        empty_to_null(F.col("license")).alias("license"),
        F.to_date(F.col("update_date"), "yyyy-MM-dd").alias("update_date"),
    )

    id_year, id_month = id_year_month(F.col("arxiv_id"))
    last = F.element_at(F.col("versions"), -1)
    first = F.element_at(F.col("versions"), 1)
    enriched = (
        shaped.withColumn("version", last["version"])
        .withColumn("version_submitted_at", last["submitted_at"])
        .withColumn("first_submitted_at", first["submitted_at"])
        .withColumn("primary_category", F.element_at(F.col("categories"), 1))
        .withColumn("source", F.lit("snapshot"))
        .withColumn("year", id_year)
        .withColumn("month", id_month)
    )

    # Duplicate ids: keep the highest version, then the latest update.
    order = Window.partitionBy("arxiv_id").orderBy(
        F.col("version").desc_nulls_last(), F.col("update_date").desc_nulls_last()
    )
    ranked = enriched.withColumn("_rank", F.row_number().over(order))
    return ranked.where(F.col("_rank") == 1).drop("_rank")


def versions_rows(papers: DataFrame) -> DataFrame:
    """One row per (arxiv_id, version) from the versions array."""
    exploded = papers.select("arxiv_id", "source", F.explode("versions").alias("v"))
    return exploded.select(
        "arxiv_id",
        F.col("v.version").alias("version"),
        F.col("v.submitted_at").alias("submitted_at"),
        "source",
    ).where(F.col("version").isNotNull())
