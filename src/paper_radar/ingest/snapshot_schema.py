"""Explicit Spark schema of the Kaggle arXiv metadata snapshot (JSON Lines)."""

from pyspark.sql.types import ArrayType, StringType, StructField, StructType

CORRUPT_COLUMN = "_corrupt_record"

VERSION_STRUCT = StructType(
    [
        StructField("version", StringType()),
        StructField("created", StringType()),
    ]
)

SNAPSHOT_SCHEMA = StructType(
    [
        StructField("id", StringType()),
        StructField("submitter", StringType()),
        StructField("authors", StringType()),
        StructField("title", StringType()),
        StructField("comments", StringType()),
        StructField("journal-ref", StringType()),
        StructField("doi", StringType()),
        StructField("report-no", StringType()),
        StructField("categories", StringType()),
        StructField("license", StringType()),
        StructField("abstract", StringType()),
        StructField("versions", ArrayType(VERSION_STRUCT)),
        StructField("update_date", StringType()),
        StructField("authors_parsed", ArrayType(ArrayType(StringType()))),
        StructField(CORRUPT_COLUMN, StringType()),
    ]
)

SNAPSHOT_FIELDS = (
    "id",
    "submitter",
    "authors",
    "title",
    "comments",
    "journal-ref",
    "doi",
    "report-no",
    "categories",
    "license",
    "abstract",
    "versions",
    "update_date",
    "authors_parsed",
)
