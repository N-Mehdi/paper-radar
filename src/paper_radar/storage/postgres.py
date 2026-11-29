"""PostgreSQL schema and idempotent merges from staging tables."""

from __future__ import annotations

from importlib import resources

import psycopg

PAPER_COLUMNS = (
    "arxiv_id",
    "version",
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
)

# Fields refreshed when a newer record arrives for the same (arxiv_id, version).
MUTABLE_COLUMNS = (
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
    "update_date",
    "source",
)

VERSION_COLUMNS = ("arxiv_id", "version", "submitted_at", "source")

DELETION_COLUMNS = ("arxiv_id", "deleted_at")

STAGING_TABLES = ("staging_papers", "staging_paper_versions", "staging_deletions")


def schema_sql() -> str:
    return resources.files("paper_radar.storage").joinpath("schema.sql").read_text("utf-8")


def apply_schema(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute(schema_sql())
    conn.commit()


def build_papers_merge_sql() -> str:
    columns = ", ".join(PAPER_COLUMNS)
    updates = []
    for name in MUTABLE_COLUMNS:
        updates.append(f"{name} = EXCLUDED.{name}")
    updates.append("updated_at = now()")
    # A newer live record means the paper is listed again.
    updates.append("deleted_at = NULL")
    # DISTINCT ON keeps one staging row per key, the most recent one.
    return (
        "WITH merged AS ("
        f" INSERT INTO papers ({columns})"
        f" SELECT DISTINCT ON (arxiv_id, version) {columns} FROM staging_papers"
        " ORDER BY arxiv_id, version, update_date DESC NULLS LAST"
        " ON CONFLICT (arxiv_id, version) DO UPDATE SET " + ", ".join(updates) + " WHERE"
        " COALESCE(EXCLUDED.update_date, DATE '0001-01-01')"
        " > COALESCE(papers.update_date, DATE '0001-01-01')"
        " RETURNING (xmax = 0) AS inserted"
        ")"
        " SELECT count(*) FILTER (WHERE inserted), count(*) FILTER (WHERE NOT inserted)"
        " FROM merged"
    )


def build_versions_merge_sql() -> str:
    columns = ", ".join(VERSION_COLUMNS)
    return (
        "WITH merged AS ("
        f" INSERT INTO paper_versions ({columns})"
        f" SELECT DISTINCT ON (arxiv_id, version) {columns} FROM staging_paper_versions"
        " ORDER BY arxiv_id, version"
        " ON CONFLICT (arxiv_id, version) DO NOTHING"
        " RETURNING 1"
        ")"
        " SELECT count(*) FROM merged"
    )


def build_deletions_merge_sql() -> str:
    # Marks every version. Rows updated after the deletion datestamp are left live,
    # so rerunning an old day never hides a paper listed again since.
    return (
        "WITH marked AS ("
        " UPDATE papers SET deleted_at = d.deleted_at, updated_at = now()"
        " FROM (SELECT arxiv_id, min(deleted_at) AS deleted_at FROM staging_deletions"
        " GROUP BY arxiv_id) AS d"
        " WHERE papers.arxiv_id = d.arxiv_id"
        " AND papers.deleted_at IS NULL"
        " AND COALESCE(papers.update_date, DATE '0001-01-01') <= d.deleted_at"
        " RETURNING papers.arxiv_id"
        ")"
        " SELECT count(DISTINCT arxiv_id), count(*) FROM marked"
    )


def merge_staging(conn: psycopg.Connection) -> dict[str, int]:
    """Merge staging tables into the main tables in one transaction."""
    with conn.cursor() as cur:
        cur.execute(build_papers_merge_sql())
        inserted, updated = cur.fetchone()
        cur.execute(build_versions_merge_sql())
        (versions_inserted,) = cur.fetchone()
        cur.execute(build_deletions_merge_sql())
        papers_deleted, rows_deleted = cur.fetchone()
    conn.commit()
    return {
        "papers_inserted": inserted,
        "papers_updated": updated,
        "versions_inserted": versions_inserted,
        "papers_deleted": papers_deleted,
        "rows_deleted": rows_deleted,
    }


def truncate_staging(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute("TRUNCATE " + ", ".join(STAGING_TABLES))
    conn.commit()


def table_count(conn: psycopg.Connection, table: str) -> int:
    allowed = ("papers", "paper_versions", *STAGING_TABLES)
    if table not in allowed:
        raise ValueError("unknown table: " + table)
    with conn.cursor() as cur:
        cur.execute(f"SELECT count(*) FROM {table}")
        (count,) = cur.fetchone()
    return count


def copy_staging(
    conn: psycopg.Connection,
    papers: list[tuple],
    versions: list[tuple],
    deletions: list[tuple] | None = None,
) -> None:
    """Refill the staging tables with COPY.

    Tuples follow PAPER_COLUMNS, VERSION_COLUMNS and DELETION_COLUMNS.
    """
    truncate_staging(conn)
    with conn.cursor() as cur:
        paper_sql = f"COPY staging_papers ({', '.join(PAPER_COLUMNS)}) FROM STDIN"
        with cur.copy(paper_sql) as copy:
            for row in papers:
                copy.write_row(row)
        version_sql = f"COPY staging_paper_versions ({', '.join(VERSION_COLUMNS)}) FROM STDIN"
        with cur.copy(version_sql) as copy:
            for row in versions:
                copy.write_row(row)
        if deletions:
            deletion_sql = f"COPY staging_deletions ({', '.join(DELETION_COLUMNS)}) FROM STDIN"
            with cur.copy(deletion_sql) as copy:
                for row in deletions:
                    copy.write_row(row)
    conn.commit()
