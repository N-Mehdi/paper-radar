"""Merge tests against the compose PostgreSQL, in a throwaway schema."""

from datetime import date, datetime

import pytest

from paper_radar.config import MissingSettingError, load_settings
from paper_radar.storage import postgres

pytestmark = pytest.mark.integration

psycopg = pytest.importorskip("psycopg")

SCHEMA = "test_merge"


@pytest.fixture()
def conn():
    try:
        settings = load_settings()
    except MissingSettingError as exc:
        pytest.skip(str(exc))
    admin = psycopg.connect(settings.postgres_dsn, autocommit=True)
    admin.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
    admin.execute(f"CREATE SCHEMA {SCHEMA}")
    connection = psycopg.connect(settings.postgres_dsn, options=f"-c search_path={SCHEMA}")
    postgres.apply_schema(connection)
    yield connection
    connection.close()
    admin.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
    admin.close()


def paper(arxiv_id, version, update_day, title="Title"):
    return (
        arxiv_id,
        version,
        title,
        "Abstract",
        "A. Author",
        None,
        ["cs.CL"],
        "cs.CL",
        None,
        None,
        None,
        None,
        None,
        datetime(2024, 1, 1),
        datetime(2024, 1, 1),
        update_day,
        "snapshot",
    )


def load_staging(conn, papers, versions):
    postgres.truncate_staging(conn)
    placeholders = ", ".join(["%s"] * len(postgres.PAPER_COLUMNS))
    columns = ", ".join(postgres.PAPER_COLUMNS)
    with conn.cursor() as cur:
        cur.executemany(
            f"INSERT INTO staging_papers ({columns}) VALUES ({placeholders})",  # noqa: S608
            papers,
        )
        cur.executemany(
            "INSERT INTO staging_paper_versions (arxiv_id, version, submitted_at, source)"
            " VALUES (%s, %s, %s, %s)",
            versions,
        )
    conn.commit()


def test_merge_is_idempotent(conn):
    papers = [paper("2401.00001", 1, date(2024, 1, 2)), paper("2401.00002", 2, date(2024, 1, 2))]
    versions = [
        ("2401.00001", 1, datetime(2024, 1, 1), "snapshot"),
        ("2401.00002", 1, datetime(2024, 1, 1), "snapshot"),
        ("2401.00002", 2, datetime(2024, 1, 2), "snapshot"),
    ]
    load_staging(conn, papers, versions)
    first = postgres.merge_staging(conn)
    assert first == {
        "papers_inserted": 2,
        "papers_updated": 0,
        "versions_inserted": 3,
        "papers_deleted": 0,
        "rows_deleted": 0,
    }

    load_staging(conn, papers, versions)
    second = postgres.merge_staging(conn)
    assert second == {
        "papers_inserted": 0,
        "papers_updated": 0,
        "versions_inserted": 0,
        "papers_deleted": 0,
        "rows_deleted": 0,
    }
    assert postgres.table_count(conn, "papers") == 2
    assert postgres.table_count(conn, "paper_versions") == 3


def test_newer_record_updates_same_version(conn):
    load_staging(conn, [paper("2401.00001", 1, date(2024, 1, 2), "Old")], [])
    postgres.merge_staging(conn)

    load_staging(conn, [paper("2401.00001", 1, date(2024, 3, 1), "New")], [])
    assert postgres.merge_staging(conn)["papers_updated"] == 1

    load_staging(conn, [paper("2401.00001", 1, date(2024, 2, 1), "Older")], [])
    assert postgres.merge_staging(conn)["papers_updated"] == 0

    with conn.cursor() as cur:
        cur.execute("SELECT title FROM papers WHERE arxiv_id = '2401.00001'")
        assert cur.fetchone()[0] == "New"


def test_new_version_adds_a_row(conn):
    load_staging(conn, [paper("2401.00001", 1, date(2024, 1, 2))], [])
    postgres.merge_staging(conn)
    load_staging(conn, [paper("2401.00001", 2, date(2024, 2, 2))], [])
    assert postgres.merge_staging(conn)["papers_inserted"] == 1
    with conn.cursor() as cur:
        cur.execute("SELECT version FROM papers_latest WHERE arxiv_id = '2401.00001'")
        assert cur.fetchone()[0] == 2


def test_duplicate_keys_in_staging_keep_latest(conn):
    duplicated = [
        paper("2401.00001", 1, date(2024, 1, 2), "First"),
        paper("2401.00001", 1, date(2024, 5, 2), "Latest"),
    ]
    load_staging(conn, duplicated, [])
    assert postgres.merge_staging(conn)["papers_inserted"] == 1
    with conn.cursor() as cur:
        cur.execute("SELECT title FROM papers WHERE arxiv_id = '2401.00001'")
        assert cur.fetchone()[0] == "Latest"
