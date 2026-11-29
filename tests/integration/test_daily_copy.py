"""COPY of daily rows into staging, then merge, in a throwaway schema."""

from datetime import date

import pytest

from paper_radar.config import MissingSettingError, load_settings
from paper_radar.pipeline.daily import staging_rows
from paper_radar.storage import postgres
from tests.unit.rows import sample_row

pytestmark = pytest.mark.integration

psycopg = pytest.importorskip("psycopg")

SCHEMA = "test_daily_copy"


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


def test_copy_then_merge_twice(conn):
    rows = [sample_row("2611.00001"), sample_row("2611.00002")]
    papers, versions, deletions = staging_rows(rows)

    postgres.copy_staging(conn, papers, versions, deletions)
    assert postgres.merge_staging(conn) == {
        "papers_inserted": 2,
        "papers_updated": 0,
        "versions_inserted": 2,
        "papers_deleted": 0,
        "rows_deleted": 0,
    }
    postgres.copy_staging(conn, papers, versions, deletions)
    assert postgres.merge_staging(conn) == {
        "papers_inserted": 0,
        "papers_updated": 0,
        "versions_inserted": 0,
        "papers_deleted": 0,
        "rows_deleted": 0,
    }
    with conn.cursor() as cur:
        cur.execute("SELECT categories, update_date FROM papers WHERE arxiv_id = '2611.00001'")
        categories, update_date = cur.fetchone()
    assert categories == ["cs.CL"]
    assert update_date == date(2026, 11, 25)
