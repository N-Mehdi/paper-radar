"""OAI deletions: deleted_at in papers and papers_latest, in a throwaway schema."""

from datetime import date

import pytest

from paper_radar.config import MissingSettingError, load_settings
from paper_radar.pipeline.daily import staging_rows
from paper_radar.storage import postgres
from tests.unit.rows import sample_row

pytestmark = pytest.mark.integration

psycopg = pytest.importorskip("psycopg")

SCHEMA = "test_deletions"

OLD_VIEW = (
    "CREATE VIEW papers_latest AS SELECT DISTINCT ON (arxiv_id) * FROM papers"
    " ORDER BY arxiv_id, version DESC"
)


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


def live(arxiv_id, version, update_day):
    row = sample_row(arxiv_id)
    row["version"] = version
    row["versions"] = [{"version": version, "submitted_at": row["first_submitted_at"]}]
    row["update_date"] = update_day
    row["datestamp"] = update_day
    return row


def gone(arxiv_id, day):
    row = sample_row(arxiv_id)
    row["deleted"] = True
    row["datestamp"] = day
    return row


def load(conn, rows):
    papers, versions, deletions = staging_rows(rows)
    postgres.copy_staging(conn, papers, versions, deletions)
    counts = postgres.merge_staging(conn)
    postgres.truncate_staging(conn)
    return counts


def deleted_at(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT arxiv_id, version, deleted_at FROM papers ORDER BY 1, 2")
        return cur.fetchall()


def latest(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT arxiv_id, version FROM papers_latest ORDER BY 1")
        return cur.fetchall()


def seed(conn):
    load(
        conn, [live("2611.00001", 1, date(2026, 11, 20)), live("2611.00002", 1, date(2026, 11, 20))]
    )
    load(conn, [live("2611.00001", 2, date(2026, 11, 24))])


def test_deletion_marks_every_version_and_hides_the_paper(conn):
    seed(conn)
    counts = load(
        conn, [gone("2611.00001", date(2026, 11, 26)), gone("2611.99999", date(2026, 11, 26))]
    )
    assert counts["papers_deleted"] == 1
    assert counts["rows_deleted"] == 2
    assert counts["papers_inserted"] == 0
    assert deleted_at(conn) == [
        ("2611.00001", 1, date(2026, 11, 26)),
        ("2611.00001", 2, date(2026, 11, 26)),
        ("2611.00002", 1, None),
    ]
    assert latest(conn) == [("2611.00002", 1)]
    assert postgres.table_count(conn, "papers") == 3


def test_deletion_rerun_changes_nothing(conn):
    seed(conn)
    day = [gone("2611.00001", date(2026, 11, 26))]
    load(conn, day)
    counts = load(conn, day)
    assert counts["papers_deleted"] == 0
    assert counts["rows_deleted"] == 0
    assert deleted_at(conn)[0][2] == date(2026, 11, 26)


def test_older_live_day_rerun_keeps_the_deletion(conn):
    seed(conn)
    load(conn, [gone("2611.00001", date(2026, 11, 26))])
    counts = load(conn, [live("2611.00001", 2, date(2026, 11, 24))])
    assert counts["papers_updated"] == 0
    assert latest(conn) == [("2611.00002", 1)]


def test_newer_live_record_lists_the_paper_again(conn):
    seed(conn)
    load(conn, [gone("2611.00001", date(2026, 11, 26))])
    counts = load(conn, [live("2611.00001", 2, date(2026, 11, 28))])
    assert counts["papers_updated"] == 1
    assert latest(conn) == [("2611.00001", 2), ("2611.00002", 1)]

    # Rerunning the deletion day afterwards does not hide it again.
    counts = load(conn, [gone("2611.00001", date(2026, 11, 26))])
    assert counts["rows_deleted"] == 0
    assert latest(conn) == [("2611.00001", 2), ("2611.00002", 1)]


def test_schema_upgrade_adds_the_column_and_filters_the_view(conn):
    with conn.cursor() as cur:
        cur.execute("DROP VIEW papers_latest")
        cur.execute("ALTER TABLE papers DROP COLUMN deleted_at")
        cur.execute(OLD_VIEW)
    conn.commit()
    # Plain insert: the current merge already refers to deleted_at.
    papers, versions, _ = staging_rows(
        [live("2611.00001", 2, date(2026, 11, 24)), live("2611.00002", 1, date(2026, 11, 20))]
    )
    postgres.copy_staging(conn, papers, versions)
    columns = ", ".join(postgres.PAPER_COLUMNS)
    with conn.cursor() as cur:
        cur.execute(f"INSERT INTO papers ({columns}) SELECT {columns} FROM staging_papers")  # noqa: S608
    conn.commit()
    postgres.truncate_staging(conn)

    postgres.apply_schema(conn)
    load(conn, [gone("2611.00002", date(2026, 11, 26))])
    assert latest(conn) == [("2611.00001", 2)]
