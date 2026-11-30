"""Corpus export from papers_latest, in a throwaway schema."""

import json
from datetime import date

import pyarrow.parquet as pq
import pytest

from paper_radar.config import MissingSettingError, load_settings
from paper_radar.embed import export
from paper_radar.pipeline.daily import staging_rows
from paper_radar.storage import postgres
from tests.unit.rows import sample_row

pytestmark = pytest.mark.integration

psycopg = pytest.importorskip("psycopg")

SCHEMA = "test_corpus_export"


@pytest.fixture()
def dsn():
    try:
        settings = load_settings()
    except MissingSettingError as exc:
        pytest.skip(str(exc))
    admin = psycopg.connect(settings.postgres_dsn, autocommit=True)
    admin.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
    admin.execute(f"CREATE SCHEMA {SCHEMA}")
    scoped = settings.postgres_dsn + f"?options=-c%20search_path%3D{SCHEMA}"
    with psycopg.connect(scoped) as conn:
        postgres.apply_schema(conn)
        rows = []
        for arxiv_id in ("math/9201001", "2611.00002", "0704.0001", "2611.00001", "hep-th/9901001"):
            rows.append(sample_row(arxiv_id))
        gone = sample_row("2611.00003")
        rows.append(gone)
        papers, versions, _ = staging_rows(rows)
        postgres.copy_staging(conn, papers, versions)
        postgres.merge_staging(conn)
        gone["deleted"] = True
        gone["datestamp"] = date(2026, 11, 26)
        _, _, deletions = staging_rows([gone])
        postgres.copy_staging(conn, [], [], deletions)
        postgres.merge_staging(conn)
    yield scoped
    admin.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
    admin.close()


def test_export_is_sorted_by_bytes_and_skips_deleted(dsn, tmp_path):
    info = export.export(dsn, tmp_path, shard_size=2)
    assert info["rows"] == 5
    assert info["shards"] == 3
    assert info["row_groups"] == 3
    table = pq.read_table(tmp_path / export.CORPUS_FILE)
    assert table.column("arxiv_id").to_pylist() == [
        "0704.0001",
        "2611.00001",
        "2611.00002",
        "hep-th/9901001",
        "math/9201001",
    ]
    written = json.loads((tmp_path / export.EXPORT_FILE).read_text())
    assert written["sha256"] == info["sha256"]
    assert written["first_id"] == "0704.0001"
    assert written["cut_off"] is not None
