"""Daily sync end to end: PostgreSQL in a throwaway schema, a throwaway Qdrant collection,
fastembed BM25 and a fake encoder (the real one needs torch)."""

import hashlib
from datetime import date

import numpy as np
import pytest

from paper_radar.config import MissingSettingError, load_settings
from paper_radar.embed import shards
from paper_radar.embedding_model import MODEL_ID, MODEL_REVISION
from paper_radar.index import bm25, state, store, sync
from paper_radar.pipeline.daily import staging_rows
from paper_radar.storage import postgres
from tests.unit.rows import sample_row

pytestmark = pytest.mark.integration

psycopg = pytest.importorskip("psycopg")
pytest.importorskip("qdrant_client")
pytest.importorskip("fastembed")

SCHEMA = "test_index_sync"
COLLECTION = "test_index_sync"
START = "2000-01-01T00:00:00+00:00"


class FakeEncoder:
    """Unit vectors derived from the text, so equal texts give equal vectors."""

    def __init__(self):
        self.calls = 0

    def health(self):
        return {
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "text_code_sha256": shards.text_code_sha256(state.SRC_DIR),
            "dim": shards.EMBEDDING_DIM,
        }

    def embed(self, texts, kind):
        self.calls += 1
        rows = []
        for text in texts:
            seed = int(hashlib.sha256((kind + text).encode()).hexdigest()[:8], 16)
            vector = np.random.default_rng(seed).normal(size=shards.EMBEDDING_DIM)
            rows.append(vector / np.linalg.norm(vector))
        return np.asarray(rows, dtype=np.float32)


@pytest.fixture()
def env():
    try:
        settings = load_settings()
    except MissingSettingError as exc:
        pytest.skip(str(exc))
    admin = psycopg.connect(settings.postgres_dsn, autocommit=True)
    admin.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
    admin.execute(f"CREATE SCHEMA {SCHEMA}")
    conn = psycopg.connect(settings.postgres_dsn, options=f"-c search_path={SCHEMA}")
    postgres.apply_schema(conn)
    client = store.connect(settings.qdrant_url)
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    store.create_collection(client, COLLECTION, dense=True, bm25_option="sparse")
    values = state.initial_state(
        {"bm25": "sparse", "avg_len": 10.0}, {"sha256": "x", "last_updated_at": START}
    )
    state.write(client, COLLECTION, values)
    yield conn, client
    client.delete_collection(COLLECTION)
    conn.close()
    admin.execute(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
    admin.close()


def paper(arxiv_id, version, day, title="Graph neural networks", abstract="Molecules."):
    row = sample_row(arxiv_id)
    row["version"] = version
    row["versions"] = [{"version": version, "submitted_at": row["first_submitted_at"]}]
    row["update_date"] = day
    row["datestamp"] = day
    row["title"] = title
    row["abstract"] = abstract
    return row


def removed(arxiv_id, day):
    row = sample_row(arxiv_id)
    row["deleted"] = True
    row["datestamp"] = day
    return row


def load(conn, rows):
    papers, versions, deletions = staging_rows(rows)
    postgres.copy_staging(conn, papers, versions, deletions)
    postgres.merge_staging(conn)
    postgres.truncate_staging(conn)


def test_sync_applies_new_changed_and_deleted_papers(env):
    conn, client = env
    encoder = FakeEncoder()
    model = bm25.load_sparse_model(10.0)
    day = date(2026, 11, 20)
    load(
        conn,
        [
            paper("2611.00001", 1, day),
            paper("2611.00002", 1, day, title="Quantum error correction"),
            paper("2611.00003", 1, day, title="Retrieval models"),
        ],
    )
    first = sync.sync(conn, client, COLLECTION, encoder, model)
    assert first["counts"] == {"papers": 3, "encode": 3, "payload": 0, "delete": 0, "loads": 1}
    report = sync.check(conn, client, COLLECTION, encoder, model, "seed")
    assert report["problems"] == []
    assert report["points"] == 3
    assert report["present"] == 3

    later = date(2026, 11, 21)
    load(
        conn,
        [
            # Same text, new metadata: payload only.
            paper("2611.00001", 1, later),
            # New version with a new abstract: encoded again.
            paper("2611.00002", 2, later, title="Quantum error correction", abstract="Qubits."),
            removed("2611.00003", later),
        ],
    )
    second = sync.sync(conn, client, COLLECTION, encoder, model)
    assert second["counts"] == {"papers": 3, "encode": 1, "payload": 1, "delete": 1, "loads": 1}
    report = sync.check(conn, client, COLLECTION, encoder, model, "seed")
    assert report["problems"] == []
    assert report["points"] == 2
    assert report["removed"] == 1
    point = client.retrieve(COLLECTION, [store.point_id("2611.00002")], with_payload=True)[0]
    assert point.payload["version"] == 2
    assert point.payload["update_date"] == "2026-11-21"

    # Nothing new: no write, and the check range is empty.
    calls = encoder.calls
    third = sync.sync(conn, client, COLLECTION, encoder, model)
    assert third["counts"]["papers"] == 0
    assert encoder.calls == calls
    assert sync.check(conn, client, COLLECTION, encoder, model, "seed")["checked"] == 0


def test_check_finds_a_missing_point_and_probes_build_vectors(env):
    conn, client = env
    encoder = FakeEncoder()
    model = bm25.load_sparse_model(10.0)
    load(
        conn,
        [paper("2611.00001", 1, date(2026, 11, 20)), paper("2611.00002", 1, date(2026, 11, 20))],
    )
    sync.sync(conn, client, COLLECTION, encoder, model)
    from qdrant_client import models

    # A point as written by the build: no text_sha256, vectors from the same encoder.
    row = sync.fetch_latest(conn, ["2611.00001"])["2611.00001"]
    text = sync.row_text(row)
    client.upsert(
        COLLECTION,
        [
            models.PointStruct(
                id=store.point_id("2611.00001"),
                vector={
                    store.DENSE: encoder.embed([text], "document")[0].tolist(),
                    store.SPARSE: bm25.sparse_documents(model, [text])[0],
                },
                payload=store.payload(row),
            )
        ],
        wait=True,
    )
    state.write(client, COLLECTION, {"built_until": "2100-01-01T00:00:00+00:00"})
    client.delete(COLLECTION, models.PointIdsList(points=[store.point_id("2611.00002")]), wait=True)
    report = sync.check(conn, client, COLLECTION, encoder, model, "seed")
    assert report["probe"]["papers"] == 1
    assert report["probe"]["cosine_min"] == pytest.approx(1.0, abs=1e-6)
    assert report["probe"]["sparse_equal"] == 1
    assert "1 points but papers_latest has 2 rows" in report["problems"]
    assert "2611.00002 is missing" in report["problems"]
    assert "2611.00001 has a stale text_sha256" in report["problems"]


class FailingEncoder(FakeEncoder):
    """Fails on its second call, as a service that goes down during the sync."""

    def embed(self, texts, kind):
        if self.calls == 1:
            self.calls += 1
            raise RuntimeError("encoder down")
        return super().embed(texts, kind)


def test_a_failed_sync_resumes_after_the_last_applied_load(env):
    conn, client = env
    model = bm25.load_sparse_model(10.0)
    load(conn, [paper("2611.00001", 1, date(2026, 11, 20))])
    load(conn, [paper("2611.00002", 1, date(2026, 11, 21), title="Quantum error correction")])
    with pytest.raises(RuntimeError, match="encoder down"):
        sync.sync(conn, client, COLLECTION, FailingEncoder(), model)
    halfway = state.read(client, COLLECTION)
    assert halfway["sync_in_progress"] is True
    assert halfway["previous_synced_until"] == START
    assert halfway["synced_until"] != START
    encoder = FakeEncoder()
    resumed = sync.sync(conn, client, COLLECTION, encoder, model)
    assert resumed["counts"]["papers"] == 1
    assert resumed["counts"]["loads"] == 1
    done = state.read(client, COLLECTION)
    assert done["sync_in_progress"] is False
    assert done["previous_synced_until"] == START
    report = sync.check(conn, client, COLLECTION, encoder, model, "seed")
    assert report["problems"] == []
    assert report["checked"] == 2
