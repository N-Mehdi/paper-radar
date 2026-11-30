from datetime import UTC, date, datetime
from importlib.metadata import version

import pytest

from paper_radar.config import MissingSettingError, load_settings
from paper_radar.embed import shards
from paper_radar.embedding_model import MODEL_ID, MODEL_REVISION
from paper_radar.index import state, sync
from tests.unit.test_config import full_env

pytest.importorskip("fastembed")

EXPORT = {"sha256": "abc", "last_updated_at": "2026-11-28T18:54:02.632605+00:00", "rows": 3}
BUILD = {"bm25": "sparse", "avg_len": 107.062}


def row(arxiv_id, title="A title", abstract="An abstract.", version_number=1):
    return {
        "arxiv_id": arxiv_id,
        "version": version_number,
        "title": title,
        "abstract": abstract,
        "primary_category": "cs.CL",
        "categories": ["cs.CL"],
        "first_submitted_at": datetime(2026, 11, 1, tzinfo=UTC),
        "update_date": date(2026, 11, 2),
    }


def health():
    return {
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "text_code_sha256": shards.text_code_sha256(state.SRC_DIR),
        "dim": shards.EMBEDDING_DIM,
    }


def test_initial_state():
    values = state.initial_state(BUILD, EXPORT)
    assert values["synced_until"] == EXPORT["last_updated_at"]
    assert values["built_until"] == EXPORT["last_updated_at"]
    assert values["fastembed"] == version("fastembed")
    assert state.synced_until(values) == datetime(2026, 11, 28, 18, 54, 2, 632605, tzinfo=UTC)
    with pytest.raises(ValueError):
        state.initial_state(BUILD, {"sha256": "abc", "last_updated_at": None})


def test_state_problems():
    values = state.initial_state(BUILD, EXPORT)
    assert state.problems(values, health()) == []
    other = health()
    other["revision"] = "main"
    assert state.problems(values, other) == ["encoder revision differs from the collection"]
    changed = dict(values)
    changed["text_code_sha256"] = "0" * 64
    changed["bm25"] = "fulltext"
    changed["fastembed"] = "0.0.1"
    found = state.problems(changed, health())
    assert "encoder text_code_sha256 differs from the collection" in found
    assert "local text code differs from the collection" in found
    assert "the daily sync supports the sparse BM25 option only" in found
    assert "installed fastembed differs from the collection" in found
    assert state.problems({}, health())[0] == "collection metadata has no model"


def ids_of(pairs):
    ids = []
    for values, _ in pairs:
        ids.append(values["arxiv_id"])
    return ids


def test_plan_sorts_papers_into_actions():
    same = row("2611.00001")
    new_text = row("2611.00002", abstract="A new abstract.", version_number=2)
    fresh = row("2611.00003")
    latest = {"2611.00001": same, "2611.00002": new_text, "2611.00003": fresh}
    stored = {
        "2611.00001": sync.text_sha256(sync.row_text(same)),
        "2611.00002": sync.text_sha256("old text"),
        "2611.00004": None,
    }
    ids = ["2611.00001", "2611.00002", "2611.00003", "2611.00004"]
    actions = sync.plan(ids, latest, stored)
    assert ids_of(actions["payload"]) == ["2611.00001"]
    assert ids_of(actions["encode"]) == ["2611.00002", "2611.00003"]
    assert actions["delete"] == ["2611.00004"]
    assert actions["encode"][0][1] == "A title A new abstract."


def test_point_payload_has_the_text_hash():
    values = sync.point_payload(row("2611.00001"), "A title An abstract.")
    assert values["text_sha256"] == sync.text_sha256("A title An abstract.")
    assert values["update_date"] == "2026-11-02"


def test_sparse_equal():
    from qdrant_client import models

    first = models.SparseVector(indices=[3, 1], values=[0.5, 1.25])
    assert sync.sparse_equal(first, models.SparseVector(indices=[1, 3], values=[1.25, 0.5]))
    assert not sync.sparse_equal(first, models.SparseVector(indices=[1, 3], values=[1.25, 0.6]))
    assert not sync.sparse_equal(first, models.SparseVector(indices=[1], values=[1.25]))


def test_encoder_url_setting():
    env = full_env()
    env["ENCODER_URL"] = ""
    with pytest.raises(MissingSettingError, match="ENCODER_URL"):
        _ = load_settings(env).encoder_url
    env["ENCODER_URL"] = "http://encoder:8000"
    assert load_settings(env).encoder_url == "http://encoder:8000"
