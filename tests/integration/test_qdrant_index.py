"""Collection layout, both BM25 options, hybrid RRF and the id check, on throwaway collections."""

from datetime import UTC, date, datetime

import numpy as np
import pytest

from paper_radar.config import MissingSettingError, load_settings
from paper_radar.embed import export
from paper_radar.embed.shards import EMBEDDING_DIM
from paper_radar.index import bm25, checks, store

pytestmark = pytest.mark.integration

pytest.importorskip("qdrant_client")
pytest.importorskip("fastembed")

PREFIX = "test_index_"
TEXTS = {
    "2611.00001": "Graph neural networks for molecule property prediction",
    "2611.00002": "Running quantum error correction on superconducting qubits",
    "2611.00003": "A survey of retrieval augmented language models",
}


def row(arxiv_id):
    return {
        "arxiv_id": arxiv_id,
        "version": 1,
        "title": TEXTS[arxiv_id],
        "primary_category": "cs.LG",
        "categories": ["cs.LG"],
        "first_submitted_at": datetime(2026, 11, 1, tzinfo=UTC),
        "update_date": date(2026, 11, int(arxiv_id[-1]) + 1),
    }


def unit_vector(position):
    vector = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    vector[position] = 1.0
    return vector.tolist()


@pytest.fixture()
def client():
    try:
        settings = load_settings()
    except MissingSettingError as exc:
        pytest.skip(str(exc))
    connection = store.connect(settings.qdrant_url)
    yield connection
    for collection in connection.get_collections().collections:
        if collection.name.startswith(PREFIX):
            connection.delete_collection(collection.name)


def fill(client, name, option):
    from qdrant_client import models

    if client.collection_exists(name):
        client.delete_collection(name)
    store.create_collection(client, name, dense=True, bm25_option=option)
    ids = sorted(TEXTS)
    texts = []
    for arxiv_id in ids:
        texts.append(TEXTS[arxiv_id])
    model = bm25.load_sparse_model(avg_len=7.0) if option == "sparse" else None
    sparse = bm25.sparse_documents(model, texts) if option == "sparse" else None
    points = []
    for position, arxiv_id in enumerate(ids):
        vector = {store.DENSE: unit_vector(position)}
        text = None
        if option == "sparse":
            vector[store.SPARSE] = sparse[position]
        else:
            text = texts[position]
        points.append(
            models.PointStruct(
                id=store.point_id(arxiv_id),
                vector=vector,
                payload=store.payload(row(arxiv_id), text),
            )
        )
    client.upsert(name, points, wait=True)
    store.start_indexing(client, name)
    store.wait_until_green(client, name, poll_seconds=0.5)
    return model


@pytest.mark.parametrize("option", bm25.OPTIONS)
def test_bm25_dense_and_hybrid(client, option):
    name = PREFIX + option
    model = fill(client, name, option)
    query, using = store.bm25_request(option, "run quantum codes", model)
    hits = store.bm25_search(client, name, query, using, 3)
    assert str(hits.points[0].id) == store.point_id("2611.00002")
    dense = store.dense_query(client, name, unit_vector(2), 1)
    assert str(dense.points[0].id) == store.point_id("2611.00003")
    hybrid = store.hybrid_search(client, name, unit_vector(1), query, using, 3)
    assert str(hybrid.points[0].id) == store.point_id("2611.00002")
    # Rank 1 in both lists with k=60 and 0-based ranks.
    assert hybrid.points[0].score == pytest.approx(2 / store.RRF_K, rel=1e-4)
    info = client.get_collection(name)
    assert info.config.params.vectors[store.DENSE].memory == "cold"
    assert info.config.hnsw_config.m == store.HNSW_M
    assert "update_date" in info.payload_schema


def test_id_check_matches_corpus(client, tmp_path):
    name = PREFIX + "ids"
    fill(client, name, "sparse")
    rows = []
    for arxiv_id in sorted(TEXTS):
        values = row(arxiv_id)
        rows.append(
            (
                arxiv_id,
                1,
                values["title"],
                "abstract",
                "cs.LG",
                ["cs.LG"],
                values["first_submitted_at"],
                values["update_date"],
            )
        )
    corpus = tmp_path / "corpus.parquet"
    export.write_corpus(iter([rows]), corpus)
    result = checks.id_check(client, name, corpus)
    assert result["passed"]
    assert result["count_exact"] == 3
    rows.append(("2611.00004", *rows[0][1:]))
    export.write_corpus(iter([rows]), corpus)
    result = checks.id_check(client, name, corpus)
    assert result["missing"] == 1
    assert not result["passed"]


def test_bm25_candidates_return_ids_and_titles(client):
    from paper_radar.eval import scidocs_leaks

    name = PREFIX + "candidates"
    model = fill(client, name, "sparse")
    candidates = scidocs_leaks.bm25_candidates(
        client, name, model, "Quantum error correction on superconducting qubits", limit=2
    )
    assert candidates[0] == ("2611.00002", TEXTS["2611.00002"])
    assert len(candidates) <= 2


def test_scidocs_build_and_retrieve(client):
    from paper_radar.eval import scidocs_eval

    name = PREFIX + "scidocs"
    corpus = [
        ("d1", "Graph neural networks", "Molecule property prediction."),
        ("d2", "Quantum error correction", "Superconducting qubits."),
        ("d3", "Retrieval augmented models", "A survey."),
    ]
    rows = []
    for position in range(3):
        rows.append(unit_vector(position))
    vectors = np.array(rows)
    info = scidocs_eval.build_collection(client, corpus, vectors.astype(np.float32), name)
    assert info["points"] == 3
    doc_of_point = {}
    for doc_id, _, _ in corpus:
        doc_of_point[store.point_id(doc_id)] = doc_id
    queries = [("q1", "quantum error correction")]
    query_vectors = np.array([unit_vector(2)], dtype=np.float32)
    runs = scidocs_eval.retrieve(client, queries, query_vectors, info["model"], doc_of_point, name)
    assert runs["dense"]["q1"][0] == "d3"
    assert runs["dense_exact"]["q1"][0] == "d3"
    assert runs["bm25"]["q1"][0] == "d2"
    assert set(runs["hybrid"]["q1"][:2]) == {"d2", "d3"}
