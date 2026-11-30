"""BM25 rankings of measure_base on a throwaway Qdrant collection."""

import pytest

from paper_radar.config import MissingSettingError, load_settings
from paper_radar.finetune import measure_base
from paper_radar.index import store

pytestmark = pytest.mark.integration

pytest.importorskip("qdrant_client")
pytest.importorskip("fastembed")

NAME = "test_validation_bm25"


def test_bm25_rankings_and_cleanup():
    try:
        settings = load_settings()
    except MissingSettingError as exc:
        pytest.skip(str(exc))
    client = store.connect(settings.qdrant_url)
    ids = ["2601.00001", "2601.00002", "2601.00003"]
    texts = [
        "Graph neural networks for molecule property prediction",
        "Quantum error correction on superconducting qubits",
        "A survey of retrieval augmented language models",
    ]
    rankings = measure_base.bm25_rankings(
        client, NAME, ids, texts, ["superconducting qubits", "language models survey"]
    )
    assert rankings[0][0] == "2601.00002"
    assert rankings[1][0] == "2601.00003"
    assert not client.collection_exists(NAME)
