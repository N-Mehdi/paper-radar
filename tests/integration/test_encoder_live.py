"""The running encoder service (compose service encoder), when ENCODER_URL is set."""

import os

import numpy as np
import pytest

from paper_radar.embed import shards
from paper_radar.embedding_model import MODEL_ID, MODEL_REVISION
from paper_radar.encoder_client import EncoderClient
from paper_radar.index import state

pytestmark = pytest.mark.integration


@pytest.fixture()
def encoder():
    url = os.environ.get("ENCODER_URL", "").strip()
    if not url:
        pytest.skip("ENCODER_URL is not set")
    client = EncoderClient(url)
    yield client
    client.close()


def test_health_matches_the_local_pins(encoder):
    health = encoder.health()
    assert health["model"] == MODEL_ID
    assert health["revision"] == MODEL_REVISION
    assert health["text_code_sha256"] == shards.text_code_sha256(state.SRC_DIR)
    assert health["dim"] == shards.EMBEDDING_DIM


def test_embed_documents_and_queries(encoder):
    documents = ["Graph neural networks for molecules", "Quantum error correction"]
    vectors = encoder.embed(documents, "document")
    assert vectors.shape == (2, shards.EMBEDDING_DIM)
    again = encoder.embed(documents[1:], "document")
    assert np.allclose(again[0], vectors[1], atol=1e-5)
    query = encoder.embed(["quantum error correction"], "query")[0]
    assert float(query @ vectors[1]) > float(query @ vectors[0])
