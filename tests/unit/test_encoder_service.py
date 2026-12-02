"""Encoder service with a tiny random BERT built locally (needs the encode and encoder groups)."""

import numpy as np
import pytest

from paper_radar.embedding_model import QUERY_INSTRUCTION, identity

pytest.importorskip("fastapi")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from fastapi.testclient import TestClient  # noqa: E402

from paper_radar import encoder_service  # noqa: E402
from paper_radar.embed import shards  # noqa: E402

WORDS = ["graph", "neural", "networks", "quantum", "represent", "this", "sentence"]


@pytest.fixture()
def service(tmp_path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]) + "\n")

    def loader():
        tokenizer = transformers.BertTokenizerFast(vocab_file=str(vocab))
        config = transformers.BertConfig(
            vocab_size=len(WORDS) + 5,
            hidden_size=shards.EMBEDDING_DIM,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
        )
        torch.manual_seed(0)
        return tokenizer, transformers.BertModel(config).eval()

    with TestClient(encoder_service.create_app(loader)) as client:
        yield client


def test_health_reports_the_pins(service):
    body = service.get("/health").json()
    assert body["source"] == encoder_service.model_source()
    assert (body["model"], body["revision"]) == identity(body["source"])
    assert body["text_code_sha256"] == shards.text_code_sha256(encoder_service.SRC_DIR)
    assert body["dim"] == shards.EMBEDDING_DIM
    assert body["max_length"] == {"document": 512, "query": 64}


def test_embed_returns_unit_vectors_in_order(service):
    texts = ["graph neural networks", "quantum"]
    body = service.post("/embed", json={"texts": texts, "kind": "document"}).json()
    vectors = np.asarray(body["vectors"], dtype=np.float32)
    assert vectors.shape == (2, shards.EMBEDDING_DIM)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    alone = service.post("/embed", json={"texts": ["quantum"], "kind": "document"}).json()
    assert np.allclose(alone["vectors"][0], vectors[1], atol=1e-5)
    query = service.post("/embed", json={"texts": ["quantum"], "kind": "query"}).json()
    assert not np.allclose(query["vectors"][0], vectors[1], atol=1e-3)


def test_embed_rejects_bad_requests(service):
    too_many = ["graph"] * (encoder_service.MAX_TEXTS + 1)
    assert service.post("/embed", json={"texts": too_many, "kind": "document"}).status_code == 422
    assert service.post("/embed", json={"texts": [], "kind": "document"}).status_code == 422
    assert service.post("/embed", json={"texts": ["a"], "kind": "title"}).status_code == 422


def test_prepare():
    assert encoder_service.prepare(["A  $\\alpha$"], "document") == ["A  $\\alpha$"]
    assert encoder_service.prepare(["A  $\\alpha$"], "query") == [QUERY_INSTRUCTION + "A alpha"]
