"""Shared encoder on a tiny random BERT built locally (needs the encode group)."""

import numpy as np
import pytest

from paper_radar.embed import encoder

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

WORDS = ["graph", "neural", "networks", "quantum", "error", "correction", "a", "survey"]


@pytest.fixture()
def tiny(tmp_path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]) + "\n")
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(vocab))
    config = transformers.BertConfig(
        vocab_size=len(WORDS) + 5,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
    )
    torch.manual_seed(0)
    model = transformers.BertModel(config).eval()
    return tokenizer, model


def test_encode_keeps_input_order_and_unit_length(tiny):
    tokenizer, model = tiny
    texts = ["graph neural networks a survey", "quantum", "error correction", "a"]
    together = encoder.encode(model, tokenizer, texts, 16, "cpu", token_budget=12, max_batch=2)
    assert together.shape == (4, 16)
    assert together.dtype == np.float32
    assert np.allclose(np.linalg.norm(together, axis=1), 1.0, atol=1e-5)
    for position, text in enumerate(texts):
        alone = encoder.encode(model, tokenizer, [text], 16, "cpu")
        assert np.allclose(alone[0], together[position], atol=1e-5)


def test_compute_dtype():
    assert encoder.compute_dtype("cuda:0") == "float16"
    assert encoder.compute_dtype("cpu") == "float32"
