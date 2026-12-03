"""Rules and helpers of phase 8: encoder runtime, Qdrant grid, fusion, A2 file."""

import json

import numpy as np
import pytest

from paper_radar.embed import onnx_encoder, shards
from paper_radar.serving import encoder_eval, sets


def interval(low, high):
    return {"delta": (low + high) / 2, "ci_low": low, "ci_high": high}


def test_encoder_rule_needs_both_cases_on_a2():
    def comparisons(queries_high, both_high):
        found = {}
        for case, high in (("queries", queries_high), ("queries_and_new_documents", both_high)):
            found[case] = {
                "a2": {"ndcg@10": {"difference": interval(high - 0.01, high)}},
                "a": {"ndcg@10": {"difference": interval(-0.05, -0.02)}},
            }
        return found

    assert encoder_eval.decide(comparisons(0.002, 0.0))
    assert not encoder_eval.decide(comparisons(0.002, -0.0001))
    assert not encoder_eval.decide(comparisons(-0.001, 0.002))


class FakeRunner:
    def __init__(self):
        self.batches = []

    def run(self, outputs, feed):
        assert outputs == [onnx_encoder.OUTPUT]
        assert set(feed) == set(onnx_encoder.INPUTS)
        ids = feed["input_ids"]
        self.batches.append(ids.shape)
        hidden = np.zeros((ids.shape[0], ids.shape[1], 4), dtype=np.float32)
        hidden[:, 0, 0] = ids.shape[1]
        hidden[:, 0, 1] = 3.0
        return [hidden]


class FakeTokenizer:
    def __call__(self, texts, truncation, max_length, padding=False, return_tensors=None):
        lengths = []
        for text in texts:
            lengths.append(min(len(text.split()) + 2, max_length))
        if return_tensors is None:
            ids = []
            for length in lengths:
                ids.append([1] * length)
            return {"input_ids": ids}
        width = max(lengths)
        ones = np.ones((len(texts), width), dtype=np.int32)
        return {"input_ids": ones, "attention_mask": ones, "token_type_ids": 0 * ones}


def test_onnx_encode_keeps_the_order_and_normalizes():
    runner = FakeRunner()
    texts = ["a b c d e f", "a", "a b c"]
    vectors = onnx_encoder.encode(runner, FakeTokenizer(), texts, 64, token_budget=8, max_batch=2)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    # Each row reflects the padded length of its own batch, in input order.
    assert vectors[0, 0] > vectors[1, 0]
    assert len(runner.batches) >= 2


def test_index_vectors_reads_rows_in_the_wanted_order(tmp_path):
    for index, ids in enumerate((["a", "b"], ["c"])):
        vectors = np.zeros((len(ids), shards.EMBEDDING_DIM), dtype=np.float32)
        for row in range(len(ids)):
            vectors[row, 0] = 10 * index + row
        np.save(shards.npy_path(tmp_path, index), vectors)
        shards.write_ids(shards.ids_path(tmp_path, index), ids)
        shards.write_manifest(shards.manifest_path(tmp_path, index), {"rows": len(ids)})
    found = encoder_eval.index_vectors(tmp_path, ["c", "a"])
    assert found[:, 0].tolist() == [10.0, 0.0]
    with pytest.raises(RuntimeError, match="missing"):
        encoder_eval.index_vectors(tmp_path, ["a", "z"])


def test_cache_is_keyed(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return np.ones((2, 3), dtype=np.float32)

    _, first = encoder_eval.cached(tmp_path, "x", {"weights": "w"}, compute)
    _, second = encoder_eval.cached(tmp_path, "x", {"weights": "w"}, compute)
    _, third = encoder_eval.cached(tmp_path, "x", {"weights": "other"}, compute)
    assert first is not None
    assert second is None
    assert third is not None
    assert len(calls) == 2


def test_a2_file_must_be_the_frozen_one(tmp_path):
    path = tmp_path / "a2_v2.jsonl"
    row = {"arxiv_id": "1", "format": "keywords", "query": "x", "kept": True, "reasons": []}
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(RuntimeError, match="frozen"):
        sets.read_a2(path)


def test_grid_rule():
    pytest.importorskip("qdrant_client")
    from paper_radar.serving import qdrant_grid

    def entry(ok):
        return {"admissible": ok}

    results = {}
    for storage, hnsw_ef in qdrant_grid.PREFERENCE:
        results[f"{storage}_ef{hnsw_ef}"] = entry(False)
    assert qdrant_grid.choose(results) == qdrant_grid.FALLBACK
    results["int8_ef128"] = entry(True)
    results["float32_ef64"] = entry(True)
    assert qdrant_grid.choose(results) == ("int8", 128)
    results["binary_ef128"] = entry(True)
    assert qdrant_grid.choose(results) == ("binary", 128)
    below = {"ndcg@10": interval(-0.004, -0.001), "recall@100": interval(-0.001, 0.001)}
    assert not qdrant_grid.admissible(below)
    level = {"ndcg@10": interval(-0.004, 0.001), "recall@100": interval(-0.001, 0.0)}
    assert qdrant_grid.admissible(level)
    params = qdrant_grid.search_params("binary", 64)
    assert params.quantization.oversampling == qdrant_grid.OVERSAMPLING["binary"]
    assert qdrant_grid.search_params(None, None).exact is True


def test_grid_scores_match_point_ids():
    pytest.importorskip("qdrant_client")
    from paper_radar.index import store
    from paper_radar.serving import qdrant_grid

    found = qdrant_grid.scores([[store.point_id("b"), store.point_id("a")]], ["a"])
    assert found["recall@100"] == [1.0]
    assert 0 < found["ndcg@10"][0] < 1


def test_exact_rankings_merge_the_shards(tmp_path, monkeypatch):
    pytest.importorskip("qdrant_client")
    from paper_radar.index import store
    from paper_radar.serving import qdrant_grid

    monkeypatch.setattr(qdrant_grid, "LIMIT", 4)
    generator = np.random.default_rng(0)
    all_ids = []
    all_vectors = []
    for index, size in enumerate((5, 3, 6)):
        vectors = generator.normal(size=(size, shards.EMBEDDING_DIM)).astype(np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        ids = []
        for row in range(size):
            ids.append(f"{index}.{row}")
        np.save(shards.npy_path(tmp_path, index), vectors)
        shards.write_ids(shards.ids_path(tmp_path, index), ids)
        shards.write_manifest(shards.manifest_path(tmp_path, index), {"rows": size})
        all_ids.extend(ids)
        all_vectors.append(vectors)
    documents = np.concatenate(all_vectors)
    queries = documents[[1, 9, 12]] + 0.1 * documents[[0, 2, 3]]
    found = qdrant_grid.exact_rankings(tmp_path, queries, block=2)
    for position, query in enumerate(queries):
        order = np.argsort(-(documents @ query), kind="stable")[:4]
        expected = []
        for row in order:
            expected.append(store.point_id(all_ids[row]))
        assert found[position] == expected


def test_fusion_rule():
    pytest.importorskip("qdrant_client")
    from paper_radar.serving import fusion

    results = {
        "dense": {"ndcg@10": 0.90},
        "rrf_1": {"ndcg@10": 0.93, "difference": {"ndcg@10": interval(0.01, 0.05)}},
        "rrf_0.5": {"ndcg@10": 0.94, "difference": {"ndcg@10": interval(-0.001, 0.08)}},
        "rrf_0.25": {"ndcg@10": 0.92, "difference": {"ndcg@10": interval(0.002, 0.04)}},
    }
    assert fusion.choose(results) == "rrf_1"
    for name in ("rrf_1", "rrf_0.25"):
        results[name]["difference"]["ndcg@10"] = interval(-0.01, 0.01)
    assert fusion.choose(results) == "dense"


def test_storage_quantization_and_production_search():
    pytest.importorskip("qdrant_client")
    from paper_radar.index import store
    from paper_radar.serving import production, qdrant_grid

    assert store.quantization_config("float32") is None
    int8 = store.quantization_config("int8").scalar
    assert int8.quantile == store.INT8_QUANTILE
    assert int8.memory == "pinned"
    assert store.quantization_config("binary").binary.encoding == "one_bit"
    with pytest.raises(ValueError, match="unknown storage"):
        store.quantization_config("float16")
    assert production.STORAGE == "int8"
    assert production.SEARCH.oversampling == qdrant_grid.OVERSAMPLING[production.STORAGE]
    assert production.SEARCH.hnsw_ef == 128
