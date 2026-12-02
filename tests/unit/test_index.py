import json
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pytest

from paper_radar.embed import consistency, export, shards
from paper_radar.eval import bm25_choice, metrics
from paper_radar.index import bm25, embeddings, store

SRC = Path(__file__).resolve().parents[2] / "src"


def corpus_row(arxiv_id):
    return (
        arxiv_id,
        2,
        "A title",
        "An abstract.",
        "cs.CL",
        ["cs.CL", "cs.IR"],
        datetime(2026, 1, 2, tzinfo=UTC),
        date(2026, 1, 3),
    )


def test_point_id_is_stable_and_distinct():
    assert store.point_id("2611.00001") == store.point_id("2611.00001")
    assert store.point_id("2611.00001") != store.point_id("2611.00002")
    assert len(store.point_id("hep-th/9901001")) == 36


def test_payload_fields():
    row = {
        "arxiv_id": "2611.00001",
        "version": 2,
        "title": "T",
        "primary_category": "cs.CL",
        "categories": ["cs.CL"],
        "first_submitted_at": datetime(2026, 11, 1, 9, 30, tzinfo=UTC),
        "update_date": date(2026, 11, 3),
    }
    values = store.payload(row)
    assert values["update_date"] == "2026-11-03"
    assert values["first_submitted_at"] == "2026-11-01T09:30:00+00:00"
    assert store.TEXT_FIELD not in values
    assert store.payload(row, "some text")[store.TEXT_FIELD] == "some text"
    row["first_submitted_at"] = None
    row["categories"] = None
    assert store.payload(row)["first_submitted_at"] is None
    assert store.payload(row)["categories"] == []


def test_percentile_is_nearest_rank():
    values = []
    for number in range(1, 101):
        values.append(float(number))
    assert metrics.percentile(values, 0.5) == 50.0
    assert metrics.percentile(values, 0.95) == 95.0
    assert metrics.percentile([3.0], 0.95) == 3.0
    with pytest.raises(ValueError):
        metrics.percentile([], 0.5)


def test_bm25_choice_rule():
    assert bm25_choice.choose({"sparse": {"ndcg@10": 0.5}, "fulltext": {"ndcg@10": 0.6}}) == (
        "fulltext"
    )
    assert bm25_choice.choose({"sparse": {"ndcg@10": 0.6}, "fulltext": {"ndcg@10": 0.5}}) == (
        "sparse"
    )
    assert bm25_choice.choose({"sparse": {"ndcg@10": 0.5}, "fulltext": {"ndcg@10": 0.5}}) == (
        "sparse"
    )
    assert metrics.summarize([bm25_choice.MISSED_RANK])["recall@100"] == 0.0


def test_bm25_query_objects():
    params = bm25.text_index_params()
    assert params.scoring.type == "bm25"
    assert params.stemmer.language == "english"
    query = bm25.text_query("graph neural networks")
    assert query.text.scoring.bm25.k == bm25.K
    assert query.text.scoring.bm25.b == bm25.B
    with pytest.raises(ValueError):
        store.bm25_request("other", "text")


def test_consistency_sample_is_seeded():
    first = consistency.sample_positions(3269967)
    assert first == consistency.sample_positions(3269967)
    assert len(set(first)) == consistency.COUNT
    assert first == sorted(first)
    assert consistency.sample_positions(3269967, seed=1) != first


def test_consistency_compare():
    gpu = np.eye(3, 4, dtype=np.float32)
    result = consistency.compare(gpu, gpu.copy())
    assert result["passed"]
    assert result["min"] == pytest.approx(1.0)
    tilted = gpu.copy()
    tilted[0] = np.array([0.99, 0.141, 0.0, 0.0], dtype=np.float32)
    result = consistency.compare(gpu, tilted)
    assert result["below_threshold"] == 1
    assert not result["passed"]


def test_consistency_reads_gpu_settings_from_manifests(tmp_path):
    shards.write_manifest(
        shards.manifest_path(tmp_path, 0), {"compute_dtype": "float16", "device": "Tesla T4"}
    )
    shards.write_manifest(
        shards.manifest_path(tmp_path, 2), {"compute_dtype": "float32", "device": "cpu"}
    )
    result = consistency.gpu_settings(tmp_path, [0, 1, 5], shard_size=2)
    assert result == {
        "gpu_compute_dtype": ["float16", "float32"],
        "gpu_device": ["Tesla T4", "cpu"],
    }
    result = consistency.gpu_settings(tmp_path, [1], shard_size=2)
    assert result == {"gpu_compute_dtype": ["float16"], "gpu_device": ["Tesla T4"]}


def fake_output(tmp_path, rows=5, shard_size=2, source="finetuned"):
    ids = []
    for number in range(rows):
        ids.append(f"2601.{number:05d}")
    batch = []
    for arxiv_id in ids:
        batch.append(corpus_row(arxiv_id))
    corpus = tmp_path / "corpus.parquet"
    export.write_corpus(iter([batch]), corpus, shard_size=shard_size)
    info = {"sha256": shards.file_sha256(corpus), "rows": rows, "shard_size": shard_size}
    out = tmp_path / "embeddings"
    out.mkdir()
    run = embeddings.expected_run(info, SRC, source)
    sizes = shards.shard_rows(rows, shard_size)
    start = 0
    for index, size in enumerate(sizes):
        vectors = np.zeros((size, shards.EMBEDDING_DIM), dtype=np.float32)
        vectors[:, 0] = 1.0
        np.save(shards.npy_path(out, index), vectors)
        shards.write_ids(shards.ids_path(out, index), ids[start : start + size])
        manifest = dict(run)
        manifest.update(
            {
                "shard": index,
                "rows": size,
                "commit": "abc",
                "npy_sha256": shards.file_sha256(shards.npy_path(out, index)),
                "ids_sha256": shards.file_sha256(shards.ids_path(out, index)),
            }
        )
        shards.write_manifest(shards.manifest_path(out, index), manifest)
        start += size
    summary = dict(run)
    summary.update({"status": "complete", "commit": "abc", "dataset": "d"})
    shards.write_manifest(out / embeddings.RUN_FILE, summary)
    np.save(out / "dev_queries.npy", np.ones((1, shards.EMBEDDING_DIM), dtype=np.float32))
    shards.write_ids(out / "dev_queries.ids.txt", ["2601.00001"])
    shards.write_manifest(out / "dev_queries.json", {"rows": 1})
    return corpus, info, out


def test_verify_accepts_a_complete_output(tmp_path):
    corpus, info, out = fake_output(tmp_path)
    result = embeddings.verify(out, corpus, info, SRC)
    assert result["problems"] == []
    assert result["source"] == "finetuned"
    assert result["rows"] == 5
    assert result["shards"] == 3
    ids, vectors = embeddings.dev_queries(out)
    assert ids == ["2601.00001"]
    assert vectors.shape == (1, shards.EMBEDDING_DIM)


def test_verify_rejects_damaged_or_foreign_output(tmp_path):
    corpus, info, out = fake_output(tmp_path)
    shards.write_ids(shards.ids_path(out, 1), ["2601.00003", "2601.00002"])
    run = json.loads((out / embeddings.RUN_FILE).read_text())
    run["max_length"] = 384
    run["status"] = "incomplete"
    shards.write_manifest(out / embeddings.RUN_FILE, run)
    problems = embeddings.verify(out, corpus, info, SRC)["problems"]
    assert "run status is incomplete" in problems
    assert "run.json max_length differs" in problems
    assert "shard 1: ids checksum differs" in problems
    assert "shard 1: ids differ from the corpus row group" in problems


def test_verify_reads_the_model_source_from_the_run(tmp_path):
    corpus, info, out = fake_output(tmp_path, source="base")
    assert embeddings.verify(out, corpus, info, SRC)["source"] == "base"
    run = json.loads((out / embeddings.RUN_FILE).read_text())
    run["revision"] = "other"
    shards.write_manifest(out / embeddings.RUN_FILE, run)
    found = embeddings.verify(out, corpus, info, SRC)
    assert found == {"problems": ["run.json model is not a known source"]}
