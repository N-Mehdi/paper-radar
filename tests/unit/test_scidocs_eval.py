import math
from pathlib import Path

import numpy as np
import pytest

from paper_radar.embed import export, shards
from paper_radar.embedding_model import MODEL_ID, MODEL_REVISION
from paper_radar.eval import metrics, scidocs, scidocs_eval, scidocs_leaks

SRC = Path(__file__).resolve().parents[2] / "src"


def test_graded_ndcg_by_hand():
    relevant = {"a": 1, "b": 1}
    assert metrics.graded_ndcg(["a", "b", "x"], relevant) == pytest.approx(1.0)
    # Relevant at ranks 2 and 3: (1/log2(3) + 1/log2(4)) / (1 + 1/log2(3)).
    expected = (1 / math.log2(3) + 0.5) / (1 + 1 / math.log2(3))
    assert metrics.graded_ndcg(["x", "a", "b"], relevant) == pytest.approx(expected)
    assert metrics.graded_ndcg(["x", "y"], relevant) == 0.0
    # Only the first k count, and the ideal list is cut at k too.
    assert metrics.graded_ndcg(["x", "a"], {"a": 1, "b": 1, "c": 1}, k=1) == 0.0
    assert metrics.graded_ndcg(["a"], {"a": 2, "b": 1}, k=1) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        metrics.graded_ndcg(["a"], {})


def test_recall_at_k():
    relevant = {"a": 1, "b": 1, "c": 1, "d": 1}
    assert metrics.recall_at_k(["a", "x", "b"], relevant, 100) == 0.5
    assert metrics.recall_at_k(["x", "a"], relevant, 1) == 0.0
    with pytest.raises(ValueError):
        metrics.recall_at_k(["a"], {})


def test_leaked_titles_exact_and_fuzzy():
    leak_titles = ["Graph Neural Networks for Molecules", "A study of quantum error correction"]
    titles = [
        "graph neural networks for molecules!",
        "A study of quantum error corrections",
        "Something else entirely",
        "",
    ]
    assert scidocs_leaks.leaked_titles(titles, leak_titles) == [True, True, False, False]
    assert scidocs_leaks.close_enough("abcdefghij" * 3, "abcdefghij" * 3 + "k")
    assert not scidocs_leaks.close_enough("short", "other")


def test_leak_free_ids(tmp_path):
    rows = []
    for arxiv_id, title in (("2601.00001", "Graph neural networks"), ("2601.00002", "Other")):
        rows.append((arxiv_id, 1, title, "abstract", "cs.LG", ["cs.LG"], None, None))
    corpus = tmp_path / "corpus.parquet"
    export.write_corpus(iter([rows]), corpus)
    split = tmp_path / "split"
    scidocs_leaks.write_ids(split / scidocs_leaks.EXACT_FILE, {"2601.00001"})
    scidocs_leaks.write_ids(split / scidocs_leaks.FUZZY_FILE, set())
    queries = [("q1", "Graph Neural Networks"), ("q2", "Unrelated title")]
    assert scidocs_eval.leak_free_ids(queries, corpus, split) == ["q2"]
    scidocs_leaks.write_ids(split / scidocs_leaks.FUZZY_FILE, {"2601.00009"})
    with pytest.raises(ValueError):
        scidocs_eval.leak_free_ids(queries, corpus, split)


def test_ids_sha256_ignores_order():
    assert scidocs_eval.ids_sha256(["b", "a"]) == scidocs_eval.ids_sha256(["a", "b"])
    assert scidocs_eval.ids_sha256(["a"]) != scidocs_eval.ids_sha256(["a", "b"])


def test_evaluate_by_subset():
    relevant = {"q1": {"d1": 1}, "q2": {"d2": 1}}
    perfect = {"q1": ["d1"], "q2": ["d2"]}
    missed = {"q1": ["d1"], "q2": ["d9"]}
    runs = {"dense": missed, "dense_exact": missed, "bm25": perfect, "hybrid": perfect}
    means, differences = scidocs_eval.evaluate(
        runs, relevant, {"all": ["q1", "q2"], "leak_free": ["q1"]}
    )
    assert means["all"]["dense"] == {"ndcg@10": 0.5, "recall@100": 0.5}
    assert means["all"]["bm25"]["ndcg@10"] == 1.0
    assert means["leak_free"]["dense"]["ndcg@10"] == 1.0
    assert differences["all"]["bm25 - dense"]["ndcg@10"]["delta"] == 0.5
    assert differences["leak_free"]["hybrid - dense"]["recall@100"]["delta"] == 0.0


def fake_output(tmp_path, corpus_ids, query_ids):
    out = tmp_path / "scidocs"
    out.mkdir()
    run = {
        "status": "complete",
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "text_code_sha256": shards.text_code_sha256(SRC),
        "dim": shards.EMBEDDING_DIM,
        "sources": scidocs.source_record(),
        "commit": "abc",
    }
    for name, ids in (("corpus", corpus_ids), ("queries", query_ids)):
        vectors = np.zeros((len(ids), shards.EMBEDDING_DIM), dtype=np.float32)
        vectors[:, 0] = 1.0
        np.save(out / (name + ".npy"), vectors)
        shards.write_ids(out / (name + ".ids.txt"), ids)
        manifest = dict(run)
        manifest.update(
            {
                "max_length": scidocs_eval.PARTS[name],
                "npy_sha256": shards.file_sha256(out / (name + ".npy")),
                "ids_sha256": shards.file_sha256(out / (name + ".ids.txt")),
            }
        )
        shards.write_manifest(out / (name + ".json"), manifest)
    shards.write_manifest(out / "run.json", run)
    return out


def test_verify_output_accepts_and_rejects(tmp_path):
    expected = {"corpus": ["d1", "d2"], "queries": ["q1"]}
    out = fake_output(tmp_path, expected["corpus"], expected["queries"])
    assert scidocs_eval.verify_output(out, expected, SRC)["problems"] == []
    shards.write_ids(out / "corpus.ids.txt", ["d2", "d1"])
    manifest = shards.read_manifest(out / "queries.json")
    manifest["max_length"] = 512
    shards.write_manifest(out / "queries.json", manifest)
    run = shards.read_manifest(out / "run.json")
    run["revision"] = "other"
    shards.write_manifest(out / "run.json", run)
    problems = scidocs_eval.verify_output(out, expected, SRC)["problems"]
    assert "run.json revision differs" in problems
    assert "corpus: ids checksum differs" in problems
    assert "corpus: ids differ from the SCIDOCS file order" in problems
    assert "queries: max_length differs" in problems
