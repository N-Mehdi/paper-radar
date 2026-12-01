"""Final measure of phase 7: scores, subsets, output checks, and the whole run on CPU with a
tiny random BERT standing for both models."""

import json

import pytest

from paper_radar.embed import shards
from paper_radar.eval import final_eval, litsearch, scidocs


def test_query_scores_by_hand():
    run = {"q1": ["a", "b", "c"], "q2": ["c", "x", "y"]}
    relevant = {"q1": {"b": 1}, "q2": {"x": 1, "z": 1}}
    found = final_eval.query_scores(run, relevant, ["q2", "q1"], ("ndcg@10", "recall@5"))
    assert found["recall@5"] == [0.5, 1.0]
    assert found["ndcg@10"][1] == pytest.approx(1 / 1.5849625007211562)
    assert found["ndcg@10"][0] == pytest.approx(
        (1 / 1.5849625007211562) / (1 + 1 / 1.5849625007211562)
    )


def test_recall_cutoffs_differ():
    ranked = []
    for number in range(30):
        ranked.append(f"d{number}")
    relevant = {"q": {"d3": 1, "d10": 1}}
    found = final_eval.query_scores({"q": ranked}, relevant, ["q"], ("recall@5", "recall@20"))
    assert found == {"recall@5": [0.5], "recall@20": [1.0]}


def runs():
    return {
        "base": {"litsearch": {"0": ["a", "b"], "1": ["c", "d"], "2": ["e", "f"]}},
        "final": {"litsearch": {"0": ["b", "a"], "1": ["d", "c"], "2": ["e", "f"]}},
    }


def test_compare_subset_is_final_minus_base():
    relevant = {"0": {"b": 1}, "1": {"d": 1}, "2": {"e": 1}}
    result = final_eval.compare_subset(runs(), "litsearch", relevant, ["0", "1", "2"])
    assert result["queries"] == 3
    assert result["ndcg@10"]["final"] == 1.0
    assert result["ndcg@10"]["difference"]["delta"] > 0
    assert result["recall@5"]["difference"]["delta"] == 0.0


def test_litsearch_subsets_follow_the_source():
    items = {"query_ids": ["0", "1", "2"], "source": {"0": "gpt4", "1": "authors", "2": "gpt4"}}
    assert final_eval.litsearch_subsets(items) == {
        "authors": ["1"],
        "gpt4": ["0", "2"],
        "all": ["0", "1", "2"],
    }


def test_litsearch_sets_map_to_both_sources():
    sources = set()
    for source in litsearch.QUERY_SOURCES.values():
        sources.add(source)
    assert sources == set(final_eval.LITSEARCH_SUBSETS)


def write_output(directory, **changes):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / final_eval.RUNS_FILE).write_text(json.dumps(runs()), encoding="utf-8")
    manifest = {
        "status": "complete",
        "final": {"model_sha256": final_eval.FINAL_MODEL_SHA256},
        "runs_sha256": shards.file_sha256(directory / final_eval.RUNS_FILE),
        "base": {"model": final_eval.MODEL_ID, "revision": final_eval.MODEL_REVISION},
        "sources": {
            "scidocs": scidocs.source_record(),
            "litsearch": scidocs.source_record(litsearch.sources()),
        },
    }
    manifest.update(changes)
    shards.write_manifest(directory / final_eval.MANIFEST_FILE, manifest)


def test_verify_output_accepts_and_rejects(tmp_path):
    write_output(tmp_path / "ok")
    assert final_eval.verify_output(tmp_path / "ok")["status"] == "complete"
    write_output(tmp_path / "partial", status="running")
    with pytest.raises(ValueError, match="not complete"):
        final_eval.verify_output(tmp_path / "partial")
    write_output(tmp_path / "other", final={"model_sha256": "0" * 64})
    with pytest.raises(ValueError, match="final model"):
        final_eval.verify_output(tmp_path / "other")
    write_output(tmp_path / "changed")
    (tmp_path / "changed" / final_eval.RUNS_FILE).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="runs"):
        final_eval.verify_output(tmp_path / "changed")


def fake_items(prefix, words):
    items = {"doc_ids": [], "doc_texts": [], "query_ids": [], "query_texts": [], "relevant": {}}
    for number, word in enumerate(words):
        items["doc_ids"].append(f"{prefix}{number}")
        items["doc_texts"].append(f"{word} w{number} w{number + 1} {word}")
    for number, word in enumerate(words[:3]):
        items["query_ids"].append(str(number))
        items["query_texts"].append(word)
        items["relevant"][str(number)] = {f"{prefix}{number}": 1}
    return items


def test_run_all_on_cpu(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    words = ("graph", "spin", "laser", "proof", "galaxy")
    directory = tmp_path / "final"
    directory.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]
    for number in range(8):
        vocab.append(f"w{number}")
    (directory / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    config = transformers.BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=600,
    )
    transformers.BertModel(config).save_pretrained(directory)
    transformers.BertTokenizer(vocab_file=str(directory / "vocab.txt")).save_pretrained(directory)

    benchmarks = {"scidocs": fake_items("s", words), "litsearch": fake_items("l", words)}
    monkeypatch.setattr(final_eval, "load_benchmarks", lambda work_dir, limit=None: benchmarks)
    monkeypatch.setattr(
        final_eval, "model_reference", lambda name, final_dir: (str(final_dir), None)
    )
    monkeypatch.setattr(
        final_eval, "FINAL_MODEL_SHA256", shards.file_sha256(directory / "model.safetensors")
    )
    output = tmp_path / "out"
    manifest = final_eval.run_all(directory, output, "cpu", tmp_path / "work")
    assert manifest["status"] == "complete"
    assert manifest["counts"]["litsearch"] == {"documents": 5, "queries": 3}
    assert manifest["truncated"]["scidocs"] == {"documents": 0, "queries": 0}
    stored = json.loads((output / final_eval.RUNS_FILE).read_text(encoding="utf-8"))
    for name in final_eval.MODELS:
        for benchmark in final_eval.BENCHMARKS:
            assert set(stored[name][benchmark]) == {"0", "1", "2"}
            assert len(stored[name][benchmark]["0"]) == 5
    # Same weights for both models: same rankings.
    assert stored["base"] == stored["final"]
    monkeypatch.setattr(final_eval, "FINAL_MODEL_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="sha256"):
        final_eval.run_all(directory, tmp_path / "out2", "cpu", tmp_path / "work")
