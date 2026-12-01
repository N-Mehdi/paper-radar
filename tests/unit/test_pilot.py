import datetime
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from paper_radar.embedding_model import QUERY_INSTRUCTION
from paper_radar.finetune import generation, pilot, splits
from paper_radar.text.normalize import normalize_text


def test_schedule_of_the_pilot():
    # 100,000 pairs, 256 per GPU on 2 GPUs: 195 full steps of 512 pairs per pass.
    assert pilot.steps_per_epoch(100000, 256, 2) == 195
    assert pilot.evaluation_steps(195, 2, 4) == [49, 98, 146, 195, 244, 293, 341, 390]
    assert pilot.warmup_steps(390) == 39
    assert pilot.evaluation_steps(5, 1, 4) == [1, 2, 4, 5]
    assert pilot.evaluation_steps(2, 2, 4) == [1, 2, 3, 4]


def test_training_pairs_use_the_abstract_without_the_title():
    papers = {"2601.00001": {"title": "A $\\alpha$ title", "abstract": "We  study $\\alpha$."}}
    columns = pilot.training_pairs(
        [{"arxiv_id": "2601.00001", "query": "A $\\alpha$ title"}], papers
    )
    assert list(columns) == ["query", "document"]
    assert columns["query"] == [QUERY_INSTRUCTION + "A alpha title"]
    assert columns["document"] == [normalize_text("We  study $\\alpha$.")]
    assert "title" not in columns["document"][0]


def rows_for(ids):
    rows = {}
    for arxiv_id in ids:
        rows[arxiv_id] = {"title": f"Title {arxiv_id}", "abstract": f"Abstract {arxiv_id}."}
    return rows


def test_validation_data_layout():
    pool = ["p1", "p2", "p3"]
    rows = rows_for(["p1", "p2", "p3", "q1", "r1", "r2"])
    a_items = [("a1", "a sentence", "doc of a1")]
    c_qrels = [("q1", "r1"), ("q1", "r2")]
    a2_rows = [
        {"arxiv_id": "p2", "query": "kw query", "kept": True},
        {"arxiv_id": "p3", "query": "too long", "kept": False},
    ]
    data = pilot.validation_data(rows, a_items, c_qrels, pool, a2_rows)
    assert data["doc_ids"] == ["p1", "p2", "p3", "a1", "q1", "r1", "r2"]
    assert data["doc_texts"][3] == "doc of a1"
    a = data["sets"]["a"]
    assert a["queries"] == [QUERY_INSTRUCTION + "a sentence"]
    assert a["gold"] == [{"a1": 1}]
    assert a["ranges"] == [[0, 4]]
    a2 = data["sets"]["a2"]
    assert a2["ids"] == ["p2"]
    assert a2["ranges"] == [[0, 3]]
    assert a2["dropped"] == 1
    c = data["sets"]["c"]
    assert c["queries"] == [QUERY_INSTRUCTION + "Title q1"]
    assert c["gold"] == [{"r1": 1, "r2": 1}]
    assert c["ranges"] == [[0, 3], [4, 7]]
    assert c["exclude"] == [4]


def test_a2_papers_must_be_in_the_pool():
    rows = rows_for(["p1"])
    with pytest.raises(ValueError, match="not in the pool"):
        pilot.validation_data(rows, [], [], ["p1"], [{"arxiv_id": "x", "query": "q", "kept": True}])


def test_exact_top_keeps_the_ranges_and_leaves_out_excluded_documents():
    torch = pytest.importorskip("torch")
    docs = torch.eye(4)
    queries = torch.tensor([[1.0, 0.5, 0.0, 0.2], [0.1, 0.05, 1.0, 0.9]])
    ranked = pilot.exact_top(queries, docs, [[0, 2], [3, 4]], None, k=3)
    assert ranked == [[0, 1, 3], [3, 0, 1]]
    ranked = pilot.exact_top(queries, docs, [[0, 2], [3, 4]], [0, 2], k=2)
    assert ranked == [[1, 3], [3, 0]]


def test_scores_and_selection():
    found = pilot.set_scores([[1, 0], [0, 1]], ["d0", "d1"], [{"d0": 1}, {"d0": 1}])
    assert found["recall@100"] == [1.0, 1.0]
    assert found["ndcg@10"][1] == 1.0
    assert 0.6 < found["ndcg@10"][0] < 0.64
    summary = pilot.summarize({"a": found, "a2": {"ndcg@10": [0.5], "recall@100": [1.0]}})
    assert summary["a"]["recall@100"] == 1.0
    assert pilot.checkpoint_score(summary) == round((summary["a"]["ndcg@10"] + 0.5) / 2, 5)


def test_best_entry_skips_the_base_model_and_keeps_the_earliest_tie():
    history = [
        {"step": 0, "score": 0.9},
        {"step": 98, "score": 0.6},
        {"step": 49, "score": 0.6},
        {"step": 146, "score": 0.5},
    ]
    assert pilot.best_entry(history)["step"] == 49
    assert pilot.best_entry([{"step": 0, "score": 0.9}]) is None


def test_remove_run_dir_only_takes_run_directories(tmp_path):
    checkpoint = tmp_path / "checkpoint-49"
    (checkpoint / "1_Pooling").mkdir(parents=True)
    (checkpoint / "optimizer.pt").write_text("x")
    (checkpoint / "1_Pooling" / "config.json").write_text("{}")
    pilot.remove_run_dir(checkpoint)
    assert not checkpoint.exists()
    pilot.remove_run_dir(tmp_path / "best.next")
    with pytest.raises(ValueError, match="not a directory of this run"):
        pilot.remove_run_dir(tmp_path)
    deep = tmp_path / "best" / "a" / "b"
    deep.mkdir(parents=True)
    with pytest.raises(ValueError, match="nested"):
        pilot.remove_run_dir(tmp_path / "best")
    assert deep.exists()


def write_split_root(root):
    directory = root / splits.VALIDATION_DIR
    splits.write_pairs(directory / splits.A_QUERIES_FILE, [("a1", "1")])
    splits.write_pairs(directory / splits.C_QRELS_FILE, [("q1", "r1")])
    (directory / splits.POOL_FILE).write_text("p1\np2\n", encoding="utf-8")


def write_corpus(path, ids):
    columns = {}
    names = ["arxiv_id", "title", "abstract", "primary_category", "first_submitted_at"]
    for name in names:
        columns[name] = []
    for arxiv_id in ids:
        columns["arxiv_id"].append(arxiv_id)
        columns["title"].append(f"Title {arxiv_id}")
        columns["abstract"].append(
            f"First sentence of {arxiv_id} is long enough here. Second one of {arxiv_id} too."
        )
        columns["primary_category"].append("cs.CL")
        columns["first_submitted_at"].append(datetime.datetime(2020, 1, 1))
    pq.write_table(pa.table(columns), path)


def test_prepare_writes_the_worker_inputs_and_refuses_reserved_papers(tmp_path):
    root = tmp_path / "splits"
    write_split_root(root)
    corpus = tmp_path / "corpus.parquet"
    write_corpus(corpus, ["a1", "q1", "r1", "p1", "p2", "t1", "t2"])
    pairs_path = tmp_path / "pairs.jsonl"
    generation.write_jsonl(
        pairs_path,
        [{"arxiv_id": "t1", "query": "first"}, {"arxiv_id": "t2", "query": "second"}],
    )
    a2_path = tmp_path / "a2.jsonl"
    generation.write_jsonl(a2_path, [{"arxiv_id": "p2", "query": "kw", "kept": True}])
    work = tmp_path / "work"
    counts = pilot.prepare(corpus, pairs_path, a2_path, root, work)
    assert counts == {
        "pairs": 2,
        "documents": 5,
        "a_queries": 1,
        "a2_queries": 1,
        "c_queries": 1,
        "a2_dropped": 0,
    }
    train = json.loads((work / "train.json").read_text(encoding="utf-8"))
    assert train["document"][0].startswith("First sentence of t1")
    data = json.loads((work / "validation.json").read_text(encoding="utf-8"))
    assert data["sets"]["a"]["queries"] == [QUERY_INSTRUCTION + "Second one of a1 too."]
    generation.write_jsonl(pairs_path, [{"arxiv_id": "p1", "query": "pool paper"}])
    with pytest.raises(ValueError, match="in a validation set"):
        pilot.prepare(corpus, pairs_path, a2_path, root, work)


def test_final_columns_use_title_and_abstract_for_every_document():
    papers = {
        "t1": {"title": "Graph  Coloring", "abstract": "We bound it."},
        "n1": {"title": "Spin", "abstract": "Glass."},
        "n2": {"title": "Laser", "abstract": "Light."},
    }
    pairs = [{"arxiv_id": "t1", "query": "coloring bounds"}]
    rows = [{"arxiv_id": "t1", "negatives": [{"arxiv_id": "n1"}, {"arxiv_id": "n2"}]}]
    columns = pilot.final_training_columns(pairs, papers, rows)
    assert list(columns) == ["query", "document", "negative_1", "negative_2"]
    assert columns["query"] == [QUERY_INSTRUCTION + "coloring bounds"]
    assert columns["document"] == ["Graph Coloring We bound it."]
    assert columns["negative_2"] == ["Laser Light."]
    with pytest.raises(ValueError, match="do not match"):
        pilot.final_training_columns(pairs, papers, [{"arxiv_id": "n1", "negatives": []}])


def test_ordered_columns_put_negatives_last_in_order():
    train = {"negative_2": ["c"], "document": ["b"], "negative_1": ["n"], "query": ["a"]}
    assert list(pilot.ordered_columns(train)) == ["query", "document", "negative_1", "negative_2"]
    with pytest.raises(ValueError, match="unexpected"):
        pilot.ordered_columns({"query": [], "document": [], "negative_3": []})


def write_final_root(root):
    write_split_root(root)
    dev_dir = root / "arxiv_dev"
    dev_dir.mkdir(parents=True)
    (dev_dir / "query_ids.txt").write_text("d1\n", encoding="utf-8")
    (dev_dir / "document_ids.txt").write_text("d1\n", encoding="utf-8")
    for name, leaked in (("scidocs_leak", "s1"), ("litsearch_leak", "l1")):
        directory = root / name
        directory.mkdir(parents=True)
        (directory / "arxiv_ids_exact.txt").write_text(leaked + "\n", encoding="utf-8")
        (directory / "arxiv_ids_fuzzy.txt").write_text("", encoding="utf-8")


def test_prepare_final_allows_scidocs_papers_and_refuses_reserved_negatives(tmp_path):
    root = tmp_path / "splits"
    write_final_root(root)
    corpus = tmp_path / "corpus.parquet"
    write_corpus(corpus, ["a1", "q1", "r1", "p1", "p2", "t1", "t2", "s1", "l1", "d1", "n1"])
    pairs_path = tmp_path / "pairs.jsonl"
    generation.write_jsonl(
        pairs_path,
        [{"arxiv_id": "t1", "query": "first"}, {"arxiv_id": "t2", "query": "second"}],
    )
    a2_path = tmp_path / "a2.jsonl"
    generation.write_jsonl(a2_path, [{"arxiv_id": "p2", "query": "kw", "kept": True}])
    negatives_path = tmp_path / "negatives.jsonl"
    rows = [
        {"arxiv_id": "t1", "negatives": [{"arxiv_id": "s1"}, {"arxiv_id": "n1"}]},
        {"arxiv_id": "t2", "negatives": [{"arxiv_id": "t1"}, {"arxiv_id": "n1"}]},
    ]
    generation.write_jsonl(negatives_path, rows)
    work = tmp_path / "work"
    counts = pilot.prepare_final(corpus, pairs_path, a2_path, negatives_path, root, work)
    assert counts == {
        "pairs": 2,
        "negatives_per_query": 2,
        "documents": 3,
        "a_queries": 1,
        "a2_queries": 1,
        "a2_dropped": 0,
    }
    train = json.loads((work / "train.json").read_text(encoding="utf-8"))
    assert train["document"][0].startswith("Title t1 First sentence of t1")
    assert train["negative_1"][0].startswith("Title s1")
    data = json.loads((work / "validation.json").read_text(encoding="utf-8"))
    assert list(data["sets"]) == ["a", "a2"]
    assert data["doc_ids"] == ["p1", "p2", "a1"]
    for reserved in ("l1", "d1", "p1"):
        rows[0]["negatives"][0]["arxiv_id"] = reserved
        generation.write_jsonl(negatives_path, rows)
        with pytest.raises(ValueError, match="is reserved"):
            pilot.prepare_final(corpus, pairs_path, a2_path, negatives_path, root, work)
