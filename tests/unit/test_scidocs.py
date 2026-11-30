import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from paper_radar.embedding_model import QUERY_INSTRUCTION
from paper_radar.eval import scidocs, scidocs_leaks


def write_parquet(path, ids, titles, texts):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({"_id": ids, "title": titles, "text": texts})
    pq.write_table(table, path)


def test_readers(tmp_path):
    write_parquet(tmp_path / "corpus.parquet", ["d1", "d2"], ["T1", "T2"], ["A1", None])
    write_parquet(tmp_path / "queries.parquet", ["q1"], [""], ["Query title"])
    qrels = tmp_path / "test.tsv"
    qrels.write_text("query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td2\t0\n", encoding="utf-8")
    assert scidocs.read_corpus(tmp_path / "corpus.parquet") == [
        ("d1", "T1", "A1"),
        ("d2", "T2", ""),
    ]
    assert scidocs.read_queries(tmp_path / "queries.parquet") == [("q1", "Query title")]
    judged = scidocs.read_qrels(qrels)
    assert judged == {"q1": {"d1": 1, "d2": 0}}
    assert scidocs.relevant(judged) == {"q1": {"d1": 1}}


def test_reader_rejects_unexpected_layout(tmp_path):
    write_parquet(tmp_path / "queries.parquet", ["q1"], ["a title"], ["text"])
    with pytest.raises(ValueError):
        scidocs.read_queries(tmp_path / "queries.parquet")
    qrels = tmp_path / "test.tsv"
    qrels.write_text("qid\tdid\tscore\n", encoding="utf-8")
    with pytest.raises(ValueError):
        scidocs.read_qrels(qrels)


def test_texts():
    assert scidocs.scidocs_query_text("A  $\\alpha$ test") == QUERY_INSTRUCTION + "A alpha test"
    assert scidocs.scidocs_query_text("A test", instruction=False) == "A test"
    assert scidocs.scidocs_document_text("Title", "") == "Title"
    assert scidocs.scidocs_document_text("Title", "Body  text") == "Title Body text"


def test_download_rejects_a_file_that_differs_from_the_pin(tmp_path, monkeypatch):
    import huggingface_hub

    for source in scidocs.SOURCES.values():
        target = scidocs.local_path(tmp_path, source)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"not the pinned file")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="sha256"):
        scidocs.download(tmp_path)


def test_source_record_has_pins():
    record = scidocs.source_record()
    assert record["qrels"]["repo"] == "BeIR/scidocs-qrels"
    assert len(record["corpus"]["revision"]) == 40
    assert len(record["queries"]["sha256"]) == 64


def test_title_key():
    assert scidocs_leaks.title_key("Géométrie, points  entiers!") == "geometrie points entiers"
    assert scidocs_leaks.title_key("Deep $\\mathcal{O}(n)$ Nets") == "deep o n nets"
    assert scidocs_leaks.title_key("snake_case-title") == "snake case title"
    assert scidocs_leaks.title_key(None) == ""


def test_fuzzy_matches():
    key = scidocs_leaks.title_key("Graph neural networks for molecule property prediction")
    candidates = [
        ("2601.00001", "Graph neural networks for molecule property prediction"),
        ("2601.00002", "Graph neural network for molecule property prediction"),
        ("2601.00003", "Graph kernels for protein function prediction"),
    ]
    found = scidocs_leaks.fuzzy_matches(key, candidates)
    assert len(found) == 1
    assert found[0][0] == "2601.00002"
    assert found[0][1] >= scidocs_leaks.THRESHOLD


def test_match_all_counts_roles_and_blocking():
    items = [
        ("query", "Graph neural networks for molecules"),
        ("relevant", "Quantum error correction with qubits"),
        ("other", "An unrelated paper title here"),
        ("other", "Attention"),
    ]
    keys = {
        "graph neural networks for molecules": ["2601.00001"],
        "attention": ["2601.00009"],
    }
    candidates = {
        "Graph neural networks for molecules": [("2601.00005", "Other")],
        "Quantum error correction with qubits": [
            ("2601.00002", "Quantum error correction with qubit"),
        ],
        "An unrelated paper title here": [],
        "Attention": [("2601.00009", "Attention")],
    }
    result = scidocs_leaks.match_all(items, keys, candidates.get)
    assert result["exact_ids"] == {"2601.00001", "2601.00009"}
    assert result["fuzzy_ids"] == {"2601.00002"}
    assert result["counts"]["query"] == {"papers": 1, "exact": 1, "fuzzy_only": 0, "any": 1}
    assert result["counts"]["relevant"]["fuzzy_only"] == 1
    assert result["counts"]["other"] == {"papers": 2, "exact": 1, "fuzzy_only": 0, "any": 1}
    # Exact matches found among the BM25 candidates: "Attention" yes, the first title no.
    assert result["blocking_recall_on_exact"] == 0.5
    assert result["exact_items_short_title"] == 1


def test_scidocs_items_roles():
    corpus = [("d1", "Relevant doc", ""), ("d2", "Judged negative", "")]
    queries = [("q1", "The query paper")]
    items = scidocs_leaks.scidocs_items(corpus, queries, {"q1": {"d1": 1, "d2": 0}})
    assert items == [
        ("query", "The query paper"),
        ("relevant", "Relevant doc"),
        ("other", "Judged negative"),
    ]


def test_ratio_buckets():
    matches = [{"ratio": 0.95}, {"ratio": 0.9599}, {"ratio": 0.991}, {"ratio": 0.97}]
    buckets = scidocs_leaks.ratio_buckets(matches)
    assert buckets["[0.95, 0.96)"] == 2
    assert buckets["[0.97, 0.98)"] == 1
    assert buckets["[0.99, 1.00)"] == 1
