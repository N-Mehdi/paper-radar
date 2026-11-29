import math
from pathlib import Path

import pytest

from paper_radar.embedding_model import QUERY_INSTRUCTION
from paper_radar.eval import arxiv_dev, metrics

ROOT = Path(__file__).resolve().parents[2]


def test_draw_is_deterministic_and_nested():
    eligible = []
    for number in range(arxiv_dev.DOCUMENT_COUNT + 500):
        eligible.append(f"2601.{number:05d}")
    queries, documents = arxiv_dev.draw(eligible)
    again_queries, again_documents = arxiv_dev.draw(list(reversed(eligible)))
    assert (queries, documents) == (again_queries, again_documents)
    assert len(queries) == arxiv_dev.QUERY_COUNT
    assert len(documents) == arxiv_dev.DOCUMENT_COUNT
    assert set(queries).issubset(documents)
    assert queries == sorted(queries)


def test_draw_needs_enough_papers():
    with pytest.raises(ValueError):
        arxiv_dev.draw(["2601.00001"])


def test_versioned_split_files():
    queries, documents = arxiv_dev.load_split(ROOT / arxiv_dev.SPLIT_DIR)
    assert len(queries) == arxiv_dev.QUERY_COUNT
    assert len(documents) == arxiv_dev.DOCUMENT_COUNT
    assert len(set(documents)) == len(documents)
    assert documents == sorted(documents)


def test_split_rejects_queries_without_document(tmp_path):
    arxiv_dev.write_ids(tmp_path / arxiv_dev.QUERY_IDS_FILE, ["a", "b"])
    arxiv_dev.write_ids(tmp_path / arxiv_dev.DOCUMENT_IDS_FILE, ["a"])
    with pytest.raises(ValueError):
        arxiv_dev.load_split(tmp_path)


def test_texts_per_variant():
    title = "On  $\\mathcal{O}(n)$ sorting"
    assert arxiv_dev.query_text(title, "raw") == QUERY_INSTRUCTION + "On $\\mathcal{O}(n)$ sorting"
    assert arxiv_dev.query_text(title, "norm") == QUERY_INSTRUCTION + "On O(n) sorting"
    assert arxiv_dev.document_text(" An\nabstract ", "raw") == "An abstract"
    with pytest.raises(ValueError):
        arxiv_dev.document_text("x", "other")


def test_metrics_from_ranks():
    summary = metrics.summarize([1, 2, 11, 150])
    assert summary["ndcg@10"] == round((1 + 1 / math.log2(3)) / 4, 5)
    assert summary["mrr@10"] == round((1 + 0.5) / 4, 5)
    assert summary["mrr"] == round((1 + 0.5 + 1 / 11 + 1 / 150) / 4, 5)
    assert summary["recall@10"] == 0.5
    assert summary["recall@100"] == 0.75
    with pytest.raises(ValueError):
        metrics.summarize([0])


def test_paired_bootstrap():
    same = metrics.paired_bootstrap([0.5, 0.2, 1.0], [0.5, 0.2, 1.0], resamples=200)
    assert same == {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    better = metrics.paired_bootstrap([0.0] * 50, [1.0] * 50, resamples=200)
    assert better["delta"] == 1.0
    assert better["ci_low"] == 1.0
    with pytest.raises(ValueError):
        metrics.paired_bootstrap([1.0], [])
