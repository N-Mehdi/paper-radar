import random

import pytest

from paper_radar.embedding_model import QUERY_INSTRUCTION
from paper_radar.finetune import negatives


def ranked(scores):
    found = []
    for number, score in enumerate(scores):
        found.append((f"c{number}", score))
    return found


def test_choose_removes_the_positive_and_likely_false_negatives():
    # Positive c1 at 0.80: the limit is 0.76, a score above it is set aside.
    candidates = ranked([0.85, 0.80, 0.78, 0.77, 0.75, 0.70, 0.60])
    row = negatives.choose(candidates, "c1", 0.80)
    assert row["discarded"] == 3
    assert row["above_positive"] == 1
    assert row["negatives"] == [
        {"arxiv_id": "c4", "score": 0.75, "rank": 4},
        {"arxiv_id": "c5", "score": 0.7, "rank": 5},
    ]


def test_choose_counts_only_the_first_hundred_candidates():
    scores = []
    for number in range(101):
        scores.append(0.99 - number * 0.0001)
    row = negatives.choose(ranked(scores), "absent", 0.5)
    assert row["discarded"] == 100
    assert row["negatives"] == []


def test_choose_keeps_one_when_only_one_is_left():
    row = negatives.choose(ranked([0.9, 0.88, 0.5]), "c0", 0.9)
    assert len(row["negatives"]) == 1
    assert row["negatives"][0]["arxiv_id"] == "c2"


def test_fill_draws_other_training_papers():
    generator = random.Random(0)  # noqa: S311, seeded draw
    row = {"arxiv_id": "p", "negatives": [{"arxiv_id": "n1", "score": 0.5, "rank": 3}]}
    added = negatives.fill(row, ["p", "n1", "x", "y"], generator)
    assert added == 1
    assert row["negatives"][1]["rank"] is None
    assert row["negatives"][1]["arxiv_id"] in ("x", "y")
    full = {"arxiv_id": "p", "negatives": row["negatives"]}
    assert negatives.fill(full, ["x"], generator) == 0


def test_query_texts_match_training():
    assert negatives.query_texts([{"query": "Graph  coloring"}]) == [
        QUERY_INSTRUCTION + "Graph coloring"
    ]


def test_summarize_counts():
    rows = [
        {
            "arxiv_id": "p1",
            "discarded": 3,
            "above_positive": 1,
            "negatives": [
                {"arxiv_id": "p2", "score": 0.5, "rank": 4},
                {"arxiv_id": "n", "score": 0.4, "rank": 5},
            ],
        },
        {
            "arxiv_id": "p2",
            "discarded": 100,
            "above_positive": 7,
            "negatives": [
                {"arxiv_id": "r1", "score": None, "rank": None},
                {"arxiv_id": "r2", "score": None, "rank": None},
            ],
        },
    ]
    counts = negatives.summarize(rows, {"p1", "p2"})
    assert counts["discarded"] == 103
    assert counts["discarded_above_positive"] == 8
    assert counts["discarded_within_ratio"] == 95
    assert counts["queries_short_of_negatives"] == 1
    assert counts["queries_by_hard_negatives"] == {"0": 1, "1": 0}
    assert counts["random_negatives"] == 2
    assert counts["negatives_that_are_training_positives"] == 1


def test_mine_on_cpu_with_masks():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    vectors = np.eye(4, dtype=np.float32)
    corpus = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.9, 0.436, 0.0, 0.0],
            [0.6, 0.8, 0.0, 0.0],
            [0.5, 0.0, 0.866, 0.0],
            [0.3, 0.0, 0.0, 0.954],
            [0.98, 0.199, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    ids = ["pos", "near", "mid", "far", "farther", "reserved"]
    matrices = [
        torch.from_numpy(corpus[:3]).half(),
        torch.from_numpy(corpus[3:]).half(),
    ]
    masks = [torch.tensor([True, True, True]), torch.tensor([True, True, False])]
    found = negatives.search(vectors[:1], ids, matrices, masks, 4)
    names = []
    for arxiv_id, _ in found[0]:
        names.append(arxiv_id)
    # "reserved" is closer than "near" but outside the training set.
    assert names == ["pos", "near", "mid", "far"]
    scores = negatives.positive_scores(vectors[:1], ["pos"], ids, matrices)
    assert scores[0] == pytest.approx(1.0, abs=1e-3)
    row = negatives.choose(found[0], "pos", scores[0])
    # 0.9 is below 0.95 times 1.0, so "near" is the first hard negative.
    assert row["negatives"][0]["arxiv_id"] == "near"
