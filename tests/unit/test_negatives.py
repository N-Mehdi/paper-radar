import random

import pytest

from paper_radar.embedding_model import QUERY_INSTRUCTION
from paper_radar.finetune import negatives


def ranked(scores):
    found = []
    for number, score in enumerate(scores):
        found.append((f"c{number}", score))
    return found


def generator():
    return random.Random(0)  # noqa: S311, seeded draw


def test_choose_draws_among_the_candidates_under_the_limit():
    # Positive c1 at 0.80: the limit is 0.72, a score above it is set aside.
    candidates = ranked([0.85, 0.80, 0.78, 0.73, 0.71, 0.70, 0.60, 0.55])
    row = negatives.choose(candidates, "c1", 0.80, generator())
    assert row["discarded"] == 3
    assert row["above_positive"] == 1
    assert row["eligible"] == 4
    names = []
    ranks = []
    for negative in row["negatives"]:
        names.append(negative["arxiv_id"])
        ranks.append(negative["rank"])
    assert set(names) <= {"c4", "c5", "c6", "c7"}
    assert len(set(names)) == 2
    assert ranks == sorted(ranks)
    # Same seed, same draw.
    assert negatives.choose(candidates, "c1", 0.80, generator()) == row


def test_the_draw_reaches_lower_ranks():
    scores = []
    for number in range(101):
        scores.append(0.70 - number * 0.001)
    seen = set()
    draws = generator()
    for _ in range(50):
        for negative in negatives.choose(ranked(scores), "absent", 0.9, draws)["negatives"]:
            seen.add(negative["rank"])
    assert max(seen) > 50


def test_choose_counts_only_the_first_hundred_candidates():
    scores = []
    for number in range(101):
        scores.append(0.99 - number * 0.0001)
    row = negatives.choose(ranked(scores), "absent", 0.5, generator())
    assert row["discarded"] == 100
    assert row["negatives"] == []


def test_choose_keeps_one_when_only_one_is_left():
    row = negatives.choose(ranked([0.9, 0.85, 0.5]), "c0", 0.9, generator())
    assert len(row["negatives"]) == 1
    assert row["negatives"][0]["arxiv_id"] == "c2"


def test_fill_draws_other_training_papers():
    draws = generator()
    row = {"arxiv_id": "p", "negatives": [{"arxiv_id": "n1", "score": 0.5, "rank": 3}]}
    added = negatives.fill(row, ["p", "n1", "x", "y"], draws)
    assert added == 1
    assert row["negatives"][1]["rank"] is None
    assert row["negatives"][1]["arxiv_id"] in ("x", "y")
    full = {"arxiv_id": "p", "negatives": row["negatives"]}
    assert negatives.fill(full, ["x"], draws) == 0


def test_query_texts_match_training():
    assert negatives.query_texts([{"query": "Graph  coloring"}]) == [
        QUERY_INSTRUCTION + "Graph coloring"
    ]


def test_summarize_counts():
    rows = [
        {
            "arxiv_id": "p1",
            "positive_score": 0.5,
            "discarded": 3,
            "eligible": 97,
            "above_positive": 1,
            "negatives": [
                {"arxiv_id": "p2", "score": 0.5, "rank": 4},
                {"arxiv_id": "n", "score": 0.4, "rank": 5},
            ],
        },
        {
            "arxiv_id": "p2",
            "positive_score": 0.9,
            "discarded": 100,
            "eligible": 0,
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
    assert counts["hard_negative_rank"]["median"] == 4
    assert counts["hard_negative_ratio_to_positive"]["p95"] == 1.0
    assert counts["eligible_per_query"]["median"] == 0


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
    row = negatives.choose(found[0], "pos", scores[0], generator())
    # "near" (0.9) is at the limit of 0.90 times 1.0 in float16 and is set aside or not;
    # "mid" and "far" are always under it.
    names = set()
    for negative in row["negatives"]:
        names.add(negative["arxiv_id"])
    assert names <= {"near", "mid", "far"}
    assert len(names) == 2
