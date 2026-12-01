import pytest

from paper_radar.finetune import pairs_v2


@pytest.mark.parametrize(
    ("query", "motive"),
    [
        ("How does the proposed method improve speaker extraction?", "the proposed"),
        ("How does the new algorithm compute interface graphs?", "the new, the novel"),
        ("What does the paper propose for demand balancing?", "the paper, the article"),
        ("Does the study find partonic collectivity?", "the study"),
        ("How does the research quantify crosstalk?", "the research"),
        ("How did the researchers measure the mass of Abell 1689?", "the researchers, the author"),
        (
            "How does the author's unified theory explain rotation curves?",
            "the researchers, the author",
        ),
        (
            "How does the presented Python library help what-if analyses?",
            "the presented, the introduced and other participles",
        ),
        ("How does the current study address the criticisms?", "the present or current work"),
        (
            "What interpretations are surveyed in this dissertation?",
            "this paper, this survey and other documents",
        ),
        ("What drives freeze-out in this model?", "in this model, framework or scenario"),
        ("How do these findings relate to migration?", "these results, these findings"),
    ],
)
def test_self_references_found(query, motive):
    assert motive in pairs_v2.self_references(query)


@pytest.mark.parametrize(
    "query",
    [
        "How does extending the expansion improve the study of quantum models?",
        "What business case can the research community demonstrate for HVAC control?",
        "How did the [OII] luminosity density change from z~1 to the present day?",
        "How have HERA experiments enhanced our understanding of QCD?",
        "sparse attention long documents",
        "What new rule is proposed for selecting vector mesons?",
        "How does the model of stimulated association explain orbital radii?",
    ],
)
def test_generic_wording_is_kept(query):
    assert pairs_v2.self_references(query) == []


def rows():
    return [
        {
            "arxiv_id": "p1",
            "format": "question",
            "query": "How does X work?",
            "kept": True,
            "reasons": [],
        },
        {
            "arxiv_id": "p2",
            "format": "question",
            "query": "How does the proposed X work?",
            "kept": True,
            "reasons": [],
        },
        {
            "arxiv_id": "p3",
            "format": "keywords",
            "query": "the proposed",
            "kept": False,
            "reasons": ["length"],
        },
        {"arxiv_id": "p4", "format": "keywords", "query": "x y z", "kept": True, "reasons": []},
        {"arxiv_id": "p5", "format": "keywords", "query": "u v w", "kept": True, "reasons": []},
    ]


def test_refilter_only_touches_kept_rows():
    version2, counts = pairs_v2.refilter(rows())
    assert version2[1]["kept"] is False
    assert version2[1]["reasons"] == [pairs_v2.REASON]
    assert version2[1]["self_references"] == ["the proposed"]
    assert version2[2] == rows()[2]
    assert version2[0] == rows()[0]
    assert counts["the proposed"] == 1


def test_build_takes_the_first_kept_rows_and_titles_of_the_same_papers():
    titles = {"p1": "T1", "p2": "T2", "p3": "T3", "p4": "T4", "p5": "T5"}
    result = pairs_v2.build(rows(), titles, target=2)
    source2_ids = []
    for pair in result["source2"]:
        source2_ids.append(pair["arxiv_id"])
    assert source2_ids == ["p1", "p4"]
    assert result["source1"] == [
        {"arxiv_id": "p1", "query": "T1"},
        {"arxiv_id": "p4", "query": "T4"},
    ]
    assert result["counts"]["kept_version1"] == 4
    assert result["counts"]["removed"] == 1
    assert result["counts"]["kept_version2"] == 3
    assert result["counts"]["pairs"] == 2
    # Fewer kept rows than the target: all of them.
    assert pairs_v2.build(rows(), titles, target=10)["counts"]["pairs"] == 3


def test_a2_goes_through_the_same_filter():
    a2_rows, counts = pairs_v2.a2_version2(rows())
    assert a2_rows == pairs_v2.refilter(rows())[0]
    assert counts["kept_version1"] == 4
    assert counts["removed"] == 1
    assert counts["kept_version2"] == 3
    assert counts["kept_by_format"] == {"question": 1, "keywords": 2}
