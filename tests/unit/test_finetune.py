from datetime import UTC, datetime

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from paper_radar.embed import export, shards
from paper_radar.eval import arxiv_dev, litsearch, litsearch_leaks, scidocs_leaks
from paper_radar.finetune import authors, measure_base, query_gen, sentences, splits, validation


def test_split_sentences():
    text = (
        "We study graphs, e.g. trees. Results improve by 0.5 dB. See Fig. 2 for details. "
        "Smith et al. show this. Is it new? Yes! J. Doe agrees."
    )
    assert sentences.split_sentences(text) == [
        "We study graphs, e.g. trees.",
        "Results improve by 0.5 dB.",
        "See Fig. 2 for details.",
        "Smith et al. show this.",
        "Is it new?",
        "Yes!",
        "J. Doe agrees.",
    ]
    assert sentences.split_sentences("") == []
    assert sentences.word_count("a  b c") == 3


def test_author_keys():
    field = (
        'Ahmed Elmekki, Asif Ahmad and Jan K\\"orner (University of X, Y), the ATLAS Collaboration'
    )
    assert authors.author_keys(field) == ["elmekki a", "ahmad a", "korner j"]
    assert authors.author_keys("J. M. Smith Jr. and A. B. C. de la Cruz") == ["smith j", "cruz a"]
    assert authors.author_keys("Madonna") == []
    assert authors.author_keys(None) == []
    assert authors.without_parentheses("a (b (c) d) e") == "a  e"


def row(arxiv_id, title="A title", abstract="One. Two.", category="cs.CL", year=2020):
    return (
        arxiv_id,
        1,
        title,
        abstract,
        category,
        [category],
        datetime(year, 1, 1, tzinfo=UTC),
        None,
    )


def write_split_root(root, dev_docs=(), leaks=(), validation_files=True):
    arxiv_dev.write_ids(root / "arxiv_dev" / arxiv_dev.QUERY_IDS_FILE, list(dev_docs[:1]) or ["x"])
    arxiv_dev.write_ids(root / "arxiv_dev" / arxiv_dev.DOCUMENT_IDS_FILE, list(dev_docs) or ["x"])
    for name in splits.LEAK_DIRS:
        scidocs_leaks.write_ids(root / name / scidocs_leaks.EXACT_FILE, set(leaks))
        scidocs_leaks.write_ids(root / name / scidocs_leaks.FUZZY_FILE, set())
    if validation_files:
        directory = root / splits.VALIDATION_DIR
        splits.write_pairs(directory / splits.A_QUERIES_FILE, [("2601.00003", "1")])
        splits.write_pairs(directory / splits.C_QRELS_FILE, [("2601.00004", "2601.00005")])
        arxiv_dev.write_ids(directory / splits.POOL_FILE, ["2601.00006"])


def test_training_ids_leave_out_every_reserved_paper(tmp_path):
    ids = []
    for number in range(1, 10):
        ids.append(f"2601.{number:05d}")
    rows = []
    for arxiv_id in ids:
        rows.append(row(arxiv_id))
    corpus = tmp_path / "corpus.parquet"
    export.write_corpus(iter([rows]), corpus)
    write_split_root(tmp_path, dev_docs=("2601.00001",), leaks=("2601.00002",))
    assert splits.training_ids(corpus, tmp_path) == ["2601.00007", "2601.00008", "2601.00009"]
    assert splits.validation_ids(tmp_path) == {
        "2601.00003",
        "2601.00004",
        "2601.00005",
        "2601.00006",
    }


def test_pick_sentence_is_seeded_and_needs_two_sentences():
    parts = ["Short one.", "This sentence has clearly more than eight words in it.", "Tiny."]
    assert validation.pick_sentence("2601.00001", parts) == 1
    assert validation.pick_sentence("2601.00001", parts[:1]) is None
    assert validation.pick_sentence("2601.00001", ["Short.", "Also short."]) is None
    assert validation.a_document("A  $\\alpha$ title", parts, 1) == "A alpha title Short one. Tiny."
    assert validation.a_query(parts, 1) == parts[1]


def test_related_papers_follow_author_category_and_years():
    rows = {
        "p": {"primary_category": "cs.CL", "first_submitted_at": datetime(2020, 1, 1)},
        "same": {"primary_category": "cs.CL", "first_submitted_at": datetime(2022, 1, 1)},
        "late": {"primary_category": "cs.CL", "first_submitted_at": datetime(2025, 1, 1)},
        "other_cat": {"primary_category": "math.CO", "first_submitted_at": datetime(2020, 1, 1)},
        "busy": {"primary_category": "cs.CL", "first_submitted_at": datetime(2020, 1, 1)},
    }
    keys = {
        "p": ["doe j", "wang y"],
        "same": ["doe j"],
        "late": ["doe j"],
        "other_cat": ["doe j"],
        "busy": ["wang y"],
    }
    index, ambiguous = validation.author_index(keys, skip=set())
    assert validation.related("p", keys, index, ambiguous, rows) == ["busy", "same"]
    ambiguous = {"wang y"}
    assert validation.related("p", keys, index, ambiguous, rows) == ["same"]


def test_build_draws_disjoint_sets(monkeypatch):
    monkeypatch.setattr(validation, "A_QUERIES", 2)
    monkeypatch.setattr(validation, "C_QUERIES", 1)
    monkeypatch.setattr(validation, "POOL", 3)
    long_abstract = "First sentence is here. This second sentence has well over eight words in it."
    rows = {}
    keys = {}
    eligible = []
    for number in range(20):
        arxiv_id = f"2601.{number:05d}"
        eligible.append(arxiv_id)
        rows[arxiv_id] = {
            "arxiv_id": arxiv_id,
            "abstract": long_abstract if number < 4 else "Only one sentence.",
            "primary_category": "cs.CL",
            "first_submitted_at": datetime(2020, 1, 1),
        }
        keys[arxiv_id] = ["shared a"] if number in (10, 11) else [f"solo{number} b"]
    result = validation.build(eligible, rows, keys)
    a_ids = set()
    for arxiv_id, _ in result["a_queries"]:
        a_ids.add(arxiv_id)
    c_ids = set()
    for query_id, relevant_id in result["c_qrels"]:
        c_ids.add(query_id)
        c_ids.add(relevant_id)
    pool = set(result["pool"])
    assert len(a_ids) == 2
    assert c_ids == {"2601.00010", "2601.00011"}
    assert len(pool) == 3
    assert not a_ids & c_ids
    assert not pool & (a_ids | c_ids)


def test_format_of_is_stable_and_balanced():
    counts = {"question": 0, "keywords": 0}
    for number in range(2000):
        counts[query_gen.format_of(f"2601.{number:05d}")] += 1
    assert query_gen.format_of("2601.00001") == query_gen.format_of("2601.00001")
    assert 900 < counts["question"] < 1100


def test_clean_output_and_messages():
    assert query_gen.clean_output('\n  Question: "Which losses train retrievers?"\nmore') == (
        "Which losses train retrievers?"
    )
    built = query_gen.messages("An abstract.", "keywords")
    assert built[0]["role"] == "system"
    assert "Abstract: An abstract." in built[1]["content"]
    assert "2 to 8 words" in built[1]["content"]


def test_shape_problems():
    title = "Graph neural networks for molecules"
    abstract = (
        "We train graph neural networks on molecules to predict their toxicity and solubility."
    )
    check = query_gen.shape_problems
    assert (
        check("Which models predict toxicity from molecular graphs?", "question", title, abstract)
        == []
    )
    assert check("molecular toxicity prediction graphs", "keywords", title, abstract) == []
    assert "no question mark" in check("Which models predict toxicity", "question", title, abstract)
    assert "length" in check("Toxicity?", "question", title, abstract)
    assert "sentence punctuation" in check("toxicity prediction?", "keywords", title, abstract)
    assert "forbidden phrase" in check(
        "What does this paper show about toxicity?", "question", title, abstract
    )
    assert "title copied" in check(
        "graph neural networks for molecules", "keywords", title, abstract
    )
    copied = "Can we train graph neural networks on molecules to predict their toxicity?"
    assert "long phrase copied" in check(copied, "question", title, abstract)
    assert check("", "question", title, abstract) == ["empty"]


def test_litsearch_queries_and_items(tmp_path):
    table = pa.table(
        {
            "query_set": ["inline_acl", "manual_iclr"],
            "query": ["Which papers?", "Any work on X?"],
            "specificity": [0, 1],
            "quality": [2, 1],
            "corpusids": [[1], [2, 3]],
        }
    )
    path = tmp_path / "query.parquet"
    pq.write_table(table, path)
    queries = litsearch.read_queries(path)
    assert queries[0]["source"] == "gpt4"
    assert queries[1]["source"] == "authors"
    items = litsearch_leaks.litsearch_items([(1, "T1", "A"), (4, "T4", "A")], queries)
    assert items == [("relevant", "T1"), ("other", "T4")]
    pq.write_table(
        pa.table(
            {
                "query_set": ["other"],
                "query": ["q"],
                "specificity": [0],
                "quality": [0],
                "corpusids": [[1]],
            }
        ),
        path,
    )
    with pytest.raises(ValueError):
        litsearch.read_queries(path)


def test_exact_top_with_exclusion():
    candidates = np.eye(4, dtype=np.float32)
    queries = np.array([[1, 0.5, 0, 0], [0, 0, 1, 0]], dtype=np.float32)
    ranked = measure_base.exact_top(queries, candidates, exclude=[0, -1], k=2)
    assert ranked[0][0] == 1
    assert 0 not in ranked[0]
    assert ranked[1][0] == 2


def test_scores_and_interval():
    scores = measure_base.scores_of([["a", "x"], ["x", "y"]], [{"a": 1}, {"b": 1}])
    assert scores["ndcg@10"] == [1.0, 0.0]
    assert scores["recall@100"] == [1.0, 0.0]
    summary = measure_base.interval([1.0, 0.0, 1.0, 0.0])
    assert summary["mean"] == 0.5
    assert summary["ci_low"] <= 0.5 <= summary["ci_high"]


def test_gather_reads_kaggle_shards(tmp_path):
    for index, ids in enumerate((["a", "b"], ["c"])):
        vectors = np.zeros((len(ids), shards.EMBEDDING_DIM), dtype=np.float32)
        for row_number in range(len(ids)):
            vectors[row_number, 0] = index * 10 + row_number
        np.save(shards.npy_path(tmp_path, index), vectors)
        shards.write_ids(shards.ids_path(tmp_path, index), ids)
    lookup = measure_base.kaggle_lookup(tmp_path)
    assert lookup == {"a": (0, 0), "b": (0, 1), "c": (1, 0)}
    gathered = measure_base.gather(tmp_path, ["c", "a", "b"], lookup)
    assert gathered[:, 0].tolist() == [10.0, 0.0, 1.0]


def test_fixed_template_replaces_the_date_call_once():
    template = '{%- set today = strftime_now("%d %B %Y") -%}{{ "Today Date: " ~ today }}'
    fixed = query_gen.fixed_template("smollm3", template)
    assert "strftime_now" not in fixed
    assert f'"{query_gen.TEMPLATE_DATE}"' in fixed
    with pytest.raises(ValueError, match="once"):
        query_gen.fixed_template("smollm3", "{{ messages }}")
    assert query_gen.fixed_template("granite", "{{ messages }}") == "{{ messages }}"
    with pytest.raises(ValueError, match="no patch"):
        query_gen.fixed_template("granite", template)


class FakeTokenizer:
    """Word-level stand-in: one id per word, a template that joins the messages."""

    chat_template = '{{ strftime_now("%d %B %Y") }}'

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}

    def decode(self, ids):
        return " ".join(ids)

    def apply_chat_template(self, chat, tokenize, add_generation_prompt, **kwargs):
        parts = []
        for message in chat:
            parts.append(message["role"] + ": " + message["content"])
        return "\n".join(parts) + ("\nassistant:" if add_generation_prompt else "")


def test_render_prompt_cuts_and_normalizes_the_abstract(monkeypatch):
    monkeypatch.setattr(query_gen, "ABSTRACT_MAX_TOKENS", 3)
    tokenizer = query_gen.prepare_tokenizer("smollm3", FakeTokenizer())
    assert tokenizer.chat_template == f'{{{{ "{query_gen.TEMPLATE_DATE}" }}}}'
    prompt = query_gen.render_prompt(
        "granite", tokenizer, "One  $\\alpha$ two three four", "keywords"
    )
    assert "Abstract: One alpha two\n" in prompt
    assert prompt.endswith("assistant:")


def test_copies_example():
    assert query_gen.copies_example("Dark matter dwarf galaxy rotation curves")
    assert query_gen.copies_example("new sparse attention long documents models")
    assert not query_gen.copies_example("dwarf galaxy rotation")
    for example in query_gen.KEYWORD_EXAMPLES:
        assert f'"{example}"' in query_gen.PROMPTS["keywords"]


def test_copy_run_threshold_is_eight_words():
    abstract = "one two three four five six seven eight nine ten"
    assert not query_gen.shares_run("x one two three four five six seven y", abstract)
    assert query_gen.shares_run("x one two three four five six seven eight y", abstract)


def test_final_training_set_takes_back_the_scidocs_papers(tmp_path):
    ids = []
    for number in range(1, 10):
        ids.append(f"2601.{number:05d}")
    rows = []
    for arxiv_id in ids:
        rows.append(row(arxiv_id))
    corpus = tmp_path / "corpus.parquet"
    export.write_corpus(iter([rows]), corpus)
    write_split_root(tmp_path, dev_docs=("2601.00001",))
    scidocs_leaks.write_ids(tmp_path / "scidocs_leak" / scidocs_leaks.EXACT_FILE, {"2601.00002"})
    scidocs_leaks.write_ids(tmp_path / "litsearch_leak" / scidocs_leaks.EXACT_FILE, {"2601.00007"})
    assert splits.training_ids(corpus, tmp_path) == ["2601.00008", "2601.00009"]
    assert splits.training_ids(corpus, tmp_path, splits.FINAL_LEAK_DIRS) == [
        "2601.00002",
        "2601.00008",
        "2601.00009",
    ]
