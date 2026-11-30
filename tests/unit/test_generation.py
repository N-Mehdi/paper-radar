import pytest

from paper_radar.finetune import generation, query_gen


def ids(count):
    values = []
    for number in range(count):
        values.append(f"2601.{number:05d}")
    return values


def test_training_order_is_seeded_and_independent_of_input_order():
    first = generation.training_order(ids(100))
    assert first == generation.training_order(list(reversed(ids(100))))
    assert sorted(first) == ids(100)
    assert first != ids(100)


def test_chunks_and_counts(monkeypatch):
    monkeypatch.setattr(generation, "CHUNK", 10)
    order = ids(35)
    assert generation.chunk_ids(order, 0) == order[:10]
    assert generation.chunk_ids(order, 3) == order[30:]
    monkeypatch.setattr(generation, "TARGET", 100)
    # No chunk yet: benchmark retention 0.8125 and a 5% margin give 130 papers, 13 chunks.
    assert generation.chunk_count_for(0, 0, 100) == 13
    assert generation.chunk_count_for(80, 100, 100) == 3
    assert generation.chunk_count_for(100, 120, 100) == 0


def test_a2_takes_the_same_number_of_each_format(monkeypatch):
    monkeypatch.setattr(generation, "A2_PER_FORMAT", 7)
    picked = generation.a2_papers(ids(200))
    assert picked == generation.a2_papers(list(reversed(ids(200))))
    counts = {"question": 0, "keywords": 0}
    for arxiv_id, kind in picked:
        assert kind == query_gen.format_of(arxiv_id)
        counts[kind] += 1
    assert counts == {"question": 7, "keywords": 7}


def test_select_kept_and_format_shares():
    rows = [
        {"arxiv_id": "a", "format": "question", "kept": True},
        {"arxiv_id": "b", "format": "keywords", "kept": False},
        {"arxiv_id": "c", "format": "keywords", "kept": True},
        {"arxiv_id": "d", "format": "question", "kept": True},
    ]
    selected = generation.select_kept(rows, target=2)
    assert [selected[0]["arxiv_id"], selected[1]["arxiv_id"]] == ["a", "c"]
    shares = generation.format_shares(selected)
    assert shares["question"] == {"pairs": 1, "share": 0.5}
    assert generation.format_shares([])["keywords"]["share"] is None


def test_judge():
    query, problems = generation.judge(
        "Question: Which losses train dense retrievers best?", "question", "Title", "Abstract."
    )
    assert query == "Which losses train dense retrievers best?"
    assert problems == []
    assert generation.judge("a, b, c", "keywords", "T", "A")[1] == []
    assert "length" in generation.judge("x", "keywords", "T", "A")[1]


def test_jsonl_round_trip(tmp_path):
    path = tmp_path / "sub" / "rows.jsonl"
    generation.write_jsonl(path, [{"a": 1}, {"b": "é"}])
    assert generation.read_jsonl(path) == [{"a": 1}, {"b": "é"}]
    assert not path.with_name("rows.jsonl.tmp").exists()


def test_worker_script_compiles():
    compile(generation.VLLM_WORKER, "vllm_worker", "exec")
    assert "prompt_token_ids" in generation.VLLM_WORKER
    with pytest.raises(KeyError):
        query_gen.GENERATORS[generation.TRAINING_GENERATOR + "x"]
