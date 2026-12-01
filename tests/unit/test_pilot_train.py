"""The pilot worker end to end on CPU with a tiny random BERT: evaluations, best model,
checkpoint rotation, stop and resume."""

import json

import pytest

pytest.importorskip("sentence_transformers")
transformers = pytest.importorskip("transformers")

from paper_radar.embed import encoder  # noqa: E402
from paper_radar.finetune import pilot, pilot_train  # noqa: E402

WORDS = ("graph", "spin", "laser", "proof", "galaxy", "protein", "market", "network")


def tiny_model(directory):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", *WORDS]
    for number in range(40):
        vocab.append(f"w{number}")
    vocab_file = directory / "vocab.txt"
    directory.mkdir(parents=True)
    vocab_file.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tokenizer = transformers.BertTokenizer(vocab_file=str(vocab_file))
    config = transformers.BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=96,
    )
    transformers.BertModel(config).save_pretrained(directory)
    tokenizer.save_pretrained(directory)


def text(number, length=6):
    words = []
    for offset in range(length):
        words.append(f"w{(number * 7 + offset) % 40}")
    words.append(WORDS[number % len(WORDS)])
    return " ".join(words)


def work_dir(path):
    queries = []
    documents = []
    for number in range(40):
        queries.append(WORDS[number % len(WORDS)])
        documents.append(text(number))
    pilot.write_json(path / "train.json", {"query": queries, "document": documents})
    doc_ids = []
    doc_texts = []
    for number in range(12):
        doc_ids.append(f"d{number}")
        doc_texts.append(text(number))
    sets = {}
    for name in pilot.SETS:
        sets[name] = {
            "ids": ["d1", "d2"],
            "queries": [WORDS[1], WORDS[2]],
            "gold": [{"d1": 1}, {"d2": 1}],
            "ranges": [[0, 12]],
            "exclude": None,
        }
    sets["c"]["exclude"] = [0, 0]
    pilot.write_json(
        path / "validation.json", {"doc_ids": doc_ids, "doc_texts": doc_texts, "sets": sets}
    )


def run(tmp_path, *extra):
    arguments = [
        "--work-dir",
        str(tmp_path / "work"),
        "--output-dir",
        str(tmp_path / "out"),
        "--model",
        str(tmp_path / "model"),
        "--revision",
        "none",
        "--epochs",
        "1",
        "--per-device-batch",
        "8",
        "--mini-batch",
        "4",
        "--document-tokens",
        "32",
        "--eval-document-tokens",
        "32",
        "--evals-per-epoch",
        "4",
        "--cpu",
        *extra,
    ]
    pilot_train.main(arguments)
    out = tmp_path / "out"
    state = json.loads((out / pilot_train.RUN_STATE).read_text(encoding="utf-8"))
    history = json.loads((out / pilot_train.HISTORY).read_text(encoding="utf-8"))
    return out, state, history


def steps_of(history):
    steps = []
    for entry in history:
        steps.append(entry["step"])
    return steps


def checkpoints_of(out):
    names = []
    for child in sorted((out / pilot_train.CHECKPOINTS).iterdir()):
        names.append(child.name)
    return names


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    tiny_model(tmp_path / "model")
    (tmp_path / "work").mkdir()
    work_dir(tmp_path / "work")
    return tmp_path


def test_full_run_keeps_the_best_model_and_the_last_checkpoint(prepared):
    out, state, history = run(prepared)
    # 40 pairs, 8 per step: 5 steps, evaluated at steps 1, 2, 4 and 5 after step 0.
    assert steps_of(history) == [0, 1, 2, 4, 5]
    assert state["status"] == "complete"
    assert state["best_step"] == pilot.best_entry(history)["step"]
    assert state["best_saved_step"] == state["best_step"]
    assert checkpoints_of(out) == ["checkpoint-5"]
    # Losses of the steps before each evaluation (none before step 1).
    assert history[1]["loss"] is None
    assert history[2]["loss"] is not None
    for entry in history:
        assert set(pilot.SETS) <= set(entry)
        assert entry["score"] == pilot.checkpoint_score(entry)
    best_scores = json.loads((out / pilot_train.BEST_SCORES).read_text(encoding="utf-8"))
    assert best_scores["step"] == state["best_step"]
    assert (out / pilot_train.BASE_SCORES).exists()
    assert not (out / pilot_train.BEST_STAGING).exists()
    # The retained model loads with the shared encoder (CLS, L2 norm).
    tokenizer, network = encoder.load_model(str(out / pilot_train.BEST_DIR), None, "cpu")
    vectors = encoder.encode(network, tokenizer, ["graph"], 16, "cpu")
    assert vectors.shape == (1, 16)
    assert abs(float((vectors**2).sum()) - 1.0) < 1e-5


def test_stopped_run_resumes_from_its_checkpoint(prepared):
    out, state, history = run(prepared, "--stop-after-evals", "2")
    assert state["status"] == "stopped"
    assert state["global_step"] == 1
    assert steps_of(history) == [0, 1]
    assert checkpoints_of(out) == ["checkpoint-1"]
    out, state, history = run(prepared)
    assert state["resumed_from"] == "checkpoint-1"
    assert state["status"] == "complete"
    assert steps_of(history) == [0, 1, 2, 4, 5]
    assert checkpoints_of(out) == ["checkpoint-5"]


def test_run_with_hard_negatives_and_without_c(prepared):
    work = prepared / "work"
    train = json.loads((work / "train.json").read_text(encoding="utf-8"))
    documents = train["document"]
    train["negative_1"] = documents[1:] + documents[:1]
    train["negative_2"] = documents[2:] + documents[:2]
    pilot.write_json(work / "train.json", train)
    data = json.loads((work / "validation.json").read_text(encoding="utf-8"))
    del data["sets"]["c"]
    pilot.write_json(work / "validation.json", data)
    out, state, history = run(prepared, "--evals-per-epoch", "1")
    assert state["status"] == "complete"
    assert state["settings"]["negatives_per_query"] == 2
    assert steps_of(history) == [0, 5]
    for entry in history:
        assert "c" not in entry
        assert entry["score"] == pilot.checkpoint_score(entry)
    best_scores = json.loads((out / pilot_train.BEST_SCORES).read_text(encoding="utf-8"))
    assert sorted(best_scores) == ["a", "a2", "step"]
