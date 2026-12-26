"""Questions, scores and summary of the evaluation."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("langgraph")

from langsmith import tracing_context

from paper_radar.rag import evaluation
from paper_radar.rag.llm import LLMDailyQuotaError, LLMError, LLMOutputError, Reply

SOURCE = {"arxiv_id": "2401.00001", "title": "T", "abstract": "A"}


def outputs(found=True):
    return {
        "found": found,
        "answer": "x",
        "sources": [SOURCE] if found else [],
        "candidates": ["2401.00001", "2401.00002"],
    }


def expected(*ids):
    return {"expected_arxiv_ids": list(ids)}


def test_versioned_questions():
    rows = evaluation.read_questions()
    assert len(rows) == 30
    without = 0
    for row in rows:
        if not row["expected_arxiv_ids"]:
            without += 1
    assert without == 3


def test_dataset_name_follows_the_content():
    rows = evaluation.read_questions()
    name = evaluation.dataset_name(rows)
    rows[0]["question"] += " Really?"
    assert evaluation.dataset_name(rows) != name


def test_duplicate_ids_are_refused(tmp_path):
    line = json.dumps({"id": "a", "question": "q", "expected_arxiv_ids": []})
    path = tmp_path / "questions.jsonl"
    path.write_text(line + "\n" + line + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        evaluation.read_questions(path)


def test_paper_scores():
    assert evaluation.retrieved(outputs(), expected("2401.00002"))["score"] == 1.0
    assert evaluation.cited(outputs(), expected("2401.00002"))["score"] == 0.0
    assert evaluation.cited(outputs(), expected("2401.00001"))["score"] == 1.0
    assert evaluation.abstained(outputs(), expected("2401.00001"))["score"] is None
    assert evaluation.retrieved(outputs(), expected())["score"] is None
    assert evaluation.abstained(outputs(), expected())["score"] == 0.0
    assert evaluation.abstained(outputs(found=False), expected())["score"] == 1.0


def judge(*verdicts):
    claims = []
    for verdict in verdicts:
        claims.append({"claim": "c", "supported": verdict})
    reply = Reply(text=json.dumps({"claims": claims}))
    return SimpleNamespace(complete=lambda messages, json_output, max_tokens: reply)


def test_faithfulness():
    with tracing_context(enabled=False):
        partly = evaluation.make_faithful(judge(True, False))({"question": "q"}, outputs())
        fully = evaluation.make_faithful(judge(True, True))({"question": "q"}, outputs())
        nothing = evaluation.make_faithful(judge())({"question": "q"}, outputs(found=False))
        with pytest.raises(LLMOutputError):
            evaluation.make_faithful(judge())({"question": "q"}, outputs())
    assert [partly["results"][0]["score"], partly["results"][1]["score"]] == [0.0, 0.5]
    assert fully["results"][0]["score"] == 1.0
    assert nothing["results"][0]["score"] is None


class Steps:
    """Answers and verdicts, raising the given errors at some calls."""

    def __init__(self, errors=None):
        self.errors = errors or {}
        self.calls = []

    def step(self, name, inputs, result):
        self.calls.append(name + inputs["question"])
        error = self.errors.pop(name + inputs["question"], None)
        if error is not None:
            raise error
        return result

    def target(self, inputs):
        return self.step("answer ", inputs, outputs())

    def faithful(self, inputs, found):
        return self.step("judge ", inputs, {"results": [{"key": "faithful", "score": 1.0}]})


ROWS = [
    {"id": "1", "question": "a", "expected_arxiv_ids": ["2401.00001"]},
    {"id": "2", "question": "b", "expected_arxiv_ids": []},
]


def test_run_continues_after_a_daily_quota(tmp_path):
    path = tmp_path / "eval" / "progress.json"
    first = Steps({"judge b": LLMDailyQuotaError("spent", 60)})
    with pytest.raises(LLMDailyQuotaError):
        evaluation.run_questions(ROWS, first.target, first.faithful, path)
    assert evaluation.count_done(evaluation.load_progress(path)) == 1
    # The second answer was saved: only its verdict is missing.
    second = Steps()
    progress = evaluation.run_questions(ROWS, second.target, second.faithful, path)
    assert second.calls == ["judge b"]
    assert evaluation.count_done(progress) == 2


def test_failed_question_is_saved_then_tried_again(tmp_path):
    path = tmp_path / "progress.json"
    first = Steps({"answer a": LLMError("boom")})
    progress = evaluation.run_questions(ROWS, first.target, first.faithful, path)
    row = evaluation.result_row(ROWS[0], progress["1"])
    assert (row["error"], row["scores"]) == ("boom", {})
    second = Steps()
    progress = evaluation.run_questions(ROWS, second.target, second.faithful, path)
    assert second.calls == ["answer a", "judge a"]
    row = evaluation.result_row(ROWS[0], progress["1"])
    assert row["error"] is None
    assert row["scores"] == {"retrieved": 1.0, "cited": 1.0, "abstained": None, "faithful": 1.0}


def test_saved_results_depend_on_the_models(tmp_path):
    one = evaluation.progress_path(ROWS, "m", "j", tmp_path)
    assert evaluation.progress_path(ROWS, "m", "j", tmp_path) == one
    assert evaluation.progress_path(ROWS, "other", "j", tmp_path) != one
    assert evaluation.progress_path(ROWS[:1], "m", "j", tmp_path) != one


def test_upload_sends_the_saved_results():
    row = evaluation.result_row(ROWS[0], {"outputs": {**outputs(), "seconds": 2.0}})
    sent = {}

    def evaluate(target, evaluators, **options):
        sent["outputs"] = target({"question": "a"})
        sent["scores"] = evaluators[0]({"question": "a"})["results"]
        return SimpleNamespace(experiment_name="ask-1")

    client = SimpleNamespace(
        has_dataset=lambda dataset_name: True,
        list_examples=lambda dataset_name: ["example"],
        evaluate=evaluate,
    )
    assert evaluation.upload(client, ROWS[:1], [row], {})[1] == "ask-1"
    assert sent["outputs"]["cited"] == ["2401.00001"]
    assert {"key": "seconds", "score": 2.0} in sent["scores"]


def test_summary_counts_errors_and_missing_scores():
    done = {"error": None, "found": True, "seconds": 5.0, "waited_seconds": 2.0}
    rows = [
        {**done, "scores": {"retrieved": 1.0, "faithful": 1.0}},
        {**done, "seconds": 9.0, "scores": {"retrieved": 0.0, "faithful": None}},
        {"error": "boom", "scores": {}},
    ]
    summary = evaluation.summarize(rows)
    assert (summary["questions"], summary["errors"]) == (3, 1)
    assert summary["retrieved"] == {"mean": 0.5, "count": 2}
    assert summary["cited"] == {"mean": None, "count": 0}
    assert summary["latency_seconds"]["p50"] == 5.0
    assert summary["latency_seconds"]["p95_without_waits"] == 7.0
