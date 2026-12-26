"""LangSmith evaluation of /ask on the questions of splits/rag_eval/questions.jsonl.

Scores per question:
- retrieved: an expected paper is among the candidates of one of the searches;
- cited: an expected paper is cited in the answer;
- abstained: for a question without expected paper, the answer is "no relevant paper";
- faithful: every claim of the answer is supported by the cited abstracts, by a judge model;
- supported_claims: share of the supported claims.

retrieved and cited are only given to questions with an expected paper, faithful and
supported_claims only to answers that cite papers. A failed question is counted in the report.

Questions run one at a time. Each answer, then each verdict, is saved in data/rag_eval as soon
as it is known. When a daily quota is reached the run stops with exit code 3, and the same
command continues later. The saved results are tied to the questions, the models and the code
of the graph: a change of any of them starts again. Once every question is done, the results
go to LangSmith as one experiment and to the report.

Run: uv run --env-file .env python -m paper_radar.rag.evaluation
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from paper_radar.rag import graph, prompts
from paper_radar.rag.llm import ChatModel, LLMDailyQuotaError, LLMError, LLMOutputError
from paper_radar.rag.sources import Filters, Source

QUESTIONS = Path("splits/rag_eval/questions.jsonl")
REPORT = Path("reports/rag_eval.json")
DATASET_PREFIX = "paper-radar-ask"
JUDGE_VARIABLE = "RAG_JUDGE_MODEL"
# Not the model of the answers, so that it does not judge itself.
DEFAULT_JUDGE = "qwen/qwen3.8-27b"
JUDGE_REASONING = "medium"
JUDGE_TOKENS = 2000
MAX_WAIT_SECONDS = 900.0
PROGRESS_DIR = Path("data/rag_eval")
CODE_FILES = ("graph.py", "prompts.py", "citations.py")
QUOTA_EXIT_CODE = 3
SCORES = ("retrieved", "cited", "abstained", "faithful", "supported_claims")


def read_questions(path: Path = QUESTIONS) -> list[dict[str, Any]]:
    rows = []
    names = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["id"] in names:
            raise ValueError(f"duplicate question id {row['id']}")
        if not row["question"].strip():
            raise ValueError(f"empty question {row['id']}")
        if not isinstance(row["expected_arxiv_ids"], list):
            raise ValueError(f"expected_arxiv_ids of {row['id']} is not a list")
        names.add(row["id"])
        rows.append(row)
    return rows


def dataset_name(rows: list[dict[str, Any]]) -> str:
    """One dataset per content: edited questions never mix with older results."""
    text = json.dumps(rows, sort_keys=True, ensure_ascii=False)
    return f"{DATASET_PREFIX}-{hashlib.sha256(text.encode()).hexdigest()[:8]}"


def ensure_dataset(client: Any, rows: list[dict[str, Any]]) -> str:
    name = dataset_name(rows)
    if client.has_dataset(dataset_name=name):
        found = 0
        for _ in client.list_examples(dataset_name=name):
            found += 1
        if found != len(rows):
            raise RuntimeError(f"dataset {name} has {found} examples instead of {len(rows)}")
        return name
    examples = []
    for row in rows:
        examples.append(
            {
                "inputs": {"question": row["question"]},
                "outputs": {"expected_arxiv_ids": row["expected_arxiv_ids"]},
                "metadata": {"question_id": row["id"]},
            }
        )
    client.create_dataset(name, description="Questions of paper-radar /ask")
    client.create_examples(dataset_name=name, examples=examples)
    return name


def make_target(compiled: Any) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def target(inputs: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        state = graph.ask(compiled, inputs["question"], Filters())
        seconds = time.perf_counter() - started
        sources = []
        for paper in state["cited"]:
            sources.append(
                {"arxiv_id": paper.arxiv_id, "title": paper.title, "abstract": paper.abstract}
            )
        return {
            "found": state["found"],
            "answer": state["answer"],
            "sources": sources,
            "candidates": state["seen"],
            "queries": state["queries"],
            "unknown_citations": state["unknown_citations"],
            "model": state["model"],
            "llm_calls": state["llm_calls"],
            "seconds": seconds,
            "waited_seconds": state["waited_seconds"],
        }

    return target


def hit(expected: list[str], found: list[str]) -> bool:
    for arxiv_id in expected:
        if arxiv_id in found:
            return True
    return False


def retrieved(outputs: dict, reference_outputs: dict) -> dict[str, Any]:
    expected = reference_outputs["expected_arxiv_ids"]
    score = float(hit(expected, outputs["candidates"])) if expected else None
    return {"key": "retrieved", "score": score}


def cited(outputs: dict, reference_outputs: dict) -> dict[str, Any]:
    expected = reference_outputs["expected_arxiv_ids"]
    names = []
    for source in outputs["sources"]:
        names.append(source["arxiv_id"])
    return {"key": "cited", "score": float(hit(expected, names)) if expected else None}


def abstained(outputs: dict, reference_outputs: dict) -> dict[str, Any]:
    expected = reference_outputs["expected_arxiv_ids"]
    return {"key": "abstained", "score": None if expected else float(not outputs["found"])}


def read_claims(body: dict[str, Any]) -> list[bool]:
    claims = body.get("claims")
    if not isinstance(claims, list) or not claims:
        raise LLMOutputError("the judge gave no claim")
    values = []
    for claim in claims:
        if not isinstance(claim, dict) or not isinstance(claim.get("supported"), bool):
            raise LLMOutputError("the judge gave a claim without a verdict")
        values.append(claim["supported"])
    return values


def make_faithful(judge: ChatModel) -> Callable[[dict, dict], dict[str, Any]]:
    def faithful(inputs: dict, outputs: dict) -> dict[str, Any]:
        if not outputs["found"]:
            return {
                "results": [
                    {"key": "faithful", "score": None},
                    {"key": "supported_claims", "score": None},
                ]
            }
        papers = []
        for source in outputs["sources"]:
            papers.append(Source(source["arxiv_id"], source["title"], source["abstract"]))
        messages = prompts.judge(inputs["question"], outputs["answer"], papers)
        claims = graph.call_json(judge, messages, read_claims, lambda reply: None, JUDGE_TOKENS)
        return {
            "results": [
                {"key": "faithful", "score": float(all(claims))},
                {"key": "supported_claims", "score": sum(claims) / len(claims)},
            ]
        }

    return faithful


def percentile(values: list[float], share: float) -> float | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Means over the questions having each score, with their number, and the latency."""
    summary: dict[str, Any] = {"questions": len(rows), "errors": 0}
    totals = []
    model_only = []
    for row in rows:
        if row["error"]:
            summary["errors"] += 1
            continue
        totals.append(row["seconds"])
        model_only.append(row["seconds"] - row["waited_seconds"])
    for name in SCORES:
        values = []
        for row in rows:
            value = row["scores"].get(name)
            if value is not None:
                values.append(value)
        summary[name] = {
            "mean": sum(values) / len(values) if values else None,
            "count": len(values),
        }
    summary["latency_seconds"] = {
        "p50": percentile(totals, 0.5),
        "p95": percentile(totals, 0.95),
        "p50_without_waits": percentile(model_only, 0.5),
        "p95_without_waits": percentile(model_only, 0.95),
    }
    return summary


def progress_path(rows: list[dict[str, Any]], model: str, judge: str, directory: Path) -> Path:
    """File of the saved results of these questions, models and graph code."""
    digest = hashlib.sha256(f"{dataset_name(rows)}\n{model}\n{judge}\n".encode())
    for name in CODE_FILES:
        digest.update((Path(__file__).parent / name).read_bytes())
    return directory / f"{digest.hexdigest()[:12]}.json"


def load_progress(path: Path) -> dict[str, dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_progress(path: Path, progress: dict[str, dict[str, Any]]) -> None:
    """Replace the file in one step, so that an interruption leaves a complete one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(progress, ensure_ascii=False, indent=1), encoding="utf-8")
    partial.replace(path)


def run_questions(
    rows: list[dict[str, Any]],
    target: Callable[[dict[str, Any]], dict[str, Any]],
    faithful: Callable[[dict, dict], dict[str, Any]],
    path: Path,
) -> dict[str, dict[str, Any]]:
    """Answer and judge what is not saved yet. LLMDailyQuotaError stops the run; the other
    model errors are saved with their question, which is tried again by the next run."""
    progress = load_progress(path)
    for row in rows:
        entry = progress.setdefault(row["id"], {})
        inputs = {"question": row["question"]}
        entry.pop("error", None)
        try:
            if "outputs" not in entry:
                entry["outputs"] = target(inputs)
                save_progress(path, progress)
            if "verdict" not in entry:
                entry["verdict"] = faithful(inputs, entry["outputs"])
        except LLMDailyQuotaError:
            raise
        except LLMError as exc:
            entry["error"] = str(exc)
        save_progress(path, progress)
        print(row["id"], entry.get("error") or "done", flush=True)
    return progress


def count_done(progress: dict[str, dict[str, Any]]) -> int:
    done = 0
    for entry in progress.values():
        if "verdict" in entry:
            done += 1
    return done


def result_row(row: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
    outputs = entry.get("outputs") or {}
    scores = {}
    if outputs:
        reference = {"expected_arxiv_ids": row["expected_arxiv_ids"]}
        for score in (retrieved, cited, abstained):
            result = score(outputs, reference)
            scores[result["key"]] = result["score"]
    for result in entry.get("verdict", {}).get("results", []):
        scores[result["key"]] = result["score"]
    cited_ids = []
    for source in outputs.get("sources", []):
        cited_ids.append(source["arxiv_id"])
    return {
        "id": row["id"],
        "question": row["question"],
        "expected_arxiv_ids": row["expected_arxiv_ids"],
        "error": entry.get("error"),
        "found": outputs.get("found"),
        "answer": outputs.get("answer"),
        "cited": cited_ids,
        "queries": outputs.get("queries"),
        "candidates": outputs.get("candidates"),
        "unknown_citations": outputs.get("unknown_citations"),
        "llm_calls": outputs.get("llm_calls"),
        "seconds": outputs.get("seconds"),
        "waited_seconds": outputs.get("waited_seconds"),
        "scores": scores,
    }


def upload(
    client: Any, questions: list[dict[str, Any]], results: list[dict[str, Any]], metadata: dict
) -> tuple[str, str]:
    """Send the saved results as one LangSmith experiment: (dataset, experiment)."""
    by_question = {}
    for row in results:
        by_question[row["question"]] = row

    def saved_answer(inputs: dict[str, Any]) -> dict[str, Any]:
        row = by_question[inputs["question"]]
        if row["error"]:
            raise LLMError(row["error"])
        outputs = {}
        for key, value in row.items():
            if key not in ("scores", "expected_arxiv_ids", "error"):
                outputs[key] = value
        return outputs

    def saved_scores(inputs: dict[str, Any]) -> dict[str, Any]:
        row = by_question[inputs["question"]]
        values = []
        for name in SCORES:
            if row["scores"].get(name) is not None:
                values.append({"key": name, "score": row["scores"][name]})
        if row["seconds"] is not None:
            values.append({"key": "seconds", "score": row["seconds"]})
        return {"results": values}

    name = ensure_dataset(client, questions)
    experiment = client.evaluate(
        saved_answer,
        data=name,
        evaluators=[saved_scores],
        experiment_prefix="ask",
        metadata=metadata,
        max_concurrency=0,
    )
    return name, experiment.experiment_name


def main(argv: list[str] | None = None) -> None:
    from langsmith import Client

    from paper_radar import api
    from paper_radar.rag import llm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)

    questions = read_questions(args.questions)
    answerer = llm.from_environment(max_wait_seconds=MAX_WAIT_SECONDS)
    judge = llm.from_environment(
        model_variable=JUDGE_VARIABLE,
        default_model=DEFAULT_JUDGE,
        max_wait_seconds=MAX_WAIT_SECONDS,
        default_reasoning=JUDGE_REASONING,
    )
    if judge.model == answerer.model:
        raise SystemExit(f"{JUDGE_VARIABLE} must differ from LLM_MODEL")
    compiled = api.default_graph(api.default_backend(), answerer)
    path = progress_path(questions, answerer.model, judge.model, PROGRESS_DIR)
    try:
        progress = run_questions(questions, make_target(compiled), make_faithful(judge), path)
    except LLMDailyQuotaError as exc:
        done = count_done(load_progress(path))
        print(f"{exc}: {done} of {len(questions)} questions done, saved in {path}")
        if exc.retry_after:
            print(f"The next request is possible in {math.ceil(exc.retry_after / 60)} minutes.")
        print("Run the same command later to continue. A question takes 3 to 5 requests.")
        raise SystemExit(QUOTA_EXIT_CODE) from exc

    rows = []
    for question in questions:
        rows.append(result_row(question, progress[question["id"]]))
    models = {"model": answerer.model, "judge": judge.model}
    dataset, experiment = upload(Client(), questions, rows, models)
    report = {
        "dataset": dataset,
        "experiment": experiment,
        **models,
        "summary": summarize(rows),
        "rows": rows,
    }
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["summary"], indent=2))
    if report["summary"]["errors"]:
        raise SystemExit("some questions failed: run the same command to try them again")


if __name__ == "__main__":
    main()
