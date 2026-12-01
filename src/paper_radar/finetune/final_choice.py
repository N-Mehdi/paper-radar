"""Rule of the last run (7d): does the new model replace the current one?

The current model is the retained checkpoint of the source 2 pilot (step 189). With d the
paired difference new minus current (nDCG@10, 95% bootstrap interval over queries), the new
model replaces it if d is positive on A2 and its interval on A is not entirely below 0. The
rule was written before the run. Step 0 of the new run must give back the base scores of the
pilot: same queries, same base model. The candidate documents are the same, but the C papers
are no longer encoded, so float16 batches differ and the check allows BASE_TOLERANCE on the
mean nDCG@10.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from paper_radar.eval import metrics

SETS = ("a2", "a")
METRICS = ("ndcg@10", "recall@100")
CURRENT_DIR = Path("data/train_pilot_source2/train_pilot/source2")
NEW_DIR = Path("data/train_final/train_pilot/final")
REPORT = Path("reports/final_choice.json")
BASE_SCORES = "base_scores.json"
BASE_TOLERANCE = 0.001
BEST_SCORES = "best_scores.json"


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def base_check(pilot_base: dict[str, Any], new_base: dict[str, Any]) -> dict[str, Any]:
    """Step 0 of both runs on A2 and A: mean nDCG@10 of each and the queries that differ."""
    found: dict[str, Any] = {}
    for name in SETS:
        if pilot_base[name]["ids"] != new_base[name]["ids"]:
            raise ValueError(f"set {name}: query ids differ")
        changed = 0
        for first, second in zip(
            pilot_base[name]["ndcg@10"], new_base[name]["ndcg@10"], strict=True
        ):
            changed += first != second
        pilot_mean = metrics.mean(pilot_base[name]["ndcg@10"])
        new_mean = metrics.mean(new_base[name]["ndcg@10"])
        found[name] = {
            "pilot": round(pilot_mean, 5),
            "new_run": round(new_mean, 5),
            "queries_changed": changed,
            "within_tolerance": abs(pilot_mean - new_mean) <= BASE_TOLERANCE,
        }
    return found


def compare(current: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Means and paired differences new minus current on A2 and A."""
    result: dict[str, Any] = {}
    for name in SETS:
        if current[name]["ids"] != new[name]["ids"]:
            raise ValueError(f"set {name}: query ids differ")
        result[name] = {"queries": len(current[name]["ids"])}
        for metric in METRICS:
            result[name][metric] = {
                "current": round(metrics.mean(current[name][metric]), 5),
                "new": round(metrics.mean(new[name][metric]), 5),
                "difference": metrics.paired_bootstrap(current[name][metric], new[name][metric]),
            }
    return result


def decide(comparison: dict[str, Any]) -> bool:
    """True when the new model replaces the current one."""
    a2 = comparison["a2"]["ndcg@10"]["difference"]
    a = comparison["a"]["ndcg@10"]["difference"]
    return a2["delta"] > 0 and not a["ci_high"] < 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Apply the rule of the last run.")
    parser.add_argument("--current-dir", type=Path, default=CURRENT_DIR)
    parser.add_argument("--new-dir", type=Path, default=NEW_DIR)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)
    base = base_check(read(args.current_dir / BASE_SCORES), read(args.new_dir / BASE_SCORES))
    for name in SETS:
        if not base[name]["within_tolerance"]:
            raise SystemExit(f"step 0 of the new run differs from the base of the pilot on {name}")
    current = read(args.current_dir / BEST_SCORES)
    new = read(args.new_dir / BEST_SCORES)
    comparison = compare(current, new)
    report = {
        "current": {"run": "source2", "step": current["step"]},
        "new": {"run": "final", "step": new["step"]},
        "base_check": base,
        "bootstrap": "paired, 2000 resamples of queries, seed 0, 95% percentile interval",
        "comparison": comparison,
        "replaces_current": decide(comparison),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
