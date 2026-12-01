import json

import pytest

from paper_radar.finetune import final_choice


def scores(a2, a):
    return {
        "step": 189,
        "a2": {"ids": ["x", "y", "z"], "ndcg@10": a2, "recall@100": [1.0, 1.0, 1.0]},
        "a": {"ids": ["u", "v", "w"], "ndcg@10": a, "recall@100": [1.0, 0.0, 1.0]},
    }


def test_new_model_replaces_when_better_on_a2_and_not_worse_on_a():
    current = scores([0.5, 0.5, 0.5], [0.4, 0.4, 0.4])
    better = scores([0.6, 0.5, 0.6], [0.4, 0.4, 0.4])
    assert final_choice.decide(final_choice.compare(current, better)) is True
    same_a2 = scores([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    assert final_choice.decide(final_choice.compare(current, same_a2)) is False
    worse_a = scores([0.6, 0.6, 0.6], [0.1, 0.1, 0.1])
    assert final_choice.decide(final_choice.compare(current, worse_a)) is False


def test_compare_refuses_other_queries():
    current = scores([0.5, 0.5, 0.5], [0.4, 0.4, 0.4])
    other = scores([0.5, 0.5, 0.5], [0.4, 0.4, 0.4])
    other["a"]["ids"] = ["u", "v", "q"]
    with pytest.raises(ValueError, match="ids differ"):
        final_choice.compare(current, other)


def test_base_check_tolerates_float_noise_only():
    pilot_base = scores([0.5, 0.5, 0.5], [0.4, 0.4, 0.4])
    close = scores([0.5, 0.5, 0.5009], [0.4, 0.4, 0.4])
    found = final_choice.base_check(pilot_base, close)
    assert found["a2"]["queries_changed"] == 1
    assert found["a2"]["within_tolerance"] is True
    far = scores([0.5, 0.5, 0.6], [0.4, 0.4, 0.4])
    assert final_choice.base_check(pilot_base, far)["a2"]["within_tolerance"] is False


def test_main_writes_the_decision(tmp_path):
    current_dir = tmp_path / "current"
    new_dir = tmp_path / "new"
    for directory, best in (
        (current_dir, scores([0.5, 0.5, 0.5], [0.4, 0.4, 0.4])),
        (new_dir, scores([0.6, 0.6, 0.5], [0.4, 0.4, 0.4])),
    ):
        directory.mkdir()
        base = scores([0.3, 0.3, 0.3], [0.2, 0.2, 0.2])
        base["step"] = 0
        (directory / final_choice.BASE_SCORES).write_text(json.dumps(base), encoding="utf-8")
        (directory / final_choice.BEST_SCORES).write_text(json.dumps(best), encoding="utf-8")
    report = tmp_path / "choice.json"
    final_choice.main(
        ["--current-dir", str(current_dir), "--new-dir", str(new_dir), "--report", str(report)]
    )
    written = json.loads(report.read_text(encoding="utf-8"))
    assert written["replaces_current"] is True
    assert written["comparison"]["a2"]["ndcg@10"]["difference"]["delta"] > 0
