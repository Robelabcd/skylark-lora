"""Checks for the Step 8 error analysis: the statistics, the comparisons, the labels."""

import json
from pathlib import Path

import pytest

from skylark_lora.analysis import (
    EXPERIMENTS,
    RESULTS,
    RUNS,
    TRAINED,
    build_summary,
    check_labels,
    count_matching,
    fresh_summary,
    group_counts,
    group_progress,
    held_out_case_ids,
    load_labels,
    mcnemar_exact,
    paired,
    slice_accuracy,
    travellers_coverage,
    wilson_interval,
)
from skylark_lora.scoring import CaseResult


def result(case_id: str, correct: bool) -> CaseResult:
    return CaseResult(
        id=case_id,
        category="simple_search",
        expected_name="search_flights",
        predicted_name="search_flights",
        format_ok=True,
        valid=True,
        correct_action=True,
        correct=correct,
        error_type=None if correct else "wrong_arguments",
    )


def example(user: str, name: str = "search_flights", **arguments) -> dict:
    return {
        "messages": [{"role": "user", "content": user}],
        "expected": {"name": name, "arguments": arguments},
    }


# ---------- Statistics ----------


def test_wilson_interval_known_values():
    low, high = wilson_interval(81, 100)
    assert (round(low, 3), round(high, 3)) == (0.722, 0.875)
    low, high = wilson_interval(41, 100)
    assert (round(low, 3), round(high, 3)) == (0.319, 0.508)


def test_wilson_interval_stays_inside_0_and_1():
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(44, 4) == pytest.approx(1.51e-9, rel=0.01)
    assert mcnemar_exact(7, 3) == pytest.approx(0.34375)
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 0) == 1.0


def test_mcnemar_is_symmetric():
    assert mcnemar_exact(10, 2) == mcnemar_exact(2, 10)


# ---------- Comparisons and slices ----------


def test_paired_counts_every_case_once():
    before = [
        result("a", True),
        result("b", True),
        result("c", False),
        result("d", False),
    ]
    after = [
        result("a", True),
        result("b", False),
        result("c", True),
        result("d", False),
    ]
    comparison = paired(before, after)
    assert comparison["counts"] == {
        "both_right": 1,
        "fixed": 1,
        "broken": 1,
        "both_wrong": 1,
    }
    assert comparison["ids"]["fixed"] == ["c"]
    assert comparison["ids"]["broken"] == ["b"]


def test_paired_needs_the_same_cases():
    with pytest.raises(ValueError):
        paired([result("a", True)], [result("b", True)])


def test_held_out_cases_are_the_nine_unseen_airport_cases():
    ids = held_out_case_ids()
    assert len(ids) == 9
    assert "search_options-012" in ids and "simple_search-015" in ids


def test_slice_accuracy():
    results = [result("a", True), result("b", False), result("c", True)]
    part = slice_accuracy(results, ["a", "b"])
    assert (part["correct"], part["total"], part["wrong_ids"]) == (1, 2, ["b"])


# ---------- Labels ----------


def test_labels_cover_exactly_the_failures(tmp_path):
    path = tmp_path / "labels.json"
    path.write_text(
        json.dumps(
            {
                "groups": {"g1": "Group one", "g2": "Group two"},
                "labels": {
                    "a": {"group": "g1"},
                    "b": {"group": "g1"},
                    "c": {"group": "g2"},
                },
            }
        )
    )
    labels = load_labels(path)
    check_labels(labels, ["a", "b", "c"])
    assert group_counts(labels) == [("g1", 2), ("g2", 1)]
    with pytest.raises(ValueError, match="missing"):
        check_labels(labels, ["a", "b", "c", "d"])
    with pytest.raises(ValueError, match="not failures"):
        check_labels(labels, ["a", "b"])


def test_labels_must_use_known_groups(tmp_path):
    path = tmp_path / "labels.json"
    path.write_text(
        json.dumps({"groups": {"g1": "One"}, "labels": {"a": {"group": "nope"}}})
    )
    with pytest.raises(ValueError, match="unknown groups"):
        load_labels(path)


# ---------- Training-data coverage ----------


def test_count_matching_first_vs_any_message():
    two_turns = {
        "messages": [
            {"role": "user", "content": "Atlanta to Miami Dec 3"},
            {"role": "assistant", "tool_call": {}},
            {"role": "user", "content": "Book the cheapest one"},
        ],
        "expected": {"name": "clarify", "arguments": {}},
    }
    first_turn = example("Cheapest flight Boston to Denver Jan 4")
    examples = [two_turns, first_turn]
    assert count_matching(examples, r"cheap", "any")["count"] == 2
    first = count_matching(examples, r"cheap", "first")
    assert first == {"count": 1, "answers": {"search_flights": 1}}


def test_travellers_early_vs_late_phrasing():
    examples = [
        example("We're two adults going from Newark to Miami on Dec 19", adults=2),
        example("Newark to Miami on Dec 19, nonstop, for 2 adults", adults=2),
        example("Newark to Miami on Dec 19"),
        example("hi", name="list_bookings"),
    ]
    assert travellers_coverage(examples) == {
        "searches": 3,
        "with_adults": 2,
        "stated_early_in_the_sentence": 1,
    }


# ---------- The real results (regression checks) ----------


def test_summary_matches_the_committed_results():
    summary = build_summary()
    assert list(summary["runs"])[:5] == list(RUNS)[:5]
    assert set(summary["experiments"]) <= set(EXPERIMENTS)
    assert summary["runs"][TRAINED]["accuracy"] == 0.81
    effect = summary["training_effect"]
    assert effect["counts"] == {
        "both_right": 37,
        "fixed": 44,
        "broken": 4,
        "both_wrong": 15,
    }
    assert summary["held_out_airports"][TRAINED]["correct"] == 6
    assert sum(g["count"] for g in summary["failure_groups"]) == 19
    data = summary["training_data"]
    assert data["examples"] == 4000
    assert data["held_out_codes_in_answers"] == 0
    assert data["travellers"]["stated_early_in_the_sentence"] == 0
    v2 = summary["training_data_v2"]
    assert v2["travellers"]["stated_early_in_the_sentence"] > 150
    assert v2["held_out_codes_in_answers"] == 0


def test_charts_are_drawn(tmp_path):
    pytest.importorskip("matplotlib")
    from skylark_lora.analysis import draw_charts

    paths = draw_charts(build_summary(), tmp_path)
    assert [p.name for p in paths] == [
        "category_accuracy.png",
        "failure_groups.png",
        "runs_accuracy.png",
    ]
    assert all(p.stat().st_size > 10_000 for p in paths)


# ---------- Step 9: experiments and fresh cases ----------


def test_group_progress_counts_labelled_failures_now_right():
    labels = {
        "groups": {"g1": "One", "g2": "Two"},
        "labels": {"a": {"group": "g1"}, "b": {"group": "g1"}, "c": {"group": "g2"}},
    }
    results = [result("a", True), result("b", False), result("c", True)]
    assert group_progress(labels, results) == [
        {"group": "g1", "description": "One", "count": 2, "now_right": 1},
        {"group": "g2", "description": "Two", "count": 1, "now_right": 1},
    ]


def test_a_new_run_is_compared_with_the_first_adapter(tmp_path):
    for name in list(RUNS.values())[:5]:
        (tmp_path / name).write_text((RESULTS / name).read_text())
    same_answers = (RESULTS / RUNS[TRAINED]).read_text()
    (tmp_path / RUNS["LoRA r16, data v2"]).write_text(same_answers)
    summary = build_summary(results_dir=tmp_path)
    experiment = summary["experiments"]["LoRA r16, data v2"]
    assert experiment["counts"]["fixed"] == 0 and experiment["counts"]["broken"] == 0
    assert experiment["mcnemar_p"] == 1.0
    assert sum(g["now_right"] for g in experiment["labelled_failures"]) == 0
    assert sum(g["count"] for g in experiment["labelled_failures"]) == 19


def test_fresh_summary(tmp_path):
    test_cases = json.loads(
        (RESULTS.parent / "data" / "eval" / "test_set.json").read_text()
    )
    fresh = []
    for i, case in enumerate(test_cases[:2]):
        fresh.append({**case, "id": f"{case['category']}-{101 + i}"})
    fresh_path = tmp_path / "fresh_set.json"
    fresh_path.write_text(json.dumps(fresh))
    assert fresh_summary(tmp_path / "missing.json", tmp_path) is None

    answers = [json.dumps(case["expected"]) for case in fresh]
    right = "\n".join(
        json.dumps({"id": c["id"], "output": a}) for c, a in zip(fresh, answers)
    )
    wrong = "\n".join(json.dumps({"id": c["id"], "output": "no"}) for c in fresh)
    (tmp_path / RUNS[TRAINED]).write_text(wrong + "\n")
    (tmp_path / RUNS["LoRA r16, data v2"]).write_text(right + "\n")
    summary = fresh_summary(fresh_path, tmp_path)
    assert summary["cases"] == 2
    assert summary["user_messages_also_in_training"] == {"v1": 0, "v2": 0}
    assert summary["runs"][TRAINED]["accuracy"] == 0.0
    assert summary["runs"]["LoRA r16, data v2"]["accuracy"] == 1.0
    assert summary["vs_first_adapter"]["LoRA r16, data v2"]["counts"]["fixed"] == 2


def test_data_v2_result_is_recorded():
    """Step 9 run 1: the committed data v2 answers and their comparison."""
    summary = build_summary()
    v2 = summary["experiments"]["LoRA r16, data v2"]
    assert summary["runs"]["LoRA r16, data v2"]["accuracy"] == 0.91
    assert (v2["counts"]["fixed"], v2["counts"]["broken"]) == (14, 4)
    fixed = {g["group"]: g["now_right"] for g in v2["labelled_failures"]}
    assert fixed["travellers_dropped"] == 4 and fixed["unseen_airport"] == 0


def test_data_size_result_is_recorded():
    """Step 9 run 2: 1,000 examples instead of 4,000."""
    summary = build_summary()
    run = summary["experiments"]["LoRA r16, 1,000 examples"]
    assert summary["runs"]["LoRA r16, 1,000 examples"]["accuracy"] == 0.74
    assert (run["counts"]["fixed"], run["counts"]["broken"]) == (3, 10)
    assert round(run["mcnemar_p"], 3) == 0.092


def test_rank4_result_is_recorded():
    """Step 9 run 3: rank 4 instead of 16, all 4,000 v1 examples."""
    summary = build_summary()
    run = summary["experiments"]["LoRA r4"]
    assert summary["runs"]["LoRA r4"]["accuracy"] == 0.85
    assert (run["counts"]["fixed"], run["counts"]["broken"]) == (5, 1)
    config = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "results"
            / "training"
            / "lora-r4_run_config.json"
        ).read_text()
    )
    assert config["summary"]["trainable_parameters"] == 1_605_632


def test_fresh_result_is_recorded():
    """Step 9: every model on the 30 fresh hand-written cases."""
    fresh = build_summary()["fresh"]
    assert fresh["cases"] == 30
    accuracy = {name: run["accuracy"] for name, run in fresh["runs"].items()}
    assert accuracy["Qwen zero-shot"] == 0.2667
    assert accuracy["Qwen + LoRA r16"] == 0.8
    assert accuracy["LoRA r16, data v2"] == 0.8333
    assert accuracy["OpenAI zero-shot"] == 1.0
    v2 = fresh["vs_first_adapter"]["LoRA r16, data v2"]
    assert v2["ids"]["fixed"] == ["search_options-103"] and v2["ids"]["broken"] == []
