"""Checks for the Step 8 error analysis: the statistics, the comparisons, the labels."""

import json

import pytest

from skylark_lora.analysis import (
    RUNS,
    TRAINED,
    build_summary,
    check_labels,
    count_matching,
    group_counts,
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
    assert set(summary["runs"]) == set(RUNS)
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


def test_charts_are_drawn(tmp_path):
    pytest.importorskip("matplotlib")
    from skylark_lora.analysis import draw_charts

    paths = draw_charts(build_summary(), tmp_path)
    assert [p.name for p in paths] == ["category_accuracy.png", "failure_groups.png"]
    assert all(p.stat().st_size > 10_000 for p in paths)
