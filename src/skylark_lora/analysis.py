"""Error analysis (Step 8): compare runs case by case and trace failures to the data.

    python -m skylark_lora.analysis            # print the report, write summary.json
    python -m skylark_lora.analysis --charts   # also draw the two slide charts

Every run is re-scored from its predictions file with the same scorer, so the
numbers here always match `scoring.py`. Nothing here needs a GPU.

What it computes:
- paired comparison: on the same 100 cases, which ones training fixed or broke;
- McNemar's exact test: could the fixed/broken split be luck?
- 95% confidence ranges (Wilson) for every score;
- slices: by category, and the cases that use held-out airports;
- failure groups: the human labels in results/analysis/failure_labels.json;
- training-data coverage: how often the phrasings behind each failure appear in
  the generated training data (counted by code, not by eye).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from math import comb, sqrt
from pathlib import Path
from statistics import median
from typing import Any

from skylark_lora.eval_set import load_eval_set
from skylark_lora.scoring import CaseResult, score_file

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
ANALYSIS_DIR = RESULTS / "analysis"
LABELS_PATH = ANALYSIS_DIR / "failure_labels.json"
AIRPORTS_PATH = Path(__file__).resolve().parent / "datagen" / "airports.json"

# Display name -> predictions file in results/.
RUNS = {
    "Qwen zero-shot": "qwen3-1.7b_zero_shot.jsonl",
    "Qwen few-shot": "qwen3-1.7b_few_shot.jsonl",
    "Qwen + LoRA r16": "qwen3-1.7b_lora_r16.jsonl",
    "OpenAI zero-shot": "openai_gpt-6.1-terra_zero_shot.jsonl",
    "OpenAI few-shot": "openai_gpt-6.1-terra_few_shot.jsonl",
    # Step 9 runs (included once their predictions exist):
    "LoRA r16, data v2": "qwen3-1.7b_lora_r16_v2.jsonl",
    "LoRA r16, 1,000 examples": "qwen3-1.7b_lora_r16_n1000.jsonl",
    "LoRA r4": "qwen3-1.7b_lora_r4.jsonl",
}
BASELINE, TRAINED, REFERENCE = "Qwen zero-shot", "Qwen + LoRA r16", "OpenAI zero-shot"
EXPERIMENTS = ["LoRA r16, data v2", "LoRA r16, 1,000 examples", "LoRA r4"]
FRESH_SET = ROOT / "data" / "eval" / "fresh_set.json"
FRESH_RESULTS = RESULTS / "fresh"

# Phrasings behind the failures, checked against the training data.
# (name, regular expression, which user message to search: "first" or "any")
COVERAGE_CHECKS = [
    ("'cheap' or 'expensive' in a first message", r"cheap|expensive", "first"),
    ("'cheap' or 'expensive' in any message", r"cheap|expensive", "any"),
    ("'my partner and I'", r"\bpartner and i\b", "any"),
    ("'N adults' (e.g. 'two adults')", r"\b(two|three|four|2|3|4) adults\b", "any"),
    ("'N seats' or 'N tickets'", r"\b(two|three|four|2|3|4) (seats|tickets)\b", "any"),
    (
        "starts with 'two of us' / 'we're two'",
        r"^(two of us|we're two|we are two)",
        "any",
    ),
    ("'there are N of us' (the template's way)", r"\bthere are \w+ of us\b", "any"),
]


# ---------- Statistics ----------


def wilson_interval(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence range for an accuracy, as fractions. Works well for small n."""
    if total == 0:
        return (0.0, 1.0)
    p = correct / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(fixed: int, broken: int) -> float:
    """Two-sided p-value: how likely a split this lopsided is if training changed nothing.

    Only cases that changed count. If training made no real difference, each
    changed case is equally likely to be a fix or a break (a fair coin).
    """
    n = fixed + broken
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(fixed, broken) + 1)) / 2**n
    return min(1.0, 2 * tail)


# ---------- Comparisons and slices ----------


def paired(before: list[CaseResult], after: list[CaseResult]) -> dict[str, Any]:
    """Case-by-case comparison of two runs on the same test cases."""
    a = {r.id: r.correct for r in before}
    b = {r.id: r.correct for r in after}
    if set(a) != set(b):
        raise ValueError("the two runs cover different test cases")
    groups: dict[str, list[str]] = {
        "both_right": [],
        "fixed": [],
        "broken": [],
        "both_wrong": [],
    }
    for case_id in sorted(a):
        key = {
            (True, True): "both_right",
            (False, True): "fixed",
            (True, False): "broken",
            (False, False): "both_wrong",
        }[(a[case_id], b[case_id])]
        groups[key].append(case_id)
    return {
        "counts": {key: len(ids) for key, ids in groups.items()},
        "ids": groups,
        "mcnemar_p": mcnemar_exact(len(groups["fixed"]), len(groups["broken"])),
    }


def held_out_airports() -> set[str]:
    return set(json.loads(AIRPORTS_PATH.read_text(encoding="utf-8"))["held_out"])


def held_out_case_ids() -> list[str]:
    """Test cases whose correct answer uses an airport never seen in training."""
    held = held_out_airports()
    ids = []
    for case in load_eval_set():
        args = case.expected["arguments"]
        if {args.get("origin"), args.get("destination")} & held:
            ids.append(case.id)
    return sorted(ids)


def slice_accuracy(results: list[CaseResult], ids: list[str]) -> dict[str, Any]:
    chosen = [r for r in results if r.id in set(ids)]
    correct = sum(r.correct for r in chosen)
    return {
        "correct": correct,
        "total": len(chosen),
        "wrong_ids": sorted(r.id for r in chosen if not r.correct),
    }


def median_latency_s(predictions_path: Path) -> float | None:
    values = []
    for line in predictions_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            latency = json.loads(line).get("latency_ms")
            if latency is not None:
                values.append(latency / 1000)
    return round(median(values), 2) if values else None


# ---------- Failure labels ----------


def load_labels(path: Path = LABELS_PATH) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    groups, labels = data["groups"], data["labels"]
    unknown = {
        case: lab["group"] for case, lab in labels.items() if lab["group"] not in groups
    }
    if unknown:
        raise ValueError(f"labels use unknown groups: {unknown}")
    return data


def check_labels(labels: dict[str, Any], failed_ids: list[str]) -> None:
    """Every failed case has exactly one label, and nothing else is labelled."""
    labelled = set(labels["labels"])
    missing = sorted(set(failed_ids) - labelled)
    extra = sorted(labelled - set(failed_ids))
    if missing or extra:
        raise ValueError(f"labels out of date: missing {missing}, not failures {extra}")


def group_progress(
    labels: dict[str, Any], results: list[CaseResult]
) -> list[dict[str, Any]]:
    """For another run: how many of each group's labelled failures it now gets right."""
    correct = {r.id: r.correct for r in results}
    out = []
    for group, description in labels["groups"].items():
        ids = sorted(c for c, lab in labels["labels"].items() if lab["group"] == group)
        if ids:
            out.append(
                {
                    "group": group,
                    "description": description,
                    "count": len(ids),
                    "now_right": sum(correct[c] for c in ids),
                }
            )
    return out


def group_counts(labels: dict[str, Any]) -> list[tuple[str, int]]:
    counts = Counter(lab["group"] for lab in labels["labels"].values())
    return [(group, counts[group]) for group in labels["groups"] if counts[group]]


# ---------- Training-data coverage ----------


def _user_messages(example: dict[str, Any]) -> list[str]:
    return [m["content"] for m in example["messages"] if m["role"] == "user"]


def count_matching(
    examples: list[dict[str, Any]], pattern: str, where: str = "any"
) -> dict[str, Any]:
    """How many examples have a user message matching `pattern` (case-insensitive).

    where="first": only the conversation's first user message.
    Returns the count and how those examples' correct answers are spread.
    """
    regex = re.compile(pattern, re.IGNORECASE)
    hits = []
    for example in examples:
        messages = _user_messages(example)
        searched = messages[:1] if where == "first" else messages
        if any(regex.search(m) for m in searched):
            hits.append(example)
    return {
        "count": len(hits),
        "answers": dict(Counter(e["expected"]["name"] for e in hits).most_common()),
    }


TRAVELLERS = re.compile(
    r"\b(\d|two|three|four|five|six|seven|eight|nine)\s+"
    r"(adults|seats|tickets|people|passengers|travell?ers)\b"
    r"|\bof us\b|\bmy \w+ and i\b|\bme and my\b|\bparty of\b",
    re.IGNORECASE,
)


def travellers_coverage(examples: list[dict[str, Any]]) -> dict[str, int]:
    """How the number of travellers is phrased in searches that state it.

    "early" = the phrase starts in the first third of the message, woven into the
    sentence ("We're two adults heading from ..."); otherwise it is tacked on
    after the route and date ("... on Jul 9, for 2 adults, economy").
    """
    searches = [e for e in examples if e["expected"]["name"] == "search_flights"]
    with_adults = [e for e in searches if "adults" in e["expected"]["arguments"]]
    early = 0
    for example in with_adults:
        message = _user_messages(example)[-1]
        match = TRAVELLERS.search(message)
        if match and match.start() < len(message) / 3:
            early += 1
    return {
        "searches": len(searches),
        "with_adults": len(with_adults),
        "stated_early_in_the_sentence": early,
    }


def travellers_in_test(results: list[CaseResult]) -> dict[str, dict[str, int]]:
    """Test cases that state a number of travellers: early vs late phrasing, and how many passed."""
    correct = {r.id: r.correct for r in results}
    out = {"early": {"cases": 0, "correct": 0}, "late": {"cases": 0, "correct": 0}}
    for case in load_eval_set():
        if not case.expected["arguments"].get("adults"):
            continue
        message = [m.content for m in case.messages if m.role == "user"][-1]
        match = TRAVELLERS.search(message)
        key = "early" if match and match.start() < len(message) / 3 else "late"
        out[key]["cases"] += 1
        out[key]["correct"] += correct[case.id]
    return out


def held_out_in_training(examples: list[dict[str, Any]]) -> int:
    """Should be 0: held-out airport codes must never appear in training answers."""
    held = held_out_airports()
    return sum(
        bool(set(json.dumps(e["expected"]).replace('"', " ").split()) & held)
        for e in examples
    )


def training_examples(version: str = "v1") -> list[dict[str, Any]]:
    """The exact 4,000 training examples (rebuilt from seed 6366, as in build.py)."""
    from skylark_lora.datagen.build import exam_user_messages, generate

    examples, _ = generate(4000, 6366, "train", exam_user_messages(), set(), version)
    return examples


def coverage(
    examples: list[dict[str, Any]], results: list[CaseResult]
) -> dict[str, Any]:
    return {
        "examples": len(examples),
        "travellers": travellers_coverage(examples),
        "travellers_in_test": travellers_in_test(results),
        "held_out_codes_in_answers": held_out_in_training(examples),
        "phrasings": [
            {"check": name, "where": where, **count_matching(examples, pattern, where)}
            for name, pattern, where in COVERAGE_CHECKS
        ],
    }


def fresh_summary(
    fresh_set: Path = FRESH_SET, fresh_results: Path = FRESH_RESULTS
) -> dict[str, Any] | None:
    """Scores on the fresh hand-written cases (Step 9), if the set and any runs exist."""
    if not fresh_set.exists():
        return None
    from skylark_lora.datagen.build import normalize
    from skylark_lora.eval_set import load_eval_set

    cases = load_eval_set(fresh_set)
    messages = {
        normalize(m.content) for c in cases for m in c.messages if m.role == "user"
    }
    overlap = {}
    for version in ("v1", "v2"):
        train = training_examples(version)
        seen = {
            normalize(m["content"])
            for e in train
            for m in e["messages"]
            if m["role"] == "user"
        }
        overlap[version] = len(messages & seen)
    runs, scored = {}, {}
    for name, filename in RUNS.items():
        path = fresh_results / filename
        if path.exists():
            results, summary = score_file(path, fresh_set)
            scored[name] = results
            low, high = wilson_interval(sum(r.correct for r in results), len(results))
            runs[name] = {
                "accuracy": summary["accuracy"],
                "range_95": [round(low, 3), round(high, 3)],
                "over_calling": summary["over_calling"],
            }
    comparisons = {
        name: paired(scored[TRAINED], scored[name])
        for name in EXPERIMENTS
        if TRAINED in scored and name in scored
    }
    return {
        "cases": len(cases),
        "user_messages_also_in_training": overlap,
        "runs": runs,
        "vs_first_adapter": comparisons,
    }


# ---------- The report ----------


def build_summary(
    results_dir: Path = RESULTS, labels_path: Path = LABELS_PATH
) -> dict[str, Any]:
    runs = {}
    scored: dict[str, list[CaseResult]] = {}
    for name, filename in RUNS.items():
        path = results_dir / filename
        if not path.exists():
            continue
        results, summary = score_file(path)
        scored[name] = results
        correct = sum(r.correct for r in results)
        low, high = wilson_interval(correct, len(results))
        runs[name] = {
            "accuracy": summary["accuracy"],
            "range_95": [round(low, 3), round(high, 3)],
            "over_calling": summary["over_calling"],
            "under_calling": summary["under_calling"],
            "by_category": summary["by_category"],
            "errors": summary["errors"],
            "median_latency_s": median_latency_s(path),
        }

    held = held_out_case_ids()
    comparison = paired(scored[BASELINE], scored[TRAINED])
    failed = [r.id for r in scored[TRAINED] if not r.correct]
    labels = load_labels(labels_path)
    check_labels(labels, failed)

    experiments = {
        name: {
            **paired(scored[TRAINED], scored[name]),
            "labelled_failures": group_progress(labels, scored[name]),
        }
        for name in EXPERIMENTS
        if name in scored
    }
    summary = {
        "runs": runs,
        "training_effect": {
            "before": BASELINE,
            "after": TRAINED,
            **comparison,
        },
        "trained_vs_reference": paired(scored[TRAINED], scored[REFERENCE]),
        "held_out_airports": {
            name: slice_accuracy(results, held) for name, results in scored.items()
        },
        "failure_groups": [
            {
                "group": group,
                "description": labels["groups"][group],
                "count": count,
                "ids": sorted(
                    c for c, lab in labels["labels"].items() if lab["group"] == group
                ),
            }
            for group, count in group_counts(labels)
        ],
        "training_data": coverage(training_examples("v1"), scored[TRAINED]),
        "training_data_v2": coverage(training_examples("v2"), scored[TRAINED]),
        "experiments": experiments,
    }
    fresh = fresh_summary()
    if fresh is not None:
        summary["fresh"] = fresh
    return summary


def format_report(summary: dict[str, Any]) -> str:
    lines = ["Scores (95% range)"]
    for name, run in summary["runs"].items():
        low, high = run["range_95"]
        lines.append(
            f"  {name:<26} {run['accuracy']:.0%}  ({low:.0%}-{high:.0%})  "
            f"over-calling {run['over_calling']:.0%}"
        )
    effect = summary["training_effect"]
    counts = effect["counts"]
    lines += [
        "",
        f"Training effect ({effect['before']} -> {effect['after']})",
        (
            f"  fixed {counts['fixed']}, broken {counts['broken']}, "
            f"still wrong {counts['both_wrong']}, stayed right {counts['both_right']}"
        ),
        f"  McNemar p = {effect['mcnemar_p']:.2g}",
        f"  broken: {', '.join(effect['ids']['broken'])}",
        "",
        "Held-out airports (never in training)",
    ]
    for name, part in summary["held_out_airports"].items():
        lines.append(f"  {name:<26} {part['correct']}/{part['total']}")
    lines += ["", "Failure groups (Qwen + LoRA r16)"]
    for group in summary["failure_groups"]:
        lines.append(f"  {group['count']:>2}  {group['description']}")
    data = summary["training_data"]
    travellers = data["travellers"]
    lines += [
        "",
        f"Training data ({data['examples']} examples)",
        (
            f"  searches stating the number of travellers: "
            f"{travellers['with_adults']} of {travellers['searches']} "
            f"({travellers['stated_early_in_the_sentence']} woven into the start of the sentence)"
        ),
        f"  held-out airport codes in answers: {data['held_out_codes_in_answers']}",
    ]
    test = data["travellers_in_test"]
    lines.append(
        f"  test cases stating travellers: early in the sentence {test['early']['cases']} "
        f"(LoRA correct {test['early']['correct']}), late {test['late']['cases']} "
        f"(LoRA correct {test['late']['correct']})"
    )
    for check in data["phrasings"]:
        lines.append(f"  {check['count']:>4}  {check['check']}")

    v2 = summary["training_data_v2"]
    lines += [
        "",
        f"Training data v2 ({v2['examples']} examples)",
        (
            f"  searches stating the number of travellers: "
            f"{v2['travellers']['with_adults']} of {v2['travellers']['searches']} "
            f"({v2['travellers']['stated_early_in_the_sentence']} at the start of the sentence)"
        ),
        f"  held-out airport codes in answers: {v2['held_out_codes_in_answers']}",
    ]
    for check in v2["phrasings"]:
        lines.append(f"  {check['count']:>4}  {check['check']}")

    for name, experiment in summary["experiments"].items():
        counts = experiment["counts"]
        lines += [
            "",
            f"{name} vs {TRAINED}",
            (
                f"  accuracy {summary['runs'][name]['accuracy']:.0%} "
                f"(vs {summary['runs'][TRAINED]['accuracy']:.0%}); "
                f"fixed {counts['fixed']}, broken {counts['broken']}, "
                f"McNemar p = {experiment['mcnemar_p']:.2g}"
            ),
        ]
        if experiment["ids"]["broken"]:
            lines.append(f"  broken: {', '.join(experiment['ids']['broken'])}")
        for group in experiment["labelled_failures"]:
            lines.append(
                f"  {group['now_right']}/{group['count']} now right  {group['description']}"
            )

    fresh = summary.get("fresh")
    if fresh:
        overlap = fresh["user_messages_also_in_training"]
        lines += [
            "",
            f"Fresh hand-written cases ({fresh['cases']})",
            f"  messages also in training data: v1 {overlap['v1']}, v2 {overlap['v2']}",
        ]
        for name, run in fresh["runs"].items():
            low, high = run["range_95"]
            lines.append(f"  {name:<26} {run['accuracy']:.0%}  ({low:.0%}-{high:.0%})")
        for name, comparison in fresh["vs_first_adapter"].items():
            counts = comparison["counts"]
            lines.append(
                f"  {name} vs {TRAINED}: fixed {counts['fixed']}, broken {counts['broken']}, "
                f"McNemar p = {comparison['mcnemar_p']:.2g}"
            )
    return "\n".join(lines)


# ---------- Charts for the slides ----------

TEXT, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
COLORS = {BASELINE: "#b8b8b8", TRAINED: "#257de0", REFERENCE: "#f47230"}


def _style(ax: Any) -> None:
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def draw_charts(summary: dict[str, Any], out_dir: Path = ANALYSIS_DIR) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    runs = summary["runs"]
    shown = [BASELINE, TRAINED, REFERENCE]
    categories = list(runs[TRAINED]["by_category"])
    improved = sum(
        runs[TRAINED]["by_category"][c] > runs[BASELINE]["by_category"][c]
        for c in categories
    )

    # 1. Accuracy by category, three runs side by side.
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    height = 0.26
    for i, name in enumerate(shown):
        ys = [k + (i - 1) * height for k in range(len(categories))]
        values = [100 * runs[name]["by_category"][c] for c in categories]
        ax.barh(
            ys,
            values,
            height=height * 0.92,
            color=COLORS[name],
            label=f"{name} ({runs[name]['accuracy']:.0%})",
        )
        for y, value in zip(ys, values):
            if value == 0:
                ax.text(1, y, "0%", va="center", color=MUTED, fontsize=8)
    ax.set_yticks(
        range(len(categories)), [c.replace("_", " ") for c in categories], color=TEXT
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Correct (% of cases in the category)", color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    ax.set_title(
        f"LoRA raised {improved} of {len(categories)} categories; clarify stays furthest from OpenAI",
        loc="left",
        color=TEXT,
        fontsize=12,
        pad=30,
    )
    ax.legend(
        frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3,
        labelcolor=TEXT, fontsize=9, borderaxespad=0.2,
    )  # fmt: skip
    fig.tight_layout()
    category_path = out_dir / "category_accuracy.png"
    fig.savefig(category_path)
    plt.close(fig)

    # 2. The failure groups.
    groups = sorted(summary["failure_groups"], key=lambda g: g["count"])
    total = sum(g["count"] for g in groups)
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=150)
    ax.barh(
        [g["description"] for g in groups],
        [g["count"] for g in groups],
        color=COLORS[TRAINED],
        height=0.6,
    )
    for k, group in enumerate(groups):
        ax.text(
            group["count"] + 0.08,
            k,
            str(group["count"]),
            va="center",
            color=TEXT,
            fontsize=10,
        )
    ax.tick_params(axis="y", labelcolor=TEXT)
    ax.set_xticks([])
    _style(ax)
    ax.spines["bottom"].set_visible(False)
    ax.set_title(
        f"Where the trained model's {total} failures come from",
        loc="left",
        color=TEXT,
        fontsize=12,
    )
    fig.tight_layout()
    groups_path = out_dir / "failure_groups.png"
    fig.savefig(groups_path)
    plt.close(fig)

    # 3. Every run's accuracy with its 95% range.
    names = list(runs)
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(names) + 1.6), dpi=150)
    for k, name in enumerate(names):
        accuracy = 100 * runs[name]["accuracy"]
        low, high = (100 * v for v in runs[name]["range_95"])
        color = (
            COLORS[REFERENCE]
            if name.startswith("OpenAI")
            else COLORS[TRAINED]
            if "LoRA" in name
            else COLORS[BASELINE]
        )
        ax.plot([low, high], [k, k], color=MUTED, linewidth=1.5, solid_capstyle="butt")
        ax.plot([accuracy], [k], "o", color=color, markersize=8)
        ax.text(high + 1.5, k, f"{accuracy:.0f}%", va="center", color=TEXT, fontsize=9)
    ax.set_yticks(range(len(names)), names, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Accuracy on the 100 test cases (line: 95% range)", color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    ax.set_title(
        "Every run on the same exam, with its uncertainty",
        loc="left",
        color=TEXT,
        fontsize=12,
    )
    fig.tight_layout()
    runs_path = out_dir / "runs_accuracy.png"
    fig.savefig(runs_path)
    plt.close(fig)
    return [category_path, groups_path, runs_path]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Step 8 error analysis.")
    parser.add_argument(
        "--charts", action="store_true", help="also draw the slide charts"
    )
    args = parser.parse_args(argv)

    summary = build_summary()
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    (ANALYSIS_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(format_report(summary))
    if args.charts:
        for path in draw_charts(summary):
            print(f"chart: {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
