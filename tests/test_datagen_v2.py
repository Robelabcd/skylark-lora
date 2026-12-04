"""Checks for data v2 (Step 9): v1 is unchanged, and v2 fills the gaps Step 8 found."""

import hashlib
import json
import random
import re
from collections import Counter

import pytest

from skylark_lora.analysis import (
    count_matching,
    held_out_in_training,
    travellers_coverage,
)
from skylark_lora.datagen import scenarios_v2
from skylark_lora.datagen.build import exam_user_messages, generate, main, normalize
from skylark_lora.datagen.scenarios_v2 import (
    SOLO_FIRST,
    clarify_v2_case,
    price_search,
    travellers_search,
)

# Fingerprints of the exact v1 data that trained the first adapter (Step 7).
V1_TRAIN_SHA256 = "c7cd58ae0014b15948a2bbd072925d95d1c10eab16bb4ff9cc0133cd4ba79d89"
V1_DEV_SHA256 = "e50a09a4881463050362a67f88bef6ac40f4ea377c85a688be5eb7cae30c2020"
PRICE_WORDS = r"cheap|expensive|pricey|budget|affordable|lowest fare|best price"


def fingerprint(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def build(version: str) -> tuple[list[dict], list[dict]]:
    forbidden, seen = exam_user_messages(), set()
    train, _ = generate(4000, 6366, "train", forbidden, seen, version)
    dev, _ = generate(400, 6367, "dev", forbidden, seen, version)
    return train, dev


@pytest.fixture(scope="module")
def v2():
    return build("v2")


def test_v1_is_exactly_the_data_the_first_adapter_was_trained_on():
    train, dev = build("v1")
    assert fingerprint(train) == V1_TRAIN_SHA256
    assert fingerprint(dev) == V1_DEV_SHA256


def test_v2_keeps_the_size_and_category_mix(v2):
    train, dev = v2
    v1_train, _ = build("v1")
    assert len(train) == 4000 and len(dev) == 400
    assert Counter(e["category"] for e in train) == Counter(
        e["category"] for e in v1_train
    )


def test_v2_states_travellers_early_in_the_sentence(v2):
    coverage = travellers_coverage(v2[0])
    assert coverage["with_adults"] / coverage["searches"] > 0.2
    assert coverage["stated_early_in_the_sentence"] > 150


def test_v2_puts_price_words_in_first_messages(v2):
    first = count_matching(v2[0], PRICE_WORDS, "first")
    assert first["count"] > 150
    assert set(first["answers"]) == {"search_flights", "clarify"}


def test_v2_never_uses_test_sentences_or_held_out_airports(v2):
    exam = exam_user_messages()
    for example in v2[0] + v2[1]:
        for message in example["messages"]:
            if message["role"] == "user":
                assert normalize(message["content"]) not in exam
    assert held_out_in_training(v2[0] + v2[1]) == 0


def test_solo_travellers_get_no_adults_and_pairs_get_two():
    solo = [re.escape(t.split("{o}")[0]) for t in SOLO_FIRST]
    rng = random.Random(0)
    seen_solo = seen_pair = 0
    for _ in range(400):
        msg, args, _ = travellers_search(rng, scenarios_v2.random_today(rng))
        if re.match("|".join(solo), msg):
            assert "adults" not in args
            seen_solo += 1
        elif re.search(
            r"\b(my \w+ and i|me and my|with my|taking my)\b", msg, re.IGNORECASE
        ):
            assert args["adults"] == 2
            seen_pair += 1
        else:
            assert args["adults"] >= 2
    assert seen_solo and seen_pair


def test_price_words_alone_never_add_a_price_argument():
    rng = random.Random(1)
    for _ in range(200):
        _, args, _ = price_search(rng, scenarios_v2.random_today(rng))
        assert set(args) <= {
            "origin",
            "destination",
            "departure_date",
            "return_date",
            "adults",
            "cabin",
            "max_stops",
        }


def test_every_new_ask_has_a_complete_counterpart(v2):
    train = v2[0]
    questions = Counter(
        e["expected"]["arguments"]["question"].split(":")[0]
        for e in train
        if e["expected"]["name"] == "clarify"
    )
    assert questions["When would you like to return?"] > 0
    assert questions["What date would you like to fly?"] > 0
    open_starts = tuple(t.split("{o}")[0] for t in scenarios_v2.OPEN_REQUESTS)
    acted = [
        e
        for e in train
        if e["expected"]["name"] == "search_flights"
        and e["messages"][0]["content"].startswith(open_starts)
    ]
    asked = [
        e
        for e in train
        if e["expected"]["name"] == "clarify"
        and e["messages"][0]["content"].startswith(open_starts)
    ]
    assert acted and asked


def test_new_clarify_scenarios_are_valid_and_varied():
    rng = random.Random(2)
    kinds = Counter(
        clarify_v2_case(rng)["expected"]["arguments"]["question"][:12]
        for _ in range(300)
    )
    assert len(kinds) >= 5


def test_build_command_writes_v2(tmp_path):
    main(["--version", "v2", "--train", "40", "--dev", "8", "--out", str(tmp_path)])
    lines = (tmp_path / "train.jsonl").read_text().splitlines()
    assert len(lines) == 40
    assert len((tmp_path / "dev.jsonl").read_text().splitlines()) == 8
