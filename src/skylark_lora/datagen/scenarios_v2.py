"""Data v2 (Step 9): the v1 builders plus scenarios that fill the gaps Step 8 found.

v1 (scenarios.py) is not changed, so every earlier result can still be reproduced.
Each v2 category uses a new scenario some of the time and the v1 builder otherwise.
The categories, their proportions (MIX) and the number of examples stay the same,
so a v1-versus-v2 comparison changes what the data says, not how much there is.

The gaps (docs/error_analysis.md):
1. The number of travellers was only ever tacked on after the route and date
   ("..., for 2 adults"), never woven into the sentence ("We're two adults...").
2. Price words ("cheapest", "not too expensive") never appeared in a first message,
   so the model learned "price word -> price tool".
3. Clarify situations (no date, vague return, no fare, which booking) had few phrasings.

Every new "ask" scenario has a complete counterpart that must be acted on, so the
model learns to ask only when something is really missing. New sentences are
written from scratch; none copies a test-set sentence, and the held-out airports
stay out (pick_pair only uses training airports).
"""

from __future__ import annotations

import datetime as dt
import random
from collections.abc import Callable
from typing import Any

from skylark_lora.datagen import dates, text
from skylark_lora.datagen.places import name, pick_pair
from skylark_lora.datagen.scenarios import (
    BUILDERS,
    Case,
    bookings_context,
    call,
    case,
    offer_references,
    random_today,
    search_case,
    search_context,
    user,
)
from skylark_lora.datagen.world import short_city

NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
COMPANIONS = [
    "wife",
    "husband",
    "partner",
    "friend",
    "colleague",
    "sister",
    "brother",
    "mom",
    "dad",
    "girlfriend",
    "boyfriend",
]

# ---------- Gap 1: the number of travellers, woven into the sentence ----------

TRAVELLERS_FIRST = [
    "We're {n} adults flying from {o} to {d} {w}",
    "{N} of us need to get from {o} to {d} {w}",
    "{N} people going {o} to {d} {w}. What do you have?",
    "Looking for {n} seats from {o} to {d} {w}",
    "Can you find {n} tickets from {o} to {d} {w}",
    "We need {n} seats {o} to {d} {w}",
    "Party of {n}, {o} to {d} {w}",
    "There are {n} of us flying {o} to {d} {w}",
    "Booking for {n} adults: {o} to {d} {w}",
    "{N} adults, {o} to {d} {w}. Any flights?",
]
PAIR_FIRST = [  # always 2 travellers
    "My {c} and I need to fly {o} to {d} {w}",
    "Me and my {c} want to go from {o} to {d} {w}",
    "My {c} and I are heading from {o} to {d} {w}. Any flights?",
    "Flying with my {c} from {o} to {d} {w}",
    "I'm taking my {c} from {o} to {d} {w}. What's available?",
]
SOLO_FIRST = [  # 1 traveller: the default, so no adults argument
    "Just me, flying {o} to {d} {w}",
    "I'm traveling alone from {o} to {d} {w}",
    "One adult, {o} to {d} {w}",
    "Solo trip from {o} to {d} {w}. What's out there?",
]


def _number(rng: random.Random, n: int) -> str:
    return rng.choice([str(n), NUMBER_WORDS[n]])


def _extras(
    rng: random.Random, depart: dt.date, args: dict[str, Any], k: int
) -> list[str]:
    """Up to k more options, tacked on as in v1: return, cabin, stops."""
    out = []
    for kind in rng.sample(["return", "cabin", "stops"], k=k):
        if kind == "return":
            phrase, back = dates.return_date(rng, depart)
            args["return_date"] = back.isoformat()
            out.append(
                rng.choice(["returning ", "back ", "coming back "]) + text.when(phrase)
            )
        elif kind == "cabin":
            cabin = rng.choice(["business", "premium", "economy"])
            if cabin != "economy":
                args["cabin"] = cabin
            out.append(
                {
                    "business": "business class",
                    "premium": "premium economy",
                    "economy": "economy is fine",
                }[cabin]
            )
        else:
            stops = rng.choice([0, 1, 2])
            args["max_stops"] = stops
            out.append(
                {0: "nonstop only", 1: "at most one stop", 2: "up to two stops"}[stops]
            )
    return out


def _route(rng: random.Random, today: dt.date, relative: bool):
    o, d = pick_pair(rng)
    o_name, d_name = name(rng, o), name(rng, d)
    phrase, depart = dates.departure(rng, today, relative)
    args: dict[str, Any] = {
        "origin": o.code,
        "destination": d.code,
        "departure_date": depart.isoformat(),
    }
    return o_name, d_name, phrase, depart, args


def travellers_search(
    rng: random.Random, today: dt.date, relative: bool = False
) -> tuple[str, dict[str, Any], list[str]]:
    """A search that states the number of travellers at the start of the sentence."""
    o_name, d_name, phrase, depart, args = _route(rng, today, relative)
    kind = rng.choices(["many", "pair", "solo"], weights=[6, 3, 1])[0]
    if kind == "many":
        n = rng.choice([2, 2, 3, 4, 5, 6])
        number = _number(rng, n)
        template = rng.choice(TRAVELLERS_FIRST)
        msg = template.format(
            n=number, N=number.capitalize(), o=o_name, d=d_name, w=text.when(phrase)
        )
        args["adults"] = n
    elif kind == "pair":
        msg = rng.choice(PAIR_FIRST).format(
            c=rng.choice(COMPANIONS), o=o_name, d=d_name, w=text.when(phrase)
        )
        args["adults"] = 2
    else:
        msg = rng.choice(SOLO_FIRST).format(o=o_name, d=d_name, w=text.when(phrase))
    msg = text.add_details(msg, _extras(rng, depart, args, rng.choice([0, 0, 1, 2])))
    return text.sentence(msg), args, [o_name, d_name]


# ---------- Gap 2: price words in a first message ----------

PRICE_FIRST = [
    "Cheapest flights from {o} to {d} {w}",
    "What's the cheapest way to fly {o} to {d} {w}",
    "Any cheap flights from {o} to {d} {w}",
    "I'm on a budget. {o} to {d} {w}, what do you have?",
    "Looking for something affordable from {o} to {d} {w}",
    "{o} to {d} {w}, cheapest option please",
    "Find me a cheap ticket {o} to {d} {w}",
    "Lowest fare {o} to {d} {w}?",
    "Nothing too pricey, just need {o} to {d} {w}",
    "Need the best price on {o} to {d} {w}",
]


def price_search(
    rng: random.Random, today: dt.date, relative: bool = False
) -> tuple[str, dict[str, Any], list[str]]:
    """Price words in a complete first request: the answer is a normal search.

    There is no price argument; the search results show the prices.
    """
    o_name, d_name, phrase, depart, args = _route(rng, today, relative)
    msg = rng.choice(PRICE_FIRST).format(o=o_name, d=d_name, w=text.when(phrase))
    extras = _extras(rng, depart, args, rng.choice([0, 0, 1]))
    if rng.random() < 0.25:
        n = rng.choice([2, 3, 4])
        args["adults"] = n
        extras.insert(0, f"for {_number(rng, n)} people")
    return text.sentence(text.add_details(msg, extras)), args, [o_name, d_name]


# ---------- Gap 3: clarify, and the complete requests that balance it ----------

OPEN_REQUESTS = [  # first messages that name a route but no date
    "What flights do you have from {o} to {d}{w}",
    "I'm planning a trip {o} to {d}{w}. Options?",
    "Show me what's available from {o} to {d}{w}",
    "Can you look up {o} to {d}{w}",
    "Considering {o} to {d}{w}. What's out there?",
]
VAGUE_RETURN = [
    "{o} to {d} {w} and coming back afterward",
    "Going from {o} to {d} {w}, then flying home later",
    "I need {o} to {d} {w} and back a few days after",
    "{o} to {d} {w}, return sometime later",
]
EXACT_RETURN = [
    "{o} to {d} {w} and coming back {r}",
    "Going from {o} to {d} {w}, then flying home {r}",
    "I need {o} to {d} {w} and back {r}",
]
PRICE_VAGUE = [
    "I need {o} to {d} {v}, preferably not too expensive",
    "Cheapest flights from {o} to {d} {v}?",
    "Something affordable from {o} to {d} {v}",
    "Looking for a cheap ticket {o} to {d} {v}",
]
NO_FARE = [
    "Go with {r}",
    "{R} works for me, book it",
    "Book me on {r}",
    "Reserve {r} please",
    "{R} looks good. Let's book",
]
CANCEL_UNCLEAR = [
    "I don't need my trip anymore, cancel it",
    "Plans changed, please cancel my reservation",
    "Get rid of my booking",
    "Please cancel the flight",
    "Cancel the trip for me",
]


def _vague_time(rng: random.Random, today: dt.date) -> str:
    month = dates.MONTHS[(today.month + rng.randint(0, 3)) % 12]
    return rng.choice(
        [
            f"sometime in {month}",
            f"in {month}",
            "next month",
            "in a few weeks",
            f"in early {month}",
        ]
    )


def clarify_v2_case(rng: random.Random) -> Case:
    today = random_today(rng)
    kind = rng.choice(
        ["no_date", "vague_return", "price_vague", "no_fare", "which_booking"]
    )

    def ask(question: str) -> dict:
        return call("clarify", question=question)

    if kind in ("no_date", "vague_return", "price_vague"):
        o, d = pick_pair(rng)
        o_name, d_name = name(rng, o), name(rng, d)
        if kind == "no_date":
            msg = rng.choice(OPEN_REQUESTS).format(o=o_name, d=d_name, w="")
            question = "What date would you like to fly?"
        elif kind == "price_vague":
            msg = rng.choice(PRICE_VAGUE).format(
                o=o_name, d=d_name, v=_vague_time(rng, today)
            )
            question = "Which exact date would you like to fly?"
        else:
            phrase, _ = dates.departure(rng, today, relative=rng.random() < 0.4)
            msg = rng.choice(VAGUE_RETURN).format(
                o=o_name, d=d_name, w=text.when(phrase)
            )
            question = "When would you like to return?"
        return case("clarify", today, [user(text.sentence(msg))], ask(question))

    if kind == "which_booking":
        context, bookings = bookings_context(rng, today, rng.choice([2, 3]))
        cities = [short_city(b.destination) for b in bookings]
        return case(
            "clarify",
            today,
            context + [user(text.sentence(rng.choice(CANCEL_UNCLEAR)))],
            ask(f"Which booking would you like to cancel: {text.join_or(cities)}?"),
        )

    context, offers = search_context(rng, today, n_offers=rng.choice([2, 3, 4]))
    ref, _ = rng.choice(offer_references(offers))
    msg = rng.choice(NO_FARE).format(r=ref, R=ref[0].upper() + ref[1:])
    return case(
        "clarify",
        today,
        context + [user(text.sentence(msg))],
        ask("Which fare would you like: basic, main, or flex?"),
    )


def complete_counterpart(
    rng: random.Random, today: dt.date
) -> tuple[str, dict[str, Any]]:
    """The same phrasings as the clarify scenarios, with the missing part supplied."""
    o_name, d_name, phrase, depart, args = _route(
        rng, today, relative=rng.random() < 0.3
    )
    if rng.random() < 0.5:
        msg = rng.choice(OPEN_REQUESTS).format(
            o=o_name, d=d_name, w=" " + text.when(phrase)
        )
    else:
        r_phrase, back = dates.return_date(rng, depart)
        args["return_date"] = back.isoformat()
        msg = rng.choice(EXACT_RETURN).format(
            o=o_name, d=d_name, w=text.when(phrase), r=text.when(r_phrase)
        )
    return text.sentence(msg), args


# ---------- The v2 builders ----------


def _search(category: str, msg: str, today: dt.date, args: dict[str, Any]) -> Case:
    return case(category, today, [user(msg)], call("search_flights", **args))


def simple_search_v2(rng: random.Random) -> Case:
    roll = rng.random()
    if roll < 0.6:
        return search_case(rng, "simple_search")
    today = random_today(rng)
    if roll < 0.85:
        msg, args, _ = price_search(rng, today)
    else:
        msg, args = complete_counterpart(rng, today)
    return _search("simple_search", msg, today, args)


def search_options_v2(rng: random.Random) -> Case:
    if rng.random() < 0.5:
        return search_case(rng, "search_options")
    today = random_today(rng)
    msg, args, _ = travellers_search(rng, today)
    return _search("search_options", msg, today, args)


def relative_date_v2(rng: random.Random) -> Case:
    if rng.random() < 0.8:
        return search_case(rng, "relative_date")
    today = random_today(rng)
    maker = rng.choice([travellers_search, price_search])
    msg, args, _ = maker(rng, today, relative=True)
    return _search("relative_date", msg, today, args)


def messy_v2(rng: random.Random) -> Case:
    if rng.random() < 0.6:
        return search_case(rng, "messy")
    today = random_today(rng)
    maker = rng.choice([travellers_search, price_search])
    raw, args, words = maker(rng, today, relative=rng.random() < 0.3)
    return _search("messy", text.messy(rng, raw, words), today, args)


def clarify_v2(rng: random.Random) -> Case:
    return BUILDERS["clarify"](rng) if rng.random() < 0.6 else clarify_v2_case(rng)


V2_BUILDERS: dict[str, Callable[[random.Random], Case]] = {
    **BUILDERS,
    "simple_search": simple_search_v2,
    "search_options": search_options_v2,
    "relative_date": relative_date_v2,
    "messy": messy_v2,
    "clarify": clarify_v2,
}
