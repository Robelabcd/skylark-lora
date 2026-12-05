"""Checks for the live demo: prompt, display of calls, and the web endpoints (no model needed)."""

import json
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer

import pytest

from skylark_lora.demo import (
    EXAMPLES,
    PAGE,
    analyse,
    chat_messages,
    describe,
    make_handler,
)
from skylark_lora.eval_set import load_eval_set
from skylark_lora.prompting import to_chat_messages


def test_demo_prompt_is_the_exam_prompt():
    case = next(c for c in load_eval_set() if len(c.messages) == 1)
    exam = to_chat_messages(case)
    demo = chat_messages(case.today.isoformat(), case.messages[0].content)
    assert demo == exam


def test_analyse_a_valid_search():
    out = analyse(
        '{"name": "search_flights", "arguments": {"origin": "BOS", "destination": "DEN", '
        '"departure_date": "2027-03-04", "adults": 2}}'
    )
    assert out["valid"] and out["format_ok"]
    assert out["summary"] == "Search flights BOS → DEN on Thu Mar 4, 2027 · 2 adults"


def test_analyse_flags_contract_breaks_and_non_json():
    bad = analyse(
        '{"name": "search_flights", "arguments": {"origin": "AUS", "destination": "New Orleans", '
        '"departure_date": "2027-04-02"}}'
    )
    assert (
        not bad["valid"] and bad["call"] is not None and "destination" in bad["error"]
    )
    none = analyse("Sure! Let me look that up for you.")
    assert not none["valid"] and none["call"] is None


def test_describe_outcomes_and_options():
    assert describe("clarify", {"question": "Which day?"}) == "Asks: Which day?"
    assert describe("decline", {"reason": "No weather."}) == "Declines: No weather."
    assert describe("list_bookings", {}) == "Looks up your bookings"
    text = describe(
        "search_flights",
        {
            "origin": "IAD",
            "destination": "MIA",
            "departure_date": "2026-12-11",
            "return_date": "2026-12-13",
            "cabin": "business",
            "max_stops": 0,
        },
    )
    assert text == (
        "Search flights IAD → MIA on Fri Dec 11, 2026 · returning Sun Dec 13, 2026"
        " · 1 adult · business · nonstop"
    )


@pytest.fixture()
def server():
    calls = []

    def backend(text, today, compare):
        calls.append((text, today, compare))
        answer = {
            "lora": {
                **analyse('{"name": "list_bookings", "arguments": {}}'),
                "seconds": 1.0,
            }
        }
        if compare:
            answer["base"] = {**analyse("not json"), "seconds": 1.0}
        return answer

    httpd = HTTPServer(("127.0.0.1", 0), make_handler(backend, PAGE.read_text()))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", calls
    httpd.shutdown()


def _post(url, data):
    request = urllib.request.Request(
        url,
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())


def test_page_and_examples_are_served(server):
    base, _ = server
    with urllib.request.urlopen(base + "/") as response:
        assert "Ask Skylark" in response.read().decode()
    with urllib.request.urlopen(base + "/api/examples") as response:
        data = json.loads(response.read())
    assert data["examples"] == EXAMPLES


def test_answer_endpoint(server):
    base, calls = server
    data = _post(
        base + "/api/answer",
        {"text": "Any trips?", "today": "2026-12-09", "compare": True},
    )
    assert data["lora"]["valid"] and not data["base"]["valid"]
    assert calls == [("Any trips?", "2026-12-09", True)]
    data = _post(base + "/api/answer", {"text": "Any trips?", "compare": False})
    assert "base" not in data


@pytest.mark.parametrize(
    "body", [{}, {"text": "  "}, {"text": "hi", "today": "not a date"}]
)
def test_bad_requests_get_400(server, body):
    base, calls = server
    with pytest.raises(urllib.error.HTTPError) as error:
        _post(base + "/api/answer", body)
    assert error.value.code == 400
    assert calls == []
