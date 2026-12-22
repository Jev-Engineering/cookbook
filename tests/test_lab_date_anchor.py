"""Exercise calendar arithmetic separately from the decision to commit."""

from __future__ import annotations

from datetime import date

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.date_anchor import next_weekday, pickup, run
from jev_cookbook.labs.trial import Trial


def test_pickup_crosses_year_and_skips_an_earlier_reminder():
    result = run()
    assert result["calls"] == 1
    assert result["outcome"] == "Pickup on 2027-01-07"
    assert result["details"]["phrase"] == "next Thursday"
    assert result["details"]["pickup_date"] == "2027-01-07"
    assert result["trace"][0]["questions"]["pickup"]["criteria"] == {
        "day_1": "next Thursday",
        "day_2": "next Tuesday",
        "ask": "No single pickup day is confirmed.",
    }


def test_tied_days_do_not_book_the_first_mention():
    result = run(challenge=True)
    assert result["calls"] == 1
    answer = result["trace"][0]["result"]["answers"]["pickup"]
    assert answer["probabilities"]["day_1"] == answer["probabilities"]["day_2"] == 0.45
    assert result["outcome"] == "Confirm which day is pickup"
    assert result["details"]["pickup_date"] is None


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("ask", None),
        ({"day_2": 74, "ask": 26}, None),
        ({"day_2": 75, "ask": 25}, "2027-01-05"),
    ],
)
def test_injected_decision_can_select_the_second_day_or_abstain(answer, expected):
    backend = ScriptedBackend(lambda state, questions, rng: {"pickup": answer})
    assert run(backend=backend)["details"]["pickup_date"] == expected


def test_weekday_convention_includes_leap_days_and_excludes_receipt():
    assert next_weekday(date(2024, 2, 28), "Thursday") == date(2024, 2, 29)
    assert next_weekday(date(2024, 2, 29), "Friday") == date(2024, 3, 1)
    assert next_weekday(date(2026, 12, 30), "Thursday") == date(2026, 12, 31)
    assert next_weekday(date(2026, 12, 31), "Thursday") == date(2027, 1, 7)


def test_ascii_case_variants_match_between_unicode_punctuation():
    trial = Trial(None, lambda state, questions, rng: {"pickup": "day_1"})
    result = pickup(trial, "Pickup “NEXT FRIDAY”.", date(2026, 12, 31))
    assert result["details"]["pickup_date"] == "2027-01-01"
    assert result["details"]["phrase"] == "NEXT FRIDAY"


@pytest.mark.parametrize(
    "message", ["Tomorrow.", "next Friday " * 255, "next FRİDAY", "énext Friday", "next Fridayé"]
)
def test_missing_or_excess_candidates_request_a_day_without_a_call(message):
    trial = Trial(None, lambda state, questions, rng: pytest.fail("unexpected decision"))
    result = pickup(trial, message, date(2026, 12, 31))
    assert result["calls"] == 0
    assert result["outcome"] == "Ask for a pickup day"
    assert result["details"]["pickup_date"] is None
