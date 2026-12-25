"""Exercise calendar arithmetic separately from the decision to commit."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.date_anchor import next_weekday, pickup, run
from jev_cookbook.labs.trial import Trial
from tests.lab_answers import fixed, live_lab, route_run
from tests.lab_checks import run_learner_path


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


# The answers this lab reveals, and the options its prediction question lists. tests/lab_checks.py
# reads both from this file, and checks the notebook before its prediction cell against them.
ANSWER_TERMS = ("2026-12-31", "2027-01-07", "Pickup on", "Confirm which day")
PREDICTION_OPTIONS = ("2026-12-31", "2027-01-07", "ask")

NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "date_anchor" / "notebook.ipynb"
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"2027-01-07"', "Not yet. Count forward"),
    ("right", '"2026-12-31"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    outputs = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)["outputs"]
    assert message in outputs["date-reveal"]
    assert "The reset matches the first reveal." in outputs["date-reset"]


def test_a_receipt_on_wednesday_moves_the_date_and_keeps_the_mention():
    confirmed = run(received=date(2026, 12, 30))
    assert confirmed["outcome"] == "Pickup on 2026-12-31"
    assert confirmed["details"]["phrase"] == run()["details"]["phrase"] == "next Thursday"
    assert (
        run(challenge=True, received=date(2026, 12, 30))["outcome"] == "Confirm which day is pickup"
    )
    assert run(received=date(2026, 12, 31)) == run()


def test_the_edited_receipt_in_the_notebook_gives_the_issue_numbers(tmp_path):
    outputs = run_learner_path(
        NOTEBOOK,
        tmp_path / "edited",
        guess="None",
        edits={"RECEIVED = date(2026, 12, 30)": "RECEIVED = date(2027, 1, 1)"},
    )["outputs"]
    assert "Edited confirmed note: Pickup on 2027-01-07" in outputs["date-feedback"]
    assert "Same mention as the default: True" in outputs["date-feedback"]
    assert "Edited ambiguous note: Confirm which day is pickup" in outputs["date-feedback"]


def test_the_default_and_the_december_30_run_send_identical_requests():
    assert run(received=date(2026, 12, 30))["trace"] == run()["trace"]


# -- live route with alternate typed answers (#915) -------------------------------------------
# The two original scenarios go through run_selection on the live route; only the typed answer
# changes. Python keeps the date rule, the 0.75 threshold and the review outcome.


def test_live_confirmed_note_books_the_thursday_in_one_request(typed_live):
    evidence, live, service = route_run(
        "date_anchor", fixed(pickup={"day_1": 0.94, "day_2": 0.04, "ask": 0.02})
    )
    assert evidence["mode"] == "live"
    assert evidence["outcome"] == "Pickup on 2027-01-07"
    assert evidence["details"]["phrase"] == "next Thursday"
    assert evidence["calls"] == len(service.calls) == live["attempts"] == 1
    assert live["source"] == ["recorded"] and live["retries"] == 0


def test_live_unexpected_choice_books_the_tuesday_it_names(typed_live):
    evidence, _, service = route_run(
        "date_anchor", fixed(pickup={"day_1": 0.04, "day_2": 0.94, "ask": 0.02})
    )
    assert evidence["outcome"] == "Pickup on 2027-01-05"
    assert evidence["details"]["phrase"] == "next Tuesday"
    assert len(service.calls) == 1


def test_live_ambiguous_note_with_tied_days_asks_and_keeps_no_date(typed_live):
    evidence, _, service = route_run(
        "date_anchor",
        fixed(pickup={"day_1": 0.45, "day_2": 0.45, "ask": 0.10}),
        challenge=True,
    )
    assert evidence["outcome"] == "Confirm which day is pickup"
    assert evidence["details"]["pickup_date"] is None
    assert "phrase" not in evidence["details"]
    assert evidence["calls"] == len(service.calls) == 1


@pytest.mark.parametrize(
    ("day_1", "outcome"),
    [(0.74, "Confirm which day is pickup"), (0.75, "Pickup on 2027-01-07")],
    ids=["just_below_threshold", "at_threshold"],
)
def test_live_confidence_threshold_is_inclusive_at_075(typed_live, day_1, outcome):
    rest = (1.0 - day_1) / 2
    evidence, _, _ = route_run(
        "date_anchor", fixed(pickup={"day_1": day_1, "day_2": rest, "ask": rest})
    )
    assert evidence["outcome"] == outcome


def test_live_early_stop_on_ask_keeps_the_note_and_no_date(typed_live):
    evidence, _, service = route_run(
        "date_anchor", fixed(pickup={"day_1": 0.05, "day_2": 0.05, "ask": 0.90})
    )
    assert evidence["outcome"] == "Confirm which day is pickup"
    assert evidence["details"]["pickup_date"] is None
    assert evidence["details"]["message"] == LAB_CONFIRMED
    assert len(service.calls) == 1


def test_live_note_without_a_weekday_asks_for_a_day_with_zero_requests(typed_live):
    def must_not_send(state, questions):
        raise AssertionError("a note with no weekday must not reach the model")

    evidence, service = live_lab(
        "date_anchor",
        must_not_send,
        lambda backend: pickup(Trial(backend, None), "Tomorrow.", date(2026, 12, 31)),
    )
    assert evidence["calls"] == 0 and service.calls == []
    assert evidence["outcome"] == "Ask for a pickup day"
    assert evidence["details"]["pickup_date"] is None


LAB_CONFIRMED = "I'll pick up the camera next Thursday. Send a reminder next Tuesday."
