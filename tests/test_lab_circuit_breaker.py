"""Check admission and completion independently from the recommender."""

from __future__ import annotations

from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.circuit_breaker import Advice, Breaker, run
from tests.lab_checks import run_learner_path


def test_recovery_rejects_expired_and_superseded_recommendations():
    result = run()
    assert result["outcome"] == "Breaker closed"
    assert result["calls"] == 4
    assert [t["state"]["phase"] for t in result["trace"]] == ["closed", "open", "open", "probing"]
    assert result["details"] == {
        "revision": 3,
        "retry_at": None,
        "probe_ticket": 2,
        "events": [
            "traffic paused",
            "cooling down",
            "invalid sample age",
            "probe started",
            "probe in flight",
            "traffic restored",
            "ignored result",
            "outdated revision",
        ],
    }


def test_failed_probe_restarts_cooldown_despite_duplicate_success():
    result = run(challenge=True)
    assert result["trace"] == run()["trace"]
    assert result["outcome"] == "Breaker open"
    assert result["details"]["retry_at"] == 8
    assert result["details"]["events"][-3:] == [
        "cooldown restarted",
        "ignored result",
        "outdated revision",
    ]


def test_ticket_is_exclusive_and_cannot_complete_a_later_probe():
    breaker = Breaker()
    assert breaker.apply(Advice(0, 0, "open", 0.7), now=1) == "traffic paused"
    assert breaker.apply(Advice(1, 3, "probe", 1), now=3) == "cooling down"
    assert breaker.apply(Advice(1, 3, "probe", 1), now=4) == "probe started"
    first = breaker.ticket
    assert breaker.apply(Advice(2, 4, "probe", 1), now=4) == "probe in flight"
    assert breaker.resolve(first, now=5, success=False) == "cooldown restarted"
    assert breaker.apply(Advice(3, 8, "probe", 1), now=8) == "probe started"
    second = breaker.ticket
    assert first != second
    assert breaker.resolve(first, now=9, success=True) == "ignored result"
    assert breaker.phase == "probing" and breaker.ticket == second
    assert breaker.resolve(second, now=10, success=True) == "traffic restored"
    assert breaker.phase == "closed" and breaker.ticket is None


@pytest.mark.parametrize(
    ("advice", "expected"),
    [
        (Advice(0, 4, "open", 1), "invalid sample age"),
        (Advice(0, 1, "open", 1), "invalid sample age"),
        (Advice(0, 3, "open", 0.69), "uncertain"),
        (Advice(0, 3, "hold", 1), "no change"),
        (Advice(0, 3, "probe", 1), "no change"),
    ],
)
def test_denials_do_not_change_the_breaker(advice, expected):
    breaker = Breaker()
    assert breaker.apply(advice, now=3) == expected
    assert breaker == Breaker()


def test_injected_indecisive_recommendations_cannot_pause_traffic():
    backend = ScriptedBackend(lambda *_: {"advice": {"open": 1, "probe": 1}})
    result = run(challenge=True, backend=backend)
    assert result["outcome"] == "Breaker closed"
    assert result["details"]["probe_ticket"] is None
    assert result["details"]["revision"] == 0
    assert set(result["details"]["events"]) == {"uncertain", "invalid sample age"}


# The answers this lab reveals, and the options its prediction question lists. tests/lab_checks.py
# reads both from this file and checks the notebook before its prediction cell against them.
ANSWER_TERMS = (
    "closed",
    "open",
    "Breaker closed",
    "Breaker open",
    "probe started",
    "probe in flight",
    "traffic restored",
    "cooldown restarted",
    "cooling down",
    "invalid sample age",
    "ignored result",
    "outdated revision",
)
PREDICTION_OPTIONS = ("closed", "open")

NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "circuit_breaker" / "notebook.ipynb"
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    (
        "wrong",
        '"closed"',
        "Not yet. Check whether a result for a probe that is no longer in flight",
    ),
    ("right", '"open"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    outputs = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)["outputs"]
    assert message in outputs["circuit-reveal"]
    assert "default    Breaker closed   2" in outputs["circuit-reveal"]
    assert "challenge  Breaker open     2" in outputs["circuit-reveal"]
    assert "1. traffic paused" in outputs["circuit-reveal"]
    assert "8. outdated revision" in outputs["circuit-reveal"]
    assert "The reset matches the first reveal." in outputs["circuit-reset"]


def test_the_learner_path_takes_an_edited_cooldown_as_its_control(tmp_path):
    outputs = run_learner_path(
        NOTEBOOK,
        tmp_path / "edited",
        guess="None",
        edits={"COOLDOWN_TICKS = 5": "COOLDOWN_TICKS = 3"},
    )["outputs"]
    feedback = outputs["circuit-feedback"]
    assert "Cooldown: 3 ticks. A probe started in the default: yes." in feedback
    assert "Default: Breaker closed | probe ticket: 2" in feedback
    assert "Challenge: Breaker open | probe ticket: 2" in feedback
    assert "4. probe started\n  5. probe in flight" in feedback


def test_the_learner_path_with_the_five_tick_claim_ends_open_without_a_probe(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "five", guess="None")["outputs"]
    feedback = outputs["circuit-feedback"]
    assert "Cooldown: 5 ticks. A probe started in the default: no." in feedback
    assert "Default: Breaker open | probe ticket: None" in feedback
    assert "Challenge: Breaker open | probe ticket: None" in feedback
    assert "cooldown: 3 ticks" in outputs["circuit-reset"]


def test_the_challenge_reveal_lists_the_failed_probe_and_the_ignored_duplicate(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "events", guess="None")["outputs"]
    reveal = outputs["circuit-reveal"]
    assert "6. cooldown restarted" in reveal
    assert "7. ignored result" in reveal
