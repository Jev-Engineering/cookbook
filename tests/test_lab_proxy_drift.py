"""Check the word-list edit, the retirement move and the learner path."""

from __future__ import annotations

from pathlib import Path

import pytest

from jev_cookbook.labs import proxy_drift
from jev_cookbook.labs.exercise import temporary
from tests.lab_checks import run_learner_path

NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "proxy_drift" / "notebook.ipynb"


def test_the_default_retires_the_proxy_after_event_seven():
    result = proxy_drift.run()
    assert result["details"]["demoted_after"] == 7
    assert result["details"]["error_events"] == [4, 5, 7]
    assert [row["source"] for row in result["details"]["history"][:7]] == ["proxy"] * 7


def test_adding_virtual_moves_the_retirement_to_event_eleven_and_the_reset_restores_it():
    original = proxy_drift.run()
    with temporary(proxy_drift, REMOTE_WORDS=frozenset({"online", "stream", "virtual"})):
        result = proxy_drift.run()
    assert result["details"]["demoted_after"] == 11
    assert result["details"]["error_events"] == [4, 7, 11]
    assert result["calls"] == 9
    assert proxy_drift.run() == original


def test_the_challenge_stays_active_under_both_word_lists():
    assert proxy_drift.run(challenge=True)["outcome"] == "Proxy still active. Readers saw 5 errors."
    with temporary(proxy_drift, REMOTE_WORDS=frozenset({"online", "stream", "virtual"})):
        assert proxy_drift.run(challenge=True)["details"]["demoted_after"] is None


ANSWER_TERMS = ("retired after event 7", "retired after event 11", "Proxy still active")
PREDICTION_OPTIONS = ("proxy", "teacher")

LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"teacher"', "Not yet. Check when the switch happens"),
    ("right", '"proxy"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    outputs = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)["outputs"]
    assert message in outputs["pd-reveal"]
    assert "Proxy retired after event 7. Readers saw 3 errors." in outputs["pd-reveal"]


def test_the_word_edit_moves_the_retirement_and_the_reset_matches(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "edited", guess='"proxy"')["outputs"]
    assert (
        "Default outcome: Proxy retired after event 11. Readers saw 3 errors."
        in outputs["pd-experiment"]
    )
    assert "proxy retired after event: 11" in outputs["pd-feedback"]
    assert "The reset matches the first reveal." in outputs["pd-reset"]
