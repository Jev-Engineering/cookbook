"""Check the ballot edit, the four-request stop, the figures and the learner path."""

from __future__ import annotations

from pathlib import Path

import pytest

from jev_cookbook.labs import switchback
from tests.lab_checks import run_learner_path

NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "switchback" / "notebook.ipynb"


def test_the_default_ballots_agree_and_mark_the_seal():
    result = switchback.run()
    assert result["calls"] == 8
    assert result["outcome"] == "Mark the three-dot seal"


def test_both_ballots_on_a_name_different_tiles_and_stop_after_four_requests():
    result = switchback.run(ballots=("A", "A"))
    assert result["calls"] == 4
    assert result["outcome"] == "Review the tile votes"
    first, second = (call["assets"]["<A>"] for call in result["trace"][2:4])
    assert first != second


def test_the_keyword_default_and_the_challenge_are_unchanged():
    assert switchback.run(ballots=("A", "C")) == switchback.run()
    assert switchback.run(challenge=True, ballots=("A", "C")) == switchback.run(challenge=True)
    assert switchback.run(challenge=True)["outcome"] == "Review the proposed seal"


ANSWER_TERMS = (
    "Mark the three-dot seal",
    "Review the tile votes",
    "Review the proposed seal",
    "t140_280",
    "t0_280",
)
PREDICTION_OPTIONS = ("same", "different")

LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"different"', "Not yet. Look at the reversed views"),
    ("right", '"same"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    result = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)
    outputs = result["outputs"]
    assert message in outputs["sb-verdict"]
    assert "Mark the three-dot seal" in outputs["sb-reveal"]
    assert result["figures"]["sb-sheet"] == 1
    assert result["figures"]["sb-figure"] == 1


def test_the_ballot_edit_stops_after_four_requests_and_the_reset_matches(tmp_path):
    result = run_learner_path(NOTEBOOK, tmp_path / "edited", guess='"same"')
    outputs = result["outputs"]
    assert "Same tile? False" in outputs["sb-feedback"]
    assert "Requests made: 4 of 8. Outcome: Review the tile votes" in outputs["sb-feedback"]
    assert result["figures"]["sb-experiment-figure"] == 1
    assert "The reset matches the first reveal." in outputs["sb-reset"]
