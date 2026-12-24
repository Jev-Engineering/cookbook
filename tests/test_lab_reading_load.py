"""Check the budget edit, the restore that sends the challenge to review, and the learner path."""

from __future__ import annotations

from pathlib import Path

import pytest

from jev_cookbook.labs import reading_load
from tests.lab_checks import run_learner_path

NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "reading_load" / "notebook.ipynb"


def test_budget_two_flags_clause_three_in_both_runs():
    for challenge in (False, True):
        result = reading_load.run(challenge=challenge)
        assert result["details"]["budget"] == 2
        assert result["details"]["over_budget"] == [3]
    assert reading_load.run()["outcome"] == "Split the game rule"
    assert reading_load.run(challenge=True)["outcome"] == "Review the dropped condition"


def test_challenge_restores_ferry_at_clause_three():
    history = reading_load.run(challenge=True)["details"]["history"][2]
    assert history["proposed"] == ["island", "pawn"]
    assert history["restored"] == ["ferry"]
    assert history["checked"] == ["ferry", "island", "pawn"]


def test_budget_three_clears_both_lists_but_the_challenge_still_needs_review():
    default = reading_load.run(budget=3)
    challenge = reading_load.run(challenge=True, budget=3)
    assert default["details"]["over_budget"] == challenge["details"]["over_budget"] == []
    assert default["outcome"] == "Rule fits the budget"
    assert challenge["outcome"] == "Review the dropped condition"


def test_keyword_default_leaves_the_traces_unchanged():
    assert reading_load.run(budget=2) == reading_load.run()
    assert reading_load.run(challenge=True, budget=2) == reading_load.run(challenge=True)


ANSWER_TERMS = ("Split the game rule", "Review the dropped condition", "Rule fits the budget")
PREDICTION_OPTIONS = ("kept", "dropped")

LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"dropped"', "Not yet. Compare what the reader proposed at clause 3"),
    ("right", '"kept"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    outputs = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)["outputs"]
    assert message in outputs["rl-reveal"]
    assert "Split the game rule" in outputs["rl-reveal"]
    assert "Review the dropped condition" in outputs["rl-reveal"]


def test_the_notebook_budget_of_three_clears_both_lists_and_the_reset_matches(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "edited", guess='"kept"')["outputs"]
    assert "Both over-budget lists are empty now." in outputs["rl-feedback"]
    assert "The challenge outcome is 'Review the dropped condition'." in outputs["rl-feedback"]
    assert "budget: 2" in outputs["rl-reset"]
    assert "The reset matches the first reveal." in outputs["rl-reset"]
