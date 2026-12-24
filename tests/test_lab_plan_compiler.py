"""Check the offers-probability edit, the budget edge and the learner path."""

from __future__ import annotations

from pathlib import Path

import pytest

from jev_cookbook.labs import plan_compiler
from tests.lab_checks import run_learner_path

NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "plan_compiler" / "notebook.ipynb"


def test_the_default_skips_wanted_and_the_pause_is_after_one_request():
    result = plan_compiler.run()
    assert result["details"]["visited"] == ["offers", "named", "window"]
    assert result["outcome"] == "List the seed offer"
    assert result["details"]["checkpoint"]["attempts"] == 1


def test_offers_at_010_visits_wanted_and_asks_for_details_in_two_requests():
    for challenge in (False, True):
        result = plan_compiler.run(challenge=challenge, offers_probability=0.10)
        assert result["calls"] == 2
        assert result["details"]["visited"] == ["offers", "wanted"]
        assert result["outcome"] == "Ask the writer for details"


def test_the_keyword_default_leaves_the_runs_unchanged():
    assert plan_compiler.run(offers_probability=0.96) == plan_compiler.run()
    assert plan_compiler.run(challenge=True, offers_probability=0.96) == plan_compiler.run(
        challenge=True
    )


ANSWER_TERMS = (
    "List the seed offer",
    "Ask the writer for details",
    "Budget exhausted before window",
    "Hold for review",
)
PREDICTION_OPTIONS = ("visit", "skip")

LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"visit"', "Not yet. Follow the edge the desk takes after offers"),
    ("right", '"skip"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    outputs = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)["outputs"]
    assert message in outputs["pc-reveal"]
    assert "Budget exhausted before window" in outputs["pc-reveal"]


def test_the_probability_edit_to_point_one_and_the_reset_match(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "edited", guess='"skip"')["outputs"]
    assert "default: 2 requests, path offers → wanted" in outputs["pc-experiment"]
    assert "challenge: 2 requests, path offers → wanted" in outputs["pc-experiment"]
    assert "Requests used: default 2 of 3 · challenge 2 of 2" in outputs["pc-feedback"]
    assert "The reset matches the first reveal." in outputs["pc-reset"]
