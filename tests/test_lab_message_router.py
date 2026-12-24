"""Check the stop-score edit, the dispatch race and the learner path."""

from __future__ import annotations

from pathlib import Path

import pytest

from jev_cookbook.labs import message_router
from tests.lab_checks import run_learner_path

NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "message_router" / "notebook.ipynb"


def test_the_correction_cancels_changelog_at_the_lab_stop_score():
    result = message_router.run(challenge=True)
    assert result["outcome"] == "Replay index"
    assert result["details"]["cancelled"] == ["changelog"]
    assert result["details"]["held"] == []


@pytest.mark.parametrize("stop", [0.89, 0.8999])
def test_a_stop_score_below_ninety_holds_both_jobs_for_review(stop):
    result = message_router.run(challenge=True, correction_stop=stop)
    assert result["outcome"] == "Review the message"
    assert result["details"]["held"] == ["changelog", "index"]
    assert result["details"]["cancelled"] == []
    assert result["details"]["blocked_by"] == "correction"


def test_a_stop_score_of_ninety_is_enough_to_cancel_and_the_default_is_unchanged():
    assert message_router.run(challenge=True, correction_stop=0.90)["details"]["cancelled"] == [
        "changelog"
    ]
    assert message_router.run(correction_stop=0.98) == message_router.run()
    assert message_router.run(challenge=True, correction_stop=0.98) == message_router.run(
        challenge=True
    )


ANSWER_TERMS = (
    "Replay changelog then index",
    "Replay index",
    "Review the message",
    "cancelled",
    "already started",
)
PREDICTION_OPTIONS = ("cancelled", "held")

LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"held"', "Not yet. Check the stop score on the correction"),
    ("right", '"cancelled"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    outputs = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)["outputs"]
    assert message in outputs["mr-reveal"]
    assert "Replay changelog then index" in outputs["mr-reveal"]
    assert "Replay index" in outputs["mr-reveal"]


def test_the_edited_stop_score_and_the_dispatch_race_show_in_the_notebook(tmp_path):
    result = run_learner_path(
        NOTEBOOK,
        tmp_path / "edited",
        guess='"held"',
        edits={"CORRECTION_STOP = 0.89": "CORRECTION_STOP = 0.90"},
    )
    outputs = result["outputs"]
    assert "Cancelled: changelog" in outputs["mr-experiment"]
    assert "before dispatch" in outputs["mr-race"] and "after dispatch" in outputs["mr-race"]
    assert "changelog already started" in outputs["mr-race"]
    assert "The reset matches the first reveal." in outputs["mr-reset"]
