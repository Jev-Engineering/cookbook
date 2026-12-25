"""Validate the whole form and charge attempts across pauses and failures."""

from graphlib import CycleError
from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.plan_compiler import FORM, Runner, Step, run
from jev_cookbook.labs.trial import Trial
from tests.lab_checks import run_learner_path


def test_checkpoint_preserves_progress_and_does_not_repeat_work():
    result = run()
    detail = result["details"]
    assert detail["checkpoint"] == {
        "attempts": 1,
        "visited": ["offers"],
        "pending": "named",
        "terminal": None,
    }
    assert result["calls"] == detail["attempts"] == 3
    assert [list(row["questions"]) for row in result["trace"]] == [
        ["offers"],
        ["named"],
        ["window"],
    ]
    assert detail["terminal"] == "list_offer"
    assert detail["pending"] is None


def test_resume_cannot_spend_more_than_the_original_cap():
    result = run(challenge=True)
    detail = result["details"]
    assert result["calls"] == detail["attempts"] == detail["cap"] == 2
    assert detail["visited"] == ["offers", "named"]
    assert detail["pending"] == "window"
    assert detail["terminal"] is None


@pytest.mark.parametrize(
    ("steps", "error"),
    [
        (FORM + (FORM[0],), "duplicate"),
        (FORM + (Step("extra", "More?", "review", "clarify"),), "Unreachable"),
        ((Step("offers", "Seeds?", "review", "typo"),), "Unknown target"),
        ((Step("review", "Seeds?", "review", "clarify"),), "Invalid"),
    ],
)
def test_malformed_form_fails_before_requests(steps, error):
    trial = Trial(None, lambda *_: pytest.fail("unexpected request"))
    with pytest.raises(ValueError, match=error):
        Runner(trial, steps, "offers", "Hello", 3)
    assert trial.calls == 0


def test_cycle_in_unused_branch_rejected_before_any_requests():
    steps = (*FORM[:3], Step("wanted", "Basil?", "offers", "clarify"))
    trial = Trial(None, lambda *_: pytest.fail("unexpected request"))
    with pytest.raises(CycleError):
        Runner(trial, steps, "offers", "I have extra seeds", 3)
    assert trial.calls == 0


def test_backend_selects_only_the_request_branch_at_inclusive_cutoffs():
    def script(state, questions, rng):
        return {"offers": 0.2} if "offers" in questions else {"wanted": 0.8}

    detail = run(backend=ScriptedBackend(script))["details"]
    assert detail["visited"] == ["offers", "wanted"]
    assert detail["terminal"] == "list_request"


def test_ambiguous_answer_is_terminal_and_returned_state_is_a_copy():
    trial = Trial(None, lambda *_: {"offers": 0.5})
    runner = Runner(trial, FORM, "offers", "Hello", 3)
    checkpoint = runner.advance(1)
    assert checkpoint["terminal"] == "review"
    checkpoint["visited"].clear()
    assert runner.advance(10)["visited"] == ["offers"]
    assert trial.calls == 1


def test_retry_charges_failed_attempt_and_keeps_last_successful_step():
    attempted = []

    def script(state, questions, rng):
        name = next(iter(questions))
        attempted.append(name)
        if len(attempted) == 2:
            raise TimeoutError
        return {name: 0.95}

    trial = Trial(None, script)
    runner = Runner(trial, FORM, "offers", "Spare basil", 3)
    with pytest.raises(TimeoutError):
        runner.advance(3)
    detail = runner.advance(10)
    assert detail["attempts"] == 3 and trial.calls == 2
    assert detail["pending"] == "window"
    assert runner.advance(10) == detail
    assert attempted == ["offers", "named", "named"]


# Notebook checks (#909): the prediction, the offers control, the prompts, the feedback and the reset.
NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "plan_compiler" / "notebook.ipynb"
ANSWER_TERMS = (
    "List the seed offer",
    "Ask the writer for details",
    "Budget exhausted before window",
    "Hold for review",
)
PREDICTION_OPTIONS = ("visit", "skip")


@pytest.mark.parametrize(
    "guess,message",
    [
        ("None", "No prediction yet"),
        ('"visit"', "Not yet. Follow the edge the desk takes after offers"),
        ('"skip"', "Right. The code gives this answer."),
    ],
    ids=["blank", "wrong", "right"],
)
def test_notebook_learner_path_for_each_prediction(tmp_path, guess, message):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "run", guess=guess)["outputs"]
    assert message in outputs["pc-reveal"]
    assert "Budget exhausted before window" in outputs["pc-reveal"]
    assert "Scripted answer to “offers”: 0.96 probability of yes." in outputs["pc-input"]
    for prompt in (
        "Is the writer offering spare seeds?",
        "Does the offer name the plant?",
        "Does it specify a pickup time?",
        "Does the writer request a specific kind of seed?",
    ):
        assert prompt in outputs["pc-input"]


@pytest.mark.parametrize(
    "value,lines",
    [
        (
            "0.10",
            [
                "default: the desk reached wanted, then the run ended at: Ask the writer for details",
                "challenge: the desk reached wanted, then the run ended at: Ask the writer for details",
            ],
        ),
        (
            "0.50",
            [
                "default: the desk never reached wanted. The run ended at: Review an uncertain answer",
                "challenge: the desk never reached wanted. The run ended at: Review an uncertain answer",
            ],
        ),
        (
            "0.96",
            [
                "default: the desk never reached wanted. The run ended at: List the seed offer",
                "challenge: the desk never reached wanted. The run ended at: Budget exhausted before window. Hold for review.",
            ],
        ),
    ],
    ids=["shipped-0.10", "invited-0.50", "original-0.96"],
)
def test_notebook_each_offers_value_feedback_follows_the_computed_result(tmp_path, value, lines):
    outputs = run_learner_path(
        NOTEBOOK,
        tmp_path / value,
        guess='"skip"',
        edits={"OFFERS_PROBABILITY = 0.10": f"OFFERS_PROBABILITY = {value}"},
    )["outputs"]
    for line in lines:
        assert line in outputs["pc-feedback"]
    assert "The reset matches the first reveal." in outputs["pc-reset"]
