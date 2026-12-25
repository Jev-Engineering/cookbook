"""Validate the whole form and charge attempts across pauses and failures."""

from graphlib import CycleError
from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.plan_compiler import FORM, Runner, Step, run
from jev_cookbook.labs.trial import Trial
from tests.lab_answers import enable_live
from tests.lab_checks import run_learner_path
from tests.lab_route import capped, run_once, scenario_stop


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


# Live route (#915 part 2): typed answers per question, a checkpoint and a resume under one cap.

FORM_ANSWERS = {"offers": 0.96, "named": 0.94, "window": 0.82, "wanted": 0.11}


def form_respond(**overrides):
    """Typed yes-probabilities by question name. Each request asks one question."""
    answers = {**FORM_ANSWERS, **overrides}

    def respond(state, questions):
        return {name: answers[name] for name in questions}

    return respond


def test_live_route_matches_both_scripted_controls(monkeypatch):
    enable_live(monkeypatch)
    default, _, service = run_once("plan_compiler", form_respond())
    assert default["outcome"] == "List the seed offer"
    assert default["calls"] == len(service.calls) == 3
    challenge, _, service = run_once("plan_compiler", form_respond(), challenge=True)
    assert challenge["outcome"] == "Budget exhausted before window. Hold for review."
    assert challenge["details"]["cap"] == 2
    assert challenge["calls"] == len(service.calls) == 2


def test_an_unexpected_no_on_the_offer_takes_the_wanted_branch(monkeypatch):
    enable_live(monkeypatch)
    evidence, _, service = run_once("plan_compiler", form_respond(offers=0.03, wanted=0.95))
    assert evidence["details"]["visited"] == ["offers", "wanted"]
    assert evidence["outcome"] == "List the seed request"
    assert len(service.calls) == 2


@pytest.mark.parametrize(
    ("window", "terminal", "outcome"),
    [
        (0.80, "list_offer", "List the seed offer"),  # inclusive yes cutoff
        (0.79, "review", "Review an uncertain answer"),
        (0.20, "clarify", "Ask the writer for details"),  # inclusive no cutoff
        (0.21, "review", "Review an uncertain answer"),
    ],
)
def test_near_tie_at_each_cutoff_on_the_live_route(monkeypatch, window, terminal, outcome):
    enable_live(monkeypatch)
    evidence, _, service = run_once("plan_compiler", form_respond(window=window), challenge=False)
    assert evidence["details"]["terminal"] == terminal
    assert evidence["outcome"] == outcome
    assert len(service.calls) == 3


def test_a_low_confidence_named_answer_holds_the_plan_for_review(monkeypatch):
    enable_live(monkeypatch)
    evidence, _, service = run_once("plan_compiler", form_respond(named=0.5))
    assert evidence["outcome"] == "Review an uncertain answer"
    assert evidence["details"]["visited"] == ["offers", "named"]
    assert evidence["details"]["terminal"] == "review"
    assert len(service.calls) == 2


def test_zero_cap_sends_nothing_and_holds_at_the_entry(monkeypatch):
    enable_live(monkeypatch)
    live, service = capped("plan_compiler-zero", form_respond(), max_requests=3)
    with live:
        runner = Runner(
            Trial(live.backend, lambda *_: pytest.fail("unexpected request")),
            FORM,
            "offers",
            "Spare basil",
            0,
        )
        checkpoint = runner.advance(3)
    assert checkpoint["attempts"] == 0 and checkpoint["pending"] == "offers"
    assert service.calls == []


def test_checkpoint_and_resume_charge_one_cap_across_both_pauses(monkeypatch):
    enable_live(monkeypatch)
    live, service = capped("plan_compiler-resume", form_respond(), max_requests=3)
    with live:
        runner = Runner(
            Trial(live.backend, lambda *_: pytest.fail("unexpected request")),
            FORM,
            "offers",
            "Spare basil seeds",
            3,
        )
        checkpoint = runner.advance(1)
        resumed = runner.advance(1)
        final = runner.advance(10)
        assert runner.advance(10) == final  # a finished plan sends nothing more
    assert checkpoint["attempts"] == 1 and resumed["attempts"] == 2
    assert final["attempts"] == 3 and final["terminal"] == "list_offer"
    assert [list(row["questions"]) for row in live.backend.trace] == [
        ["offers"],
        ["named"],
        ["window"],
    ]
    assert len(service.calls) == 3


def test_a_live_budget_below_the_lab_cap_stops_the_resumed_plan(monkeypatch):
    enable_live(monkeypatch)
    report, service = scenario_stop(
        "plan_compiler", form_respond(), challenge=False, max_requests=2
    )
    assert report.stop is not None and report.stop.reason == "budget exhausted"
    assert report.stop.decisions == len(service.calls) == 2
    questions = [list(call["questions"]) for call in service.calls]
    assert questions == [["offers"], ["named"]], (
        "the resumed plan must not repeat the first question"
    )
    assert report.results == ()
