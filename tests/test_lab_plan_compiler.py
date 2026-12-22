"""Validate the whole form and charge attempts across pauses and failures."""

from graphlib import CycleError

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.plan_compiler import FORM, Runner, Step, run
from jev_cookbook.labs.trial import Trial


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
