"""The draft is the subject of the review, never a request for a section."""

import pytest

from jev_cookbook import Choice, ScriptedBackend
from jev_cookbook.labs.question_lint import lint, run
from jev_cookbook.labs.trial import Trial


def test_one_call_checks_three_defects_without_running_the_draft():
    report = run()
    assert report["details"] == {"status": "pass", "errors": [], "review": []}
    assert report["calls"] == 1
    call = report["trace"][0]
    assert call["state"]["draft"]["type"] == "choice"
    assert set(call["state"]["draft"]["criteria"]) == {"notice", "profile"}
    assert set(call["questions"]) == {"bundled", "unsupported", "overlap"}
    assert all(q["type"] == "noul" for q in call["questions"].values())


def test_adding_a_fee_request_leaves_the_pitch_unchanged_and_flags_two_problems():
    default = run()
    challenge = run(challenge=True)
    assert challenge["calls"] == 1
    state = challenge["trace"][0]["state"]
    assert state["sample"] == default["trace"][0]["state"]["sample"]
    assert "photographer" in state["draft"]["instructions"]
    assert challenge["details"] == {
        "status": "revise",
        "errors": ["bundled", "unsupported"],
        "review": [],
    }


@pytest.mark.parametrize(
    ("prompt", "description", "issue"),
    [
        (" ", "Tell a resident's story.", "missing instructions"),
        ("Which section?", None, "missing description"),
        ("Which section?", "  ANNOUNCE   a local change. ", "duplicate descriptions"),
    ],
)
def test_invalid_wording_stops_before_a_call(prompt, description, issue):
    draft = Choice(
        instructions=prompt,
        criteria={"notice": "Announce a local change.", "profile": description},
    )
    trial = Trial(None, lambda state, questions, rng: {})
    assert lint(trial, {}, draft) == {"status": "revise", "errors": [issue], "review": []}
    assert trial.calls == 0


def test_injected_uncertainty_sends_even_the_short_draft_for_review():
    backend = ScriptedBackend(
        lambda state, questions, rng: {"bundled": 0.2, "unsupported": 0.5, "overlap": 0.1}
    )
    report = run(backend=backend)
    assert report["outcome"] == "Review draft -> unsupported"
    assert report["details"] == {"status": "review", "errors": [], "review": ["unsupported"]}


def test_a_revision_takes_priority_and_retains_borderline_findings():
    backend = ScriptedBackend(
        lambda state, questions, rng: {"bundled": 0.2, "unsupported": 0.79, "overlap": 0.8}
    )
    assert run(backend=backend)["details"] == {
        "status": "revise",
        "errors": ["overlap"],
        "review": ["unsupported"],
    }
