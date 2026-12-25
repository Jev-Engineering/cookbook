"""The draft is the subject of the review, never a request for a section."""

from pathlib import Path

import pytest

from jev_cookbook import Choice, ScriptedBackend
from jev_cookbook.labs.question_lint import draft_for, duplicate_groups, lint, run
from jev_cookbook.labs.trial import Trial
from tests.lab_checks import run_learner_path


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


# The answers this lab reveals, and the options its prediction question lists. tests/lab_checks.py
# reads both from this file, and checks the notebook before its prediction cell against them.
ANSWER_TERMS = ("duplicate descriptions", "revise")
PREDICTION_OPTIONS = ("0", "1", "3")

NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "question_lint" / "notebook.ipynb"
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"1"', "Not yet. Read the wording check"),
    ("right", '"0"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    outputs = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)["outputs"]
    assert message in outputs["lint-reveal"]
    assert "The reset matches the first reveal." in outputs["lint-reset"]


def test_equal_descriptions_after_normalizing_stop_before_any_call():
    edited = run(profile="  announce a   LOCAL change. ")
    assert edited["calls"] == 0
    assert edited["outcome"] == "Revise draft -> duplicate descriptions"
    assert edited["details"] == {
        "status": "revise",
        "errors": ["duplicate descriptions"],
        "review": [],
    }
    assert duplicate_groups(draft_for(profile="  announce a   LOCAL change. ")) == {
        "announce a local change.": ["notice", "profile"]
    }
    assert duplicate_groups(draft_for()) == {}
    assert run(profile="Tell a resident's story.") == run()


def test_the_edited_profile_in_the_notebook_is_refused_with_its_normalized_text(tmp_path):
    outputs = run_learner_path(
        NOTEBOOK,
        tmp_path / "edited",
        guess="None",
        edits={
            'PROFILE = "Tell a resident\'s story."': 'PROFILE = "  announce a   LOCAL change. "'
        },
    )["outputs"]
    assert "Status: revise" in outputs["lint-feedback"]
    assert "Calls: 0" in outputs["lint-feedback"]
    assert "{'announce a local change.': ['notice', 'profile']}" in outputs["lint-feedback"]


def test_a_duplicate_before_a_blank_description_is_reported_as_a_duplicate():
    draft = Choice(
        instructions="Which section?",
        criteria={"a": "Same text.", "b": "same  TEXT.", "c": " "},
    )
    trial = Trial(None, lambda state, questions, rng: {})
    assert lint(trial, {}, draft) == {
        "status": "revise",
        "errors": ["duplicate descriptions"],
        "review": [],
    }
    assert trial.calls == 0
