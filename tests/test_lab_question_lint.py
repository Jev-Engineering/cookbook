"""The draft is the subject of the review, never a request for a section."""

from pathlib import Path

import pytest

from jev_cookbook import Choice, ScriptedBackend
from jev_cookbook.labs.question_lint import PITCH, draft_for, duplicate_groups, lint, run
from jev_cookbook.labs.trial import Trial
from tests.lab_answers import fixed, live_lab, route_run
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


# -- live route with alternate typed answers (#915) -------------------------------------------
# Python checks the draft's wording first; a draft it rejects never reaches the model. A Noul at or
# above 0.8 is a definite error, one above 0.2 is kept for review, and the rest pass.


CLEAN = {"bundled": 0.04, "unsupported": 0.08, "overlap": 0.06}


def test_live_clean_draft_passes_in_one_request(typed_live):
    evidence, live, service = route_run("question_lint", fixed(**CLEAN))
    assert evidence["outcome"] == "Draft passes"
    assert evidence["details"] == {"status": "pass", "errors": [], "review": []}
    assert evidence["calls"] == len(service.calls) == live["attempts"] == 1


def test_live_bundled_and_unsupported_draft_is_sent_back_for_revision(typed_live):
    evidence, _, service = route_run(
        "question_lint",
        fixed(bundled=0.96, unsupported=0.92, overlap=0.06),
        challenge=True,
    )
    assert evidence["outcome"] == "Revise draft -> bundled, unsupported"
    assert evidence["details"]["errors"] == ["bundled", "unsupported"]
    assert evidence["calls"] == len(service.calls) == 1


def test_live_unexpected_overlap_is_a_definite_error(typed_live):
    evidence, _, _ = route_run("question_lint", fixed(**{**CLEAN, "overlap": 0.90}))
    assert evidence["outcome"] == "Revise draft -> overlap"


@pytest.mark.parametrize(
    ("overlap", "status", "outcome"),
    [
        (0.20, "pass", "Draft passes"),
        (0.21, "review", "Review draft -> overlap"),
        (0.50, "review", "Review draft -> overlap"),
        (0.80, "revise", "Revise draft -> overlap"),
    ],
    ids=["at_0.2_passes", "just_above_0.2_reviews", "middle_reviews", "at_0.8_is_an_error"],
)
def test_live_thresholds_split_pass_review_and_revise(typed_live, overlap, status, outcome):
    evidence, _, _ = route_run("question_lint", fixed(**{**CLEAN, "overlap": overlap}))
    assert evidence["details"]["status"] == status
    assert evidence["outcome"] == outcome


def test_live_duplicate_description_after_normalizing_is_rejected_with_zero_requests(typed_live):
    def must_not_send(state, questions):
        raise AssertionError("a rejected draft must not reach the model")

    evidence, service = live_lab(
        "question_lint", must_not_send, run, profile="  announce a   LOCAL change. "
    )
    assert evidence["calls"] == 0 and service.calls == []
    assert evidence["outcome"] == "Revise draft -> duplicate descriptions"
    assert evidence["details"]["status"] == "revise"
    assert evidence["details"]["review"] == []


@pytest.mark.parametrize(
    ("draft", "error"),
    [
        (
            Choice(instructions="   ", criteria={"notice": "Local", "profile": "Story"}),
            "missing instructions",
        ),
        (
            Choice(instructions="Which section?", criteria={"notice": "Local", "profile": "  "}),
            "missing description",
        ),
    ],
    ids=["blank_question", "blank_description"],
)
def test_live_other_rejected_drafts_make_zero_requests(typed_live, draft, error):
    def must_not_send(state, questions):
        raise AssertionError("a rejected draft must not reach the model")

    evidence, service = live_lab(
        "question_lint",
        must_not_send,
        lambda backend: lint(Trial(backend, None), PITCH, draft),
    )
    assert service.calls == []
    assert evidence["status"] == "revise" and evidence["errors"] == [error]
    assert evidence["review"] == []


def test_live_decided_defect_and_open_review_are_named_apart(typed_live):
    evidence, _, service = route_run(
        "question_lint", fixed(bundled=0.96, unsupported=0.04, overlap=0.50)
    )
    assert evidence["outcome"] == "Revise draft -> bundled; overlap waits for review"
    assert evidence["details"]["errors"] == ["bundled"]
    assert evidence["details"]["review"] == ["overlap"]
    assert evidence["calls"] == len(service.calls) == 1


def test_live_two_open_reviews_under_a_decided_error_are_both_named_as_waiting(typed_live):
    evidence, _, _ = route_run("question_lint", fixed(bundled=0.50, unsupported=0.50, overlap=0.90))
    assert evidence["outcome"] == "Revise draft -> overlap; bundled, unsupported wait for review"
    assert evidence["details"]["errors"] == ["overlap"]
    assert evidence["details"]["review"] == ["bundled", "unsupported"]
