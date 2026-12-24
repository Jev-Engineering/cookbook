"""A teacher can agree with the local rule and still be wrong."""

from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.proxy_drift import TITLES, run, serve
from jev_cookbook.labs.trial import Trial
from tests.lab_checks import run_learner_path


def test_demotion_applies_only_to_future_releases():
    result = run()
    report = result["details"]
    rows = report["history"]
    assert result["calls"] == 11
    assert [r["event"] for r in rows if r["audit"]] == [1, 2, 3, 4, 5, 7]
    assert (report["audit_matches"], report["scorable_audits"]) == (4, 6)
    assert report["demoted_after"] == 7
    assert report["error_events"] == [4, 5, 7]
    assert rows[6]["released"] == "onsite" and rows[6]["teacher"] == "remote"
    assert [r["source"] for r in rows] == ["proxy"] * 7 + ["teacher"] * 5
    assert all(set(call["state"]) == {"title"} for call in result["trace"])


def test_shifted_sampling_hides_errors_despite_perfect_audit_record():
    result = run(challenge=True)
    report = result["details"]
    rows = report["history"]
    assert result["calls"] == 8
    assert [r["event"] for r in rows if r["audit"]] == [1, 2, 3, 4, 6, 8, 10, 12]
    assert (report["audit_matches"], report["scorable_audits"]) == (8, 8)
    assert report["demoted_after"] is None
    assert rows[3]["released"] == rows[3]["teacher"] == "remote"
    assert report["error_events"] == [4, 5, 7, 9, 11]
    assert report["withheld"] == []


def test_uncertain_audits_do_not_trigger_demotion():
    def tied(state, questions, rng):
        return {"venue": {"remote": 1, "onsite": 1}}

    report = run(backend=ScriptedBackend(tied))["details"]
    assert report["demoted_after"] is None
    assert report["scorable_audits"] == 0
    assert report["withheld"] == []


def test_uncertain_teacher_after_demotion_withholds_instead_of_guessing():
    def disagree_twice(state, questions, rng):
        if state["title"] == TITLES[0]:
            return {"venue": "onsite"}
        if state["title"] == TITLES[1]:
            return {"venue": "remote"}
        return {"venue": {"onsite": 7, "remote": 3}}

    report = run(backend=ScriptedBackend(disagree_twice))["details"]
    assert report["demoted_after"] == 2
    assert report["error_events"] == []
    assert report["withheld"] == list(range(3, 13))


def test_rolling_window_evicts_old_disagreement():
    answers = iter(["onsite", "onsite", "remote", "onsite"])

    def script(state, questions, rng):
        return {"venue": next(answers)}

    report = serve(Trial(None, script), TITLES[:4], audit_even=False)
    assert report["audit_matches"] == 2
    assert report["demoted_after"] is None


# Notebook checks (#909): the prediction, the word control, the titles and the reset.
NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "proxy_drift" / "notebook.ipynb"
ANSWER_TERMS = ("retired after event 7", "retired after event 11", "Proxy still active")
PREDICTION_OPTIONS = ("remote", "onsite")


@pytest.mark.parametrize(
    "guess,message",
    [
        ("None", "No prediction yet"),
        ('"remote"', "Not yet. Check the proxy's two words against the title"),
        ('"onsite"', "Right. The code gives this answer."),
    ],
    ids=["blank", "wrong", "right"],
)
def test_notebook_learner_path_for_each_prediction(tmp_path, guess, message):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "run", guess=guess)["outputs"]
    assert message in outputs["pd-reveal"]
    assert "Outcome: Proxy retired after event 7. Readers saw 3 errors." in outputs["pd-reveal"]
    assert "Join a video-only sketch club" in outputs["pd-input"]


def test_notebook_virtual_changes_events_five_and_nine_and_the_reset_matches(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "virtual", guess='"onsite"')["outputs"]
    assert (
        "5      Join a virtual tour with a headset        onsite        remote"
        in outputs["pd-feedback"]
    )
    assert "9      Virtual Q&A from home" in outputs["pd-feedback"]
    assert "Retired after event, after: 11" in outputs["pd-feedback"]
    assert "The reset matches the first reveal." in outputs["pd-reset"]


def test_notebook_live_changes_no_label_and_says_so(tmp_path):
    outputs = run_learner_path(
        NOTEBOOK,
        tmp_path / "live",
        guess='"onsite"',
        edits={'EXTRA_WORD = "virtual"': 'EXTRA_WORD = "live"'},
    )["outputs"]
    assert (
        "No title contains 'live', so the proxy's label of every event stays the same."
        in outputs["pd-feedback"]
    )
    assert "Outcome, default: Proxy retired after event 7." in outputs["pd-experiment"]
