"""A teacher can agree with the local rule and still be wrong."""

from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs import proxy_drift
from jev_cookbook.labs.proxy_drift import TITLES, run, serve
from jev_cookbook.labs.trial import Trial
from tests.lab_answers import enable_live, live_lab, route_capped, route_run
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


# Notebook checks (#909): the prediction, the word control, the audits, the early switch and the reset.
NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "proxy_drift" / "notebook.ipynb"
ANSWER_TERMS = ("retired after event 7", "retired after event 11", "Proxy still active")
PREDICTION_OPTIONS = ("remote", "onsite")
# The teacher's remote weights, one per title in order, as in the lab's run().
TEACHER_REMOTE = (96, 3, 89, 92, 95, 5, 91, 8, 98, 9, 86, 2)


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


def test_notebook_virtual_moves_the_retirement_from_seven_to_eleven(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "virtual", guess='"onsite"')["outputs"]
    feedback = outputs["pd-feedback"]
    assert "Audits that disagreed, before: [5, 7] · after: [7, 11]" in feedback
    assert "Retired after event, before: 7" in feedback
    assert "Retired after event, after: 11" in feedback
    assert "Readers saw wrong labels at: [4, 7, 11]" in feedback
    assert "The reset matches the first reveal." in outputs["pd-reset"]


@pytest.mark.parametrize("word", ["live", "stream"])
def test_notebook_a_word_that_changes_no_label_is_reported_as_such(tmp_path, word):
    outputs = run_learner_path(
        NOTEBOOK,
        tmp_path / word,
        guess='"onsite"',
        edits={'EXTRA_WORD = "virtual"': f'EXTRA_WORD = "{word}"'},
    )["outputs"]
    assert f"Adding '{word}' changes no proxy label." in outputs["pd-feedback"]
    assert "Retired after event, after: 7" in outputs["pd-feedback"]


def test_an_earlier_switch_changes_events_five_and_seven_only_in_the_default():
    # Scripted teacher: events 1 and 2 disagree with the proxy, so the switch comes at event 2.
    weights = list(TEACHER_REMOTE)
    weights[0], weights[1] = 2, 96

    def script(state, questions, rng):
        return {
            "venue": {
                "remote": weights[TITLE_INDEX[state["title"]]],
                "onsite": 100 - weights[TITLE_INDEX[state["title"]]],
            }
        }

    TITLE_INDEX = {title: index for index, title in enumerate(proxy_drift.TITLES)}
    base = proxy_drift.run()
    early = proxy_drift.run(backend=ScriptedBackend(script))
    assert early["details"]["demoted_after"] == 2
    changed = [
        row["event"]
        for row, other in zip(base["details"]["history"], early["details"]["history"], strict=True)
        if row["released"] != other["released"]
    ]
    assert changed == [5, 7]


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
    assert "Adding 'live' changes no proxy label." in outputs["pd-feedback"]
    assert "Outcome, default: Proxy retired after event 7." in outputs["pd-experiment"]


# Live route (#915 part 2): typed teacher answers, withheld events and request counts.

REMOTE_WEIGHTS = (96, 3, 89, 92, 95, 5, 91, 8, 98, 9, 86, 2)


def teacher(**overrides):
    """Typed teacher answers. Keys are titles; values are the remote probability (0 to 1)."""
    by_title = {t: w / 100 for t, w in zip(TITLES, REMOTE_WEIGHTS, strict=True)}
    by_title.update(overrides)

    def respond(state, questions):
        remote = by_title[state["title"]]
        return {"venue": {"remote": remote, "onsite": 1 - remote}}

    return respond


def test_live_route_matches_the_scripted_outcomes(monkeypatch):
    enable_live(monkeypatch)
    default, _, service = route_run("proxy_drift", teacher())
    assert default["outcome"] == "Proxy retired after event 7. Readers saw 3 errors."
    assert default["calls"] == len(service.calls) == 11
    challenge, _, service = route_run("proxy_drift", teacher(), challenge=True)
    assert challenge["outcome"] == "Proxy still active. Readers saw 5 errors."
    assert challenge["calls"] == len(service.calls) == 8


def test_unexpected_remote_judgment_for_the_virtual_qa_changes_the_error_count(monkeypatch):
    enable_live(monkeypatch)
    evidence, _, service = route_run("proxy_drift", teacher(**{"Virtual Q&A from home": 0.2}))
    assert evidence["outcome"] == "Proxy retired after event 7. Readers saw 4 errors."
    assert 9 in evidence["details"]["error_events"]
    assert evidence["details"]["withheld"] == []
    assert len(service.calls) == 11


def test_two_withheld_events_are_counted_in_the_plural(monkeypatch):
    enable_live(monkeypatch)
    evidence, _, service = route_run(
        "proxy_drift",
        teacher(**{"Bookbinding in Studio A": 0.5, "Dial in for an artist talk": 0.5}),
    )
    assert evidence["details"]["withheld"] == [10, 11]
    assert evidence["outcome"] == (
        "Proxy retired after event 7. Readers saw 3 errors. "
        "2 events withheld, because the teacher was unsure."
    )
    assert len(service.calls) == 11


def test_a_withheld_event_is_counted_in_the_outcome(monkeypatch):
    enable_live(monkeypatch)
    evidence, _, service = route_run("proxy_drift", teacher(**{"Bookbinding in Studio A": 0.5}))
    assert evidence["details"]["withheld"] == [10]
    assert evidence["outcome"] == (
        "Proxy retired after event 7. Readers saw 3 errors. "
        "1 event withheld, because the teacher was unsure."
    )
    assert evidence["details"]["history"][9]["released"] is None
    assert len(service.calls) == 11


@pytest.mark.parametrize(("remote", "judgment"), [(0.20, "onsite"), (0.21, None)])
def test_teacher_cutoff_is_inclusive_on_the_live_route(monkeypatch, remote, judgment):
    enable_live(monkeypatch)
    # Event 7 is a local audit. The proxy labels it onsite; the teacher's remote 0.20 gives onsite 0.80
    # (accepted, and it matches the proxy); 0.21 gives onsite 0.79 (unsure, so not scored).
    evidence, _, service = route_run(
        "proxy_drift", teacher(**{"Join a video-only sketch club": remote})
    )
    assert evidence["details"]["history"][6]["teacher"] == judgment
    assert evidence["details"]["demoted_after"] == 9
    assert len(service.calls) == 10


def test_request_cap_stops_the_stream_at_the_sixth_event(monkeypatch):
    enable_live(monkeypatch)
    report, service = route_capped("proxy_drift", teacher(), challenge=False, max_requests=5)
    assert report.stop is not None and report.stop.reason == "budget exhausted"
    assert report.stop.decisions == len(service.calls) == 5
    assert report.results == ()


def test_an_empty_stream_serves_nothing_and_makes_no_request(monkeypatch):
    from jev_cookbook.labs.trial import Trial

    enable_live(monkeypatch)
    report, service = live_lab(
        "proxy_drift-empty", teacher(), lambda backend: serve(Trial(backend, None), [], False)
    )
    assert report == {
        "history": [],
        "demoted_after": None,
        "audit_matches": 0,
        "scorable_audits": 0,
    }
    assert service.calls == []
