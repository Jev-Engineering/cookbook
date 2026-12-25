"""Exercise the planner with delayed replies, duplicate events and uncertain stops."""

from __future__ import annotations

from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.message_router import Message, Start, plan, run
from jev_cookbook.labs.trial import Trial
from tests.lab_answers import enable_live, live_lab, route_capped, route_run
from tests.lab_checks import run_learner_path


def test_only_the_challenge_retracts_the_older_entry():
    normal, correction = run(), run(challenge=True)
    assert (normal["calls"], normal["outcome"]) == (3, "Replay changelog then index")
    assert (correction["calls"], correction["outcome"]) == (4, "Replay index")
    assert normal["trace"] == correction["trace"][:3]
    for result in (normal, correction):
        assert result["details"]["naive_replay"] == ["changelog", "index"]
        assert result["details"]["steered"] == ["lead"]
    assert normal["details"]["replay"] == ["changelog", "index"]
    assert correction["details"]["replay"] == ["index"]
    assert correction["details"]["cancelled"] == ["changelog"]
    last = correction["trace"][-1]
    assert set(last["questions"]) == {"route", "stop"}
    assert last["state"]["addressed"] == normal["trace"][1]["state"]["message"]
    assert last["state"]["guidance"] == [normal["trace"][0]["state"]["message"]]


@pytest.mark.parametrize(
    ("suggestion", "stop"),
    [
        ({"interrupt": 89, "steer": 11}, 0.99),
        ("interrupt", 0.89),
        ("queue", 0.97),
        ("steer", 0.01),  # A pending task cannot steer the active turn.
    ],
)
def test_unresolved_correction_holds_the_queue(suggestion, stop):
    def script(state, questions, rng):
        if state["reply_to"] == "changelog":
            return {"route": suggestion, "stop": stop}
        return {"route": "queue" if state["reply_to"] is None else "steer", "stop": 0.01}

    result = run(challenge=True, backend=ScriptedBackend(script))
    assert result["outcome"] == "Review the message"
    details = result["details"]
    assert details["blocked_by"] == "correction"
    assert details["held"] == ["changelog", "index"]
    assert details["replay"] == details["cancelled"] == []


def boundary_script(state, questions, rng):
    if state["message"] == "Stop this task.":
        return {"route": {"interrupt": 9, "steer": 1}, "stop": 0.90}
    return {"route": {"queue": 9, "steer": 1}, "stop": 0.10}


def simulate(*messages):
    return plan(Trial(None, boundary_script), "Draft a guide.", list(messages))


def test_cancel_by_id_preserves_order_even_after_redelivery():
    second = Message("b", "Read the notes.")
    cancel = Message("d", "Stop this task.", "b")
    result = simulate(
        Message("c", "Sort the index."),
        second,
        Message("a", "Read the notes."),
        cancel,
        second,
        cancel,
    )
    assert result["calls"] == 4
    assert result["details"]["naive_replay"] == ["c", "b", "a"]
    assert result["details"]["cancelled"] == ["b"]
    assert result["details"]["replay"] == ["c", "a"]


@pytest.mark.parametrize(
    ("target", "calls", "outcome"),
    [
        ("current", 2, "Pause current work"),
        (None, 2, "Review the message"),
        ("missing", 1, "Review the message"),
    ],
)
def test_active_or_unresolved_stop_never_releases_work(target, calls, outcome):
    result = simulate(
        Message("a", "Sort the index."),
        Message("b", "Stop this task.", target),
        Message("c", "Read the notes."),
    )
    assert (result["calls"], result["outcome"]) == (calls, outcome)
    assert result["details"]["held"] == ["a"]
    assert result["details"]["unread"] == ["c"]
    assert result["details"]["replay"] == result["details"]["cancelled"] == []


def test_conflicting_delivery_cannot_overwrite_a_queued_event():
    with pytest.raises(ValueError, match="two different events"):
        simulate(Message("a", "Sort the index."), Message("a", "Read the notes."))


def test_cancel_before_and_after_worker_dispatch():
    jobs = [Message("changelog", "Update the changelog."), Message("index", "Refresh the index.")]
    cancel = Message("correction", "Stop this task.", "changelog")
    dispatch = Start("changelog")

    early = simulate(*jobs, cancel, dispatch)
    assert early["calls"] == 3
    assert early["details"]["cancelled"] == ["changelog"]
    assert early["details"]["started"] == []
    assert early["details"]["replay"] == ["index"]

    late = simulate(*jobs, dispatch, cancel)
    assert late["outcome"] == "changelog already started"
    assert late["calls"] == 2
    assert late["details"]["started"] == ["changelog"]
    assert late["details"]["cancelled"] == late["details"]["replay"] == []
    assert late["details"]["held"] == ["index"]
    assert late["details"]["blocked_by"] == "correction"


def test_dispatch_cannot_jump_the_queue():
    with pytest.raises(ValueError, match="first pending"):
        simulate(Message("a", "Sort the index."), Message("b", "Read the notes."), Start("b"))


# Notebook checks (#909): the prediction, the stop-score control, the race and the reset.
NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "message_router" / "notebook.ipynb"
ANSWER_TERMS = (
    "Replay changelog then index",
    "Replay index",
    "Review the message",
    "cancelled",
    "already started",
)
PREDICTION_OPTIONS = ("cancelled", "held")


@pytest.mark.parametrize(
    "guess,message",
    [
        ("None", "No prediction yet"),
        ('"held"', "Not yet. Compare the correction's stop score with the 0.90"),
        ('"cancelled"', "Right. The code gives this answer."),
    ],
    ids=["blank", "wrong", "right"],
)
def test_notebook_learner_path_for_each_prediction(tmp_path, guess, message):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "run", guess=guess)["outputs"]
    assert message in outputs["mr-reveal"]
    assert "Replay changelog then index" in outputs["mr-reveal"]
    assert "before dispatch" in outputs["mr-race"]
    assert "changelog already started" in outputs["mr-race"]


@pytest.mark.parametrize(
    "stop,line",
    [
        ("0.89", "Python does not trust the correction at this stop score, so it waits."),
        ("0.90", "Python cancels changelog at this stop score."),
        ("0.98", "Python cancels changelog at this stop score."),
    ],
    ids=["shipped-0.89", "invited-0.90", "original-0.98"],
)
def test_notebook_each_stop_score_feedback_follows_the_computed_result(tmp_path, stop, line):
    outputs = run_learner_path(
        NOTEBOOK,
        tmp_path / stop,
        guess='"held"',
        edits={"CORRECTION_STOP = 0.89": f"CORRECTION_STOP = {stop}"},
    )["outputs"]
    assert line in outputs["mr-feedback"]
    assert "The reset matches the first reveal." in outputs["mr-reset"]


# Live route (#915 part 2): typed answers through the live backend, with request counts.

OPENING = "Open the introduction with a failure case."
CHANGELOG = "After that, update the changelog."
INDEX = "Then refresh the index."
CORRECTION = "Skip the changelog."


def routed(overrides=None, correction_stop=0.98):
    """Typed answers keyed by message text. Each value is (route, stop) or a full spec."""
    specs = {
        OPENING: ({"steer": 0.95, "queue": 0.05}, 0.01),
        CHANGELOG: ({"queue": 0.94, "steer": 0.06}, 0.02),
        INDEX: ({"queue": 0.94, "steer": 0.06}, 0.02),
        CORRECTION: ({"interrupt": 0.96, "steer": 0.04}, correction_stop),
    }
    specs.update(overrides or {})

    def respond(state, questions):
        route, stop = specs[state["message"]]
        return {"route": route, "stop": stop}

    return respond


def test_live_route_matches_the_scripted_outcomes_and_counts_each_request(monkeypatch):
    enable_live(monkeypatch)
    evidence, live, service = route_run("message_router", routed())
    assert evidence["outcome"] == "Replay changelog then index"
    assert evidence["calls"] == len(service.calls) == live["decisions"] == 3
    assert evidence["details"]["replay"] == ["changelog", "index"]
    evidence, live, service = route_run("message_router", routed(), challenge=True)
    assert evidence["outcome"] == "Replay index"
    assert evidence["details"]["cancelled"] == ["changelog"]
    assert len(service.calls) == 4


def test_unexpected_steer_for_the_changelog_keeps_it_as_guidance_not_work(monkeypatch):
    enable_live(monkeypatch)
    evidence, live, service = route_run(
        "message_router", routed({CHANGELOG: ({"steer": 0.95, "queue": 0.05}, 0.02)})
    )
    details = evidence["details"]
    assert evidence["outcome"] == "Replay index"
    assert details["steered"] == ["lead", "changelog"]
    assert details["naive_replay"] == details["replay"] == ["index"]
    assert len(service.calls) == 3


def test_low_confidence_route_holds_the_queue_for_review(monkeypatch):
    enable_live(monkeypatch)
    evidence, live, service = route_run(
        "message_router", routed({INDEX: ({"queue": 0.85, "steer": 0.15}, 0.02)})
    )
    details = evidence["details"]
    assert evidence["outcome"] == "Review the message"
    assert details["blocked_by"] == "index"
    assert details["held"] == ["changelog"] and details["replay"] == []
    assert details["unread"] == []
    assert len(service.calls) == 3


@pytest.mark.parametrize(
    ("route", "stop", "outcome"),
    [
        # The route cutoff is 0.90, inclusive. The stop cutoff is 0.10, inclusive.
        ({"queue": 0.90, "steer": 0.10}, 0.10, "Replay changelog then index"),
        ({"queue": 0.89, "steer": 0.11}, 0.10, "Review the message"),
        ({"queue": 0.94, "steer": 0.06}, 0.11, "Review the message"),
    ],
)
def test_near_tie_at_each_cutoff_on_the_live_route(monkeypatch, route, stop, outcome):
    enable_live(monkeypatch)
    evidence, live, service = route_run("message_router", routed({INDEX: (route, stop)}))
    assert evidence["outcome"] == outcome
    assert len(service.calls) == 3


@pytest.mark.parametrize("stop", [0.90, 0.89])
def test_interrupt_needs_a_stop_score_of_at_least_0_90_on_the_live_route(monkeypatch, stop):
    enable_live(monkeypatch)
    evidence, live, service = route_run(
        "message_router", routed(correction_stop=stop), challenge=True
    )
    if stop == 0.90:
        assert evidence["outcome"] == "Replay index"
        assert evidence["details"]["cancelled"] == ["changelog"]
    else:
        assert evidence["outcome"] == "Review the message"
        assert evidence["details"]["held"] == ["changelog", "index"]
        assert evidence["details"]["cancelled"] == []
    assert len(service.calls) == 4


def test_request_cap_of_two_stops_before_the_third_message_and_sends_nothing_more(monkeypatch):
    enable_live(monkeypatch)
    report, service = route_capped("message_router", routed(), challenge=False, max_requests=2)
    assert report.stop is not None and report.stop.decisions == 2
    assert report.stop.reason == "budget exhausted"
    assert len(service.calls) == 2 and report.results == ()


def test_steered_messages_with_no_queue_say_so_instead_of_no_follow_ups(monkeypatch):
    enable_live(monkeypatch)
    everything_steers = routed(
        {
            CHANGELOG: ({"steer": 0.95, "queue": 0.05}, 0.01),
            INDEX: ({"steer": 0.95, "queue": 0.05}, 0.01),
        }
    )
    evidence, live, service = route_run("message_router", everything_steers)
    assert evidence["outcome"] == "Steered 3 messages. No follow-ups."
    assert evidence["details"]["steered"] == ["lead", "changelog", "index"]
    assert evidence["details"]["replay"] == []
    assert len(service.calls) == 3


def test_an_empty_session_makes_no_request(monkeypatch):
    from jev_cookbook.labs.message_router import plan
    from jev_cookbook.labs.trial import Trial

    enable_live(monkeypatch)
    evidence, service = live_lab(
        "message_router-empty", routed(), lambda backend: plan(Trial(backend, None), "Draft.", [])
    )
    assert evidence["outcome"] == "No follow-ups"
    assert evidence["calls"] == 0 and service.calls == []


def test_steered_count_and_cancelled_job_when_nothing_else_is_queued(monkeypatch):
    enable_live(monkeypatch)
    # lead steers, changelog queues, index steers, and the correction cancels the changelog.
    evidence, _, service = route_run(
        "message_router",
        routed({INDEX: ({"steer": 0.95, "queue": 0.05}, 0.01)}, correction_stop=0.98),
        challenge=True,
    )
    assert evidence["outcome"] == "Steered 2 messages, cancelled changelog. No follow-ups."
    assert evidence["details"]["steered"] == ["lead", "index"]
    assert evidence["details"]["replay"] == []
    assert len(service.calls) == 4


def test_a_single_steered_message_is_singular(monkeypatch):
    from jev_cookbook.labs.message_router import Message, plan
    from jev_cookbook.labs.trial import Trial

    enable_live(monkeypatch)
    evidence, service = live_lab(
        "message_router",
        routed(),
        lambda backend: plan(Trial(backend, None), "Draft.", [Message("lead", OPENING)]),
    )
    assert evidence["outcome"] == "Steered 1 message. No follow-ups."
    assert len(service.calls) == 1


def steer_script(state, questions, rng):
    if state["message"] == "Stop this task.":
        return {"route": {"interrupt": 9, "steer": 1}, "stop": 0.98}
    if state["message"].startswith("Note:"):
        return {"route": {"steer": 9, "queue": 1}, "stop": 0.10}
    return {"route": {"queue": 9, "steer": 1}, "stop": 0.10}


def test_two_cancelled_jobs_are_both_named_in_the_steered_outcome():
    result = plan(
        Trial(None, steer_script),
        "Draft a guide.",
        [
            Message("a", "Draft the intro."),
            Message("b", "Draft the outro."),
            Message("n1", "Note: keep it short."),
            Message("n2", "Note: use plain words."),
            Message("x", "Stop this task.", "a"),
            Message("y", "Stop this task.", "b"),
        ],
    )
    assert result["details"]["steered"] == ["n1", "n2"]
    assert result["details"]["cancelled"] == ["a", "b"]
    assert result["details"]["replay"] == []
    assert result["outcome"] == "Steered 2 messages, cancelled a, b. No follow-ups."
