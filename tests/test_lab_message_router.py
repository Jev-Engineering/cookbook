"""Exercise the planner with delayed replies, duplicate events and uncertain stops."""

from __future__ import annotations

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.message_router import Message, Start, plan, run
from jev_cookbook.labs.trial import Trial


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
