"""Coverage for overlapping meeting windows and bounded context."""

from __future__ import annotations

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.meeting_delta import Turn, collect, run
from jev_cookbook.labs.trial import Trial


def test_replays_are_free_but_identical_replies_from_different_turns_count():
    report = run()
    assert report["calls"] == 4
    assert report["details"] == {"commitments": [2, 4], "review": [], "duplicates": 3}
    states = [row["state"] for row in report["trace"]]
    assert [state["current"]["seq"] for state in states] == [1, 2, 3, 4]
    assert [[turn["seq"] for turn in s["context"]] for s in states] == [[], [1], [1, 2], [2, 3]]
    assert states[1]["current"]["text"] == states[3]["current"]["text"] == "I will."


def test_tentative_reply_needs_review_once_despite_replay():
    report = run(challenge=True)
    assert report["calls"] == 4
    assert report["details"] == {"commitments": [2], "review": [4], "duplicates": 3}


def test_backend_controls_extraction_at_both_boundaries():
    def script(state, questions, rng):
        assert set(questions) == {"commitment"}
        return {"commitment": {1: 0.85, 2: 0.15, 3: 0.84, 4: 0.16}[state["current"]["seq"]]}

    report = run(backend=ScriptedBackend(script))
    assert report["calls"] == 4
    assert report["details"] == {"commitments": [1], "review": [3, 4], "duplicates": 3}


@pytest.mark.parametrize(
    ("later", "reason"),
    [
        (Turn(3, "Ari", "I cannot."), "changed"),
        (Turn(3, "Dee", "I can."), "changed"),
        (Turn(2, "Ari", "Wait a second."), "out of order"),
    ],
)
def test_conflicting_replay_or_late_arrival_requires_rebuild(later, reason):
    trial = Trial(None, lambda state, questions, rng: {"commitment": 0.96})
    first = Turn(3, "Ari", "I can.")
    with pytest.raises(ValueError, match=reason):
        collect(trial, [[first], [first, later]])
    assert trial.calls == 1


def test_empty_windows_do_no_work():
    report = collect(Trial(None, lambda *_: pytest.fail("unexpected decision")), [[], []])
    assert report["calls"] == 0
    assert report["details"] == {"commitments": [], "review": [], "duplicates": 0}
