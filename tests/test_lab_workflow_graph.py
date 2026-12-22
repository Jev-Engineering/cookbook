"""A complete set of local choices can still describe a broken flowchart."""

from __future__ import annotations

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.trial import Trial
from jev_cookbook.labs.workflow_graph import ReviewNeeded, reconstruct, run, validate


def test_roles_control_which_links_are_requested():
    result = run()
    assert result["calls"] == 2
    assert set(result["trace"][1]["questions"]) == {
        "intake.next",
        "check.yes",
        "check.no",
        "label.next",
    }
    assert result["details"]["graph"] == {
        "shelve": {},
        "repair": {},
        "label": {"next": "shelve"},
        "intake": {"next": "check"},
        "check": {"yes": "label", "no": "repair"},
    }


def test_valid_local_destinations_can_strand_a_step():
    result = run(challenge=True)
    assert result["calls"] == 2
    assert result["trace"][1]["result"]["answers"]["check.yes"]["choice"] == "shelve"
    assert result["details"] == {"graph": None, "reason": "Unreachable steps include label"}


@pytest.mark.parametrize("role", ["unknown", {"action": 1, "test": 1}])
def test_unresolved_roles_prevent_any_destination_request(role):
    def script(state, questions, rng):
        return {step: role for step in questions}

    result = run(backend=ScriptedBackend(script))
    assert result["calls"] == 1
    assert result["details"]["graph"] is None
    assert "Unresolved choice" in result["outcome"]


@pytest.mark.parametrize("choice", ["unknown", {"a": 1, "b": 1}])
def test_unresolved_destinations_do_not_become_edges(choice):
    def script(state, questions, rng):
        if "a" in questions:
            return {"a": "action", "b": "stop"}
        return {"a.next": choice}

    with pytest.raises(ReviewNeeded, match=r"Unresolved choice for a\.next"):
        reconstruct({"a": "Log", "b": "Close"}, "a", Trial(None, script))


def test_a_single_terminal_step_has_no_relationship_questions():
    trial = Trial(None, lambda *_: {"done": "stop"})
    assert reconstruct({"done": "Complete."}, "done", trial) == {"done": {}}
    assert trial.calls == 1


@pytest.mark.parametrize(
    ("graph", "reason"),
    [
        ({"a": {"next": "missing"}}, "Invalid destination"),
        ({"a": {"yes": "b"}, "b": {}}, "Incomplete connections"),
        ({"a": {"yes": "b", "no": "b"}, "b": {}}, "Identical branch"),
        ({"a": {"next": "b"}, "b": {"next": "a"}}, "Cycle"),
        ({"a": {}, "b": {"next": "b"}}, "Unreachable"),
        ({"b": {}}, "Missing entry"),
    ],
)
def test_graph_guards(graph, reason):
    with pytest.raises(ReviewNeeded, match=reason):
        validate(graph, "a")


def test_injected_roles_move_the_branch_to_a_different_step():
    def script(state, questions, rng):
        if "intake" in questions:
            return {
                "intake": "test",
                "check": "action",
                "label": "action",
                "shelve": "stop",
                "repair": "stop",
            }
        return {
            "intake.yes": "check",
            "intake.no": "repair",
            "check.next": "label",
            "label.next": "shelve",
        }

    result = run(challenge=True, backend=ScriptedBackend(script))
    options = result["trace"][1]["questions"]["intake.yes"]["criteria"]
    assert options["check"]["role"] == "action"
    assert result["details"]["graph"]["intake"] == {"yes": "check", "no": "repair"}
    assert result["details"]["graph"]["check"] == {"next": "label"}
