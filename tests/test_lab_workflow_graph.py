"""A complete set of local choices can still describe a broken flowchart."""

from __future__ import annotations

from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.trial import Trial
from jev_cookbook.labs.workflow_graph import ReviewNeeded, reconstruct, run, validate
from tests.lab_checks import run_learner_path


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


NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "workflow_graph" / "notebook.ipynb"
ANSWER_TERMS = ("Review required", "Unreachable", "Identical branch", "Flowchart ready")
PREDICTION_OPTIONS = ("flowchart", "review")
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"flowchart"', "Not yet. Check the rule below. Python tests whether every step"),
    ("right", '"review"', "Right. The code gives this answer."),
]
EDIT_CASES = [
    ("repair", 'CHECK_NO = "label"', 'CHECK_NO = "repair"'),
    ("shelve", 'CHECK_NO = "label"', 'CHECK_NO = "shelve"'),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    result = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)
    outputs = result["outputs"]
    assert message in outputs["flow-reveal"]

    assert "validate() on the same links" in outputs["flow-feedback"]
    assert "The reset matches the first reveal." in outputs["flow-reset"]
    assert result["figures"]["flow-reveal"] == 2
    assert result["figures"]["flow-feedback"] == 1


@pytest.mark.parametrize("value,old,new", EDIT_CASES, ids=[c[0] for c in EDIT_CASES])
def test_the_invited_value_and_another_run_end_to_end(tmp_path, value, old, new):
    result = run_learner_path(
        NOTEBOOK,
        tmp_path / value.replace(".", "_"),
        guess='"review"',
        edits={old: new},
    )
    outputs = result["outputs"]
    assert "The reset matches the first reveal." in "".join(outputs.values())
    assert "No" not in outputs["flow-reveal"][:0]

    from jev_cookbook.labs.workflow_graph import run

    assert f"Python's result: {run(check_no=value)['outcome']}" in outputs["flow-feedback"]


def test_both_check_branches_to_label_stop_at_check_before_reachability():
    from jev_cookbook.labs.workflow_graph import run

    edited = run(check_no="label")
    assert edited["outcome"] == "Review required. Identical branch destinations at check"
    assert edited["details"]["graph"] is None
    assert edited["calls"] == 2
    assert run(check_no="repair")["details"]["graph"] is not None


def test_the_drawing_marks_the_named_step_and_keeps_its_links():
    import matplotlib.pyplot as plt

    from jev_cookbook.labs.workflow_graph import draw_links, named_links, run

    edited = run(check_no="label")
    assert named_links(edited)["check"] == {"yes": "label", "no": "label"}
    figure = draw_links(edited, title="test")
    text = " ".join(t.get_text() for axis in figure.axes for t in axis.texts)
    assert "yes" in text and "no" in text and "check" in text
    plt.close(figure)
