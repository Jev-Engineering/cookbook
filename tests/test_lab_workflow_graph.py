"""A complete set of local choices can still describe a broken flowchart."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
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
# The shipped control value and its feedback: a learner-path run must show these exact lines.
SHIPPED_LINES = [
    "default: Flowchart ready for inspection",
    "challenge: Review required. Unreachable steps include label",
    "Python's result: Review required. Identical branch destinations at check",
    "Graph returned: False",
    "validate() on the same links: Identical branch destinations at check",
]
FIGURE_COUNTS = {"flow-reveal": 2, "flow-feedback": 1}
EDIT_CASES = [
    ("repair", 'CHECK_NO = "label"', 'CHECK_NO = "repair"'),
    ("shelve", 'CHECK_NO = "label"', 'CHECK_NO = "shelve"'),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    result = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)
    outputs = result["outputs"]
    assert message in outputs["flow-reveal"]
    shown = "\n".join(outputs.values())
    for line in SHIPPED_LINES:
        assert line in shown, line
    for cell_id, count in FIGURE_COUNTS.items():
        assert result["figures"][cell_id] == count, cell_id
    assert "The reset matches the first reveal." in outputs["flow-reset"]


@pytest.mark.parametrize("value,old,new", EDIT_CASES, ids=[c[0] for c in EDIT_CASES])
def test_the_invited_value_runs_end_to_end(tmp_path, value, old, new):
    result = run_learner_path(
        NOTEBOOK, tmp_path / value.replace(".", "_"), guess="None", edits={old: new}
    )
    outputs = result["outputs"]
    assert "The reset matches the first reveal." in outputs["flow-reset"]
    assert result["figures"]["flow-feedback"] == 1

    from jev_cookbook.labs.workflow_graph import run

    result = run(check_no=value)
    assert f"Python's result: {result['outcome']}" in outputs["flow-feedback"]


_spec = importlib.util.spec_from_file_location(
    "_style_assertions", Path(__file__).with_name("_style_assertions.py")
)
_style = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_style)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


_WORKFLOW_CASES = {
    "default": lambda: run(),
    "challenge": lambda: run(challenge=True),
    "no-repair": lambda: run(check_no="repair"),
    "no-label": lambda: run(check_no="label"),
    "no-shelve": lambda: run(check_no="shelve"),
}


def _workflow_figure(case):
    from jev_cookbook.labs.workflow_graph import draw_links

    return draw_links(_WORKFLOW_CASES[case](), title=case)


def _arrow_polylines(figure):
    """The centreline of each arrow in display pixels, sampled along its connector curve.

    The figure must be drawn first. The connector is a quadratic curve through three points, or
    a straight line through two. The arrowhead is not part of the centreline.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.text import Annotation

    FigureCanvasAgg(figure)
    figure.canvas.draw()
    lines = []
    for axis in figure.axes:
        for artist in axis.texts:
            if isinstance(artist, Annotation) and artist.arrow_patch is not None:
                connector = artist.arrow_patch._get_path_in_displaycoord()[0][0]
                pts = np.asarray(connector.vertices, dtype=float)
                if len(pts) == 3:
                    t = np.linspace(0.0, 1.0, 40)[:, None]
                    pts = (1 - t) ** 2 * pts[0] + 2 * (1 - t) * t * pts[1] + t**2 * pts[2]
                lines.append(pts)
    return lines


def _crossing(a, b):
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    for i in range(len(a) - 1):
        for j in range(len(b) - 1):
            p1, p2, p3, p4 = a[i], a[i + 1], b[j], b[j + 1]
            d1, d2 = orient(p3, p4, p1), orient(p3, p4, p2)
            d3, d4 = orient(p1, p2, p3), orient(p1, p2, p4)
            if d1 * d2 < 0 and d3 * d4 < 0:
                return True
    return False


@pytest.mark.parametrize("case", list(_WORKFLOW_CASES))
def test_the_workflow_figure_has_no_overlapping_or_cut_off_text_and_no_crossing_arrows(case):
    figure = _workflow_figure(case)
    _style.assert_no_overlapping_text(figure, skip_switched_off_axes=True)
    axis = figure.axes[0]
    inside = axis.get_window_extent()
    for artist in axis.texts:
        if artist.get_text():
            box = artist.get_window_extent()
            assert (
                inside.x0 <= box.x0
                and box.x1 <= inside.x1
                and inside.y0 <= box.y0
                and box.y1 <= inside.y1
            ), f"{artist.get_text()!r} lies outside the drawing area in {case}"
    lines = _arrow_polylines(figure)
    assert lines, "no arrows drawn"
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            assert not _crossing(lines[i], lines[j]), f"arrows {i} and {j} cross in {case}"


def test_the_workflow_labels_are_exact_for_the_shipped_edit():
    figure = _workflow_figure("no-label")
    texts = sorted(t.get_text() for t in figure.axes[0].texts if t.get_text())
    assert texts == sorted(
        ["intake", "check", "label", "shelve", "repair", "next", "next", "yes", "no"]
    )
    assert figure.axes[0].get_title("left") == "no-label"
