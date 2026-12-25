"""A complete set of local choices can still describe a broken flowchart."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.trial import Trial
from jev_cookbook.labs.workflow_graph import ReviewNeeded, reconstruct, run, validate
from tests import _style_assertions as _style
from tests.lab_answers import capped, enable_live, route_capped, route_run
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


@pytest.mark.parametrize("case", list(_WORKFLOW_CASES))
def test_no_arrow_or_arrowhead_enters_the_label_of_another_arrow(case):
    """A label may sit on its own arrow, but no other arrow's line or head may reach it.

    The head is about 10 pixels long, so an arrow counts as entering a label when its line or its
    end point, grown by 10 pixels, reaches the label's box. A label sits on its own arrow, so exactly
    one arrow may reach it; a second arrow reaching it is a collision.
    """
    from jev_cookbook.labs.workflow_graph import POSITIONS

    figure = _workflow_figure(case)
    lines = _arrow_polylines(figure)
    axis = figure.axes[0]
    labels = [t for t in axis.texts if t.get_text() and t.get_text() not in POSITIONS]
    assert labels, "no arrow labels drawn"
    for label in labels:
        box = label.get_window_extent()
        reached = []
        for index, pts in enumerate(lines):
            line_hit = any(
                box.x0 - 2 <= x <= box.x1 + 2 and box.y0 - 2 <= y <= box.y1 + 2 for x, y in pts
            )
            ex, ey = pts[-1]
            head_hit = box.x0 - 10 <= ex <= box.x1 + 10 and box.y0 - 10 <= ey <= box.y1 + 10
            if line_hit or head_hit:
                reached.append(index)
        assert len(reached) <= 1, (
            f"label {label.get_text()!r} in {case} is reached by arrows {reached}"
        )


def test_the_workflow_labels_are_exact_for_the_shipped_edit():
    figure = _workflow_figure("no-label")
    texts = sorted(t.get_text() for t in figure.axes[0].texts if t.get_text())
    assert texts == sorted(
        ["intake", "check", "label", "shelve", "repair", "next", "next", "yes", "no"]
    )
    assert figure.axes[0].get_title("left") == "no-label"


# Live route (#915 part 2): typed roles and destinations, with the confidence floor and cap.
ROLES = {
    "intake": {"action": 1.0},
    "check": {"test": 1.0},
    "label": {"action": 1.0},
    "repair": {"stop": 1.0},
    "shelve": {"stop": 1.0},
}
DESTINATIONS = {
    "intake.next": {"check": 1.0},
    "check.yes": {"label": 1.0},
    "check.no": {"repair": 1.0},
    "label.next": {"shelve": 1.0},
}


def roles_and_links(roles=None, links=None):
    """Typed answers: ``roles`` overrides a step's role probabilities, ``links`` a destination's."""
    role_table = {**ROLES, **(roles or {})}
    link_table = {**DESTINATIONS, **(links or {})}

    def respond(state, questions):
        if "intake" in questions:
            return {step: role_table[step] for step in questions}
        return {name: link_table[name] for name in questions}

    return respond


def test_live_route_matches_the_scripted_outcomes(monkeypatch):
    enable_live(monkeypatch)
    default, _, service = route_run("workflow_graph", roles_and_links())
    assert default["outcome"] == "Flowchart ready for inspection"
    assert default["calls"] == len(service.calls) == 2
    challenge, _, service = route_run(
        "workflow_graph", roles_and_links(links={"check.yes": {"shelve": 1.0}}), challenge=True
    )
    assert challenge["outcome"] == "Review required. Unreachable steps include label"
    assert challenge["calls"] == len(service.calls) == 2


def test_a_low_confidence_role_sends_the_notes_for_review_without_a_second_call(monkeypatch):
    enable_live(monkeypatch)
    evidence, _, service = route_run(
        "workflow_graph", roles_and_links(roles={"intake": {"action": 0.6, "stop": 0.4}})
    )
    assert evidence["outcome"] == "Review required. Low confidence for intake"
    assert evidence["details"]["graph"] is None
    assert len(service.calls) == 1


@pytest.mark.parametrize(
    ("probability", "outcome"),
    [
        (0.80, "Flowchart ready for inspection"),  # inclusive floor
        (0.79, "Review required. Low confidence for check.yes"),
    ],
)
def test_confidence_floor_is_inclusive_on_a_destination(monkeypatch, probability, outcome):
    enable_live(monkeypatch)
    links = {"check.yes": {"label": probability, "repair": 1 - probability}}
    evidence, _, service = route_run("workflow_graph", roles_and_links(links=links))
    assert evidence["outcome"] == outcome
    assert len(service.calls) == 2


def test_an_unexpected_repair_destination_for_the_yes_path_is_an_identical_branch(monkeypatch):
    enable_live(monkeypatch)
    evidence, _, service = route_run(
        "workflow_graph", roles_and_links(links={"check.yes": {"repair": 1.0}})
    )
    assert evidence["outcome"] == "Review required. Identical branch destinations at check"
    assert len(service.calls) == 2


def test_an_unexpected_no_destination_leaves_repair_unreachable(monkeypatch):
    enable_live(monkeypatch)
    evidence, _, service = route_run(
        "workflow_graph", roles_and_links(links={"check.no": {"shelve": 1.0}})
    )
    assert evidence["outcome"] == "Review required. Unreachable steps include repair"
    assert len(service.calls) == 2


def test_a_destination_answered_unknown_is_unresolved(monkeypatch):
    enable_live(monkeypatch)
    evidence, _, service = route_run(
        "workflow_graph", roles_and_links(links={"check.no": {"unknown": 0.9, "repair": 0.1}})
    )
    assert evidence["outcome"] == "Review required. Unresolved choice for check.no"
    assert len(service.calls) == 2


def test_request_cap_of_one_stops_before_the_destination_call(monkeypatch):
    enable_live(monkeypatch)
    report, service = route_capped(
        "workflow_graph", roles_and_links(), challenge=False, max_requests=1
    )
    assert report.stop is not None and report.stop.decisions == len(service.calls) == 1
    assert report.results == ()


def test_an_empty_step_list_is_refused_before_any_request(monkeypatch):
    from jev_cookbook.labs.trial import Trial
    from jev_cookbook.labs.workflow_graph import ReviewNeeded, reconstruct

    enable_live(monkeypatch)
    live, service = capped("workflow_graph-empty", roles_and_links())
    with live:
        with pytest.raises(ReviewNeeded, match="Missing entry"):
            reconstruct({}, "intake", Trial(live.backend, None))
    assert service.calls == []


def test_the_red_outline_marks_exactly_the_steps_the_reason_names():
    # The shipped edit sends both branches of "check" to "label", and Python's reason names "check".
    from matplotlib.colors import to_hex

    from jev_cookbook.labs.workflow_graph import POSITIONS, draw_links

    result = run(check_no="label")
    assert result["details"]["reason"] == "Identical branch destinations at check"
    figure = draw_links(result, title="outline")
    outlines = {
        text.get_text(): to_hex(text.get_bbox_patch().get_edgecolor())
        for text in figure.axes[0].texts
        if text.get_text() in POSITIONS
    }
    assert set(outlines) == set(POSITIONS)
    assert outlines["check"] == "#b00020"
    assert {step for step, colour in outlines.items() if colour == "#b00020"} == {"check"}
    assert {colour for step, colour in outlines.items() if step != "check"} == {"#1f4e79"}


def test_the_red_outline_is_absent_when_no_step_is_named():
    from matplotlib.colors import to_hex

    from jev_cookbook.labs.workflow_graph import POSITIONS, draw_links

    figure = draw_links(run(), title="outline")
    colours = {
        to_hex(text.get_bbox_patch().get_edgecolor())
        for text in figure.axes[0].texts
        if text.get_text() in POSITIONS
    }
    assert colours == {"#1f4e79"}
