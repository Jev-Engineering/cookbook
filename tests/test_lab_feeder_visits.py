"""Two independent perches and the difference between silence and an empty frame."""

from __future__ import annotations

from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.feeder_visits import run, visit_log
from tests import _style_assertions as _style
from tests.lab_checks import run_learner_path


def test_occlusion_changes_only_the_left_visit():
    default, challenge = run(), run(challenge=True)
    assert default["calls"] == challenge["calls"] == 5
    assert default["outcome"] == "Logged 2 feeder visits"
    assert challenge["outcome"] == "Logged 3 feeder visits"
    a, b = default["details"]["visits"], challenge["details"]["visits"]
    assert a["left"] == [{"species": "cardinal", "first": 0, "last": 3, "sightings": 3}]
    assert b["left"] == [
        {"species": "cardinal", "first": 0, "last": 0, "sightings": 1},
        {"species": "cardinal", "first": 3, "last": 3, "sightings": 1},
    ]
    assert a["right"] == b["right"] == [{"species": "jay", "first": 1, "last": 2, "sightings": 2}]
    pairs = zip(default["trace"], challenge["trace"], strict=True)
    assert [i for i, (x, y) in enumerate(pairs) if x["assets"] != y["assets"]] == [2]


def test_gap_uses_time_since_last_sighting_and_does_not_extend_endpoints():
    rows = [(0, "blocked"), (1, "jay"), (1.25, "blocked"), (3, "jay"), (3.5, "blocked")]
    assert visit_log(rows) == [{"species": "jay", "first": 1, "last": 3, "sightings": 2}]
    assert len(visit_log(rows, max_gap=1.99)) == 2
    assert len(visit_log([(0, "jay"), (6, "jay")])) == 2


def test_fractional_timestamps_keep_the_gap_cutoff_inclusive():
    start = [(2.001, "jay"), (3.001, "blocked")]
    assert visit_log([*start, (4.001, "jay")]) == [
        {"species": "jay", "first": 2.001, "last": 4.001, "sightings": 2}
    ]
    assert len(visit_log([*start, (4.001001, "jay")])) == 2


@pytest.mark.parametrize("middle", ["empty", "uncertain", "cardinal"])
def test_clear_departure_ambiguous_result_or_different_species_splits_visit(middle):
    visits = visit_log([(0, "jay"), (1, middle), (2, "jay")])
    assert [row["first"] for row in visits if row["species"] == "jay"] == [0, 2]


def test_tied_decision_never_turns_into_a_sighting():
    def script(state, questions, rng):
        tie = {"cardinal": 0.5, "empty": 0.5}
        return {"left": tie if state["timestamp_seconds"] == 2 else "empty", "right": "empty"}

    result = run(backend=ScriptedBackend(script))
    assert result["outcome"] == "Review uncertain sightings"
    assert result["details"]["visits"] == {"left": [], "right": []}
    assert result["details"]["review"] == [{"perch": "left", "timestamp_seconds": 2}]


def test_injected_backend_can_create_a_single_visit_at_the_cutoff():
    def script(state, questions, rng):
        return {"left": "empty", "right": {"cardinal": 0.8, "empty": 0.2}}

    result = run(backend=ScriptedBackend(script))
    assert result["outcome"] == "Logged 1 feeder visit"
    assert result["details"]["visits"]["right"][0]["sightings"] == 5


def test_invalid_time_order_and_nonfinite_gap_are_rejected():
    with pytest.raises(ValueError, match="strictly increasing"):
        visit_log([(1, "jay"), (1, "blocked")])
    with pytest.raises(ValueError, match="max_gap"):
        visit_log([(1, "jay")], max_gap=float("nan"))


NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "feeder_visits" / "notebook.ipynb"
ANSWER_TERMS = ("Logged 3", "Logged 2")
PREDICTION_OPTIONS = ("two", "three")
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"two"', "Not yet. Check the rule below. A blocked frame is skipped"),
    ("right", '"three"', "Right. The code gives this answer."),
]
# The shipped control value and its feedback: a learner-path run must show these exact lines.
SHIPPED_LINES = [
    "challenge: 3 visits · Logged 3 feeder visits",
    "Gap 3 s · left perch: 1 visit(s), 2 confirmed sightings",
    "Total visits: 2 · calls: 5",
    "Frame 2 blocked: 2 total visits",
    "Frame 2 empty:   3 total visits",
]
FIGURE_COUNTS = {"feeder-input": 1, "feeder-reveal": 1, "feeder-feedback": 1}
EDIT_CASES = [
    ("2", "MAX_GAP = 3", "MAX_GAP = 2"),
    ("1", "MAX_GAP = 3", "MAX_GAP = 1"),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    result = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)
    outputs = result["outputs"]
    assert message in outputs["feeder-reveal"]
    shown = "\n".join(outputs.values())
    for line in SHIPPED_LINES:
        assert line in shown, line
    for cell_id, count in FIGURE_COUNTS.items():
        assert result["figures"][cell_id] == count, cell_id
    assert "The reset matches the first reveal." in outputs["feeder-reset"]


@pytest.mark.parametrize("value,old,new", EDIT_CASES, ids=[c[0] for c in EDIT_CASES])
def test_the_invited_value_runs_end_to_end(tmp_path, value, old, new):
    result = run_learner_path(
        NOTEBOOK, tmp_path / value.replace(".", "_"), guess="None", edits={old: new}
    )
    outputs = result["outputs"]
    assert "The reset matches the first reveal." in outputs["feeder-reset"]
    assert result["figures"]["feeder-feedback"] == 1

    from jev_cookbook.labs.feeder_visits import run

    gap = float(value)
    result = run(challenge=True, max_gap=gap)
    left = result["details"]["visits"]["left"]
    total = sum(len(rows) for rows in result["details"]["visits"].values())
    assert f"Gap {value} s · left perch: {len(left)} visit(s), " in outputs["feeder-feedback"]
    assert f"Total visits: {total} · calls: 5" in outputs["feeder-feedback"]


_assert_inside_axes = _style.assert_inside_axes


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    import matplotlib.pyplot as plt

    plt.close("all")


_STRIP_CELLS = ["blocked\nnot seen"] * 2 + ["cardinal"] * 2 + ["empty\nperch"] * 4 + ["jay"] * 2


def _strip(gap):
    from jev_cookbook.labs.feeder_visits import run, strip

    return strip(run(challenge=True, max_gap=gap), title="t")


@pytest.mark.parametrize("gap", [0, 1, 2, 3])
def test_the_strip_has_no_overlapping_or_cut_off_text_at_every_gap(gap):
    figure = _strip(gap)
    _style.assert_no_overlapping_text(figure)
    _assert_inside_axes(figure.axes[0])


@pytest.mark.parametrize(
    "gap,visits",
    [
        (3, ["cardinal\n2 seen", "jay\n2 seen"]),
        (2, ["cardinal\n1 seen", "cardinal\n1 seen", "jay\n2 seen"]),
        (1, ["cardinal\n1 seen", "cardinal\n1 seen", "jay\n2 seen"]),
        (0, ["cardinal\n1 seen", "cardinal\n1 seen", "jay\n1 seen", "jay\n1 seen"]),
    ],
)
def test_the_strip_labels_each_frame_and_visit_exactly(gap, visits):
    texts = sorted(t.get_text() for t in _strip(gap).axes[0].texts if t.get_text())
    assert texts == sorted(_STRIP_CELLS + visits)


def test_the_frames_the_notebook_describes_come_from_the_lab_trace():
    # The notebook prints each frame from the challenge's own trace; these are the typed facts the
    # reader is told, pinned here so a change to the frames or the script must update both.
    trace = run(challenge=True)["trace"]
    facts = {
        step["state"]["timestamp_seconds"]: (
            step["result"]["answers"]["left"]["choice"],
            step["result"]["answers"]["right"]["choice"],
        )
        for step in trace
    }
    assert facts == {
        0: ("cardinal", "empty"),
        1: ("blocked", "jay"),
        2: ("blocked", "jay"),
        3: ("cardinal", "empty"),
        4: ("empty", "empty"),
    }


def test_the_feeder_notebook_prints_the_jay_on_the_right_at_one_and_two_seconds(tmp_path):
    output = run_learner_path(NOTEBOOK, tmp_path / "frames", guess="None")["outputs"][
        "feeder-input"
    ]
    for second in (1, 2):
        assert (
            f"  {second} s: foliage hides it on the left perch; blue jay on the right perch"
            in output
        )
    assert "  0 s: cardinal on the left perch; empty on the right perch" in output


# -- the live section (#918, images): perch positions in the descriptions -------------------------


def test_the_described_perch_positions_are_where_the_frames_draw_the_birds():
    import numpy as np

    from jev_cookbook.labs.feeder_visits import draw_frame

    assert "left perch is centred near x = 136" in _frame_text()
    assert "right perch near x = 424" in _frame_text()
    left = np.asarray(draw_frame("cardinal", "empty"))
    red = np.all(left == (202, 49, 43), axis=2)
    cols = np.nonzero(red)[1]
    assert cols.size > 0 and abs(cols.mean() - 136) <= 12
    right = np.asarray(draw_frame("empty", "jay"))
    blue = np.all(right == (42, 118, 171), axis=2)
    assert abs(np.nonzero(blue)[1].mean() - 424) <= 12


def _frame_text():
    from jev_cookbook.labs.catalog import LABS
    from jev_cookbook.labs.run import Scenario, preview

    lab_ = next(item for item in LABS if item.slug == "feeder_visits")
    return preview([Scenario(lab_, challenge=True)]).text()


def _live_show_row(slug, cell_id, guesses=None):
    """The live cell's show_row, read from the notebook and run on evidence the shared answers
    never reach: None, 0, 0.0, False and a stop with no details."""
    import ast
    import json

    notebook = Path(__file__).resolve().parents[1] / "labs" / slug / "notebook.ipynb"
    cells = json.loads(notebook.read_text("utf-8"))["cells"]
    code = next("".join(c["source"]) for c in cells if c.get("id") == cell_id)
    func = next(
        n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name == "show_row"
    )
    namespace = {"guesses": guesses or {}}
    exec(compile(ast.Module([func], []), "show_row", "exec"), namespace)
    return namespace["show_row"]


def test_show_row_counts_zero_visits_and_prints_the_prediction_values():
    show = _live_show_row("feeder_visits", "feeder-live", {"visits": 0})
    empty = {"outcome": "Logged 0 feeder visits", "details": {"visits": {"left": [], "right": []}}}
    assert show("c", empty) == "predicted 0; left 0 and right 0 visits; Logged 0 feeder visits"
    assert show("c", {"outcome": "stopped", "details": {"visits": None}}) == (
        "predicted 0; visits not reached; stopped"
    )


def test_show_row_says_so_far_while_an_uncertain_sighting_is_waiting_for_review():
    show = _live_show_row("feeder_visits", "feeder-live", {"visits": "two"})
    waiting = {
        "outcome": "Review uncertain sightings",
        "details": {"visits": {"left": [{}], "right": []}, "review": [{"perch": "left"}]},
    }
    assert (
        show("c", waiting)
        == "predicted two; left 1 and right 0 visits so far; Review uncertain sightings"
    )
