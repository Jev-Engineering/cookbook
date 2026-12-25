"""Two independent perches and the difference between silence and an empty frame."""

from __future__ import annotations

from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.feeder_visits import run, visit_log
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
    "Figure labels: Edited: gap 3 seconds",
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
    assert f"Figure labels: Edited: gap {value} seconds" in outputs["feeder-feedback"]


def test_a_three_second_gap_joins_the_blocked_frames_and_an_empty_perch_does_not():
    from jev_cookbook.labs.feeder_visits import run, visit_log

    assert len(run(challenge=True, max_gap=3)["details"]["visits"]["left"]) == 1
    assert len(run(challenge=True)["details"]["visits"]["left"]) == 2
    empty_at_2 = [(0, "cardinal"), (1, "blocked"), (2, "empty"), (3, "cardinal"), (4, "empty")]
    assert len(visit_log(empty_at_2, max_gap=3)) == 2


def test_the_strip_labels_blocked_frames_apart_from_empty_perches():
    import matplotlib.pyplot as plt

    from jev_cookbook.labs.feeder_visits import run, strip

    figure = strip(run(challenge=True), title="test")
    text = " ".join(t.get_text() for axis in figure.axes for t in axis.texts)
    assert "not seen" in text and "empty" in text and "visit" in text
    plt.close(figure)
