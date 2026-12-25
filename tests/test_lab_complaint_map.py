"""The map's unit of analysis is the rated report."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from jev_cookbook import ScriptedBackend
from jev_cookbook.labs.complaint_map import cell, heatmap, run
from jev_cookbook.labs.trial import Trial
from tests.lab_checks import run_learner_path


def test_repeated_text_is_judged_once_across_cells():
    result = run()
    assert result["calls"] == 4
    requests = result["trace"]
    assert all(set(item["state"]) == {"report"} for item in requests)
    assert len({item["state"]["report"] for item in requests}) == 4
    cells = result["details"]["cells"]
    assert sum(row["reports"] for row in cells.values()) == 5
    assert cells["SW"] == {"reports": 2, "rated": 1, "per_report": 0.1, "per_text": 0.1}
    assert cells["SE"] == {"reports": 0, "rated": 0, "per_report": None, "per_text": None}


def test_repeats_reverse_the_ranking_only_when_weight_is_restored():
    regular = run()
    repeated = run(challenge=True)
    assert regular["trace"] == repeated["trace"]
    assert regular["details"]["highest"] == ["NW"]
    result = repeated["details"]
    assert result["highest"] == ["NE"]
    assert result["naive_highest"] == ["NW"]
    assert result["cells"]["NW"] == {
        "reports": 5,
        "rated": 5,
        "per_report": pytest.approx((4 * 0.1 + 1.9) / 5),
        "per_text": 1.0,
    }
    assert result["cells"]["NE"]["per_report"] == 0.8
    assert result["cells"]["SW"] == regular["details"]["cells"]["SW"]


def test_tied_specificity_does_not_cool_the_map():
    backend = ScriptedBackend(lambda *_: {"specific": 0.5, "impact": [1, 0, 0]})
    result = run(backend=backend)
    assert result["outcome"] == "No rated reports"
    assert result["details"]["highest"] == result["details"]["naive_highest"] == []
    assert result["details"]["cells"]["NW"]["per_report"] is None


def test_zero_impact_and_equal_leaders_are_preserved():
    backend = ScriptedBackend(lambda *_: {"specific": 1, "impact": [1, 0, 0]})
    details = run(backend=backend)["details"]
    assert details["highest"] == ["NW", "NE", "SW"]
    assert details["cells"]["SW"]["per_report"] == 0
    assert details["cells"]["SW"]["rated"] == 2


def test_coordinates_respect_the_origin_and_cell_boundaries_before_any_call():
    assert [cell(x, y) for x, y in [(0, 0), (99, 100), (100, 99), (199, 199)]] == [
        "SW",
        "NW",
        "SE",
        "NE",
    ]
    trial = Trial(None, lambda *_: pytest.fail("invalid grid should abort before scoring"))
    with pytest.raises(ValueError, match="outside"):
        heatmap([(20, 30, "ok"), (200, 0, "invalid")], trial)
    assert trial.calls == 0


def test_plots_share_the_scale_keep_north_up_and_mask_missing_values():
    from jev_cookbook.labs.complaint_map import plot

    figure = plot(run(challenge=True)["details"]["cells"])
    naive, weighted = [axis.images[0] for axis in figure.axes]
    assert naive.get_clim() == weighted.get_clim() == (0, 2)
    assert naive.get_array()[0, 0] == 1
    grid = weighted.get_array()
    assert grid[0, 0] == pytest.approx(0.46)
    assert grid[1, 0] == 0.1
    assert grid.mask[1, 1]


NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "complaint_map" / "notebook.ipynb"
ANSWER_TERMS = ("NW", "NE", "0.46", "1.54", "0.80")
PREDICTION_OPTIONS = ("NW", "NE")
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"NW"', "Not yet. Check the rule below. Each report counts once"),
    ("right", '"NE"', "Right. The code gives this answer."),
]
# The shipped control value and its feedback: a learner-path run must show these exact lines.
SHIPPED_LINES = [
    "Added text: the climbing frame",
    "Highest per report: NW · calls: 4",
    "NW: per report 0.46 -> 1.54",
    "Quarters whose per-text mean changed: none",
]
FIGURE_COUNTS = {"map-reveal": 1, "map-feedback": 1}
EDIT_CASES = [
    ("PAINT", "ADDED_TEXT = CLOSURE", "ADDED_TEXT = PAINT"),
    ("COURTS", "ADDED_TEXT = CLOSURE", "ADDED_TEXT = COURTS"),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    result = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)
    outputs = result["outputs"]
    assert message in outputs["map-reveal"]
    shown = "\n".join(outputs.values())
    for line in SHIPPED_LINES:
        assert line in shown, line
    for cell_id, count in FIGURE_COUNTS.items():
        assert result["figures"][cell_id] == count, cell_id
    assert "The reset matches the first reveal." in outputs["map-reset"]


@pytest.mark.parametrize("value,old,new", EDIT_CASES, ids=[c[0] for c in EDIT_CASES])
def test_the_invited_value_runs_end_to_end(tmp_path, value, old, new):
    result = run_learner_path(
        NOTEBOOK, tmp_path / value.replace(".", "_"), guess="None", edits={old: new}
    )
    outputs = result["outputs"]
    assert "The reset matches the first reveal." in outputs["map-reset"]
    assert result["figures"]["map-feedback"] == 1

    from jev_cookbook.labs.complaint_map import COURTS, PAINT, run

    text = {"PAINT": PAINT, "COURTS": COURTS}[value]
    base = run(challenge=True)["details"]["cells"]
    edited = run(challenge=True, added_text=text)
    highest = ", ".join(edited["details"]["highest"])
    moved = [
        n
        for n in edited["details"]["cells"]
        if edited["details"]["cells"][n]["per_text"] != base[n]["per_text"]
    ]
    assert f"Highest per report: {highest} · calls: 4" in outputs["map-feedback"]
    assert (
        f"Quarters whose per-text mean changed: {', '.join(moved) or 'none'}"
        in outputs["map-feedback"]
    )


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


def _map_figure(added):
    from jev_cookbook.labs.complaint_map import CLOSURE, COURTS, PAINT, VAGUE, plot, run

    text = {None: None, "PAINT": PAINT, "CLOSURE": CLOSURE, "COURTS": COURTS, "VAGUE": VAGUE}[added]
    return plot(run(challenge=True, added_text=text)["details"]["cells"])


@pytest.mark.parametrize("added", [None, "PAINT", "CLOSURE", "COURTS", "VAGUE"])
def test_the_map_figure_has_no_overlapping_or_cut_off_text_at_every_value(added):
    _style.assert_no_overlapping_text(_map_figure(added))


def test_the_map_labels_every_quarter_exactly_for_the_shipped_closure_text():
    figure = _map_figure("CLOSURE")
    texts = sorted(t.get_text() for axis in figure.axes for t in axis.texts)
    assert texts == sorted(
        [
            "NW\n1.00\n5 of 5 rated",
            "NE\n0.80\n1 of 1 rated",
            "SW\n0.10\n1 of 2 rated",
            "SE\nNo rating\nNo reports",
            "NW\n1.54\n5 of 5 rated",
            "NE\n0.80\n1 of 1 rated",
            "SW\n0.10\n1 of 2 rated",
            "SE\nNo rating\nNo reports",
        ]
    )
    assert [axis.get_title(loc="center") for axis in figure.axes] == [
        "One vote per text",
        "One vote per report",
    ]
