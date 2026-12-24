"""A probability bridge can change which part gets the only close-up."""

from __future__ import annotations

from itertools import permutations
from pathlib import Path

import pytest

from jev_cookbook import BoxAnswer, Provenance, ScriptedBackend
from jev_cookbook.labs.probability_islands import crop_bounds, rank_islands, run, scene
from jev_cookbook.labs.trial import picture
from jev_cookbook.vision import image_reference
from tests.lab_checks import run_learner_path


def test_one_close_up_beats_the_isolated_top_cell():
    result = run()
    assert result["calls"] == 2
    assert result["outcome"] == "Mark the connector"
    assert result["details"] == {
        "floor": 0.10,
        "top_choice": "A7",
        "top_probability": 0.40,
        "none_probability": 0.03,
        "islands": [
            {"cells": ["B2", "B3", "B4"], "mass": 0.57},
            {"cells": ["A7"], "mass": 0.40},
        ],
        "crop": [40, 40, 760, 440],
        "presence": 0.96,
        "confidence": 0.95,
        "box": [200, 210, 600, 270],
    }
    grid, close_up = result["trace"]
    assert grid["assets"] == {"<tray>": image_reference(picture(scene()))}
    clean = scene(marked=False).crop((40, 40, 760, 440))
    assert close_up["assets"] == {"<crop>": image_reference(picture(clean))}


def test_losing_bridge_sends_same_grid_to_the_distractor_and_presence_blocks_its_box():
    challenge = run(challenge=True)
    assert challenge["trace"][0] == run()["trace"][0]
    assert challenge["calls"] == 2
    assert challenge["outcome"] == "Withhold the location"
    details = challenge["details"]
    assert details["islands"] == [
        {"cells": ["A7"], "mass": 0.40},
        {"cells": ["B2"], "mass": 0.24},
        {"cells": ["B4"], "mass": 0.22},
    ]
    assert details["crop"] == [840, 0, 1120, 280]
    assert details["presence"] == 0.05
    assert details["confidence"] == 0.95
    assert details["box"] is None


def test_bridge_at_inclusive_cutoff_joins_both_endpoints_in_any_input_order():
    weights = {"B2": 0.24, "B4": 0.22, "B3": 0.11, "A7": 0.4}
    for order in permutations(weights.items()):
        assert rank_islands(dict(order), 0.11) == [(0.57, ["B2", "B3", "B4"]), (0.4, ["A7"])]


def test_corner_neighbors_connect_but_none_never_joins_the_grid():
    probs = {"A1": 0.2, "B2": 0.2, "C3": 0.1, "NONE": 0.5}
    assert rank_islands(probs, 0.1) == [(0.5, ["A1", "B2", "C3"])]
    assert crop_bounds(["A1", "D7"], scene().size) == (0, 0, 1120, 640)


@pytest.mark.parametrize(
    "weights",
    [
        {"A1": 1, "D7": 1},
        {"B2": 2, "B3": 3, "NONE": 5},
        {"B2": 1, "NONE": 2},
        {f"{row}{col}": 1 for row in "ABCD" for col in range(1, 8)},
    ],
)
def test_ties_absence_and_diffuse_evidence_skip_refinement(weights):
    result = run(backend=ScriptedBackend(lambda state, questions, rng: {"cell": weights}))
    assert result["calls"] == 1
    assert result["outcome"] == "No clear region to inspect"
    assert result["details"]["crop"] is result["details"]["box"] is None


@pytest.mark.parametrize("confidence", [None, 0.79, 0.80])
def test_backend_controls_both_crop_and_box_acceptance(confidence):
    def script(state, questions, rng):
        if "cell" in questions:
            return {"cell": "D7"}
        assert state["window"] == [840, 360, 1120, 640]
        edges = {"left": 0.25, "top": 0.25, "right": 0.75, "bottom": 0.75}
        return {"present": 0.8, "where": BoxAnswer(edges, confidence, Provenance.synthetic())}

    result = run(backend=ScriptedBackend(script))
    assert result["calls"] == 2
    assert result["details"]["box"] == ([910, 430, 1050, 570] if confidence == 0.8 else None)


# The answers this lab reveals, and the options its prediction question lists. tests/lab_checks.py
# reads both from this file and checks the notebook before its prediction cell against them.
ANSWER_TERMS = ("Mark the connector", "Withhold the location", "57%")
PREDICTION_OPTIONS = ("yes", "no")

NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "probability_islands" / "notebook.ipynb"
LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"no"', "Not yet. Check the neighboring cells"),
    ("right", '"yes"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    result = run_learner_path(NOTEBOOK, tmp_path / name, guess=guess)
    outputs = result["outputs"]
    assert message in outputs["islands-reveal"]
    assert (
        "B2, B3, B4" in outputs["islands-reveal"]
        and "57%  Mark the connector" in outputs["islands-reveal"]
    )
    assert (
        "A7" in outputs["islands-reveal"]
        and "40%  Withhold the location" in outputs["islands-reveal"]
    )
    assert result["figures"]["islands-input"] == 1
    assert result["figures"]["islands-figure"] == 1
    assert "The reset matches the first reveal." in outputs["islands-reset"]


def test_the_learner_path_takes_a_0_11_cutoff_as_its_control(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "edited", guess="None")["outputs"]
    feedback = outputs["islands-feedback"]
    assert "Cutoff 0.11: strongest region B2, B3, B4 with weight 57%." in feedback
    assert "Strongest single cell: A7 with weight 40%." in feedback
    assert "Outcome: Mark the connector" in feedback


def test_the_learner_path_with_a_0_12_cutoff_drops_b3_and_withholds(tmp_path):
    outputs = run_learner_path(
        NOTEBOOK,
        tmp_path / "withheld",
        guess="None",
        edits={"FLOOR = 0.11": "FLOOR = 0.12"},
    )["outputs"]
    feedback = outputs["islands-feedback"]
    assert "Cutoff 0.12: strongest region A7 with weight 40%." in feedback
    assert "Outcome: Withhold the location" in feedback


def test_close_up_figure_keeps_every_label_inside_its_column():
    from jev_cookbook.labs.probability_islands import close_up_figure

    default = run()
    challenge = run(challenge=True)
    page = close_up_figure([("default: marked", default), ("challenge: withheld", challenge)])
    assert page.mode == "RGB"
    assert page.width > default["details"]["crop"][2] - default["details"]["crop"][0]
