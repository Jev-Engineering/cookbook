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
ANSWER_TERMS = ("Mark the connector", "Withhold the location", "0.57", "yes")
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
        and "0.57  Mark the connector" in outputs["islands-reveal"]
    )
    assert (
        "A7" in outputs["islands-reveal"]
        and "0.40  Withhold the location" in outputs["islands-reveal"]
    )
    assert result["figures"]["islands-input"] == 1
    assert result["figures"]["islands-figure"] == 1
    assert "The reset matches the first reveal." in outputs["islands-reset"]


def test_the_learner_path_takes_a_0_11_cutoff_as_its_control(tmp_path):
    outputs = run_learner_path(NOTEBOOK, tmp_path / "edited", guess="None")["outputs"]
    feedback = outputs["islands-feedback"]
    assert "Cutoff 0.11: Mark the connector." in feedback
    assert "Strongest region: B2, B3, B4 with weight 0.57." in feedback
    assert "Strongest single cell: A7 with weight 0.40." in feedback


def test_the_learner_path_with_a_0_12_cutoff_drops_b3_and_withholds(tmp_path):
    outputs = run_learner_path(
        NOTEBOOK,
        tmp_path / "withheld",
        guess="None",
        edits={"FLOOR = 0.11": "FLOOR = 0.12"},
    )["outputs"]
    feedback = outputs["islands-feedback"]
    assert "Cutoff 0.12: Withhold the location." in feedback
    assert "Strongest region: A7 with weight 0.40." in feedback


def test_close_up_figure_keeps_every_label_inside_its_column():
    from jev_cookbook.labs.probability_islands import close_up_figure

    default = run()
    challenge = run(challenge=True)
    page = close_up_figure([("default: marked", default), ("challenge: withheld", challenge)])
    assert page.mode == "RGB"
    assert page.width > default["details"]["crop"][2] - default["details"]["crop"][0]


def test_floor_keyword_default_changes_nothing_and_0_11_restores_b3():
    assert run() == run(floor=0.10)
    assert run(challenge=True) == run(challenge=True, floor=0.12)
    restored = run(challenge=True, floor=0.11)
    assert restored["details"]["floor"] == 0.11
    assert restored["details"]["islands"][0]["cells"] == ["B2", "B3", "B4"]
    assert restored["outcome"] == "Mark the connector"


def test_floor_keyword_with_no_cell_above_it_withholds_without_an_error():
    result = run(challenge=True, floor=0.5)
    assert result["details"]["islands"] == []
    assert result["outcome"] == "No clear region to inspect"


def test_floor_keyword_rejects_zero_with_the_lab_error():
    with pytest.raises(ValueError):
        run(floor=0)


def test_the_learner_path_with_a_0_5_cutoff_does_not_crash(tmp_path):
    outputs = run_learner_path(
        NOTEBOOK,
        tmp_path / "empty",
        guess="None",
        edits={"FLOOR = 0.11": "FLOOR = 0.5"},
    )["outputs"]
    feedback = outputs["islands-feedback"]
    assert "Cutoff 0.50: No clear region to inspect." in feedback
    assert "No cell reaches this cutoff, so there is no region to inspect." in feedback


# Label checks. A label is a white text run in a band at the top of its figure. The tests fail when a
# column has no label, when a label runs into the gap after it, or when two labels touch.


def _label_runs(image, top: int, bottom: int) -> list[tuple[int, int]]:
    """The x extents of white text in rows top..bottom, merging gaps of up to 25 pixels."""
    pixels = image.convert("RGB").load()
    columns = [
        x for x in range(image.width) if any(min(pixels[x, y]) > 200 for y in range(top, bottom))
    ]
    runs: list[list[int]] = []
    for x in columns:
        if runs and x - runs[-1][1] <= 25:
            runs[-1][1] = x
        else:
            runs.append([x, x])
    return [(start, end) for start, end in runs]


def test_close_up_figure_has_one_label_per_run_and_the_second_fits_its_column():
    from jev_cookbook.labs.probability_islands import close_up_figure

    page = close_up_figure(
        [("default: marked", run()), ("challenge: withheld", run(challenge=True))]
    )
    runs = _label_runs(page, 0, 55)
    assert len(runs) == 2, runs
    assert runs[1][1] <= page.width - 5, runs
    assert runs[1][0] - runs[0][1] > 25
    # A label cut off on the left starts at column 0; each label keeps a margin of at least 8.
    assert all(start >= 8 for start, _ in runs), runs


def test_a_missing_label_is_detected_by_the_label_runs_helper():
    from PIL import Image

    blank = Image.new("RGB", (200, 60), (15, 27, 45))
    assert _label_runs(blank, 0, 50) == []


@pytest.mark.parametrize(
    "pixels, too_small",
    [
        ([200, 210, 249, 260], True),  # 49 wide
        ([200, 210, 250, 260], False),  # 50 wide, at the cutoff
        ([200, 210, 250, 259], True),  # 49 tall
        ([200, 210, 250, 260], False),  # 50 tall, at the cutoff
    ],
)
def test_the_close_up_box_size_cutoff_holds_on_both_sides(pixels, too_small):
    from jev_cookbook.labs.probability_islands import box_too_small

    assert box_too_small(pixels) is too_small


# -- the live section (#918, images) -------------------------------------------------------------


def test_the_row_half_of_the_mapping_sentence_names_the_close_up_top():
    import re

    from jev_cookbook.labs.catalog import LABS
    from jev_cookbook.labs.run import Scenario, preview

    lab_ = next(item for item in LABS if item.slug == "probability_islands")
    text = preview([Scenario(lab_, challenge=True)]).text()
    lines = [line for line in text.splitlines() if "row v is row" in line]
    assert len(lines) == 1
    box = re.search(r"bounds \((\d+), (\d+), (\d+), (\d+)\)", lines[0])
    row = re.search(r"row v is row (\d+) \+ v", lines[0])
    column = re.search(r"column (\d+) \+ u", lines[0])
    assert int(row.group(1)) == int(box.group(2)), lines[0]
    assert int(column.group(1)) == int(box.group(1)), lines[0]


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


def test_show_row_names_a_cell_only_when_jev_chose_one():
    show = _live_show_row("probability_islands", "islands-live")
    assert show("c", {"outcome": "O", "details": {"top_choice": "A7"}}) == "top cell A7; O"
    assert show("c", {"outcome": "O", "details": {"top_choice": 0}}) == "top cell 0; O"
    assert show("c", {"outcome": "O", "details": {"top_choice": "NONE"}}) == "no cell named; O"
    assert (
        show("c", {"outcome": "stopped", "details": {"top_choice": None}})
        == "cell not decided; stopped"
    )
    assert show("c", {}) == "cell not decided; no outcome recorded"
