"""Quantities the notebook and README state in words, each re-derived from the committed
helpers, fixtures or cell source and held to the number the prose writes.

A number written as a word ("three backends") is read by no numeral check, so each test below
derives the quantity from what the recipe actually holds, asserts the literal value, and then
asserts the prose still states that value in the same words.
"""

import ast
import json
import re
from pathlib import Path

from jev_cookbook import load_helpers
from jev_cookbook.fixtures import load_labels

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _flat(text):
    return re.sub(r"\s+", " ", text)


def _notebook():
    return json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))


def _markdown():
    """Every markdown cell of the notebook, joined, with whitespace collapsed."""
    cells = _notebook()["cells"]
    return _flat(" ".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown"))


def _readme():
    return _flat((RECIPE / "README.md").read_text("utf-8"))


def _code_cell(cell_id):
    cell = next(c for c in _notebook()["cells"] if c.get("id") == cell_id)
    assert cell["cell_type"] == "code"
    return "".join(cell["source"])


def test_the_harness_has_three_backends_two_of_them_fabricated():
    lanes = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))["backends"]
    fabricated = [name for name, lane in lanes.items() if lane.get("replay_only")]
    assert len(lanes) == 3
    assert sorted(fabricated) == ["atlas-compact", "northstar-7b"]
    assert len(fabricated) == 2
    assert len(sorted((RECIPE / "fixtures").glob("responses*.json"))) == 3
    prose = _markdown()
    assert "to three decision backends: Jev, and two fabricated decision adapters" in prose
    assert "No cell below ranks the three backends" in prose
    assert "Three backends answer identically" in prose
    assert "the other two are fabricated decision adapters" in prose
    assert "for all three backends and both" in prose
    assert "propositions for all three." in prose
    assert "the three backends sit on different confidence scales" in prose
    assert "the other two backends' matrices" in prose
    assert "ranks the three backends; each is a pipeline check" in prose
    readme = _readme()
    assert "to three decision backends through one" in readme
    assert "Jev, and two fabricated decision adapters" in readme
    assert "propositions, for all three backends)" in readme
    assert "the three backends sit on different" in readme
    assert "identically to all three backends" in readme
    assert "synthetic, for all three backends" in readme


def test_request_a_asks_three_questions_two_of_them_noul_propositions():
    questions = helpers.build_questions_a()
    nouls = [name for name, q in questions.items() if q.type == "noul"]
    assert len(questions) == 3
    assert nouls == ["verifiable", "names_control"]
    assert len(nouls) == 2
    prose = _markdown()
    assert "three independent judgments about one statement" in prose
    assert "and two `Noul` propositions" in prose
    assert "and two [`Noul`]" in prose
    assert "the two `Noul` propositions" in prose
    assert "category and two `Noul` propositions" in _readme()


def test_the_category_question_has_four_options():
    assert len(helpers.CATEGORIES) == 4
    assert len(helpers.build_questions_a()["category"].criteria) == 4
    assert "over the four [compliance categories]" in _markdown()


def test_one_task_is_at_most_two_requests():
    """Request A (always) and request B (only when the category calls for it)."""
    builders = sorted(name for name in dir(helpers) if name.startswith("build_questions_"))
    assert builders == ["build_questions_a", "build_questions_b"]
    assert len(builders) == 2
    assert set(helpers.build_questions_a()).isdisjoint(helpers.build_questions_b())
    prose = _markdown()
    assert "Two requests make up one task" in prose
    assert "at most two (request A always, request B at most once)" in prose


def test_two_thresholds_are_chosen_per_backend():
    """The calibration cell calls ``select_confidence_threshold`` twice per backend: once for
    the choice threshold, once for the gate width."""
    tree = ast.parse(_code_cell("calibrate"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "select_confidence_threshold"
    ]
    assert len(calls) == 2
    assert "Two thresholds are chosen per backend" in _markdown()


def test_three_gold_statements_sit_at_specificity_level_three():
    labels = load_labels(RECIPE)
    level_three = [ident for ident, label in labels.items() if label.get("specificity") == 3]
    assert len(level_three) == 3
    assert "the three gold level-3 statements" in _markdown()
