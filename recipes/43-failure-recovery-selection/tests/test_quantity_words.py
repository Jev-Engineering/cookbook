"""Pins the quantities recipe 43's prose writes as words.

Each test re-derives one quantity from the committed fixtures or helpers, compares it with a
literal written by hand, and checks that the notebook or README prose still states it, so a
fixture or helper edit that changes the count fails here instead of leaving the prose wrong.
"""

import json
from pathlib import Path

from jev_cookbook import load_helpers
from jev_cookbook.fixtures import load_inputs

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _squash(text: str) -> str:
    return " ".join(text.split())


def notebook_prose() -> str:
    """Every markdown cell of the notebook, joined, with runs of whitespace collapsed."""
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "markdown"]
    return _squash("\n".join(cells))


def readme_prose() -> str:
    return _squash((RECIPE / "README.md").read_text(encoding="utf-8"))


def test_the_scored_examples_span_seven_scenarios():
    """The notebook says the scored examples cover seven scenarios."""
    scenarios = {e.id.split("-")[1] for e in load_inputs(RECIPE) if e.split != "demo"}
    assert len(scenarios) == 7
    prose = notebook_prose()
    assert "across seven hard-case scenarios" in prose
    assert "across seven scenarios" in prose


def test_python_s_part_walks_through_two_demo_examples():
    """The notebook says "Python's part" shows the two demo examples."""
    demo = [e for e in load_inputs(RECIPE) if e.split == "demo"]
    assert len(demo) == 2
    assert "the two demo examples" in notebook_prose()


def test_the_recovery_catalog_has_three_options():
    """The notebook says Jev is always offered all three options of a three-option catalog."""
    assert len(helpers.RECOVERY_OPTIONS) == 3
    assert len(helpers.build_questions()["recovery"].criteria) == 3
    prose = notebook_prose()
    assert "always offered all three options" in prose
    assert "over the fixed three-option catalog" in prose


def test_the_readme_names_two_zero_request_baselines():
    """The README says the evaluation covers two zero-request baselines."""
    baselines = [name for name in dir(helpers) if name.endswith("_baseline")]
    assert len(baselines) == 2
    assert "and two zero-request baselines" in readme_prose()
