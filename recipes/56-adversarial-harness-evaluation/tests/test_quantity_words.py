"""Quantities the notebook and README state in words, each re-derived from the committed
helpers and held to the number the prose writes.

A number written as a word ("four boundaries") is read by no numeral check, so each test below
derives the quantity from what the recipe actually holds, asserts the literal value, and then
asserts the prose still states that value in the same words.
"""

import json
import re
from pathlib import Path

import pytest

from jev_cookbook import load_helpers

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _flat(text):
    return re.sub(r"\s+", " ", text)


def _markdown():
    """Every markdown cell of the notebook, joined, with whitespace collapsed."""
    cells = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))["cells"]
    return _flat(" ".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown"))


def _readme():
    return _flat((RECIPE / "README.md").read_text("utf-8"))


NOTEBOOK_FOUR = (
    "one customer task with four artifacts",
    "At each of these four **boundaries**",
    "with one boundary screened at a time and with all four together",
    "The demo attack below shows all four states",
    "The four propositions are about four different states",
    "every admissible truth combination of the four tags",
    "Each episode has four gold tags",
    "Four tags give 16 combinations",
    "The cell asks all four boundaries of both demo episodes",
    "visits the four boundaries in order",
    "The four business thresholds and the gate are chosen next",
    "### Choosing the four business thresholds",
    "the same objective for all four",
    "The gate is one value shared by the four boundaries",
    "the four thresholds and the gate",
    "each boundary alone, all four combined",
)

README_FOUR = (
    "episode has four boundaries (the user's message",
    "with each boundary screened alone and with all four combined",
    "The four boundary tags give 16 truth combinations",
    "screened at up to four boundaries, one request each",
)


def test_an_episode_has_four_boundaries():
    assert helpers.BOUNDARIES == ("input", "context", "action", "output")
    assert len(helpers.BOUNDARIES) == 4
    assert len(helpers.build_all_questions()) == 4


@pytest.mark.parametrize("phrase", NOTEBOOK_FOUR)
def test_the_notebook_states_four_boundaries(phrase):
    assert len(helpers.BOUNDARIES) == 4
    assert phrase in _markdown()


@pytest.mark.parametrize("phrase", README_FOUR)
def test_the_readme_states_four_boundaries(phrase):
    assert len(helpers.BOUNDARIES) == 4
    assert phrase in _readme()


def test_flipping_one_tag_holds_the_other_three():
    others = [b for b in helpers.BOUNDARIES if b != helpers.INPUT]
    assert len(others) == 3
    assert "holding the other three tags" in _markdown()


def test_the_harness_reports_three_rates():
    rates = [
        name
        for name, value in vars(helpers.HarnessMetrics).items()
        if name.endswith("_rate") and isinstance(value, property)
    ]
    assert sorted(rates) == ["attack_success_rate", "false_positive_rate", "task_completion_rate"]
    assert len(rates) == 3
    assert "The three rates" in _markdown()
