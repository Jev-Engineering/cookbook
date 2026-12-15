"""Quantities the notebook states in words, each re-derived from the committed helpers or
fixtures and held to the number the prose writes.

A number written as a word ("the other four") is read by no numeral check, so each test below
derives the quantity from what the recipe actually holds, asserts the literal value, and then
asserts the prose still states that value in the same words.
"""

import json
import re
from collections import Counter
from pathlib import Path

from jev_cookbook import load_helpers
from jev_cookbook.fixtures import load_inputs

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _markdown():
    """Every markdown cell of the notebook, joined, with whitespace collapsed."""
    cells = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))["cells"]
    text = " ".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
    return re.sub(r"\s+", " ", text)


def test_four_options_besides_the_unclear_fallback():
    actionable = [name for name in helpers.OPTIONS if name != helpers.UNCLEAR]
    assert len(actionable) == 4
    assert len(helpers.build_questions()["progress"].criteria) == 5
    prose = _markdown()
    assert "forcing it into one of the other four" in prose
    assert "one of the four actionable labels" in prose


def test_the_polling_transcript_has_two_identical_status_checks():
    """In R-206 the baseline sees two turns whose action and result are character for
    character the same."""
    checkpoints = [e for e in load_inputs(RECIPE) if e.fields["transcript"] == "R-206"]
    last = max(checkpoints, key=lambda e: e.fields["turn"])
    pairs = Counter((t["action"], t["result"]) for t in last.fields["turns"])
    repeated = [pair for pair, count in pairs.items() if count > 1]
    assert len(repeated) == 1
    assert pairs[repeated[0]] == 2
    assert repeated[0][0].startswith("deploy_status")
    assert "because two identical status checks returned identical results" in _markdown()
