"""The café notebook's edited value must be a whole number of cents (#910, from the #921 review).

Kept apart from tests/test_lab_cafe_cart.py, which another open pull request changes. A fractional
LARGE_CENTS used to end in "ValueError: Unknown format code 'd'" deep in the cart arithmetic; the
notebook's own cell now raises ``ValueError`` with a sentence the learner can act on.

The match is on the exception line that Python prints (``ValueError: LARGE_CENTS must be ...``) at
the start of a line, not on the sentence anywhere in the output: a traceback also quotes the cell's
source, so a plain substring match would pass even when the guard is gone.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.lab_checks import run_learner_path

NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "cafe_cart" / "notebook.ipynb"
SENTENCE = "LARGE_CENTS must be a whole number of cents, such as 90 or 125"
EXCEPTION_LINE = re.compile(rf"^ValueError: {re.escape(SENTENCE)}$", re.MULTILINE)
ANSI = re.compile(r"\x1b\[[0-9;]*m")


@pytest.mark.parametrize("value", ["100.5", "'125'", "True", "-5"])
def test_a_bad_large_cents_stops_at_the_cell_with_the_sentence(tmp_path, value):
    with pytest.raises(AssertionError) as info:
        run_learner_path(
            NOTEBOOK,
            tmp_path / "bad",
            guess="None",
            edits={"LARGE_CENTS = 100": f"LARGE_CENTS = {value}"},
        )
    text = ANSI.sub("", str(info.value))
    assert EXCEPTION_LINE.search(text), text[-800:]
    assert "Unknown format code" not in text


def test_a_whole_number_edit_still_runs(tmp_path):
    result = run_learner_path(
        NOTEBOOK,
        tmp_path / "good",
        guess="None",
        edits={"LARGE_CENTS = 100": "LARGE_CENTS = 125"},
    )
    assert "cafe-experiment" in result["outputs"]
