"""The café notebook's edited value must be a whole number of cents (#910, from the #921 review).

Kept apart from tests/test_lab_cafe_cart.py, which another open pull request changes. A fractional
LARGE_CENTS used to end in "ValueError: Unknown format code 'd'" deep in the cart arithmetic; the
notebook now stops at its own cell with a sentence the learner can act on.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.lab_checks import run_learner_path

NOTEBOOK = Path(__file__).resolve().parents[1] / "labs" / "cafe_cart" / "notebook.ipynb"
MESSAGE = "LARGE_CENTS must be a whole number of cents, such as 90 or 125"


@pytest.mark.parametrize("value", ["100.5", "'125'", "True"])
def test_a_fractional_or_non_integer_large_cents_stops_with_the_sentence(tmp_path, value):
    with pytest.raises(AssertionError, match=MESSAGE.replace(".", r"\.")):
        run_learner_path(
            NOTEBOOK,
            tmp_path / "bad",
            guess="None",
            edits={"LARGE_CENTS = 100": f"LARGE_CENTS = {value}"},
        )


def test_a_whole_number_edit_still_runs(tmp_path):
    result = run_learner_path(
        NOTEBOOK,
        tmp_path / "good",
        guess="None",
        edits={"LARGE_CENTS = 100": "LARGE_CENTS = 125"},
    )
    assert "cafe-experiment" in result["outputs"]
