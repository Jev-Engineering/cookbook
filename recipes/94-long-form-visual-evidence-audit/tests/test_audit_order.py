"""When `helpers.audit` composes the three propositions, and when it returns before that.

The composition is the last step. A metadata problem, an invalid or missing answer and a failed
confidence gate each return early, and an invalid threshold raises before anything else is read.
The expected reasons are literals typed from the rule's documented behavior, and a spy on
`compose` shows whether the composition ran at all."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from jev_cookbook import load_helpers

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

REPORT = {
    "seed": 5,
    "target_characters": 40000,
    "asset": "PUMP-07",
    "claim": "guard",
    "statement_at": 0.9,
    "evidence": {"kind": "observed", "at": 0.5, "by_description": True},
}
PHOTO = {"path": "assets/photo-v01.png", "asset": "PUMP-07", "taken": "2026-03-12"}
# Answers that clear a gate of 0.5 and would compose to photo_supported.
CLEAN = (0.94, 0.04, 0.91)
GATE = "confidence below the threshold"


def fields(photo=None):
    return {"report": dict(REPORT), "photo": dict(PHOTO, **(photo or {}))}


def answers(values):
    return {name: SimpleNamespace(noul=p) for name, p in zip(helpers.CLAIMS, values, strict=True)}


@pytest.fixture
def composed(monkeypatch):
    """The list of truth tags `compose` was called with."""
    calls = []
    real = helpers.compose

    def spy(bits):
        calls.append(list(bits))
        return real(bits)

    monkeypatch.setattr(helpers, "compose", spy)
    return calls


@pytest.mark.parametrize(
    "photo, values, threshold, reason",
    [
        ({"asset": "PUMP-04"}, CLEAN, 0.5, "photograph is of another asset"),
        ({"taken": "2026-03-14"}, CLEAN, 0.5, "photograph taken outside the inspection campaign"),
        ({"taken": "12 March"}, CLEAN, 0.5, "incomplete photograph metadata"),
        ({}, (0.94, None, 0.91), 0.5, "invalid or missing answer"),
        ({}, CLEAN, 0.95, GATE),
        ({}, (0.94, 0.5, 0.91), 0.0, GATE),
    ],
)
def test_an_early_return_never_reaches_the_composition(composed, photo, values, threshold, reason):
    decided = helpers.audit("x", fields(photo), answers(values), threshold)
    assert (decided.outcome, decided.reason) == ("review", reason)
    assert composed == []


def test_the_composition_runs_once_for_a_statement_that_clears_every_earlier_step(composed):
    decided = helpers.audit("x", fields(), answers(CLEAN), 0.5)
    assert (decided.outcome, decided.reason) == (
        "photo_supported",
        "the photograph shows the stated condition",
    )
    assert composed == [[True, False, True]]


def test_a_failed_gate_keeps_its_certainty_and_the_other_early_returns_have_none():
    below = helpers.audit("x", fields(), answers(CLEAN), 0.95)
    assert below.certainty == pytest.approx(0.82)
    metadata = helpers.audit("x", fields({"asset": "PUMP-04"}), answers(CLEAN), 0.5)
    invalid = helpers.audit("x", fields(), answers((0.94, None, 0.91)), 0.5)
    assert metadata.certainty is None and invalid.certainty is None


@pytest.mark.parametrize("position", range(3))
def test_a_tie_in_any_position_goes_to_review_even_at_a_threshold_of_zero(composed, position):
    values = list(CLEAN)
    values[position] = 0.5
    decided = helpers.audit("x", fields(), answers(values), 0.0)
    assert (decided.outcome, decided.reason) == ("review", GATE)
    assert decided.certainty == pytest.approx(0.0)
    assert composed == []


def test_a_threshold_of_zero_and_of_one_are_valid_configurations(composed):
    assert helpers.audit("x", fields(), answers(CLEAN), 0.0).outcome == "photo_supported"
    sure = helpers.audit("x", fields(), answers((1.0, 0.0, 1.0)), 1.0)
    assert sure.outcome == "photo_supported" and sure.certainty == pytest.approx(1.0)
    assert len(composed) == 2


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf"), True, "0.5", None])
def test_an_invalid_threshold_raises_before_metadata_or_answers_are_read(composed, threshold):
    # Every other input is also invalid, so the error shows the threshold is checked first.
    broken = fields({"asset": "PUMP-04", "taken": "12 March"})
    with pytest.raises(ValueError, match="threshold"):
        helpers.audit("x", broken, answers((None, "yes", 2.0)), threshold)
    with pytest.raises(ValueError, match="threshold"):
        helpers.audit("x", fields(), answers((0.5, 0.5, 0.5)), threshold)
    assert composed == []


@pytest.mark.parametrize(
    "photo, values, expected",
    [
        # A metadata problem hides an invalid answer and a tie.
        ({"asset": "PUMP-04"}, (None, "yes", 0.5), "photograph is of another asset"),
        # The asset is compared before the date, so a wrong asset hides unreadable dates.
        ({"asset": "PUMP-04", "taken": "12 March"}, CLEAN, "photograph is of another asset"),
        (
            {"taken": "2026-03-08"},
            (0.5, 0.5, 0.5),
            "photograph taken outside the inspection campaign",
        ),
        # An invalid answer hides a tie, whichever position the tie is in.
        ({}, (0.5, None, 0.5), "invalid or missing answer"),
        ({}, (0.5, 0.5, float("nan")), "invalid or missing answer"),
    ],
)
def test_several_problems_at_once_report_the_first_in_order(composed, photo, values, expected):
    decided = helpers.audit("x", fields(photo), answers(values), 0.0)
    assert (decided.outcome, decided.reason, decided.certainty) == ("review", expected, None)
    assert composed == []


def test_an_empty_set_of_answers_is_invalid_not_a_tie(composed):
    decided = helpers.audit("x", fields(), {}, 0.0)
    assert (decided.outcome, decided.reason) == ("review", "invalid or missing answer")
    assert composed == []


def test_the_notebook_source_does_not_claim_the_composition_always_runs():
    # Reads the committed notebook's "Python's part" explanation, not its exact sentences.
    cells = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))["cells"]
    text = " ".join("".join(c["source"]) for c in cells if c["id"] == "python-md").lower()
    assert "helpers.audit" in text
    assert "whatever the model answers" not in text
    assert "early" in text and "tie" in text and "raises" in text
