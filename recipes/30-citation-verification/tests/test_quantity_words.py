"""Quantities the notebook and README state in words about this recipe's committed data and
structure, each re-derived from the fixtures, helpers or constants and checked against a
literal number, with the sentence that states it checked to still say so."""

import json
from pathlib import Path

from jev_cookbook import load_helpers
from jev_cookbook.fixtures import load_inputs

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _notebook_markdown():
    cells = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))["cells"]
    return "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")


def _assert_phrases(notebook=()):
    markdown = _notebook_markdown()
    for phrase in notebook:
        assert phrase in markdown, f"the notebook no longer says {phrase!r}"


def test_jev_names_one_of_three_outcomes():
    """The option set is three outcomes: supported, unsupported, contradicted."""
    assert len(helpers.OPTIONS) == 3
    assert len(helpers.build_questions()["relation"].criteria) == 3
    _assert_phrases(
        notebook=(
            "name one of three outcomes",
            "A `Choice` fits because the three outcomes are exclusive",
            "an even third of the three",
            "for the three real outcomes",
        )
    )


def test_two_outcomes_are_flagged_for_correction():
    """Two of the outcomes, `unsupported` and `contradicted`, flag a claim for correction: the
    two classes, and the two failure modes, the notebook compares."""
    flagged = [option for option in helpers.OPTIONS if helpers.should_flag(option)]
    assert len(flagged) == 2
    _assert_phrases(
        notebook=(
            "the harder of this recipe's two failure modes",
            "that gap between the two classes",
        )
    )


def test_the_fixtures_hold_two_demo_claims_one_per_hard_case():
    """Two `demo` claims are shown up close: one whose citation never resolves and one whose
    citation resolves to the wrong passage."""
    demo = [e for e in load_inputs(RECIPE) if e.split == "demo"]
    assert len(demo) == 2
    assert sorted(helpers.resolve_citation(e.fields) is None for e in demo) == [False, True]
    _assert_phrases(
        notebook=(
            "look at the two hard cases above answered in full",
            "it excludes the two `demo` claims shown earlier",
        )
    )
