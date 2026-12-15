"""Counts the notebook and README state in words, re-derived from the committed fixtures and
helpers, with a check that the prose still states each one."""

import json
from pathlib import Path

from jev_cookbook import load_helpers
from jev_cookbook.fixtures import load_inputs, select_split

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _squash(text):
    return " ".join(text.split())


def _notebook_prose():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))
    return _squash(
        "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "markdown")
    )


NOTEBOOK = _notebook_prose()
README = _squash((RECIPE / "README.md").read_text(encoding="utf-8"))


def _says(text, *phrases):
    for phrase in phrases:
        assert phrase in text, phrase


def test_ten_queries_are_scored_and_three_demo_passages_shown():
    """The notebook says ten queries are scored and the three answers shown up close are the
    demo passages."""
    examples = load_inputs(RECIPE)
    scored = [e for e in examples if e.split in ("validation", "test")]
    assert len({e.fields["query_id"] for e in scored}) == 10
    assert len(select_split(examples, "demo")) == 3
    _says(
        NOTEBOOK,
        "For each of ten scored queries",
        "40 scored passages across ten queries",
        "These three are `demo` passages",
    )


def test_the_rubric_has_four_levels():
    """The notebook says the rubric has four levels, three besides `direct`."""
    assert len(helpers.RELEVANCE_LEVELS) == 4
    assert len(helpers.RELEVANCE_LEVELS[:-1]) == 3
    _says(
        NOTEBOOK,
        "Python builds the four levels from `RELEVANCE_LEVELS`",
        "at every one of the four levels",
        "and so on for the other three levels",
    )
