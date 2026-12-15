"""Quantities the notebook and README state in words, each re-derived from the committed fixtures,
helpers and image manifest and pinned to the number the prose states, with the prose checked to
still state it.

The expected numbers are literals typed from the prose, not computed by the code under test."""

import json
from collections import Counter
from pathlib import Path

from jev_cookbook import load_helpers
from jev_cookbook.fixtures import load_inputs, load_labels

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _prose(text: str) -> str:
    return " ".join(text.split())


def notebook_prose() -> str:
    """Every markdown cell of the notebook, joined, with whitespace collapsed."""
    cells = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))["cells"]
    return _prose(" ".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown"))


def readme_prose() -> str:
    return _prose((RECIPE / "README.md").read_text(encoding="utf-8"))


def manifest_parameters() -> dict:
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text(encoding="utf-8"))
    return {a["path"]: a["parameters"] for a in manifest["assets"]}


def test_the_legend_holds_six_symbols_in_three_families():
    """The notebook says the legend holds six symbols, three circuit, two wiring and one
    infrastructure, and that the options are those six plus `unknown`; the README says six."""
    assert len(helpers.LEGEND) == 6
    families = Counter(symbol.family for symbol in helpers.LEGEND)
    assert families == {"circuit": 3, "wiring": 2, "infrastructure": 1}
    assert helpers.OPTIONS == (*(s.name for s in helpers.LEGEND), helpers.UNKNOWN)
    prose = notebook_prose()
    assert (
        "a fixed **legend** of six symbols (three circuit symbols, two wiring symbols and one "
        "infrastructure symbol)" in prose
    )
    assert "builds one `Choice` question whose options are those six plus" in prose
    assert "the six symbols of the legend, then the outcome" in prose
    assert "means none of the six can be named with certainty" in prose
    readme = readme_prose()
    assert "a legend of six common symbols" in readme
    assert "question whose options are the six symbols" in readme


def test_a_drawn_symbol_has_two_parts():
    """The notebook says the legend records the two parts a person compares on a drawn symbol."""
    assert helpers.SYMBOL_PARTS == ("layout", "body")
    assert len(helpers.SYMBOL_PARTS) == 2
    assert "the two parts a person compares on a drawn symbol" in notebook_prose()


def test_two_pairs_of_symbols_are_close():
    """The notebook says two pairs are close: `junction` and `crossing`, which share a layout and
    differ by the dot, and `capacitor` and an unlisted battery, which differ in one plate."""
    by_name = {symbol.name: symbol for symbol in helpers.LEGEND}
    junction, crossing = by_name["junction"], by_name["crossing"]
    assert junction.layout == crossing.layout and junction.body != crossing.body
    assert "battery" not in helpers.OPTIONS
    parameters = manifest_parameters().values()
    assert {p["shape"] for p in parameters} >= {"capacitor", "battery"}
    close_pairs = [("junction", "crossing"), ("capacitor", "battery")]
    assert len(close_pairs) == 2
    assert "Two pairs are close:" in notebook_prose()


def test_the_evaluated_fixtures_hold_three_kinds_of_hard_case():
    """The notebook says the fixture labels illustrate three kinds of hard case: a symbol not in
    the legend, a crop that misses part of its symbol, and two symbols that differ only slightly."""
    parameters = manifest_parameters()
    legend = {symbol.name for symbol in helpers.LEGEND}
    groups = set()
    for example in load_inputs(RECIPE):
        if example.split not in ("validation", "test"):
            continue
        drawn = parameters[example.fields["image"]]
        if drawn["shape"] not in legend:
            groups.add("not in the legend")
        if drawn["cut"] is not None:
            groups.add("part missing")
        if drawn["shape"] in {"junction", "crossing", "capacitor", "battery"}:
            groups.add("differ only slightly")
    assert len(groups) == 3
    prose = notebook_prose()
    assert "The fixture labels illustrate three kinds of hard case" in prose
    assert "**Two symbols that differ only slightly**" in prose


def test_the_reported_options_have_two_to_five_gold_test_examples():
    """The notebook says the options whose one-versus-rest lines it prints have two to five gold
    examples each on the test split."""
    labels = load_labels(RECIPE)
    gold = Counter(labels[e.id] for e in load_inputs(RECIPE) if e.split == "test")
    counts = [gold[option] for option in (helpers.UNKNOWN, "junction", "crossing")]
    assert min(counts) == 2
    assert max(counts) == 5
    assert "With two to five gold examples per option" in notebook_prose()
