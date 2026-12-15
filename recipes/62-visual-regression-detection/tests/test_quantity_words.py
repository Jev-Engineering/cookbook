"""Quantities the notebook and README state in words, each re-derived from the committed fixtures,
helpers and generator and pinned to the number the prose states, with the prose checked to still
state it.

The expected numbers are literals typed from the prose, not computed by the code under test."""

import dataclasses
import importlib.util
import json
from pathlib import Path

from jev_cookbook import load_helpers
from jev_cookbook.fixtures import load_inputs, load_labels
from jev_cookbook.vision import image_request_profile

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


def build_fixtures_module():
    spec = importlib.util.spec_from_file_location("recipe62_words", RECIPE / "build_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_request_holds_the_two_screenshots_once_each():
    """The notebook and README say the state holds the two references (the two screenshots), so
    each request carries two image copies, and an unchanged pair's two screenshots have the same
    bytes, so its request carries two copies of one distinct image."""
    changes = {row[0]: row[4] for row in build_fixtures_module().ROWS}
    questions = helpers.build_questions()
    unchanged = []
    for example in load_inputs(RECIPE):
        paths = [example.fields[side] for side in ("before", "after")]
        assert len(paths) == 2
        state, assets = helpers.build_request(example.fields)
        assert list(state) == ["before", "after"]
        profile = image_request_profile(state, questions, assets)
        assert profile.copies == 2 and profile.state_copies == 2
        same_bytes = (RECIPE / paths[0]).read_bytes() == (RECIPE / paths[1]).read_bytes()
        if not changes[example.id]:
            unchanged.append(example.id)
            assert same_bytes and state["before"] == state["after"]
            assert profile.distinct_assets == 1
        else:
            assert not same_bytes and profile.distinct_assets == 2
    assert unchanged
    prose = notebook_prose()
    assert "comparing the two, an element" in prose
    assert "the **paths** of the two screenshots" in prose
    assert "The state holds only the two references" in prose
    assert "It says what the two images are" in prose
    assert "its state (the two screenshots)" in prose
    assert "An unchanged pair carries two copies of one distinct image" in prose
    assert "because the two references are the same" in prose
    readme = readme_prose()
    assert "An unchanged pair's two screenshots have the same bytes" in readme
    assert "its request carries two copies of one distinct image" in readme


def test_the_policy_freezes_three_settings():
    """The notebook and README say three settings (three selections) are chosen on validation: a
    threshold per category, a severity cutoff and a confidence gate."""
    fields = [field.name for field in dataclasses.fields(helpers.Policy)]
    assert fields == ["thresholds", "cutoff", "gate"]
    assert len(fields) == 3
    prose = notebook_prose()
    assert "All three settings are chosen on `validation` and frozen" in prose
    assert "The three settings are chosen once" in prose
    readme = readme_prose()
    assert "the three settings frozen on `validation`" in readme
    assert "(the three selections, the composition rule" in readme


def test_the_question_cell_prints_three_statements_after_the_first():
    """The notebook says the question cell prints the first proposition and the other three
    statements."""
    nouls = [
        name
        for name, question in helpers.build_questions().items()
        if question.to_dict()["type"] == "noul"
    ]
    assert len(nouls[1:]) == 3
    assert "the other three statements" in notebook_prose()


def test_the_pairs_named_for_two_simultaneous_changes_have_two():
    """The notebook says the demo pair shows two changes at once, and that `v15` and `t15` hold
    two simultaneous changes of different severity; the README says the same of the fixtures."""
    rows = {row[0]: row for row in build_fixtures_module().ROWS}
    demo = helpers.gold_label(rows["d01"][4])
    assert len(demo["severity"]) == 2
    labels = load_labels(RECIPE)
    for ident in ("v15", "t15"):
        severities = labels[ident]["severity"]
        assert len(severities) == 2
        assert len(set(severities.values())) == 2
    prose = notebook_prose()
    assert "The demo pair below shows two changes at once" in prose
    assert "**Two simultaneous changes of different severity**" in prose
    assert "pairs with two simultaneous changes of different severity" in readme_prose()
