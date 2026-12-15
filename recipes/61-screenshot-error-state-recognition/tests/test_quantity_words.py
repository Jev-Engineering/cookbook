"""Quantities the notebook and README state in words, each re-derived from the committed fixtures,
helpers and generator and pinned to the number the prose states, with the prose checked to still
state it.

The expected numbers are literals typed from the prose, not computed by the code under test."""

import importlib.util
import json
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


def build_fixtures_module():
    spec = importlib.util.spec_from_file_location("recipe61_words", RECIPE / "build_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_option_list_holds_four_categories_besides_the_fallback():
    """The notebook and README name four visual categories, with `unknown` fitting none of them."""
    categories = [option for option in helpers.OPTIONS if option != helpers.UNKNOWN]
    assert len(categories) == 4
    prose = notebook_prose()
    assert "are the four visual categories" in prose
    assert "means the screen fits none of the four" in prose
    assert "this recipe gates the four categories on confidence" in prose
    assert "A screen that fits none of the four" in prose
    assert "not the ones the four categories name" in prose
    assert "screens that fit none of the four categories" in readme_prose()


def test_two_categories_carry_a_look_alike_clause_in_their_criteria():
    """The notebook says two of the categories have a look-alike, so their criteria say what does
    not change the answer."""
    criteria = helpers.build_questions()["app_state"].criteria
    with_clause = [
        name
        for name, text in criteria.items()
        if name != helpers.UNKNOWN and ("does not change" in text or "even when" in text)
    ]
    assert with_clause == ["loading", "auth_failure"]
    assert len(with_clause) == 2
    assert "Two of them have a look-alike" in notebook_prose()


def test_the_evaluated_fixtures_hold_three_kinds_of_hard_case():
    """The notebook says the fixtures include three kinds of hard case: look-alike pairs, screens
    that fit none of the four categories, and a partially rendered screen."""
    kind_of = {row[0]: row[3] for row in build_fixtures_module().ROWS}
    labels = load_labels(RECIPE)
    look_alikes = {"waiting_with_warning", "rejected_inline", "sign_in_with_hint"}
    groups = set()
    for example in load_inputs(RECIPE):
        if example.split not in ("validation", "test"):
            continue
        kind = kind_of[example.id]
        if kind in look_alikes:
            groups.add("look-alike pair")
        elif kind == "partial_render":
            groups.add("partially rendered")
        elif labels[example.id] == helpers.UNKNOWN:
            groups.add("fits none of the four")
    assert len(groups) == 3
    assert "The fixtures include three kinds of hard case" in notebook_prose()


def test_the_partially_rendered_screen_draws_two_placeholders_and_nothing_else():
    """The notebook says the partially rendered screen has a title bar and two grey placeholders
    and nothing else."""
    module = build_fixtures_module()
    row = next(r for r in module.ROWS if r[3] == "partial_render")
    canvas = module.draw(row)
    outside_window = [
        name for name in canvas.objects if name != "window" and not name.startswith("window.")
    ]
    assert outside_window == ["placeholder_a", "placeholder_b"]
    assert all(canvas.objects[name].kind == "rect" for name in outside_window)
    assert len(outside_window) == 2
    assert "with a title bar and two grey placeholders and nothing else" in notebook_prose()
