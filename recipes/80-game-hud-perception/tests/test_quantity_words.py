"""Quantities the notebook and README state in words, each re-derived from the committed fixtures
and image manifest and pinned to the number the prose states, with the prose checked to still
state it.

The expected numbers are literals typed from the prose, not computed by the code under test."""

import json
from collections import Counter
from pathlib import Path

from jev_cookbook.fixtures import load_inputs, load_labels

RECIPE = Path(__file__).resolve().parent.parent


def _prose(text: str) -> str:
    return " ".join(text.split())


def notebook_prose() -> str:
    """Every markdown cell of the notebook, joined, with whitespace collapsed."""
    cells = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))["cells"]
    return _prose(" ".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown"))


def readme_prose() -> str:
    return _prose((RECIPE / "README.md").read_text(encoding="utf-8"))


def manifest_parameters() -> dict:
    """The scene parameters the generator recorded for each image, by example id."""
    assets = json.loads((RECIPE / "assets-manifest.json").read_text(encoding="utf-8"))["assets"]
    by_path = {asset["path"]: asset["parameters"] for asset in assets}
    return {example.id: by_path[example.fields["image"]] for example in load_inputs(RECIPE)}


def test_a_screenshot_shows_zero_to_two_enemies_and_none_only_when_the_indicator_is_left_out():
    """The generator draws one enemy per intent, so the manifest's intent lists give the range."""
    parameters = manifest_parameters()
    counts = Counter(len(scene["intents"]) for scene in parameters.values())
    assert counts == {0: 2, 1: 21, 2: 3}
    assert (min(counts), max(counts)) == (0, 2)
    no_enemy = {ident for ident, scene in parameters.items() if not scene["intents"]}
    assert no_enemy == {"v11", "t11"}
    labels = load_labels(RECIPE)
    for example in load_inputs(RECIPE):
        if example.id in no_enemy:
            assert example.fields["kind"] == "enemy_indicator"
            assert labels[example.id]["presence"] == "absent"
    prose = notebook_prose()
    assert "from zero to two enemies with an intent indicator above each" in prose
    assert (
        "No enemy is drawn only when the screenshot requests an enemy indicator and leaves it "
        "out, so every other screenshot shows one or two." in prose
    )
    assert "one or two enemies with an intent indicator" not in prose


def test_the_two_copies_of_a_card_are_on_v05_and_t05():
    """Each draws the requested card twice in a hand, and no other card request does."""
    parameters = manifest_parameters()
    twice = set()
    for example in load_inputs(RECIPE):
        if example.fields["kind"] == "card":
            hand = parameters[example.id]["hand"]
            if hand.count(example.fields["name"]) == 2:
                twice.add(example.id)
    assert twice == {"v05", "t05"}
    prose = notebook_prose()
    assert "draw it twice" in prose
    assert "two cards can share a title" in prose


def test_exactly_two_labelled_boxes_sit_on_the_four_ambiguous_screenshots():
    """The ambiguous labels list two matching boxes each, and no other label lists more than one."""
    labels = load_labels(RECIPE)
    ambiguous = {i for i, label in labels.items() if label["presence"] == "ambiguous"}
    assert ambiguous == {"v05", "v10", "t05", "t10"}
    assert {i: len(label["boxes"]) for i, label in labels.items() if len(label["boxes"]) != 1} == {
        **{i: 2 for i in ambiguous},
        **{i: 0 for i, label in labels.items() if label["presence"] == "absent"},
    }
    assert "The two ambiguous test screenshots have no single right rectangle" in notebook_prose()


def test_the_scored_fixtures_hold_four_kinds_of_hard_case():
    """A missing element, two copies, a look-alike of another kind and a partly covered card."""
    parameters = manifest_parameters()
    labels = load_labels(RECIPE)
    kinds = {}
    for example in load_inputs(RECIPE):
        if example.split == "demo":
            continue
        scene = parameters[example.id]
        kind, name = example.fields["kind"], example.fields.get("name")
        lookalike = (
            (kind == "card" and scene["relic"] == name)
            or (kind == "energy_meter" and scene["potion"])
            or (kind == "action_button" and scene["button"] not in (None, name))
        )
        hard = []
        if labels[example.id]["presence"] == "ambiguous":
            hard.append("two copies")
        if scene["cover"] is not None:
            hard.append("partly covered")
        if labels[example.id]["presence"] == "absent":
            hard.append("look-alike" if lookalike else "missing")
        for case in hard:
            kinds.setdefault(case, set()).add(example.id)
    assert kinds == {
        "two copies": {"v05", "v10", "t05", "t10"},
        "partly covered": {"v09", "t09"},
        "look-alike": {"v07", "v08", "t06", "t07", "t08"},
        "missing": {"v06", "v11", "t11"},
    }
    assert len(kinds) == 4
    assert (
        "four hard cases: a missing element, two copies of it, a look-alike of another kind and "
        "a partly covered card" in readme_prose()
    )
