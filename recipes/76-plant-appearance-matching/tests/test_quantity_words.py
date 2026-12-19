"""Quantities the notebook and README state in words, each re-derived from the committed fixtures,
helpers and image manifest and pinned to the number the prose states, with the prose checked to
still state it (CONTRIBUTING.md section 6, docs/quantity-words.md).

The expected numbers are literals typed from the prose, not computed by the code under test."""

import json
import re
from pathlib import Path

from jev_cookbook import load_helpers
from jev_cookbook.fixtures import load_inputs, load_labels
from jev_cookbook.vision import image_request_profile

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _prose(text: str) -> str:
    return " ".join(text.split())


def notebook_cells() -> list[dict]:
    return json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))["cells"]


def notebook_prose() -> str:
    """Every markdown cell of the notebook, joined, with whitespace collapsed."""
    return _prose(
        " ".join("".join(c["source"]) for c in notebook_cells() if c["cell_type"] == "markdown")
    )


def readme_prose() -> str:
    return _prose((RECIPE / "README.md").read_text(encoding="utf-8"))


def manifest_parameters() -> dict:
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text(encoding="utf-8"))
    return {a["path"]: a["parameters"] for a in manifest["assets"]}


def test_there_are_four_groups():
    """The notebook and README say Python owns four invented appearance groups."""
    assert len(helpers.GROUPS) == 4
    assert list(helpers.OPTIONS) == [g.name for g in helpers.GROUPS] + ["unknown"]
    prose = notebook_prose()
    assert "which of four invented appearance groups" in prose
    assert "the four groups plus" in prose
    assert "Python owns four invented appearance groups" in readme_prose()


def test_an_appearance_is_three_traits():
    """The notebook says an appearance is the three traits a person would compare."""
    assert helpers.TRAITS == ("leaf", "colour", "flower")
    assert len(helpers.TRAITS) == 3
    assert "the three traits a person would compare on a potted plant" in notebook_prose()


def test_exactly_two_of_the_four_groups_differ_in_one_trait():
    """The notebook says two of the four groups differ in exactly one trait, the flower."""
    pairs = [
        (a.name, b.name)
        for i, a in enumerate(helpers.GROUPS)
        for b in helpers.GROUPS[i + 1 :]
        if sum(getattr(a, t) != getattr(b, t) for t in helpers.TRAITS) == 1
    ]
    assert pairs == [("RAGOS", "RIZOX")]
    assert len({name for pair in pairs for name in pair}) == 2
    assert "Two of the four groups, `RAGOS` and `RIZOX`, differ in exactly one trait" in (
        notebook_prose()
    )


def test_each_group_has_two_labeled_examples_and_there_are_eight():
    """The notebook and README say each group has two labeled examples, eight in all, each in
    its group's criteria."""
    examples = helpers.example_assets()
    assert {name: len(pairs) for name, pairs in examples.items()} == dict.fromkeys(
        [g.name for g in helpers.GROUPS], 2
    )
    question = helpers.build_questions()["group"]
    for name, pairs in examples.items():
        assert sum(question.criteria[name].count(ref) for ref, _ in pairs) == 2
    assert sum(len(pairs) for pairs in examples.values()) == 8
    on_disk = [p for p in manifest_parameters() if Path(p).name.startswith("example-")]
    assert len(on_disk) == 8
    prose = notebook_prose()
    assert "each group has two **labeled examples**" in prose
    assert "Each group's criteria hold its two **labeled examples**" in prose
    assert "each group carries two of them" in prose
    assert "the eight labeled examples that the question's criteria use" in prose
    readme = readme_prose()
    assert "Each group option's criteria hold two labeled examples" in readme
    assert "each group carries two" in readme
    assert "the eight labeled examples) for each request" in readme
    assert "eight labeled examples, two per group, and 31 query photographs" in readme
    assert "39 different image files, eight labeled examples and 31 queries" in readme
    assert "Compare the two labeled examples per group here" in readme


def test_each_request_carries_nine_copies_of_nine_images_and_the_second_example_costs_four():
    """The notebook and README say each request carries nine copies of nine distinct images, and
    that the second example per group costs four more copies on every request."""
    questions = helpers.build_questions()
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        profile = image_request_profile(state, questions, assets)
        assert (profile.copies, profile.distinct_assets) == (9, 9)
    # One example per group would be the query plus one image per group.
    assert 9 - (1 + len(helpers.GROUPS)) == 4
    prose = notebook_prose()
    assert (
        "each of the eight labeled examples (two in each group's criteria): nine copies of nine "
        "distinct images"
    ) in prose
    assert "A second example per group costs four more copies on every request" in prose
    readme = readme_prose()
    assert "Each request carries nine image copies of nine distinct images" in readme
    assert "the eight labeled examples once each, two in each group's criteria" in readme


def test_queries_have_two_three_or_four_pairs_of_leaves():
    """The notebook says a query plant may have two, three or four pairs of leaves."""
    params = manifest_parameters()
    pairs = {params[e.fields["image"]]["pairs"] for e in load_inputs(RECIPE)}
    assert pairs == {2, 3, 4}
    assert "the plant may have two, three or four pairs of leaves" in notebook_prose()


def test_the_evaluated_fixtures_hold_four_kinds_of_hard_case():
    """The notebook says the fixture labels illustrate four kinds of hard case: a plant outside
    every group, a hidden trait that separates two groups, the two similar groups, and a
    condition other than the examples'."""
    labels = load_labels(RECIPE)
    params = manifest_parameters()
    kinds = set()
    for example in load_inputs(RECIPE):
        if example.split not in ("validation", "test"):
            continue
        drawn = params[example.fields["image"]]
        gold = labels[example.id]
        if gold == helpers.UNKNOWN and drawn["hidden"] is None:
            kinds.add("outside every group")
        if gold == helpers.UNKNOWN and drawn["hidden"] is not None:
            kinds.add("hidden trait separates two groups")
        if gold in ("RAGOS", "RIZOX"):
            kinds.add("similar groups")
        if example.fields["condition"] != "studio":
            kinds.add("different condition")
    assert len(kinds) == 4
    assert "The fixture labels illustrate four kinds of hard case" in notebook_prose()


def test_every_hidden_flower_unknown_leaves_exactly_two_groups():
    """The notebook says the hidden flower is the one trait that tells two groups apart."""
    params = manifest_parameters()
    labels = load_labels(RECIPE)
    hidden = [
        e
        for e in load_inputs(RECIPE)
        if labels.get(e.id) == helpers.UNKNOWN and params[e.fields["image"]]["hidden"]
    ]
    assert [e.id for e in hidden] == ["v12", "v13", "t13", "t14"]
    for example in hidden:
        drawn = params[example.fields["image"]]
        visible = {t: None if drawn["hidden"] == t else drawn[t] for t in helpers.TRAITS}
        assert helpers.candidates(visible) == ["RAGOS", "RIZOX"], example.id
    assert "the one trait that tells them apart" in notebook_prose()


def test_unknown_covers_three_kinds_of_picture_all_in_the_fixtures():
    """The notebook says `unknown` covers three kinds of picture: an appearance no group has, a
    pot with no plant, and a hidden flower that leaves two groups possible."""
    params = manifest_parameters()
    labels = load_labels(RECIPE)
    kinds = set()
    for example in load_inputs(RECIPE):
        if labels.get(example.id) != helpers.UNKNOWN:
            continue
        drawn = params[example.fields["image"]]
        if not drawn["plant"]:
            kinds.add("no plant")
        elif drawn["hidden"]:
            kinds.add("hidden flower")
        else:
            kinds.add("no group has it")
    assert len(kinds) == 3
    assert "it covers three kinds of picture" in notebook_prose()


def test_the_question_cell_shortens_each_reference_to_eight_digits():
    """The notebook says each reference is shortened to its first eight digits for display."""
    source = "".join(next(c for c in notebook_cells() if c.get("id") == "questions")["source"])
    assert "([0-9a-f]{8})[0-9a-f]{56}" in source
    assert re.search(r"\{8\}", source)
    assert "first eight digits" in notebook_prose()
