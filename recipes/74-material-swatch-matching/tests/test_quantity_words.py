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


def manifest_paths() -> list:
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text(encoding="utf-8"))
    return [a["path"] for a in manifest["assets"]]


def test_the_collection_is_six_swatches_two_of_each_material():
    """The notebook and README say the collection is six swatches: two textiles, two paints and
    two floorings."""
    assert len(helpers.COLLECTION) == 6
    assert Counter(s.material for s in helpers.COLLECTION) == {
        "textile": 2,
        "paint": 2,
        "flooring": 2,
    }
    assert "six invented material swatches: two textiles, two paints and two floorings" in (
        notebook_prose()
    )
    assert "six invented swatches (two textiles, two paints and two floorings)" in readme_prose()


def test_an_appearance_has_three_features_and_three_pairs_differ_in_one():
    """The notebook says an appearance is three features, and that three pairs of swatches differ
    in exactly one feature."""
    assert helpers.APPEARANCE == ("colour", "pattern", "texture")
    assert len(helpers.APPEARANCE) == 3
    pairs = 0
    swatches = helpers.COLLECTION
    for i, first in enumerate(swatches):
        for second in swatches[i + 1 :]:
            differing = [a for a in helpers.APPEARANCE if getattr(first, a) != getattr(second, a)]
            pairs += len(differing) == 1
    assert pairs == 3
    prose = notebook_prose()
    assert "the three features a person would compare on a sample card" in prose
    assert "Three pairs differ in exactly one feature" in prose


def test_the_options_are_six_swatches_then_two_outcomes():
    """The notebook says the option list is the six swatches, then the two outcomes, and that the
    question's criteria use six references."""
    options = list(helpers.OPTIONS)
    assert len(options) == 8
    assert options[:6] == [s.name for s in helpers.COLLECTION]
    assert options[6:] == [helpers.NO_MATCH, helpers.UNCERTAIN]
    question = helpers.build_questions()["swatch"]
    with_image = [c for c in question.criteria.values() if "image:sha256:" in c]
    assert len(with_image) == 6
    prose = notebook_prose()
    assert "the six swatches, then the two outcomes this use case names" in prose
    assert "the six references that the question's criteria use" in prose
    assert "the two outcome options on their own" in prose
    assert "beside two outcome options in words only" in readme_prose()


def test_each_request_carries_seven_copies_of_seven_distinct_images():
    """The notebook and README say each request carries one copy of the query image plus one copy
    of each of the six references: seven copies of seven distinct images."""
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        assert len(assets) == 7
        assert list(state.values()).count(state["query"]) == 1
    assert "seven copies of seven distinct images" in notebook_prose()
    readme = readme_prose()
    assert "seven image copies of seven distinct images" in readme
    assert "the six reference images once each" in readme
    assert "one query image plus the six references" in readme


def test_the_assets_hold_six_reference_images_one_per_swatch():
    """The README says the assets hold six reference images, one per swatch, beside 31 queries."""
    paths = manifest_paths()
    references = [p for p in paths if Path(p).name.startswith("reference-")]
    assert sorted(references) == sorted(s.reference_path for s in helpers.COLLECTION)
    assert len(references) == 6
    assert sum(Path(p).name.startswith("query-") for p in paths) == 31
    readme = readme_prose()
    assert "six reference images, one per swatch" in readme
    assert "six references and 31 queries" in readme


def test_the_evaluated_fixtures_hold_four_kinds_of_hard_case():
    """The notebook says the fixture labels illustrate four kinds of hard case: a material the
    collection does not hold, two close swatches a picture cannot tell apart, the same material
    under different light, and a condition other than the reference's."""
    labels = load_labels(RECIPE)
    groups = set()
    for example in load_inputs(RECIPE):
        if example.split not in ("validation", "test"):
            continue
        gold, condition = labels[example.id], example.fields["condition"]
        if gold == helpers.NO_MATCH:
            groups.add("not in the collection")
        if gold == helpers.UNCERTAIN:
            groups.add("close pair not told apart")
        if gold in helpers.OPTIONS[:6] and condition in ("warm", "cool", "dim"):
            groups.add("different light")
        if condition != "studio":
            groups.add("different condition")
    assert len(groups) == 4
    assert "The fixture labels illustrate four kinds of hard case" in notebook_prose()


def test_every_swatch_appears_under_at_least_two_lights():
    """The notebook says every swatch appears under at least two lights."""
    labels = load_labels(RECIPE)
    lights = {}
    for example in load_inputs(RECIPE):
        gold = labels.get(example.id)
        if gold in helpers.OPTIONS[:6] and example.fields["condition"] in (
            "studio",
            "warm",
            "cool",
            "dim",
        ):
            lights.setdefault(gold, set()).add(example.fields["condition"])
    assert set(lights) == set(helpers.OPTIONS[:6])
    assert min(len(seen) for seen in lights.values()) >= 2
    assert "every swatch appears under at least two lights" in notebook_prose()


def test_every_uncertain_picture_fits_exactly_two_swatches():
    """The notebook and README say an `uncertain` picture fits two swatches, and that `t14`
    leaves two possible matches."""
    labels = load_labels(RECIPE)
    uncertain = [e for e in load_inputs(RECIPE) if labels.get(e.id) == helpers.UNCERTAIN]
    assert [e.id for e in uncertain] == ["v12", "v13", "t13", "t14"]
    for example in uncertain:
        assert example.fields["condition"] == "soft"
    soft_pair = [
        s.name
        for s in helpers.COLLECTION
        if helpers.gold_label(helpers.visible_features(s.appearance(), "soft")) == helpers.UNCERTAIN
    ]
    assert soft_pair == ["KESAX", "NABAN"]
    sample = helpers.visible_features(helpers.COLLECTION[0].appearance(), "soft")
    assert len(helpers.candidates(sample)) == 2
    prose = notebook_prose()
    assert "**Two swatches close in appearance, and a picture that cannot tell them apart**" in (
        prose
    )
    assert "even though the soft-focus image leaves two possible matches" in prose
    assert "(two swatches agree with every feature the photograph shows" in readme_prose()
