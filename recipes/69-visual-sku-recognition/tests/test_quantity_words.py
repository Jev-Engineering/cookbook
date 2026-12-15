"""Quantities the notebook and README state in words, each re-derived from the committed fixtures,
helpers and image manifest and pinned to the number the prose states, with the prose checked to
still state it.

The expected numbers are literals typed from the prose, not computed by the code under test."""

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


def manifest_parameters() -> dict:
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text(encoding="utf-8"))
    return {a["path"]: a["parameters"] for a in manifest["assets"]}


def test_a_design_has_three_features():
    """The notebook says a design is the three features a person would compare on a tin."""
    assert helpers.ATTRIBUTES == ("body", "lid", "emblem")
    assert len(helpers.ATTRIBUTES) == 3
    assert "the three features a person would compare on a tin" in notebook_prose()


def test_the_evaluated_fixtures_hold_four_kinds_of_hard_case():
    """The notebook says the fixture labels illustrate four kinds of hard case: a design the
    catalogue does not hold, a picture that cannot tell two products apart, the two products that
    differ in one feature, and a condition other than the reference's."""
    labels = load_labels(RECIPE)
    one_feature_pair = {"DEGUM", "BIVEN"}
    groups = set()
    for example in load_inputs(RECIPE):
        if example.split not in ("validation", "test"):
            continue
        gold = labels[example.id]
        if gold == helpers.NO_MATCH:
            groups.add("not in the catalogue")
        if gold == helpers.UNCERTAIN:
            groups.add("cannot tell two products apart")
        if gold in one_feature_pair:
            groups.add("one-feature pair")
        if example.fields["condition"] != "studio":
            groups.add("different condition")
    assert len(groups) == 4
    assert "The fixture labels illustrate four kinds of hard case" in notebook_prose()


def test_every_uncertain_picture_fits_exactly_two_products():
    """The notebook and README say an `uncertain` picture cannot tell two products apart, and that
    `t14` leaves two possible matches."""
    params = manifest_parameters()
    labels = load_labels(RECIPE)
    uncertain = [e for e in load_inputs(RECIPE) if labels.get(e.id) == helpers.UNCERTAIN]
    assert [e.id for e in uncertain] == ["v12", "v13", "t13", "t14"]
    for example in uncertain:
        drawn = params[example.fields["image"]]
        visible = {a: None if drawn["hidden"] == a else drawn[a] for a in helpers.ATTRIBUTES}
        assert len(helpers.candidates(visible)) == 2, example.id
    prose = notebook_prose()
    assert "**A picture that cannot tell two products apart**" in prose
    assert "even though the image leaves two possible matches" in prose
    assert "cannot tell two products apart" in readme_prose()


def test_the_assets_hold_six_reference_images_one_per_product():
    """The README says the assets hold six reference images, one per product, beside the
    queries."""
    references = [p for p in manifest_parameters() if Path(p).name.startswith("reference-")]
    assert sorted(references) == sorted(
        f"assets/reference-{sku.name.lower()}.png" for sku in helpers.CATALOG
    )
    assert len(references) == 6
    readme = readme_prose()
    assert "six reference images, one per product" in readme
    assert "six references and 31 queries" in readme
