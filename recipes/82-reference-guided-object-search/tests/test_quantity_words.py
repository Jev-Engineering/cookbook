"""Quantities the notebook and README state in words about products and reference photos, each
re-derived from the committed helpers, inputs and image manifest and pinned to the number the prose
states, with the prose checked to still state it.

The expected numbers are literals typed from the prose, not computed by the code under test."""

import json
from pathlib import Path

from jev_cookbook import load_helpers
from jev_cookbook.fixtures import load_inputs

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


def _manifest_reference_paths() -> set[str]:
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text(encoding="utf-8"))
    return {a["path"] for a in manifest["assets"] if a["path"].startswith("assets/reference-")}


def test_the_catalog_holds_six_targets_and_two_clutter_products():
    names = [product.name for product in helpers.CATALOG]
    clutter = [name for name in names if name not in helpers.TARGETS]
    assert len(names) == 8
    assert len(set(names)) == 8
    assert len(helpers.TARGETS) == 6
    assert set(helpers.TARGETS) <= set(names)
    assert clutter == ["BRIBUX", "TIRIZEX"]


def test_every_scene_searches_for_one_of_the_six_targets_and_never_for_clutter():
    searched = set()
    for example in load_inputs(RECIPE):
        reference = Path(example.fields["reference"]).name
        name = reference.removeprefix("reference-").removesuffix(".png").upper()
        searched.add(name)
    assert len(searched) == 6
    assert searched == set(helpers.TARGETS)
    assert not searched & {"BRIBUX", "TIRIZEX"}


def test_the_six_reference_photos_are_the_targets_and_no_clutter_product_has_one():
    expected = {helpers.PRODUCTS[name].reference_path for name in helpers.TARGETS}
    on_disk = {f"assets/{path.name}" for path in (RECIPE / "assets").glob("reference-*.png")}
    assert len(expected) == 6
    assert on_disk == expected
    assert _manifest_reference_paths() == expected
    clutter_paths = {helpers.PRODUCTS[name].reference_path for name in ("BRIBUX", "TIRIZEX")}
    assert not clutter_paths & on_disk
    inputs_references = {example.fields["reference"] for example in load_inputs(RECIPE)}
    assert inputs_references == expected


def test_the_notebook_names_six_products_and_six_reference_photos():
    prose = notebook_prose()
    assert "each names one of six invented products, whose reference photo shows it alone" in prose
    assert "25 drawn scenes and six reference photos of invented products" in prose


def test_the_readme_separates_six_target_products_from_two_clutter_products():
    prose = readme_prose()
    assert "The catalog contains eight invented products." in prose
    assert "Each request asks for one of six target products." in prose
    assert "The other two, BRIBUX and TIRIZEX, appear only as shelf clutter." in prose
    assert "Each one searches for" not in prose
    assert "never searched for" not in prose
    assert "six invented products;" not in prose
