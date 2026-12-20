"""Quantities recipe 83 states about its pictures and its tiles, pinned to the committed data.

The expected numbers are typed by hand from the labels, the manifest and the tile bounds. The
right tiles come from ``helpers.correct_options`` and are cross-checked against plain pixel
geometry for the pictures where the choice of rule matters.
"""

import json
import re
from collections import Counter
from pathlib import Path

from PIL import Image

from jev_cookbook import load_helpers
from jev_cookbook.fixtures import load_inputs, load_labels
from jev_cookbook.vision import gold_box

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

# The four tiles of a 1200 x 880 picture as (left, top, right, bottom), in the order of TILES.
TILE_BOUNDS = {
    "tile_1": (0, 0, 640, 480),
    "tile_2": (560, 0, 1200, 480),
    "tile_3": (0, 400, 640, 880),
    "tile_4": (560, 400, 1200, 880),
}


def pixel_box(label):
    """A gold label's rectangle in whole pixels of the 1200 x 880 picture."""
    box = gold_box(label)
    width, height = helpers.IMAGE_SIZE
    return (
        round(box["left"] * width),
        round(box["top"] * height),
        round(box["right"] * width),
        round(box["bottom"] * height),
    )


def whole_in(pixels, bounds):
    left, top, right, bottom = pixels
    x0, y0, x1, y1 = bounds
    return x0 <= left and y0 <= top and right <= x1 and bottom <= y1


def right_tiles():
    """``{id: set of right options}`` of every scored picture, from the helper."""
    cut = helpers.cut_tiles(Image.new("RGB", helpers.IMAGE_SIZE, "white"))
    labels = load_labels(RECIPE)
    return {
        e.id: helpers.correct_options(labels[e.id], cut)
        for e in load_inputs(RECIPE)
        if e.split != "demo"
    }


def test_the_tile_bounds_are_the_ones_the_geometry_below_uses():
    cut = helpers.cut_tiles(Image.new("RGB", helpers.IMAGE_SIZE, "white"))
    assert {tile.name: tile.bounds for tile in cut} == TILE_BOUNDS


def test_how_many_pictures_hold_the_target():
    inputs = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    present = Counter(
        e.split for e in inputs if e.split != "demo" and labels[e.id]["present"] is True
    )
    assert Counter(e.split for e in inputs) == {"validation": 8, "test": 10, "demo": 1}
    assert present == {"validation": 6, "test": 7}
    # The demo picture has no gold label, so the labels alone miss its target. The manifest
    # records what each board was drawn with, and it agrees with the labels on every other one.
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    drawn = {
        Path(entry["path"]).stem.removeprefix("board-"): entry["parameters"]["target"] is not None
        for entry in manifest["assets"]
        if entry["generator"] == "build_fixtures.py:draw_board"
    }
    assert len(drawn) == 19 and drawn["d01"] is True
    assert all(drawn[e.id] == labels[e.id]["present"] for e in inputs if e.split != "demo")
    assert sum(drawn.values()) == 14
    # The notebook says the number once, so the digits it prints must be this count.
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "setup-md")
    assert re.search(r"\btarget\b[^.]*\b14\b", "".join(cell["source"]))


def test_how_many_tiles_are_right_for_each_picture():
    options = right_tiles()
    by_split = {"validation": Counter(), "test": Counter()}
    for e in load_inputs(RECIPE):
        if e.split != "demo":
            by_split[e.split][len(options[e.id])] += 1
    # keys are the number of right options: 1 is a single tile or no_match, 2 a pair, 4 all tiles
    assert by_split["validation"] == {1: 7, 2: 1}
    assert by_split["test"] == {1: 8, 2: 1, 4: 1}
    absent = {i for i, right in options.items() if right == {helpers.NO_MATCH}}
    assert absent == {"v03", "v04", "t03", "t04", "t10"}
    assert Counter(len(right) for right in options.values()) == {1: 15, 2: 2, 4: 1}


def test_the_pictures_with_more_than_one_right_tile_and_the_one_that_crosses_a_seam():
    options = right_tiles()
    assert options["v02"] == {"tile_1", "tile_2"}
    assert options["t05"] == {"tile_1", "tile_3"}
    assert options["t09"] == set(helpers.TILES)
    assert options["t02"] == {"tile_2"}  # it crosses x=640, so tile_1 does not hold it whole
    multiple = {i for i, right in options.items() if len(right) > 1}
    assert multiple == {"v02", "t05", "t09"}


def test_the_central_picture_sits_in_the_square_every_tile_shares():
    labels = load_labels(RECIPE)
    # The one square that all four tiles cover.
    square = (
        max(b[0] for b in TILE_BOUNDS.values()),
        max(b[1] for b in TILE_BOUNDS.values()),
        min(b[2] for b in TILE_BOUNDS.values()),
        min(b[3] for b in TILE_BOUNDS.values()),
    )
    assert square == (560, 400, 640, 480)
    # The gold rectangle is not the rectangle the board was drawn from: it starts one pixel lower.
    assert pixel_box(labels["t09"]) == (600, 431, 636, 462)
    assert whole_in(pixel_box(labels["t09"]), square)
    # Plain geometry agrees with the helper on every present picture.
    options = right_tiles()
    for ident, right in options.items():
        if right != {helpers.NO_MATCH}:
            box = pixel_box(labels[ident])
            assert right == {n for n, b in TILE_BOUNDS.items() if whole_in(box, b)}, ident
    left, _top, right, _bottom = pixel_box(labels["t02"])
    assert (left, right) == (628, 658)
    assert left < 640 < right
