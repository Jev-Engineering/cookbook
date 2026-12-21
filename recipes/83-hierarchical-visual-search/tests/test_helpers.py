"""Tests for recipe 83's helpers. They load the helpers by file path."""

import ast
import base64
import dataclasses
import functools
import hashlib
import importlib.util
import io
import json
import os
import random
import re
import shutil
import stat
import struct
import sys
import zlib
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from jev_cookbook import (
    BoxAnswer,
    ChoiceAnswer,
    Provenance,
    get_backend,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import ReviewQueue
from jev_cookbook.vision import image_reference

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def choice(top, probability):
    """A tile answer that puts ``probability`` on ``top`` and spreads the rest evenly."""
    others = [option for option in helpers.OPTIONS if option != top]
    rest = (1 - probability) / len(others)
    probabilities = {option: rest for option in others}
    probabilities[top] = probability
    return ChoiceAnswer.from_probabilities(probabilities, Provenance.synthetic())


def box_answer(box, confidence):
    return BoxAnswer(box, confidence, Provenance.synthetic())


def gold(box):
    return {"present": False} if box is None else {"present": True, "box": box}


def tiles():
    return helpers.cut_tiles(Image.new("RGB", helpers.IMAGE_SIZE, "white"))


def full_box(left, top, right, bottom):
    """A box on the full 1200 x 880 picture, from pixel edges."""
    width, height = helpers.IMAGE_SIZE
    return {
        "left": left / width,
        "top": top / height,
        "right": right / width,
        "bottom": bottom / height,
    }


def tile_box(left, top, right, bottom):
    """A box on one 640 x 480 tile, from pixel edges."""
    width, height = helpers.TILE_SIZE
    return {
        "left": left / width,
        "top": top / height,
        "right": right / width,
        "bottom": bottom / height,
    }


class Recorder:
    """Passes every request to the replay backend and keeps its replay key, in order."""

    def __init__(self, backend):
        self.backend = backend
        self.keys = []

    def decide(self, state, questions, *, assets=None):
        self.keys.append(replay_key(state, questions, assets=assets))
        return self.backend.decide(state, questions, assets=assets)


class Capture(Recorder):
    """A Recorder that also keeps the assets of every request, in order."""

    def __init__(self, backend):
        super().__init__(backend)
        self.assets = []

    def decide(self, state, questions, *, assets=None):
        self.assets.append(assets)
        return super().decide(state, questions, assets=assets)


def replay():
    return get_backend(fixtures=responses_path(RECIPE), images=True)


def frozen_gates():
    """Both gates, chosen on validation exactly as the notebook's python-rule cell chooses them."""
    backend = replay()
    labels = load_labels(RECIPE)
    validation = [e for e in load_inputs(RECIPE) if e.split == "validation"]
    searches = [helpers.search(backend, e.fields["image"], 0.0, 0.0) for e in validation]
    gold_labels = [labels[e.id] for e in validation]

    def frozen(pool):
        try:
            return select_confidence_threshold(*pool, target_accuracy=1.0)
        except ValueError:  # an empty pool, or no confidence with only right answers above it
            return helpers.NO_GATE

    return frozen(helpers.tile_pool(searches, gold_labels)), frozen(
        helpers.box_pool(searches, gold_labels)
    )


# -- questions -------------------------------------------------------------------------------


def test_questions_are_built_by_python():
    questions = helpers.build_questions()
    assert list(questions) == ["tiles", "region", "closeup"]
    tile = questions["tiles"]["tile"].to_dict()
    assert tile["type"] == "choice"
    assert tile["instructions"] == (
        "`tile_1`, `tile_2`, `tile_3` and `tile_4` are four overlapping parts of one picture. "
        "The target is a small red triangle pointing up; a red triangle pointing down, a blue "
        "triangle pointing up, a red square or a red circle is not the target. Which part shows "
        "the whole target? Any part that shows all of it is a valid choice."
    )
    assert tile["criteria"] == {
        "tile_1": "The top left part, `tile_1`, shows the whole of the target.",
        "tile_2": "The top right part, `tile_2`, shows the whole of the target.",
        "tile_3": "The bottom left part, `tile_3`, shows the whole of the target.",
        "tile_4": "The bottom right part, `tile_4`, shows the whole of the target.",
        "no_match": "None of the four parts shows the target anywhere.",
        "uncertain": (
            "The parts do not settle it: the only candidate is cut by an edge, or it cannot be "
            "told apart from a look-alike."
        ),
    }
    region = questions["region"]["region"].to_dict()
    closeup = questions["closeup"]["location"].to_dict()
    assert (region["type"], closeup["type"]) == ("box", "box")
    assert region["instructions"] == (
        "The small red triangle pointing up in `tile`; a red triangle pointing down, a blue "
        "triangle pointing up, a red square or a red circle is not the target."
    )
    assert closeup["instructions"] == (
        "The small red triangle pointing up in `closeup`; a red triangle pointing down, a blue "
        "triangle pointing up, a red square or a red circle is not the target."
    )


# -- fixtures and images ---------------------------------------------------------------------


def test_every_replay_key_in_the_fixtures_matches_the_current_requests():
    # The fixture validator cannot see question or tile drift; this test can. Each example lists
    # the key of every request its search sends, in order: one, two or three. Validation and the
    # demo run with both gates at 0 and test with the frozen gates, as in the notebook. The key
    # covers the bytes of every tile and close-up, so a changed picture or cut fails here.
    tile_gate, box_gate = frozen_gates()
    for example in load_inputs(RECIPE):
        gates = (tile_gate, box_gate) if example.split == "test" else (0.0, 0.0)
        recorder = Recorder(replay())
        found = helpers.search(recorder, example.fields["image"], *gates)
        assert tuple(recorder.keys) == tuple(example.replay_keys), example.id
        assert found.requests == len(recorder.keys)


def test_every_scene_can_be_redrawn_from_its_manifest_entry():
    # A shared scene is rebuilt from the generator and parameters its entry records and compared
    # with the committed file. A function in build_fixtures.py is covered by the emitted test
    # that reruns that script and compares every fixture, manifest and image byte. A different
    # script requires extending that regeneration test and this coverage assertion together.
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    assert manifest["assets"], "the image recipe must have manifest entries"
    for entry in manifest["assets"]:
        module, separator, function = entry["generator"].partition(":")
        assert separator and function, "each entry must name a generator function"
        if module == "jev_cookbook.synthetic_images":
            assert si.check_reproducible(RECIPE, entry) in ("unchanged", "kept-committed-bytes")
        else:
            assert module == "build_fixtures.py", "extend the regeneration test for this script"
            script = RECIPE / module
            assert script.is_file(), "the declared generator script must exist"
            definitions = ast.parse(script.read_text("utf-8")).body
            assert any(
                isinstance(node, ast.FunctionDef) and node.name == function for node in definitions
            )
            coverage = RECIPE / "tests" / "test_build_fixtures.py"
            assert coverage.is_file(), "custom scenes need the fixture/image regeneration test"
            checks = ast.parse(coverage.read_text("utf-8")).body
            assert any(
                isinstance(node, ast.FunctionDef)
                and node.name == "test_the_generator_reproduces_the_committed_fixtures_and_images"
                for node in checks
            )


def test_a_picture_of_another_size_is_refused():
    with pytest.raises(ValueError, match="would make 6 tiles"):
        helpers.cut_tiles(Image.new("RGB", (1200, 900), "white"))


# -- tiles and the tile rule -----------------------------------------------------------------


def test_the_four_tiles_overlap_by_80_pixels_and_cover_the_picture():
    assert [tile.bounds for tile in tiles()] == [
        (0, 0, 640, 480),
        (560, 0, 1200, 480),
        (0, 400, 640, 880),
        (560, 400, 1200, 880),
    ]


def test_the_right_tiles_come_from_the_gold_box():
    cut = tiles()
    assert helpers.correct_options(gold(None), cut) == {"no_match"}
    assert helpers.correct_options(gold(full_box(100, 100, 140, 130)), cut) == {"tile_1"}
    # inside the 80 pixel overlap of all four tiles: every tile is right
    assert helpers.correct_options(gold(full_box(580, 420, 620, 460)), cut) == set(helpers.TILES)
    # inside the vertical overlap only: the two top tiles
    assert helpers.correct_options(gold(full_box(580, 100, 620, 130)), cut) == {"tile_1", "tile_2"}
    # wider than the overlap, across the seam: no tile holds it whole, which the fixtures never draw
    with pytest.raises(ValueError, match="no tile shows the whole gold box"):
        helpers.correct_options(gold(full_box(540, 100, 660, 130)), cut)


def test_uncertain_is_a_review_at_any_confidence_and_never_right():
    for probability in (0.2, 0.6, 0.99):
        found = helpers.tile_step(choice("uncertain", probability), 0.0)
        assert (found.kind, found.reason) == ("review", "the tile answer is uncertain")
    assert not helpers.tile_correct(choice("uncertain", 0.99), gold(None), tiles())


def test_the_tile_gate_applies_to_no_match_as_well():
    confident = choice("no_match", 0.9)
    unsure = choice("no_match", 0.4)
    assert helpers.tile_step(confident, 0.5).outcome == ("absent", None)
    low = helpers.tile_step(unsure, 0.5)
    assert (low.kind, low.reason) == ("review", "confidence below the threshold")
    assert helpers.tile_step(choice("tile_3", 0.9), 0.5) == "tile_3"
    assert not helpers.tile_acted(unsure, 0.5) and helpers.tile_acted(confident, 0.5)


def test_a_gate_outside_zero_to_one_is_an_error():
    with pytest.raises(ValueError, match="tile_gate"):
        helpers.tile_step(choice("tile_1", 0.9), 1.5)
    with pytest.raises(ValueError, match="box_gate"):
        helpers.closeup_step(None, box_answer(tile_box(1, 1, 9, 9), 0.9), -0.1)


def test_the_tile_rule_over_a_grid_of_answers_and_gates():
    # Every option at 21 probabilities by 5 gates: uncertain is always a review; anything else
    # below the gate is a review; at or above it, no_match is an absence and a tile is chosen.
    for option in helpers.OPTIONS:
        for step in range(21):
            answer = choice(option, 0.2 + 0.04 * step)
            for gate in (0.0, 0.25, 0.5, 0.75, 1.0):
                verdict = helpers.tile_step(answer, gate)
                if answer.choice == "uncertain" or answer.confidence < gate:
                    assert verdict.kind == "review", (option, step, gate)
                elif answer.choice == "no_match":
                    assert verdict.kind == "absent", (option, step, gate)
                else:
                    assert verdict == answer.choice, (option, step, gate)


# -- the coarse rectangle and the close-up ---------------------------------------------------


def test_only_an_inner_tile_edge_stops_the_search():
    top_left, top_right, bottom_left, bottom_right = tiles()
    # tile_1's right and bottom edges are inner; its left and top are the picture's own edges
    assert helpers.touches_inner_edge(top_left, tile_box(600, 100, 640, 140))
    assert helpers.touches_inner_edge(top_left, tile_box(100, 440, 140, 479))
    assert not helpers.touches_inner_edge(top_left, tile_box(0, 0, 40, 40))
    assert not helpers.touches_inner_edge(top_left, tile_box(300, 200, 340, 240))
    # tile_4's left and top edges are inner, its right and bottom are the picture's
    assert helpers.touches_inner_edge(bottom_right, tile_box(1, 100, 40, 140))
    assert not helpers.touches_inner_edge(bottom_right, tile_box(600, 440, 640, 480))
    stopped = helpers.region_step(top_left, box_answer(tile_box(600, 100, 640, 140), 0.8))
    assert (stopped.kind, stopped.reason) == (
        "review",
        "the rectangle touches a tile edge inside the picture",
    )
    assert helpers.region_step(top_right, box_answer(tile_box(300, 200, 340, 240), 0.8)) is None


def test_the_closeup_maps_back_to_the_full_picture_exactly():
    tile = tiles()[3]  # bottom right, at (560, 400) on the full picture
    closeup = helpers.cut_closeup(tile, tile_box(100, 100, 140, 130))
    assert closeup.crop == (60, 70, 180, 160)  # widened by the rectangle's size on each side
    assert min(closeup.image.size) >= 280  # scaled up to the minimum side
    whole = {"left": 0.0, "top": 0.0, "right": 1.0, "bottom": 1.0}
    assert closeup.transform.to_original(whole) == pytest.approx(full_box(620, 470, 740, 560))
    inner = full_box(660, 500, 700, 530)
    there = closeup.transform.to_derived(inner)
    assert closeup.transform.to_original(there) == pytest.approx(inner)
    assert closeup.transform.visible_fraction(inner) == Fraction(1)


def test_the_closeup_rule():
    closeup = helpers.cut_closeup(tiles()[0], tile_box(100, 100, 140, 130))
    rectangle = {"left": 0.4, "top": 0.4, "right": 0.6, "bottom": 0.6}
    missing = helpers.closeup_step(closeup, box_answer(rectangle, None), 0.5)
    assert (missing.kind, missing.reason) == ("review", "the rectangle has no confidence")
    low = helpers.closeup_step(closeup, box_answer(rectangle, 0.4), 0.5)
    assert (low.kind, low.reason) == ("review", "confidence below the threshold")
    found = helpers.closeup_step(closeup, box_answer(rectangle, 0.5), 0.5)
    assert (found.kind, found.reason) == (
        "located",
        "confident rectangle, mapped to the full picture",
    )
    assert found.box == pytest.approx(closeup.transform.to_original(rectangle))


def test_only_an_inner_closeup_edge_sends_the_final_rectangle_to_review():
    # On tile_1 a coarse rectangle at its top-left corner gives a close-up whose left and top
    # edges are the picture's own; its right and bottom edges cut the picture.
    closeup = helpers.cut_closeup(tiles()[0], tile_box(10, 10, 40, 40))
    assert closeup.crop[:2] == (0, 0)
    corner = {"left": 0.0, "top": 0.0, "right": 0.5, "bottom": 0.5}
    kept = helpers.closeup_step(closeup, box_answer(corner, 0.9), 0.5)
    assert kept.kind == "located"
    for cut in (
        {"left": 0.5, "top": 0.2, "right": 1.0, "bottom": 0.6},
        {"left": 0.2, "top": 0.5, "right": 0.6, "bottom": 1.0},
    ):
        stopped = helpers.closeup_step(closeup, box_answer(cut, 0.9), 0.5)
        assert (stopped.kind, stopped.reason) == (
            "review",
            "the final rectangle touches a close-up edge inside the picture",
        )
    # in the middle of a tile every close-up edge cuts the picture
    middle = helpers.cut_closeup(tiles()[0], tile_box(300, 200, 340, 240))
    for cut in (
        {"left": 0.0, "top": 0.3, "right": 0.4, "bottom": 0.6},
        {"left": 0.3, "top": 0.0, "right": 0.6, "bottom": 0.4},
    ):
        assert helpers.closeup_step(middle, box_answer(cut, 0.9), 0.5).kind == "review"


def test_a_rectangle_only_counts_on_a_present_target():
    target = full_box(100, 100, 140, 130)
    located = helpers.Localized(
        "located", target, "confident rectangle, mapped to the full picture"
    )
    assert helpers.box_hit(located, gold(target)) and helpers.final_correct(located, gold(target))
    assert not helpers.box_hit(located, gold(None))
    assert not helpers.final_correct(located, gold(None))
    absent = helpers.Localized("absent", None, "no tile shows the target")
    assert helpers.final_correct(absent, gold(None)) and not helpers.final_correct(
        absent, gold(target)
    )
    # IoU 0.5 is a hit: half the width of the target, all its height
    half = full_box(100, 100, 120, 130)
    assert helpers.box_hit(helpers.Localized("located", half, ""), gold(target))


# -- one picture end to end and the review queue ---------------------------------------------


def test_the_search_stops_as_soon_as_a_rule_decides():
    tile_gate, box_gate = frozen_gates()
    examples = {e.id: e for e in load_inputs(RECIPE)}
    backend = replay()
    absent = helpers.search(backend, examples["t03"].fields["image"], tile_gate, box_gate)
    assert (absent.result.kind, absent.requests, absent.image_copies) == ("absent", 1, 4)
    seam = helpers.search(backend, examples["t02"].fields["image"], tile_gate, box_gate)
    assert (seam.result.kind, seam.requests, seam.image_copies) == ("review", 2, 5)
    found = helpers.search(backend, examples["t01"].fields["image"], tile_gate, box_gate)
    assert (found.result.kind, found.requests, found.image_copies) == ("located", 3, 6)


def test_reviews_go_to_the_queue_with_their_reason():
    tile_gate, box_gate = frozen_gates()
    backend = replay()
    test = [e for e in load_inputs(RECIPE) if e.split == "test"]
    searches = [helpers.search(backend, e.fields["image"], tile_gate, box_gate) for e in test]
    queue = ReviewQueue()
    routed = helpers.queue_reviews(queue, [e.id for e in test], searches)
    assert list(routed.review_keys) == ["t02", "t05", "t06", "t10"]
    reasons = {e.id: s.result.reason for e, s in zip(test, searches, strict=True)}
    assert reasons["t05"] == reasons["t10"] == "confidence below the threshold"
    assert reasons["t06"] == "the tile answer is uncertain"


def test_a_gate_validation_could_not_choose_sends_every_answer_to_review():
    for option in helpers.OPTIONS:
        found = helpers.tile_step(choice(option, 0.99), helpers.NO_GATE)
        assert found.kind == "review"
    assert helpers.tile_step(choice("tile_2", 0.99), helpers.NO_GATE).reason == (
        "no tile threshold could be chosen on validation"
    )
    closeup = helpers.cut_closeup(tiles()[0], tile_box(100, 100, 140, 130))
    rectangle = {"left": 0.4, "top": 0.4, "right": 0.6, "bottom": 0.6}
    found = helpers.closeup_step(closeup, box_answer(rectangle, 1.0), helpers.NO_GATE)
    assert (found.kind, found.reason) == (
        "review",
        "no box threshold could be chosen on validation",
    )
    assert helpers.gate_text(None) == "none (every answer goes to review)"
    assert helpers.gate_text(0.64) == "0.6400"


def test_a_rectangle_another_rule_stopped_does_not_inform_the_box_gate():
    backend = replay()
    validation = [e for e in load_inputs(RECIPE) if e.split == "validation"]
    labels = load_labels(RECIPE)
    searches = [helpers.search(backend, e.fields["image"], 0.0, 0.0) for e in validation]
    gold_labels = [labels[e.id] for e in validation]
    correct, confidence = helpers.box_pool(searches, gold_labels)
    assert len(confidence) == sum(s.result.kind == "located" for s in searches) > 0
    # the same rectangles, one now stopped by the close-up edge rule: it leaves the pool
    first = next(i for i, s in enumerate(searches) if s.result.kind == "located")
    stopped = helpers.Localized(
        "review", None, "the final rectangle touches a close-up edge inside the picture"
    )
    searches[first] = dataclasses.replace(searches[first], result=stopped)
    fewer_correct, fewer = helpers.box_pool(searches, gold_labels)
    assert len(fewer) == len(confidence) - 1 and len(fewer_correct) == len(correct) - 1


def test_every_request_reports_its_image_copies_and_bytes():
    tile_gate, box_gate = frozen_gates()
    backend = replay()
    for example in load_inputs(RECIPE):
        gates = (tile_gate, box_gate) if example.split == "test" else (0.0, 0.0)
        found = helpers.search(backend, example.fields["image"], *gates)
        assert [profile.copies for profile in found.profiles] == [4, 1, 1][: found.requests]
        assert found.image_copies == 4 + (found.requests - 1)
        assert len(found.request_bytes) == found.requests
        assert all(size > 0 for size in found.request_bytes)


def test_a_review_is_queued_with_the_answer_its_reason_is_about():
    tile_gate, box_gate = frozen_gates()
    backend = replay()
    examples = {e.id: e for e in load_inputs(RECIPE)}
    ids = ["t02", "t05", "t06"]  # edge after the coarse Box, low final Box, uncertain tile
    searches = [
        helpers.search(backend, examples[i].fields["image"], tile_gate, box_gate) for i in ids
    ]
    queue = ReviewQueue()
    helpers.queue_reviews(queue, ids, searches)
    queued = {entry.item["picture"]: entry.answer for entry in queue.pending()}
    assert queued["t02"]["type"] == "box" and queued["t02"] == searches[0].region_answer.to_dict()
    assert queued["t05"] == searches[1].closeup_answer.to_dict()
    assert queued["t06"]["type"] == "choice" and queued["t06"]["choice"] == "uncertain"


def test_stored_answers_are_not_all_right():
    # A wrong answer anywhere is a weak guard: it would still pass even if a confidence gate
    # caught every mistake. Mirror the notebook's own threshold selection here (the lowest
    # confidence at which every validation tile answer is right) and require a wrong `test` tile
    # answer at or above it: a mistake the gate still lets through, which is what evaluating on
    # `test` exists to catch.
    backend = replay()
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)
    validation = [e for e in examples if e.split == "validation"]
    val_searches = [helpers.search(backend, e.fields["image"], 0.0, 0.0) for e in validation]
    gate = select_confidence_threshold(
        *helpers.tile_pool(val_searches, [labels[e.id] for e in validation]),
        target_accuracy=1.0,
    )
    test = [e for e in examples if e.split == "test"]
    test_searches = [helpers.search(backend, e.fields["image"], gate, 1.0) for e in test]
    wrong_and_confident = [
        e.id
        for e, found in zip(test, test_searches, strict=True)
        if found.tile_answer.choice != "uncertain"
        and not helpers.tile_correct(found.tile_answer, labels[e.id], found.tiles)
        and found.tile_answer.confidence >= gate
    ]
    assert wrong_and_confident, "expected at least one confidently wrong test answer"


def test_the_notebook_selects_both_thresholds_by_target_accuracy_not_min_coverage():
    # The value a test re-derives pins an objective only if no other objective reaches the same
    # value on this pool, so the committed cell source is what pins it: both real
    # select_confidence_threshold calls in the python-rule cell use target_accuracy=1.0.
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    source = "".join(cell["source"])
    assert source.count("select_confidence_threshold(") == 2
    assert source.count("target_accuracy=1.0") == 2
    assert "min_coverage" not in source


# -- saved tiles and close-ups: stable bytes for the requests that carry them ----------------
# Python cuts every tile and close-up at run time, and the ones the committed requests carry are
# also saved once each under assets/derived/, named from their pixels. derived_asset finds a
# saved file by those pixels and keeps its bytes under the shared byte policy
# (si.select_png_bytes), so a replay key does not depend on which PNG encoder this environment
# has. Most tests below stay offline and small: they use a synthetic tile or close-up and a
# temporary folder as the recipe root, never the committed files, except where a test says it
# checks them.


@functools.cache
def texture():
    """A 1200 x 880 board of seeded, contrasting rectangles on a solid background.

    It is cheap to encode, yet irregular enough that two compression levels write other bytes, and
    it has structure in the top left tile and in the 100, 100, 240, 230 close-up region.
    """
    width, height = helpers.IMAGE_SIZE
    picture = Image.new("RGB", helpers.IMAGE_SIZE, (30, 60, 90))
    rng = random.Random(7)
    for _ in range(400):
        left, top = rng.randrange(width - 8), rng.randrange(height - 8)
        box = (left, top, left + rng.randrange(3, 60), top + rng.randrange(3, 40))
        picture.paste(tuple(rng.randrange(0, 256, 64) for _ in range(3)), box)
    for box, color in (
        ((20, 20, 90, 70), (250, 250, 20)),
        ((100, 100, 240, 230), (200, 40, 40)),
        ((120, 120, 160, 200), (20, 220, 220)),
    ):
        picture.paste(color, box)
    return picture


def sample_piece(kind, shade=None):
    """A tile (the top left one) or the close-up around a patch of ``shade`` on that tile."""
    picture = texture().copy()
    if shade is not None:
        picture.paste(shade, (100, 100, 240, 230))
    tile = helpers.cut_tiles(picture)[0]
    if kind == "tile":
        return tile.image
    return helpers.cut_closeup(tile, tile_box(100, 100, 240, 230)).image


def encoded(image, level):
    """``image`` as PNG bytes at another compression level: the same pixels, other bytes."""
    buffer = io.BytesIO()
    image.save(buffer, "PNG", compress_level=level, optimize=False)
    return buffer.getvalue()


def transparent(image):
    """The same RGB as a PNG with an alpha channel, wholly transparent."""
    rgba = image.convert("RGBA")
    rgba.putalpha(0)
    return encoded(rgba, 9)


def sixteen_bit(image):
    """The same RGB as a 16-bit PNG: each sample's high byte is the 8-bit value, its low byte 0."""
    width, height = image.size
    raw, stride, body = image.convert("RGB").tobytes(), image.width * 3, bytearray()
    for y in range(height):
        row = bytearray(stride * 2)
        row[0::2] = raw[y * stride : (y + 1) * stride]
        body += b"\x00" + row

    def chunk(name, data):
        crc = struct.pack(">I", zlib.crc32(name + data))
        return struct.pack(">I", len(data)) + name + data + crc

    header = struct.pack(">IIBBBBB", width, height, 16, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(bytes(body), 9))
        + chunk(b"IEND", b"")
    )


def save_evidence(root, image, data):
    path = root / helpers.derived_path(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def request_key(data):
    """The replay key of the stage 2 request that carries a tile with exactly these PNG bytes."""
    asset = {
        "type": "image",
        "format": "png",
        "data_base64": base64.b64encode(data).decode("ascii"),
    }
    reference = image_reference(asset)
    return replay_key(
        {"tile": reference}, helpers.build_questions()["region"], assets={reference: asset}
    )


@pytest.fixture(params=(True, False), ids=("canonical", "noncanonical"))
def canonical(request, monkeypatch):
    """Run the test under each byte policy of docs/synthetic-images.md, whatever the machine is."""
    monkeypatch.setattr(si, "bytes_are_canonical", lambda: request.param)
    return request.param


@pytest.fixture(params=("tile", "closeup"))
def kind(request):
    return request.param


@pytest.fixture
def piece_root(tmp_path, monkeypatch):
    """An empty recipe root for the helpers' lookup of saved files."""
    monkeypatch.setattr(helpers, "ROOT", tmp_path)
    return tmp_path


def test_closeup_at_rebuilds_a_closeup_from_its_recorded_crop():
    tile = tiles()[3]
    first = helpers.cut_closeup(tile, tile_box(100, 100, 140, 130))
    again = helpers.closeup_at(tile, first.crop)
    assert again.crop == first.crop and again.image.tobytes() == first.image.tobytes()
    whole = {"left": 0.0, "top": 0.0, "right": 1.0, "bottom": 1.0}
    assert again.transform.to_original(whole) == first.transform.to_original(whole)


def test_the_saved_name_is_made_from_the_pixels_alone(kind):
    plain, red = sample_piece(kind), sample_piece(kind, (200, 0, 0))
    path = helpers.derived_path(plain)
    assert path == helpers.derived_path(plain.copy()) != helpers.derived_path(red)
    pattern = rf"{re.escape(helpers.DERIVED_FOLDER)}/img-\d+x\d+\.[0-9a-f]{{64}}\.png"
    assert re.fullmatch(pattern, path)
    assert f"img-{plain.width}x{plain.height}.{si.pixels_sha256(plain)}.png" in path
    # Short, with forward slashes, and the digest alone is the one long run for the hygiene check.
    assert len(path) < 100 and "\\" not in path
    runs = re.findall(r"[A-Za-z0-9_+=-]{32,}", path.rpartition("/")[2])
    assert runs == [si.pixels_sha256(plain)]


def test_saved_bytes_equal_to_the_fresh_encoding_are_used_either_way(piece_root, canonical, kind):
    image = sample_piece(kind)
    fresh = si.encode_png(image)
    save_evidence(piece_root, image, fresh)
    assert base64.b64decode(helpers.derived_asset(image)["data_base64"]) == fresh


def test_alternate_compression_of_the_same_pixels_follows_the_byte_policy(
    piece_root, canonical, kind
):
    image = sample_piece(kind)
    fresh = si.encode_png(image)
    saved = encoded(image, 1)
    assert saved != fresh and si.png_pixels_equal(saved, fresh)
    save_evidence(piece_root, image, saved)
    if canonical:
        # The canonical encoder would have written other bytes, so the file is not evidence.
        with pytest.raises(si.RegenerationMismatch):
            helpers.derived_asset(image)
        return
    assert base64.b64decode(helpers.derived_asset(image)["data_base64"]) == saved
    state, assets = helpers.single_image_request("tile", image)
    key = replay_key(state, helpers.build_questions()["region"], assets=assets)
    # The request carries the saved bytes, so its key is the one the fixtures recorded and not
    # the key of this encoder's own bytes for the same pixels.
    assert key == request_key(saved) and key != request_key(fresh)


@pytest.mark.parametrize(
    "make_bad",
    (
        lambda image: si.encode_png(sample_piece("tile", (200, 0, 0))),
        transparent,
        sixteen_bit,
        lambda image: si.encode_png(image)[:-20],
        lambda image: b"not a png",
        lambda image: b"",
    ),
    ids=("other pixels", "transparent", "16-bit", "truncated", "not a png", "empty"),
)
def test_wrong_transparent_16_bit_or_corrupt_evidence_is_rejected_and_left_alone(
    piece_root, canonical, make_bad
):
    image = sample_piece("tile")
    bad = make_bad(image)
    path = save_evidence(piece_root, image, bad)
    with pytest.raises(si.RegenerationMismatch):
        helpers.derived_asset(image)
    with pytest.raises(si.RegenerationMismatch):
        helpers.single_image_request("tile", image)
    assert path.read_bytes() == bad  # the lookup repairs nothing


def test_oversized_or_non_file_evidence_is_refused(piece_root):
    image = sample_piece("tile")
    path = save_evidence(piece_root, image, b"\x89PNG\r\n\x1a\n" + bytes(si.MAX_ASSET_BYTES))
    with pytest.raises(si.RegenerationMismatch, match="byte cap"):
        helpers.derived_asset(image)
    path.unlink()
    path.mkdir()
    with pytest.raises(si.RegenerationMismatch, match="regular file"):
        helpers.derived_asset(image)


def test_an_unseen_piece_is_encoded_fresh_and_nothing_is_written(piece_root, kind):
    image, other = sample_piece(kind), sample_piece(kind, (200, 0, 0))
    fresh = si.encode_png(image)
    assert base64.b64decode(helpers.derived_asset(image)["data_base64"]) == fresh
    assert list(piece_root.iterdir()) == []
    # A file for other pixels is not evidence for this image, whatever its bytes are.
    save_evidence(piece_root, other, b"not a png")
    before = sorted(piece_root.rglob("*"))
    assert base64.b64decode(helpers.derived_asset(image)["data_base64"]) == fresh
    assert sorted(piece_root.rglob("*")) == before


def test_an_unknown_closeup_of_a_committed_board_is_encoded_fresh_and_writes_nothing():
    tile = helpers.cut_tiles(helpers.load_picture("assets/board-d01.png"))[3]
    closeup = helpers.cut_closeup(tile, tile_box(301, 217, 359, 263))  # no committed search cut it
    assert not (RECIPE / helpers.derived_path(closeup.image)).exists()
    before = sorted((RECIPE / "assets").rglob("*"))
    _state, assets = helpers.single_image_request("closeup", closeup.image)
    (asset,) = assets.values()
    assert base64.b64decode(asset["data_base64"]) == si.encode_png(closeup.image)
    assert sorted((RECIPE / "assets").rglob("*")) == before


MISSING_LINK = "behind a link to something that is missing"  # the message of the file checks


def refuse_a_dangling_board(module, board, root, overwrite):
    """Not a test itself. A planned board that is a link to nothing, in a real ``assets`` folder.
    No folder is linked, so only the file check in ``preflight`` can refuse it."""
    (root / "assets").mkdir(parents=True)
    missing = root / "missing-board.png"
    (root / board[1]).symlink_to(missing)
    before = sorted(root.rglob("*"))
    with pytest.raises(si.RegenerationMismatch, match=MISSING_LINK) as caught:
        module.write_plan([board], overwrite, folder=root)
    assert type(caught.value) is si.RegenerationMismatch  # not a folder or listing refusal
    assert str(caught.value).startswith(f"{board[1]}: ")
    assert not missing.exists() and sorted(root.rglob("*")) == before


def refuse_a_dangling_piece(module, piece, root, overwrite):
    """Not a test itself. A planned tile that is a link to nothing, in a real ``assets/derived``."""
    (root / helpers.DERIVED_FOLDER).mkdir(parents=True)
    missing = root / "missing-piece.png"
    (root / piece[1]).symlink_to(missing)
    before = sorted(root.rglob("*"))
    with pytest.raises(si.RegenerationMismatch, match=MISSING_LINK) as caught:
        module.write_plan([piece], overwrite, folder=root)
    assert type(caught.value) is si.RegenerationMismatch
    assert str(caught.value).startswith(f"{piece[1]}: ")
    assert not missing.exists() and sorted(root.rglob("*")) == before


def refuse_a_dangling_folder_above_a_file(module, image, folder_name, root, overwrite):
    """Not a test itself. ``preflight`` called directly, since ``write_plan`` refuses a linked
    folder first. ``folder_name`` is a link to nothing above the planned ``image`` file."""
    (root / folder_name).parent.mkdir(parents=True, exist_ok=True)
    missing = root / "missing-folder"
    (root / folder_name).symlink_to(missing, target_is_directory=True)
    with pytest.raises(si.RegenerationMismatch, match=MISSING_LINK) as caught:
        module.preflight([image], overwrite, root)
    assert type(caught.value) is si.RegenerationMismatch
    assert str(caught.value).startswith(f"{image[1]}: ")
    assert not missing.exists()


def refuse_dangling_links_on_planned_destinations(planned, folder, monkeypatch):
    """Not a test itself: called by a test that has already seen symbolic links work here."""
    module, canvases, cuts = planned
    images = module.plan_images(module.ROWS, canvases, cuts)
    board, piece = images[0], images[len(module.ROWS)]
    for overwrite in (False, True):
        refuse_a_dangling_board(module, board, folder / f"board-{overwrite}", overwrite)
        refuse_a_dangling_piece(module, piece, folder / f"piece-{overwrite}", overwrite)
        refuse_a_dangling_folder_above_a_file(
            module, piece, helpers.DERIVED_FOLDER, folder / f"derived-{overwrite}", overwrite
        )
        refuse_a_dangling_folder_above_a_file(
            module, board, "assets", folder / f"assets-{overwrite}", overwrite
        )

    # Disabling the file check must fail the board case, so it is not satisfied by another
    # refusal. The board then reaches the save, which is stubbed to report it.
    def saved_anyway(*_args, **_kwargs):
        raise RuntimeError("would have saved")

    with monkeypatch.context() as broken:
        broken.setattr(module.helpers, "_refuse_dangling_link", lambda *_args: None)
        broken.setattr(si, "write_assets", saved_anyway)
        with pytest.raises(RuntimeError, match="would have saved"):
            refuse_a_dangling_board(module, board, folder / "board-unchecked", False)


def refuse_to_walk_a_linked_output_folder(planned, folder, monkeypatch, link_name, target_exists):
    """Not a test itself: called by a test that has already seen symbolic links work here.
    ``link_name`` (``assets`` or ``assets/derived``) is a link, to a folder inside the recipe
    that exists or to one that is missing. Either is refused as a link, before anything is listed
    behind it, and the message does not advise ``--overwrite-assets``."""
    module, canvases, cuts = planned
    piece = module.plan_images(module.ROWS, canvases, cuts)[len(module.ROWS)]
    for overwrite in (False, True):
        root = folder / f"{link_name.replace('/', '-')}-{target_exists}-{overwrite}"
        (root / link_name).parent.mkdir(parents=True)
        real = root / "real-folder"
        if target_exists:
            real.mkdir()
            (real / "unlisted.png").write_bytes(b"kept as evidence")
        (root / link_name).symlink_to(real, target_is_directory=True)
        before = sorted(root.rglob("*"))
        listed, real_scandir = [], os.scandir

        def recording(path, *args, listed=listed, real_scandir=real_scandir, **kwargs):
            listed.append(Path(path))
            return real_scandir(path, *args, **kwargs)

        with monkeypatch.context() as watching:
            watching.setattr(os, "scandir", recording)
            with pytest.raises(module.UnwritableAssetFolder) as caught:
                module.write_plan([piece], overwrite, folder=root)
        message = str(caught.value)
        # The right folder was refused, as a link and not as a listing or a dangling file.
        assert caught.value.name == link_name
        assert message.startswith(f"{link_name}: is a link")
        assert "Replace it with a real folder" in message and "do not change this" in message
        assert MISSING_LINK not in message
        assert not isinstance(caught.value, module.UnlistedDerivedAssets)
        # The link and its target were never listed, and nothing changed.
        assert root / link_name not in listed and real not in listed
        assert sorted(root.rglob("*")) == before
        if target_exists:
            assert (real / "unlisted.png").read_bytes() == b"kept as evidence"
        else:
            assert not real.exists()


def test_a_saved_file_that_leaves_the_recipe_is_refused(tmp_path, monkeypatch, planned):
    recipe, outside = tmp_path / "recipe", tmp_path / "outside.png"
    recipe.mkdir()
    image = sample_piece("tile")
    outside.write_bytes(si.encode_png(image))
    link = recipe / helpers.derived_path(image)
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symbolic links are not available here")
    monkeypatch.setattr(helpers, "ROOT", recipe)
    with pytest.raises(ValueError, match="outside"):
        helpers.derived_asset(image)
    # The same setup, with a link that dangles outside the recipe, is refused as outside too.
    link.unlink()
    link.symlink_to(tmp_path / "nowhere-outside.png")
    with pytest.raises(ValueError, match="outside"):
        helpers.derived_asset(image)
    # And a link that dangles inside the recipe is not taken for a cut with no saved file.
    link.unlink()
    link.symlink_to(recipe / "nowhere.png")
    with pytest.raises(si.RegenerationMismatch, match="missing"):
        helpers.saved_bytes(helpers.derived_path(image))
    with pytest.raises(si.RegenerationMismatch):
        helpers.derived_asset(image)
    assert link.is_symlink() and not link.exists()  # the lookup repairs nothing
    # A link on a folder above the file, to a folder that is not there, is refused the same way.
    path = helpers.derived_path(image)
    link.unlink()
    link.parent.rmdir()
    link.parent.symlink_to(recipe / "missing-dir", target_is_directory=True)
    before = sorted(recipe.rglob("*"))
    with pytest.raises(si.RegenerationMismatch, match="missing"):
        helpers.saved_bytes(path)
    with pytest.raises(si.RegenerationMismatch, match="missing"):
        helpers.derived_asset(image)
    assert link.parent.is_symlink() and not (recipe / "missing-dir").exists()
    assert sorted(recipe.rglob("*")) == before  # nothing was written and nothing fell back
    # So is a link on the assets folder itself.
    link.parent.unlink()
    (recipe / "assets").rmdir()
    (recipe / "assets").symlink_to(recipe / "missing-assets", target_is_directory=True)
    with pytest.raises(si.RegenerationMismatch, match="missing"):
        helpers.saved_bytes(path)
    with pytest.raises(si.RegenerationMismatch, match="missing"):
        helpers.derived_asset(image)
    assert not (recipe / "missing-assets").exists()
    # A folder that is truly absent is still just a cut with no saved file.
    (recipe / "assets").unlink()
    assert helpers.saved_bytes(path) is None
    assert list(recipe.iterdir()) == []
    # A link to a folder that exists is not a dangling link.
    (recipe / "real").mkdir()
    (recipe / "assets").symlink_to(recipe / "real", target_is_directory=True)
    assert helpers.saved_bytes("assets/derived/none.png") is None
    assert helpers.saved_bytes("assets/none.png") is None
    # The builder's plan refuses a dangling link on a planned destination, creating nothing.
    refuse_dangling_links_on_planned_destinations(planned, tmp_path / "plans", monkeypatch)
    # And it never walks a linked output folder to look for unlisted files. The notebook reads
    # through such a link, but the builder writes into these folders, so it refuses them.
    for link_name in ("assets", helpers.DERIVED_FOLDER):
        for target_exists in (True, False):
            refuse_to_walk_a_linked_output_folder(
                planned, tmp_path / "walks", monkeypatch, link_name, target_exists
            )


def test_a_name_on_the_way_to_missing_evidence_that_cannot_be_examined_is_refused(
    tmp_path, monkeypatch
):
    recipe = tmp_path / "recipe"
    (recipe / "assets").mkdir(parents=True)
    monkeypatch.setattr(helpers, "ROOT", recipe)
    real_lstat, denied = Path.lstat, PermissionError("denied")

    def lstat_or_deny(self, *args, **kwargs):
        if self == recipe / "assets":
            raise denied
        return real_lstat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", lstat_or_deny)
    with pytest.raises(si.RegenerationMismatch, match="cannot be read") as caught:
        helpers.saved_bytes("assets/derived/none.png")
    assert caught.value.__cause__ is denied


def test_saved_evidence_that_cannot_be_opened_after_a_successful_stat_is_refused(
    tmp_path, monkeypatch
):
    recipe = tmp_path / "recipe"
    recipe.mkdir()
    image = sample_piece("tile")
    path = helpers.derived_path(image)
    file = recipe / path
    file.parent.mkdir(parents=True)
    file.write_bytes(si.encode_png(image))
    monkeypatch.setattr(helpers, "ROOT", recipe)
    real_open, target = Path.open, file.resolve()
    denied = PermissionError("denied")

    def open_or_deny(self, *args, **kwargs):
        if self == target:
            raise denied
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_or_deny)
    with pytest.raises(si.RegenerationMismatch, match="cannot be read") as caught:
        helpers.saved_bytes(path)
    assert path in str(caught.value)
    assert caught.value.__cause__ is denied
    with pytest.raises(si.RegenerationMismatch):
        helpers.derived_asset(image)


def test_planning_ignores_saved_evidence_and_serves_boards_from_memory(piece_root, canonical):
    image = sample_piece("tile")
    save_evidence(piece_root, image, b"stale evidence")
    with pytest.raises(si.RegenerationMismatch):
        helpers.derived_asset(image)
    board, path = Image.new("RGB", helpers.IMAGE_SIZE, "white"), "assets/not-on-disk.png"
    with helpers.planning({path: board}):
        assert helpers.load_picture(path).size == helpers.IMAGE_SIZE
        asset = helpers.derived_asset(image)
        with pytest.raises(RuntimeError):
            with helpers.planning({}):
                pass
    assert base64.b64decode(asset["data_base64"]) == si.encode_png(image)
    with pytest.raises(si.RegenerationMismatch):  # the lookup is back once planning ends
        helpers.derived_asset(image)
    with pytest.raises((OSError, ValueError)):  # and so is the disk
        helpers.load_picture(path)


def test_a_forced_alternate_encoder_keeps_every_replay_key_and_the_saved_bytes(monkeypatch):
    # The committed files are canonical. Force another compression and the byte policy of a
    # machine that is not canonical, then replay every example: each request must carry exactly
    # the saved bytes of its tile or close-up, so every replay key is the recorded one.
    def alternate(image):
        return encoded(image.convert("RGB"), 1)

    monkeypatch.setattr(si, "encode_png", alternate)
    monkeypatch.setattr(si, "bytes_are_canonical", lambda: False)
    demo = helpers.cut_tiles(helpers.load_picture("assets/board-d01.png"))
    assert any(
        alternate(tile.image) != (RECIPE / helpers.derived_path(tile.image)).read_bytes()
        for tile in demo
    ), "the forced encoder must write other bytes than the committed files hold"
    tile_gate, box_gate = frozen_gates()
    carried = set()
    for example in load_inputs(RECIPE):
        gates = (tile_gate, box_gate) if example.split == "test" else (0.0, 0.0)
        recorder = Capture(replay())
        helpers.search(recorder, example.fields["image"], *gates)
        assert tuple(recorder.keys) == tuple(example.replay_keys), example.id
        for assets in recorder.assets:
            for asset in assets.values():
                data = base64.b64decode(asset["data_base64"])
                with Image.open(io.BytesIO(data)) as picture:
                    path = helpers.derived_path(picture)
                assert data == (RECIPE / path).read_bytes(), (example.id, path)
                carried.add(path)
    assert carried


# -- the fixture builder's plan: boards and the tiles and close-ups the searches cut ---------


@functools.cache
def builder():
    """build_fixtures.py loaded once by path (the functions under test are plain Python)."""
    spec = importlib.util.spec_from_file_location(
        "recipe83_build_fixtures_for_the_piece_tests", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def planned():
    """``(builder, board canvases, searches cut)`` from one dry pass over every row."""
    module = builder()
    canvases = [module.draw(row) for row in module.ROWS]
    return module, canvases, module.cut_pieces(module.ROWS, canvases)


def piece_paths(found):
    """The saved paths of every tile of a search and of its close-up, if it cut one."""
    paths = [helpers.derived_path(tile.image) for tile in found.tiles]
    if found.closeup is not None:
        paths.append(helpers.derived_path(found.closeup.image))
    return paths


def assert_clean_rebuild_equals_the_committed_evidence(module, canvases, cuts, folder):
    """Build the whole plan into the empty ``folder`` and compare every image and the manifest
    with the committed ones. The manifest has the schema and the order ``main`` writes."""
    shutil.copyfile(RECIPE / "build_fixtures.py", folder / "build_fixtures.py")  # provenance
    assert not (folder / "assets").exists()
    images = module.plan_images(module.ROWS, canvases, cuts)
    entries = module.write_plan(images, False, folder=folder)
    assert len(images) == len(entries) == 106
    rebuilt = sorted(p.relative_to(folder).as_posix() for p in (folder / "assets").rglob("*.png"))
    saved = sorted(p.relative_to(RECIPE).as_posix() for p in (RECIPE / "assets").rglob("*.png"))
    assert rebuilt == saved == sorted(path for _canvas, path, _description in images)
    assert len(rebuilt) == 106
    for path in saved:
        assert (folder / path).read_bytes() == (RECIPE / path).read_bytes(), path
    manifest = json.dumps({"schema": 1, "assets": entries}, indent=2) + "\n"
    assert manifest.encode("utf-8") == (RECIPE / "assets-manifest.json").read_bytes()


def test_the_plan_is_exactly_what_the_committed_searches_cut(planned, tmp_path, monkeypatch):
    module, canvases, cuts = planned
    examples = load_inputs(RECIPE)
    assert [index for index, _found in cuts] == list(range(len(module.ROWS)))
    assert len(cuts) == len(examples) == 19
    tile_gate, box_gate = frozen_gates()
    recorder = Recorder(replay())
    if si.bytes_are_canonical():
        # A clean rebuild is the committed evidence, and the real searches below then read their
        # boards, tiles and close-ups from that rebuild, so the replay keys come from it.
        assert_clean_rebuild_equals_the_committed_evidence(module, canvases, cuts, tmp_path)
        monkeypatch.setattr(helpers, "ROOT", tmp_path)
    # Otherwise the searches read the committed assets. The fixture paths stay load_inputs's.
    for (index, dry), example in zip(cuts, examples, strict=True):
        assert module.ROWS[index][0] == example.id
        gates = (tile_gate, box_gate) if example.split == "test" else (0.0, 0.0)
        recorder.keys.clear()
        actual = helpers.search(recorder, example.fields["image"], *gates)
        assert recorder.keys == list(example.replay_keys), example.id
        assert actual.requests == dry.requests == len(example.replay_keys), example.id
        assert piece_paths(actual) == piece_paths(dry), example.id
        assert (actual.closeup is None) == (dry.closeup is None)


def test_the_plan_keeps_every_request_and_adds_only_the_distinct_pieces_they_carry(planned):
    module, canvases, cuts = planned
    examples = load_inputs(RECIPE)
    requests = sum(len(e.replay_keys) for e in examples)
    assert requests == sum(found.requests for _index, found in cuts) == 42
    declared = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))["backends"]["main"]
    assert declared["requests"] == requests  # saving pieces adds no request
    images = module.plan_images(module.ROWS, canvases, cuts)
    paths = [path for _canvas, path, _description in images]
    boards = len(module.ROWS)
    assert paths[:boards] == [module.image_path(row[0]) for row in module.ROWS]
    assert len(paths) == len(set(paths))
    assert all(path.startswith(helpers.DERIVED_FOLDER + "/") for path in paths[boards:])
    cut = {path for _index, found in cuts for path in piece_paths(found)}
    assert set(paths[boards:]) == cut
    # A close-up is cut exactly for the searches that sent a third request.
    closeups = sum(found.closeup is not None for _index, found in cuts)
    assert closeups == sum(len(e.replay_keys) == 3 for e in examples) > 0


def test_every_planned_image_is_rebuilt_by_its_generator_from_its_stored_parameters(planned):
    module, canvases, cuts = planned
    names = set()
    for canvas, path, _description in module.plan_images(module.ROWS, canvases, cuts):
        name = canvas.generator.partition(":")[2]
        names.add(name)
        rebuilt = getattr(module, name)(**canvas.parameters)
        assert si.pixels_sha256(rebuilt.image) == si.pixels_sha256(canvas.image), path
        if name != "draw_board":
            assert path == helpers.derived_path(rebuilt.image)
            assert (rebuilt.generator, rebuilt.parameters) == (canvas.generator, canvas.parameters)
    assert names == {"draw_board", "draw_tile", "draw_closeup"}


def test_a_late_invalid_piece_writes_nothing_and_overwrite_replaces_the_stale_file(
    planned, tmp_path
):
    module, canvases, cuts = planned
    shutil.copyfile(RECIPE / "build_fixtures.py", tmp_path / "build_fixtures.py")
    images = module.plan_images(module.ROWS, canvases, cuts)
    last_canvas, last_path, _description = images[-1]
    stale = tmp_path / last_path
    stale.parent.mkdir(parents=True)
    stale.write_bytes(si.encode_png(sample_piece("tile", (200, 0, 0))))  # a valid PNG, other pixels
    expected = {tmp_path / "build_fixtures.py", stale}
    with pytest.raises(si.RegenerationMismatch):
        module.write_plan(images, False, folder=tmp_path)
    # Every image before the invalid one was valid, and none was written.
    assert {p for p in tmp_path.rglob("*") if p.is_file()} == expected
    assert stale.read_bytes() == si.encode_png(sample_piece("tile", (200, 0, 0)))
    # The explicit regeneration is not blocked by the stale file.
    entries = module.write_plan(images, True, folder=tmp_path)
    assert len(entries) == len(images)
    assert [entry["path"] for entry in entries] == sorted(entry["path"] for entry in entries)
    assert si.pixels_sha256(stale.read_bytes()) == si.pixels_sha256(last_canvas.image)
    generators = [entry["generator"] for entry in entries]
    assert generators.count("build_fixtures.py:draw_board") == len(module.ROWS) == 19
    assert len(images) - 19 == sum(g != "build_fixtures.py:draw_board" for g in generators)


def test_the_plan_is_checked_as_strictly_as_the_run_before_anything_is_saved(
    planned, tmp_path, monkeypatch
):
    # On an encoder that is not canonical, si.write_assets keeps an existing file with the same
    # pixels in any format. derived_asset would refuse a transparent one later, so the builder
    # must refuse it first, with no file written.
    module, canvases, cuts = planned
    monkeypatch.setattr(si, "bytes_are_canonical", lambda: False)
    images = module.plan_images(module.ROWS, canvases, cuts)
    canvas, path, _description = images[len(module.ROWS)]
    target = tmp_path / path
    target.parent.mkdir(parents=True)
    target.write_bytes(transparent(canvas.image))
    before = target.read_bytes()
    with pytest.raises(si.RegenerationMismatch):
        module.write_plan(images, False, folder=tmp_path)
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == [target]
    assert target.read_bytes() == before
    # An explicit overwrite skips the bytes of an existing regular file, and still checks paths.
    module.preflight(images, True, tmp_path)


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_folder_in_place_of_the_last_png_fails_before_an_earlier_png_is_installed(
    planned, tmp_path, overwrite
):
    module, canvases, cuts = planned
    shutil.copyfile(RECIPE / "build_fixtures.py", tmp_path / "build_fixtures.py")
    images = module.plan_images(module.ROWS, canvases, cuts)
    blocker = tmp_path / images[-1][1]
    blocker.mkdir(parents=True)
    before = sorted(tmp_path.rglob("*"))
    with pytest.raises(si.RegenerationMismatch):
        module.write_plan(images, overwrite, folder=tmp_path)
    assert sorted(tmp_path.rglob("*")) == before  # no earlier missing PNG was installed
    assert blocker.is_dir()


@pytest.mark.parametrize("overwrite", [False, True])
def test_files_a_changed_plan_no_longer_names_are_listed_and_refused_before_any_write(
    planned, tmp_path, tmp_path_factory, monkeypatch, overwrite
):
    module, canvases, cuts = planned
    aside = tmp_path_factory.mktemp("moved-aside")  # outside the recipe folder
    shutil.copyfile(RECIPE / "build_fixtures.py", tmp_path / "build_fixtures.py")
    images = module.plan_images(module.ROWS, canvases, cuts)
    boards = len(module.ROWS)
    # A tiny changed plan: a board that is not saved yet, then a piece that is not saved yet.
    # The piece the plan named before is on disk, beside an unrelated PNG and an unexpected
    # folder, created out of sorted order.
    changed = [images[0], images[boards + 1]]
    former_canvas, former, _description = images[boards]
    derived = tmp_path / helpers.DERIVED_FOLDER
    derived.mkdir(parents=True)
    (derived / "zz-unrelated.png").write_bytes(si.encode_png(sample_piece("tile", (0, 90, 0))))
    (derived / "mm-folder").mkdir()
    (derived / "mm-folder" / "inner.png").write_bytes(b"never listed")
    (tmp_path / former).write_bytes(si.encode_png(former_canvas.image))
    (derived / "aa-unrelated.png").write_bytes(b"not even a png")
    before = {}
    for number, path in enumerate(sorted(p for p in tmp_path.rglob("*") if p.is_file())):
        os.utime(path, ns=(10**18 + number, 10**18 + number))  # a time no write would repeat
        before[path] = (path.read_bytes(), path.stat().st_mtime_ns)
    tree = sorted(tmp_path.rglob("*"))

    def installed(*_args, **_kwargs):
        raise AssertionError("nothing may be installed for a plan that leaves files behind")

    monkeypatch.setattr(si, "write_assets", installed)
    with pytest.raises(module.UnlistedDerivedAssets) as caught:
        module.write_plan(changed, overwrite, folder=tmp_path)
    assert caught.value.paths == (
        "assets/derived/aa-unrelated.png",
        former,
        "assets/derived/mm-folder",
        "assets/derived/zz-unrelated.png",
    )
    assert isinstance(caught.value, si.RegenerationMismatch)
    message = str(caught.value)
    assert all(path in message for path in caught.value.paths)
    assert "inner.png" not in message and "Move them aside" in message
    # No earlier destination was installed, nothing was deleted, no byte or time changed.
    assert not (tmp_path / changed[0][1]).exists()
    assert sorted(tmp_path.rglob("*")) == tree
    for path, (data, mtime) in before.items():
        assert (path.read_bytes(), path.stat().st_mtime_ns) == (data, mtime), path
    # Moving every listed entry aside, as the message says, leaves a plan that builds.
    for path in caught.value.paths:
        shutil.move(tmp_path / path, aside / Path(path).name)
    assert module.unlisted_derived(changed, tmp_path) == []
    monkeypatch.undo()
    entries = module.write_plan(changed, overwrite, folder=tmp_path)
    assert [entry["path"] for entry in entries] == sorted(path for _c, path, _d in changed)
    assert (aside / "mm-folder" / "inner.png").read_bytes() == b"never listed"


@pytest.mark.parametrize("overwrite", [False, True])
def test_unlisted_files_are_named_before_a_corrupt_planned_tile_is_judged(
    planned, tmp_path, monkeypatch, overwrite
):
    module, canvases, cuts = planned
    piece = module.plan_images(module.ROWS, canvases, cuts)[len(module.ROWS)]
    derived = tmp_path / helpers.DERIVED_FOLDER
    derived.mkdir(parents=True)
    (tmp_path / piece[1]).write_bytes(b"not a png")
    (derived / "zz-unrelated.png").write_bytes(b"kept")
    before = sorted(tmp_path.rglob("*"))
    monkeypatch.setattr(si, "write_assets", lambda *_a, **_k: pytest.fail("nothing is written"))
    with pytest.raises(module.UnlistedDerivedAssets) as caught:
        module.write_plan([piece], overwrite, folder=tmp_path)
    assert caught.value.paths == ("assets/derived/zz-unrelated.png",)
    assert (tmp_path / piece[1]).read_bytes() == b"not a png"
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_reparse_point_or_a_file_for_the_derived_folder_is_refused_before_any_png_is_opened(
    planned, tmp_path, monkeypatch, overwrite
):
    module, canvases, cuts = planned
    piece = module.plan_images(module.ROWS, canvases, cuts)[len(module.ROWS)]
    derived = tmp_path / helpers.DERIVED_FOLDER
    derived.mkdir(parents=True)
    (tmp_path / piece[1]).write_bytes(si.encode_png(piece[0].image))  # valid, and planned

    def opened(*_args, **_kwargs):
        raise AssertionError("no planned PNG may be opened or examined first")

    monkeypatch.setattr(module.helpers, "saved_bytes", opened)
    monkeypatch.setattr(module.helpers, "resolve_asset_path", opened)
    before = sorted(tmp_path.rglob("*"))
    # A Windows junction is a directory that carries the reparse bit, simulated on any platform.
    real_lstat = Path.lstat

    def lstat_with_reparse_bit(self, *args, **kwargs):
        info = real_lstat(self, *args, **kwargs)
        if self != derived:
            return info
        bit = stat.FILE_ATTRIBUTE_REPARSE_POINT
        return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=bit)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "lstat", lstat_with_reparse_bit)
        with pytest.raises(si.RegenerationMismatch, match="is a link") as caught:
            module.write_plan([piece], overwrite, folder=tmp_path)
    assert not isinstance(caught.value, module.UnlistedDerivedAssets)
    assert sorted(tmp_path.rglob("*")) == before
    # A regular file where the folder belongs is a plain error, not a link.
    shutil.rmtree(derived)
    derived.write_bytes(b"a file")
    with pytest.raises(si.RegenerationMismatch, match="is a file, not a folder"):
        module.write_plan([piece], overwrite, folder=tmp_path)
    assert derived.read_bytes() == b"a file"


NO_TAG = object()  # the result carries no st_reparse_tag at all
REPARSE_BIT = stat.FILE_ATTRIBUTE_REPARSE_POINT


def lstat_with_windows_fields(monkeypatch, path, **fields):
    """Make ``Path.lstat`` of ``path`` report a directory with the given Windows fields, as an
    ``os.stat_result`` would on Windows, on any platform. Nothing on disk changes."""
    real_lstat = Path.lstat

    def lstat(self, *args, **kwargs):
        info = real_lstat(self, *args, **kwargs)
        if self != path:
            return info
        return SimpleNamespace(st_mode=info.st_mode, **fields)

    monkeypatch.setattr(Path, "lstat", lstat)


@pytest.fixture(scope="module")
def planned_images(planned):
    """The full plan, built once for the module from ``planned``."""
    module, canvases, cuts = planned
    return module.plan_images(module.ROWS, canvases, cuts)


@pytest.fixture(scope="module")
def planned_piece(planned, planned_images):
    """``(the first planned piece, its PNG bytes)``, encoded once and shared read-only."""
    piece = planned_images[len(planned[0].ROWS)]
    return piece, si.encode_png(piece[0].image)


def derived_folder_with_one_extra(planned_image, png, root):
    """``assets/derived`` holding the planned file and one extra, which only a listing can find."""
    derived = root / helpers.DERIVED_FOLDER
    derived.mkdir(parents=True)
    (root / planned_image[1]).write_bytes(png)
    (derived / "zz-extra.png").write_bytes(b"extra evidence")
    return derived


@pytest.mark.parametrize(
    "tag",
    [
        pytest.param(0xA000000C, id="symlink"),
        pytest.param(0xA0000003, id="junction"),
        pytest.param(0xA000001D, id="wsl-symlink-name-surrogate"),
        pytest.param(0x20000042, id="reserved-name-surrogate"),
        pytest.param(NO_TAG, id="missing-tag"),
        pytest.param(None, id="tag-is-none"),
        pytest.param(0, id="zero"),
        pytest.param(-1, id="negative"),
        pytest.param(2**32, id="over-32-bits"),
        pytest.param(True, id="bool"),
        pytest.param("0xA000000C", id="text"),
    ],
)
@pytest.mark.parametrize("overwrite", [False, True])
def test_a_reparse_point_that_may_redirect_is_refused_without_being_listed(
    planned, planned_piece, tmp_path, monkeypatch, tag, overwrite
):
    module = planned[0]
    piece, png = planned_piece
    derived = derived_folder_with_one_extra(piece, png, tmp_path)
    before = sorted(tmp_path.rglob("*"))
    fields = {"st_file_attributes": REPARSE_BIT}
    if tag is not NO_TAG:
        fields["st_reparse_tag"] = tag
    lstat_with_windows_fields(monkeypatch, derived, **fields)
    listed, real_scandir = [], os.scandir

    def recording(path, *args, **kwargs):
        listed.append(Path(path))
        return real_scandir(path, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", recording)
    with pytest.raises(module.UnwritableAssetFolder) as caught:
        module.write_plan([piece], overwrite, folder=tmp_path)
    assert caught.value.name == helpers.DERIVED_FOLDER
    assert str(caught.value).startswith(f"{helpers.DERIVED_FOLDER}: is a link")
    assert derived not in listed  # never entered, so never followed
    monkeypatch.undo()
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.parametrize(
    ("attributes", "tag"),
    [
        pytest.param(REPARSE_BIT, 0x9000701A, id="onedrive-files-on-demand"),
        pytest.param(REPARSE_BIT, 0x9000001A, id="cloud-root"),
        pytest.param(REPARSE_BIT, 0x80000013, id="deduplicated-volume"),
        pytest.param(0x10, NO_TAG, id="plain-directory-attributes"),
    ],
)
@pytest.mark.parametrize("overwrite", [False, True])
def test_a_reparse_point_that_holds_no_redirect_is_read_as_the_folder_it_is(
    planned, planned_piece, tmp_path, monkeypatch, attributes, tag, overwrite
):
    module = planned[0]
    piece, png = planned_piece
    derived = derived_folder_with_one_extra(piece, png, tmp_path)
    fields = {"st_file_attributes": attributes}
    if tag is not NO_TAG:
        fields["st_reparse_tag"] = tag
    lstat_with_windows_fields(monkeypatch, derived, **fields)
    monkeypatch.setattr(si, "write_assets", lambda *_a, **_k: pytest.fail("nothing is written"))
    # It is listed like any folder, so the extra file is found and named, not mistaken for a link.
    assert module.unlisted_assets([piece], tmp_path) == [f"{helpers.DERIVED_FOLDER}/zz-extra.png"]
    with pytest.raises(module.UnlistedDerivedAssets) as caught:
        module.write_plan([piece], overwrite, folder=tmp_path)
    assert caught.value.paths == (f"{helpers.DERIVED_FOLDER}/zz-extra.png",)


# What an unlisted entry is, by the sorted paths the plan after a change leaves behind. A board
# is left directly under assets/ when an id in ROWS changes, for example d01 to d02. A tile or
# close-up is left under assets/derived/ when a scripted crop changes.
STALE_ENTRIES = {
    "source-board": ("assets/board-d02.png",),
    "derived-file": ("assets/derived/aa-old.png",),
    "mixed": (
        "assets/board-a00.png",
        "assets/board-d02.png",
        "assets/derived/aa-old.png",
        "assets/derived/zz-old.png",
        "assets/old-folder",
    ),
}


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("case", STALE_ENTRIES)
def test_stale_boards_and_pieces_are_listed_in_sorted_order_and_refused_before_any_write(
    planned, planned_images, tmp_path, tmp_path_factory, monkeypatch, case, overwrite
):
    module = planned[0]
    aside = tmp_path_factory.mktemp("moved-aside")  # outside the recipe folder
    shutil.copyfile(RECIPE / "build_fixtures.py", tmp_path / "build_fixtures.py")
    images = planned_images
    assert module.unlisted_assets(images, RECIPE) == []  # the committed plan leaves nothing behind
    renamed = [images[0], images[len(module.ROWS)]]  # the plan after the change
    (tmp_path / helpers.DERIVED_FOLDER).mkdir(parents=True)
    for canvas, path, _description in renamed:  # the planned files are already saved
        (tmp_path / path).write_bytes(si.encode_png(canvas.image))
    expected = STALE_ENTRIES[case]
    for name in reversed(expected):  # created out of sorted order
        stale = tmp_path / name
        if name.endswith("folder"):
            stale.mkdir()
            (stale / "inner.png").write_bytes(b"never listed")
        else:
            stale.write_bytes(b"old evidence of " + name.encode())
    before = {}
    for number, path in enumerate(sorted(p for p in tmp_path.rglob("*") if p.is_file())):
        os.utime(path, ns=(10**18 + number, 10**18 + number))  # a time no write would repeat
        before[path] = (path.read_bytes(), path.stat().st_mtime_ns)
    tree = sorted(tmp_path.rglob("*"))
    monkeypatch.setattr(si, "write_assets", lambda *_a, **_k: pytest.fail("nothing is written"))
    with pytest.raises(module.UnlistedDerivedAssets) as caught:
        module.write_plan(renamed, overwrite, folder=tmp_path)
    assert caught.value.paths == expected
    assert module.unlisted_assets(renamed, tmp_path) == list(expected)  # the same on every run
    message = str(caught.value)
    assert all(path in message for path in expected) and "inner.png" not in message
    assert sorted(tmp_path.rglob("*")) == tree  # nothing was added, removed or renamed
    for path, (data, mtime) in before.items():
        assert (path.read_bytes(), path.stat().st_mtime_ns) == (data, mtime), path
    # Moving every listed entry aside, as the message says, leaves a plan that builds.
    for name in expected:
        shutil.move(tmp_path / name, aside / Path(name).name)
        assert (aside / Path(name).name).exists()
    assert module.unlisted_assets(renamed, tmp_path) == []
    monkeypatch.undo()
    entries = module.write_plan(renamed, overwrite, folder=tmp_path)
    assert [entry["path"] for entry in entries] == sorted(path for _c, path, _d in renamed)
    if case == "mixed":
        assert (aside / "old-folder" / "inner.png").read_bytes() == b"never listed"


def test_a_linked_output_folder_is_refused_by_main_without_advising_an_overwrite(monkeypatch):
    module = builder()

    def refuse(*_args, **_kwargs):
        raise module.UnwritableAssetFolder(helpers.DERIVED_FOLDER, "is a link.")

    monkeypatch.setattr(module, "write_images", refuse)
    monkeypatch.setattr(sys, "argv", ["build_fixtures.py"])
    with pytest.raises(SystemExit) as caught:
        module.main()
    text = str(caught.value)
    assert text.startswith(f"refused: {helpers.DERIVED_FOLDER}: is a link.")
    assert "do not change this" in text and "to accept the redrawn" not in text


def test_a_missing_or_exactly_planned_derived_folder_has_nothing_unlisted(planned, tmp_path):
    module, canvases, cuts = planned
    images = module.plan_images(module.ROWS, canvases, cuts)
    piece = images[len(module.ROWS)]
    assert module.unlisted_derived(images, tmp_path) == []  # no assets folder at all
    (tmp_path / "assets").mkdir()
    assert module.unlisted_derived(images, tmp_path) == []  # no derived folder
    (tmp_path / piece[1]).parent.mkdir()
    (tmp_path / piece[1]).write_bytes(si.encode_png(piece[0].image))
    assert module.unlisted_derived([piece], tmp_path) == []
    assert sorted(tmp_path.rglob("*")) == [
        tmp_path / "assets",
        tmp_path / "assets" / "derived",
        tmp_path / piece[1],
    ]


def test_the_committed_pieces_are_the_planned_ones_with_provenance_that_rebuilds_them(planned):
    # The one test of the committed saved files and their manifest entries.
    module, canvases, cuts = planned
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    prefix = helpers.DERIVED_FOLDER + "/"
    entries = {e["path"]: e for e in manifest["assets"] if e["path"].startswith(prefix)}
    boards = [e for e in manifest["assets"] if not e["path"].startswith(prefix)]
    assert len(boards) == 19
    assert {e["generator"] for e in boards} == {"build_fixtures.py:draw_board"}
    on_disk = {
        p.relative_to(RECIPE).as_posix() for p in (RECIPE / "assets" / "derived").glob("*.png")
    }
    expected = {
        path
        for _canvas, path, _description in module.plan_images(module.ROWS, canvases, cuts)
        if path.startswith(prefix)
    }
    assert set(entries) == on_disk == expected
    for path, entry in entries.items():
        script, _separator, name = entry["generator"].partition(":")
        assert script == "build_fixtures.py" and name in ("draw_tile", "draw_closeup")
        assert entry["attestations"]["synthetic"] is True
        rebuilt = getattr(module, name)(**entry["parameters"])
        saved = (RECIPE / path).read_bytes()
        assert helpers.derived_path(rebuilt.image) == path
        assert hashlib.sha256(saved).hexdigest() == entry["sha256"]
        # The saved bytes are the evidence, the rebuilt pixels kept under the byte policy.
        assert si.select_png_bytes(rebuilt.png(), saved, label=path) == saved
        # And the lookup the notebook uses returns exactly those bytes.
        assert base64.b64decode(helpers.derived_asset(rebuilt.image)["data_base64"]) == saved
