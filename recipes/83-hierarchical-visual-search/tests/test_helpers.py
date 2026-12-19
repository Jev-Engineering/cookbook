"""Tests for recipe 83's helpers. They load the helpers by file path."""

import ast
import dataclasses
import json
from fractions import Fraction
from pathlib import Path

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
        "the whole target? If two parts both show all of it, either one is right."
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
