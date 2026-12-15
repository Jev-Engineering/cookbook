"""helpers.py: the gold-level rules, the request and its image copies, the gates, the verdict
and the review queue, each checked on hand-made answers rather than the fixtures."""

import dataclasses
import inspect
import json
import math
from pathlib import Path

import pytest
from PIL import Image

from jev_cookbook import Provenance, Score, ScoreAnswer, get_backend, load_helpers
from jev_cookbook.evaluation import score_level
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import ReviewQueue
from jev_cookbook.vision import image_request_profile

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def answer(level, top=0.9):
    """A Score answer whose most probable level is ``level`` with probability ``top``."""
    rest = (1.0 - top) / 3
    probabilities = [top if i == level else rest for i in range(4)]
    return ScoreAnswer.from_probabilities(
        probabilities, list(helpers.RUBRICS[helpers.PALETTE]), Provenance.synthetic()
    )


def result(palette=3, surface=3, shapes=3, *, top=0.9):
    return {
        helpers.PALETTE: answer(palette, top),
        helpers.SURFACE: answer(surface, top),
        helpers.SHAPES: answer(shapes, top),
    }


def picture(on, off, ground=10):
    """A one-row picture with ``on`` palette pixels, ``off`` off-palette pixels and cream."""
    image = Image.new("RGB", (on + off + ground, 1), helpers.CREAM)
    for x in range(on):
        image.putpixel((x, 0), helpers.PALETTE_PAINTS["clay"])
    for x in range(on, on + off):
        image.putpixel((x, 0), helpers.OFF_PAINTS["magenta"])
    return image


@pytest.mark.parametrize(
    ("share", "level"),
    [(0.0, 3), (0.01, 2), (0.499, 2), (0.5, 1), (0.501, 1), (0.99, 1), (1.0, 0)],
)
def test_palette_level_follows_the_majority_of_the_shape_area(share, level):
    assert helpers.palette_level(share) == level


@pytest.mark.parametrize("share", [-0.1, 1.1, math.nan])
def test_palette_level_refuses_a_share_outside_zero_to_one(share):
    with pytest.raises(ValueError):
        helpers.palette_level(share)


def test_off_palette_share_counts_shape_pixels_and_ignores_the_ground():
    assert helpers.off_palette_share(picture(3, 1)) == 0.25
    assert helpers.off_palette_share(picture(4, 0, ground=50)) == 0.0
    with pytest.raises(ValueError, match="no shape pixel"):
        helpers.off_palette_share(picture(0, 0))
    odd = picture(2, 2)
    odd.putpixel((0, 0), (1, 2, 3))
    with pytest.raises(ValueError, match="neither the ground nor a known paint"):
        helpers.off_palette_share(odd)


@pytest.mark.parametrize(("marked", "level"), [(0, 3), (1, 2), (2, 1), (4, 1), (5, 0)])
def test_surface_level_counts_marked_shapes(marked, level):
    assert helpers.surface_level(marked, 5) == level


@pytest.mark.parametrize(("angular", "level"), [(0, 3), (1, 2), (2, 2), (3, 1), (4, 1), (5, 0)])
def test_shapes_level_counts_angular_shapes(angular, level):
    assert helpers.shapes_level(angular, 5) == level


@pytest.mark.parametrize(("part", "shapes"), [(-1, 5), (6, 5), (1, 1), (True, 5), (1.0, 5)])
def test_counted_levels_refuse_impossible_counts(part, shapes):
    with pytest.raises(ValueError):
        helpers.surface_level(part, shapes)
    with pytest.raises(ValueError):
        helpers.shapes_level(part, shapes)


def test_gold_verdict_needs_every_criterion_at_the_pass_level():
    assert helpers.gold_verdict({"palette": 2, "surface": 2, "shapes": 2}) == helpers.ON_BRIEF
    assert helpers.gold_verdict({"palette": 3, "surface": 1, "shapes": 3}) == helpers.REVISE
    with pytest.raises(ValueError):
        helpers.gold_verdict({"palette": 3, "surface": 3})


def test_rubric_levels_stand_alone_and_name_no_neighbour():
    for criterion, levels in helpers.RUBRICS.items():
        assert len(levels) == len(helpers.LEVEL_NAMES) == 4
        assert len(set(levels)) == 4
        for text in levels:
            lowered = text.lower()
            for word in ("level", "better", "worse", "than the", "previous", "next"):
                assert word not in lowered, (criterion, word, text)


def test_each_question_holds_its_own_tile_once_and_no_other():
    tiles = helpers.moodboard_assets()
    questions = helpers.build_questions()
    assert list(questions) == list(helpers.CRITERIA)
    for criterion, question in questions.items():
        assert isinstance(question, Score)
        assert question.criteria == list(helpers.RUBRICS[criterion])
        for other, (reference, _asset) in tiles.items():
            expected = 1 if other == criterion else 0
            assert question.instructions.count(reference) == expected, (criterion, other)


def test_the_request_carries_four_copies_and_the_whole_moodboard_would_carry_ten():
    state, assets = helpers.build_request({"image": "assets/illustration-d01.png"})
    assert list(state) == ["illustration"]
    profile = image_request_profile(state, helpers.build_questions(), assets)
    assert (profile.copies, profile.distinct_assets, profile.state_copies) == (4, 4, 1)
    assert dict(profile.per_question) == dict.fromkeys(helpers.CRITERIA, 1)
    whole = image_request_profile(state, helpers.build_questions(every_tile=True), assets)
    assert (whole.copies, whole.distinct_assets) == (10, 4)


def test_build_request_refuses_a_tile_as_the_illustration():
    with pytest.raises(ValueError, match="moodboard tile"):
        helpers.build_request({"image": helpers.MOODBOARD[helpers.SHAPES]})


def test_choose_gates_freezes_one_threshold_per_criterion():
    golds = [{"palette": 3, "surface": 3, "shapes": 3}] * 3
    results = [
        result(top=0.9),
        {**result(top=0.9), helpers.SURFACE: answer(1, top=0.5)},  # a low-confidence wrong level
        result(top=0.8),
    ]
    gates = helpers.choose_gates(results, golds, target_accuracy=1.0)
    assert gates[helpers.PALETTE] == pytest.approx(answer(3, 0.8).confidence)
    assert gates[helpers.SURFACE] == pytest.approx(answer(3, 0.8).confidence)
    assert gates[helpers.SURFACE] > answer(1, 0.5).confidence


def test_choose_gates_returns_none_when_no_threshold_reaches_the_target():
    golds = [{"palette": 0, "surface": 3, "shapes": 3}]
    gates = helpers.choose_gates([result(palette=3, top=1.0)], golds, target_accuracy=1.0)
    assert gates[helpers.PALETTE] is None
    verdict = helpers.decide("IL-X", result(palette=3, top=1.0), gates)
    assert verdict.kind == helpers.REVIEW and verdict.withheld == (helpers.PALETTE,)


def test_choose_gates_refuses_unmatched_inputs():
    with pytest.raises(ValueError):
        helpers.choose_gates([result()], [], target_accuracy=1.0)


GATES = dict.fromkeys(("palette", "surface", "shapes"), 0.7)


def test_decide_delivers_on_brief_only_with_every_criterion_delivered_at_the_pass_level():
    verdict = helpers.decide("IL-1", result(3, 2, 3), GATES)
    assert verdict.kind == helpers.ON_BRIEF
    assert verdict.revise == () and verdict.withheld == ()
    assert [s.level for s in verdict.scores] == [3, 2, 3]


def test_decide_revises_on_a_confident_failure_even_with_a_withheld_criterion():
    answers = {**result(1, 3, 3), helpers.SHAPES: answer(3, top=0.3)}
    verdict = helpers.decide("IL-2", answers, GATES)
    assert verdict.kind == helpers.REVISE
    assert verdict.revise == (helpers.PALETTE,)
    assert verdict.withheld == (helpers.SHAPES,)


def test_decide_reviews_when_a_needed_criterion_is_withheld():
    answers = {**result(3, 3, 3), helpers.SURFACE: answer(3, top=0.3)}
    verdict = helpers.decide("IL-3", answers, GATES)
    assert verdict.kind == helpers.REVIEW
    assert verdict.reason == "confidence below the threshold"
    assert verdict.withheld == (helpers.SURFACE,)


def test_a_withheld_failing_level_is_not_a_revision():
    answers = {**result(3, 3, 3), helpers.SURFACE: answer(0, top=0.3)}
    assert helpers.decide("IL-4", answers, GATES).kind == helpers.REVIEW


def test_decide_refuses_a_missing_criterion_and_a_bad_gate():
    with pytest.raises(ValueError, match="does not answer"):
        helpers.decide("IL-5", {helpers.PALETTE: answer(3)}, GATES)
    with pytest.raises(ValueError, match="between 0 and 1"):
        helpers.decide("IL-6", result(), {**GATES, helpers.PALETTE: 1.5})


def test_queue_reviews_queues_only_reviews_with_every_level_kept():
    verdicts = [
        helpers.decide("IL-ok", result(), GATES),
        helpers.decide("IL-bad", result(0, 3, 3), GATES),
        helpers.decide("IL-unsure", {**result(), helpers.SHAPES: answer(2, top=0.3)}, GATES),
    ]
    # The notebook passes the backend's DecisionResult; these hand-made answers stay out of the queue.
    verdicts = [dataclasses.replace(v, result=None) for v in verdicts]
    queue = ReviewQueue()
    routed = helpers.queue_reviews(queue, verdicts)
    assert routed.review_keys == ("IL-unsure",)
    pending = queue.pending()
    assert [item.item for item in pending] == [
        {
            "illustration": "IL-unsure",
            "withheld": ["shapes"],
            "levels": {"palette": 3, "surface": 3, "shapes": 2},
        }
    ]
    assert pending[0].reason == "confidence below the threshold"


# --- the stored answers and the frozen gates ----------------------------------------------------


def stored_results():
    backend = get_backend(fixtures=responses_path(RECIPE), images=True)
    questions = helpers.build_questions()
    found = {}
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        found[example.id] = backend.decide(state, questions, assets=assets)
    return found


def test_stored_answers_are_not_all_right_above_the_frozen_gate():
    # A wrong answer anywhere is a weak guard: it would still pass if every gate caught every
    # mistake. Re-derive the gates the notebook freezes on validation and require a wrong test
    # level at or above its criterion's gate: a mistake the frozen rule delivers.
    results = stored_results()
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)
    validation = [e for e in examples if e.split == "validation"]
    gates = helpers.choose_gates(
        [results[e.id] for e in validation],
        [labels[e.id] for e in validation],
        target_accuracy=1.0,
    )
    assert gates[helpers.PALETTE] is not None
    test = [e for e in examples if e.split == "test"]
    wrong_and_confident = [
        e.id
        for e in test
        if int(score_level(results[e.id][helpers.PALETTE])) != labels[e.id][helpers.PALETTE]
        and results[e.id][helpers.PALETTE].confidence >= gates[helpers.PALETTE]
    ]
    assert wrong_and_confident == ["t12"]
    # and the verdict that mistake produces is a delivered on_brief for a gold revise
    verdict = helpers.decide("IL-T12", results["t12"], gates)
    assert verdict.kind == helpers.ON_BRIEF
    assert helpers.gold_verdict(labels["t12"]) == helpers.REVISE


def test_the_notebook_selects_the_gates_by_target_accuracy_not_min_coverage():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    source = "".join(cell["source"])
    assert source.count("helpers.choose_gates(") == 1
    assert source.count("target_accuracy=1.0") == 1
    calibration = inspect.getsource(helpers.choose_gates)
    assert calibration.count("select_confidence_threshold(") == 1
    assert "target_accuracy=target_accuracy" in calibration
    assert "min_coverage" not in source + calibration
