"""The rule holds for any answer; the committed replay is frozen, scored and simulated as stated."""

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from jev_cookbook import BoxAnswer, NoulAnswer, Provenance, ReplayBackend, load_helpers
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path, select_split
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.vision import AssetPathError, box_iou, gold_box

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
POLICY = helpers.Policy(0.9, 0.84)
SIZE = (640, 400)
BOX = {"left": 0.2, "top": 0.3, "right": 0.6, "bottom": 0.5}


def observation(present=0.98, unique=0.98, confidence=0.99, box=None):
    provenance = Provenance.synthetic()
    judgments = {
        "present": NoulAnswer(present, provenance),
        "unique": NoulAnswer(unique, provenance),
    }
    location = BoxAnswer(BOX if box is None else box, confidence, provenance)
    return helpers.Observation(judgments, location)


def replay():
    return ReplayBackend.from_json(responses_path(RECIPE))


def validation_data():
    examples = load_inputs(RECIPE)
    validation = select_split(examples, "validation")
    backend = replay()
    observations = {e.id: helpers.observe(backend, e.fields, RECIPE) for e in validation}
    return validation, observations, load_labels(RECIPE)


def scored_test():
    backend = replay()
    labels = load_labels(RECIPE)
    test = select_split(load_inputs(RECIPE), "test")
    observations = {e.id: helpers.observe(backend, e.fields, RECIPE) for e in test}
    outcomes = {
        e.id: helpers.route(observations[e.id], POLICY, helpers.dimensions(e.fields, RECIPE))
        for e in test
    }
    return test, observations, outcomes, labels


@pytest.mark.parametrize(
    ("kwargs", "status", "reason"),
    [
        ({"present": 0.02, "unique": 0.02}, "absent", "component judged absent"),
        ({"present": 0.02, "unique": 0.97}, "review", "absence conflicts with a unique match"),
        ({"present": 0.50}, "review", "confidence below the threshold"),
        ({"present": 0.89}, "review", "confidence below the threshold"),
        ({"present": 0.11, "unique": 0.02}, "review", "confidence below the threshold"),
        ({"unique": 0.85}, "review", "confidence below the threshold"),
        ({"unique": 0.03}, "review", "more than one symbol fits the kind and tag"),
        ({"confidence": 0.83}, "review", "confidence below the threshold"),
        ({"confidence": None}, "review", "box confidence unavailable"),
        ({}, "located", "all gates passed"),
    ],
)
def test_the_rule_holds_whatever_the_answers(kwargs, status, reason):
    outcome = helpers.route(observation(**kwargs), POLICY, SIZE)
    assert (outcome.status, outcome.reason) == (status, reason)
    if status != "located":
        assert outcome.box is None and outcome.pixels is None


def test_the_probability_bounds_are_inclusive():
    assert helpers.route(observation(present=0.90), POLICY, SIZE).status == "located"
    assert helpers.route(observation(present=0.10, unique=0.10), POLICY, SIZE).status == "absent"
    assert helpers.route(observation(confidence=0.84), POLICY, SIZE).status == "located"


@pytest.mark.parametrize(
    "box",
    [
        {"left": 0.6, "top": 0.3, "right": 0.2, "bottom": 0.5},
        {"left": -0.1, "top": 0.3, "right": 0.2, "bottom": 0.5},
        {"left": 0.2, "top": 0.3, "right": 1.2, "bottom": 0.5},
        {"left": 0.2, "top": 0.3, "right": 0.2, "bottom": 0.5},
        {"left": 0.2, "top": 0.3, "right": float("nan"), "bottom": 0.5},
        {"left": 0.2, "top": 0.3, "right": 0.6},
    ],
)
def test_invalid_rectangles_are_reviewed_not_clamped(box):
    # A typed BoxAnswer refuses these on construction; a raw answer must not slip past the rule.
    seen = observation()
    raw = helpers.Observation(seen.judgments, SimpleNamespace(box=box, confidence=0.99))
    outcome = helpers.route(raw, POLICY, SIZE)
    assert (outcome.status, outcome.reason) == ("review", "box outside image bounds or invalid")
    assert outcome.pixels is None


def test_pixel_conversion_uses_the_real_image_size():
    outcome = helpers.route(observation(), POLICY, SIZE)
    assert outcome.pixels == (128, 120, 384, 200)
    with pytest.raises(ValueError, match="dimensions"):
        helpers.to_pixels(BOX, (0, 400))


def test_mark_up_writes_a_simulated_markup_or_a_review_and_nothing_for_absence():
    example = select_split(load_inputs(RECIPE), "demo")[0]
    markups, reviews = ActionLog(), ReviewQueue()
    located, _, _ = helpers.mark_up(example, observation(), POLICY, RECIPE, markups, reviews)
    helpers.mark_up(example, observation(unique=0.03), POLICY, RECIPE, markups, reviews)
    helpers.mark_up(
        example, observation(present=0.01, unique=0.01), POLICY, RECIPE, markups, reviews
    )
    [markup] = markups.to_dicts()
    assert markup["kind"] == "annotate_drawing" and markup["executed"] is False
    assert markup["payload"] == {
        "example": "d01",
        "drawing": "CW-501",
        "kind": "gate valve",
        "tag": "V-118",
        "pixels": list(located.pixels),
    }
    assert set(markup["answer"]) == {"present", "unique", "component_box"}
    [review] = reviews.to_dicts()
    assert review["reason"] == "more than one symbol fits the kind and tag"
    assert review["item"] == {"example": "d01", "drawing": "CW-501"}


def test_annotation_draws_only_a_located_rectangle():
    example = select_split(load_inputs(RECIPE), "demo")[0]
    picture = helpers.open_image(example.fields, RECIPE)
    located = helpers.route(observation(), POLICY, picture.size)
    reviewed = helpers.route(observation(unique=0.5), POLICY, picture.size)
    assert list(helpers.annotate(picture, reviewed, "V-118").tobytes()) == list(picture.tobytes())
    assert list(helpers.annotate(picture, located, "V-118").tobytes()) != list(picture.tobytes())


def test_one_request_per_drawing_holds_two_nouls_and_the_box():
    example = select_split(load_inputs(RECIPE), "demo")[0]
    state, assets = helpers.request_data(example.fields, RECIPE)
    assert set(state) == {"drawing", "kind", "tag"} and len(assets) == 1
    assert state["drawing"].startswith("image:sha256:")
    questions = helpers.build_questions(state)
    assert set(questions) == {"present", "unique", "component_box"}
    assert "gate valve" in questions["component_box"].instructions
    assert "'V-118'" in questions["component_box"].instructions
    leaked = json.dumps(state)
    assert "assets/" not in leaked and "d01" not in leaked


def test_unknown_kinds_and_paths_outside_the_recipe_are_refused():
    fields = dict(select_split(load_inputs(RECIPE), "demo")[0].fields)
    with pytest.raises(ValueError, match="kind"):
        helpers.request_data({**fields, "kind": "butterfly valve"}, RECIPE)
    with pytest.raises(AssetPathError):
        helpers.request_data(
            {**fields, "image": "../77-visual-browser-element-locator/x.png"}, RECIPE
        )


def test_selection_is_on_validation_only_and_pins_both_objectives():
    with pytest.raises(ValueError, match="validation"):
        helpers.select_policy(select_split(load_inputs(RECIPE), "test"), {}, {})
    noul_source = inspect.getsource(helpers.select_noul_bound)
    box_source = inspect.getsource(helpers.select_policy)
    assert "target_accuracy=1.0" in noul_source
    assert "target_accuracy=1.0" in box_source
    assert helpers.select_policy(*validation_data()) == POLICY


def test_stored_answers_are_not_all_right():
    validation, observations, labels = validation_data()
    bound = helpers.select_noul_bound(validation, observations, labels)
    policy = helpers.select_policy(validation, observations, labels)
    test, test_observations, outcomes, _ = scored_test()
    # A statement is settled when its probability is at or beyond the bound on either side.
    wrong_and_confident = [
        (example.id, name)
        for example in test
        for name, expected in helpers.noul_gold(labels[example.id]).items()
        if max(
            test_observations[example.id].judgments[name].noul,
            1 - test_observations[example.id].judgments[name].noul,
        )
        >= bound
        and (test_observations[example.id].judgments[name].noul > 0.5) != expected
    ]
    assert wrong_and_confident == [("t12", "present"), ("t12", "unique")]
    wrong_box = [
        e.id
        for e in test
        if outcomes[e.id].status == "located"
        and test_observations[e.id].location.confidence >= policy.box
        and box_iou(outcomes[e.id].box, gold_box(labels[e.id]["target"])) < helpers.IOU_TARGET
    ]
    assert wrong_box == ["t06"]


def test_the_test_split_scores_as_the_notebook_says():
    test, _, outcomes, labels = scored_test()
    report, summary = helpers.summarize(test, outcomes, labels)
    assert summary["N"] == 12 and summary["answered"] == 8 and summary["reviewed"] == 4
    assert report.n_absent == 2 and report.false_positives == 0
    assert [e.id for e in test if outcomes[e.id].reason == "confidence below the threshold"] == [
        "t05",
        "t09",
        "t11",
    ]
    assert outcomes["t10"].reason == "more than one symbol fits the kind and tag"
    assert outcomes["t12"].status == "absent" and gold_box(labels["t12"]["target"]) is not None


def test_box_only_baseline_never_answers_absent():
    test, observations, _, labels = scored_test()
    baseline = {e.id: helpers.box_only(observations[e.id], POLICY, SIZE) for e in test}
    assert all(out.status != "absent" for out in baseline.values())
    report, _ = helpers.summarize(test, baseline, labels)
    assert report.false_positives == report.n_absent == 2


def test_gate_effect_changes_both_sides_for_presence_and_only_yes_for_uniqueness():
    present = helpers.gate_effect("present", POLICY, SIZE)
    unique = helpers.gate_effect("unique", POLICY, SIZE)
    assert {(u, g) for _, u, g in present["above"]} == {("located", "review")}
    assert {(u, g) for _, u, g in present["at_or_below"]} == {("absent", "review")}
    assert len(present["above"]) == 39 and len(present["at_or_below"]) == 40
    assert len(unique["above"]) == 39 and unique["at_or_below"] == []
    with pytest.raises(ValueError, match="proposition"):
        helpers.gate_effect("enabled", POLICY, SIZE)


def test_every_gold_box_lies_on_its_drawing_and_duplicates_name_the_first():
    labels = load_labels(RECIPE)
    for example in load_inputs(RECIPE):
        if example.split == "demo":
            continue
        label = labels[example.id]
        with Image.open(RECIPE / example.fields["image"]) as picture:
            assert picture.size == SIZE
        target = gold_box(label["target"])
        assert label["unique"] == (len(label["instances"]) == 1)
        if target is not None:
            assert label["instances"][0] == target
