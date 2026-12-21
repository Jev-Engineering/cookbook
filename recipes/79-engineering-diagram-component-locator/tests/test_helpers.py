"""The rule holds for any answer; the committed replay is frozen, scored and simulated as stated."""

import importlib.util
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from jev_cookbook import BoxAnswer, NoulAnswer, Provenance, ReplayBackend, load_helpers
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path, select_split
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.vision import AssetPathError, box_iou, draw_boxes, gold_box

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
POLICY = helpers.Policy(0.9, 0.84)
SIZE = (640, 400)
BOX = {"left": 0.2, "top": 0.3, "right": 0.6, "bottom": 0.5}
# Gold labels in the shared Box label format, for validation examples built inside a test.
ABSENT_LABEL = {"target": {"present": False}, "unique": False, "instances": []}
FAR_BOX = {"top": 0.6, "bottom": 0.8, "left": 0.7, "right": 0.9}
PRESENT_LABEL = {
    "target": {"present": True, "box": FAR_BOX},
    "unique": True,
    "instances": [FAR_BOX],
}


def load_generator():
    """build_fixtures.py by path, so its layout constants and drawing code are plain objects."""
    spec = importlib.util.spec_from_file_location(
        "recipe79_build_fixtures", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CountingBackend:
    """Counts the requests a recipe function sends to the backend it wraps."""

    def __init__(self, inner):
        self.inner, self.calls = inner, 0

    def decide(self, *args, **kwargs):
        self.calls += 1
        return self.inner.decide(*args, **kwargs)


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


def test_each_queued_drawing_retains_its_own_propositions_and_rectangle():
    test, observations, _, _ = scored_test()
    reviews = ReviewQueue()
    for example in test:
        helpers.mark_up(example, observations[example.id], POLICY, RECIPE, reviews=reviews)
    pending = reviews.pending()
    assert [item.item["example"] for item in pending] == ["t05", "t09", "t10", "t11"]
    for item in pending:
        seen = observations[item.item["example"]]
        assert item.answer == {
            "present": seen.judgments["present"].to_dict(),
            "unique": seen.judgments["unique"].to_dict(),
            "component_box": seen.location.to_dict(),
        }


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


def test_the_stated_layout_is_the_generators_drawing_layout():
    """The notebook's two process lines and eight symbol slots are the generator's layout.

    They describe how build_fixtures.py lays out each drawing's pixels, not a field of the
    state, the labels or a request. A slot may stay empty, so a drawing holds at most eight
    symbols.
    """
    generator = load_generator()
    assert len(generator.LINES) == 2 and len(generator.SLOTS) == 8
    assert {y for _, y in generator.SLOTS} == set(generator.LINES.values())
    assert sorted(y for _, y in generator.SLOTS) == [150] * 5 + [270] * 3
    assert set(generator.PREFIX) == {
        "gate valve",
        "globe valve",
        "check valve",
        "pressure gauge",
        "flange",
    }
    for row in generator.ROWS:
        _canvas, symbols = generator.draw(row)
        assert 0 < len(symbols) <= len(generator.SLOTS)


def test_the_fixture_counts_the_notebook_states():
    examples = load_inputs(RECIPE)
    splits = ("validation", "test", "demo")
    counts = {split: len(select_split(examples, split)) for split in splits}
    assert len(examples) == 26 and counts == {"validation": 12, "test": 12, "demo": 2}
    assert len(load_labels(RECIPE)) == 24


def test_policy_accepts_an_absent_gate_and_refuses_an_invalid_one():
    assert helpers.Policy(None, None).noul_gate is None
    assert helpers.Policy(0.75, None).box is None
    for noul, box in ((0.4, 0.5), (1.1, 0.5), (0.9, 1.2), (0.9, -0.1)):
        with pytest.raises(ValueError, match="invalid policy"):
            helpers.Policy(noul, box)


def test_no_validation_samples_freeze_a_policy_that_settles_nothing():
    policy = helpers.select_policy([], {}, {})
    assert policy == helpers.Policy(None, None)
    # Even answers that would be confident everywhere are not used without a frozen gate.
    for kwargs in ({}, {"present": 0.0, "unique": 0.0}):
        outcome = helpers.route(observation(**kwargs), policy, SIZE)
        assert (outcome.status, outcome.reason) == ("review", helpers.NO_GATE_REASON)
        assert outcome.box is None and outcome.pixels is None
    # Fitting is still validation-only: a test example never reaches the fallback.
    with pytest.raises(ValueError, match="validation"):
        helpers.select_policy([SimpleNamespace(id="t", split="test")], {}, {})


def test_no_feasible_noul_cut_freezes_a_policy_that_settles_nothing():
    # A confident yes on an absent component is wrong at the highest confidence available, so
    # no threshold leaves every settled statement right.
    wrong = SimpleNamespace(id="x1", split="validation")
    seen = {"x1": observation(present=0.75, unique=0.25)}
    assert helpers.select_noul_bound([wrong], seen, {"x1": ABSENT_LABEL}) is None
    policy = helpers.select_policy([wrong], seen, {"x1": ABSENT_LABEL})
    assert policy == helpers.Policy(None, None)
    example = select_split(load_inputs(RECIPE), "demo")[0]
    markups, reviews = ActionLog(), ReviewQueue()
    outcome, _, _ = helpers.mark_up(example, observation(), policy, RECIPE, markups, reviews)
    assert (outcome.status, outcome.reason) == ("review", helpers.NO_GATE_REASON)
    assert markups.to_dicts() == []
    assert [item["reason"] for item in reviews.to_dicts()] == [helpers.NO_GATE_REASON]


def test_no_feasible_box_cut_uses_no_rectangle_but_still_answers_absent():
    # Both statements are settled and right, but the rectangle is far from the gold box at
    # every confidence, so no Box gate is feasible.
    wrong_box = SimpleNamespace(id="x1", split="validation")
    seen = {"x1": observation(present=0.75, unique=0.75, confidence=0.99)}
    policy = helpers.select_policy([wrong_box], seen, {"x1": PRESENT_LABEL})
    assert policy == helpers.Policy(0.75, None)
    located = helpers.route(observation(present=0.75, unique=0.75), policy, SIZE)
    assert (located.status, located.reason) == ("review", helpers.NO_GATE_REASON)
    assert located.box is None and located.pixels is None
    assert helpers.route(observation(present=0.25, unique=0.25), policy, SIZE).status == "absent"
    # The baseline has the same gate, so it cannot use a rectangle either.
    assert helpers.box_only(observation(), policy, SIZE).reason == helpers.NO_GATE_REASON


def test_no_eligible_validation_rectangle_leaves_the_box_gate_unfrozen():
    # Only an absent drawing: the Noul gate is feasible, but the rule never reaches a rectangle.
    absent_only = SimpleNamespace(id="x1", split="validation")
    seen = {"x1": observation(present=0.25, unique=0.25)}
    policy = helpers.select_policy([absent_only], seen, {"x1": ABSENT_LABEL})
    assert policy == helpers.Policy(0.75, None)
    assert list(helpers.box_selection_rows([absent_only], seen, policy.noul)) == []
    outcome = helpers.route(observation(present=0.75, unique=0.75), policy, SIZE)
    assert (outcome.status, outcome.reason) == ("review", helpers.NO_GATE_REASON)


def test_gate_effect_holds_the_other_replies_at_their_feasible_maxima():
    # A bound of 1.0 is valid: only probability 0 or 1 settles. The old held replies (0.99 and
    # 0.98) are not settled there, so they sent every grid point to review before the varied
    # gate could act, and the measured effect read zero.
    policy = helpers.Policy(1.0, 0.84)
    maxima = observation(present=1.0, unique=1.0, confidence=1.0)
    assert helpers.route(maxima, policy, SIZE).status == "located"
    assert helpers.route(observation(present=0.99, unique=1.0), policy, SIZE).status == "review"
    assert helpers.route(observation(present=0.0, unique=0.0), policy, SIZE).status == "absent"
    present = helpers.gate_effect("present", policy, SIZE)
    unique = helpers.gate_effect("unique", policy, SIZE)
    assert {(u, g) for _, u, g in present["above"]} == {("located", "review")}
    assert {(u, g) for _, u, g in present["at_or_below"]} == {("absent", "review")}
    assert len(present["above"]) == 49 and len(present["at_or_below"]) == 50
    assert {(u, g) for _, u, g in unique["above"]} == {("located", "review")}
    assert len(unique["above"]) == 49 and unique["at_or_below"] == []
    # The two probabilities the bound settles are the only grid points that do not change.
    assert 1.0 not in [p for p, _, _ in unique["above"]]
    assert 0.0 not in [p for p, _, _ in present["at_or_below"]]


def test_gate_effect_is_measured_without_the_box_gate_when_none_was_frozen():
    without_box_gate = helpers.Policy(POLICY.noul, None)
    for name in helpers.NOUL_NAMES:
        expected = helpers.gate_effect(name, POLICY, SIZE)
        assert helpers.gate_effect(name, without_box_gate, SIZE) == expected


def test_a_zero_gate_effect_is_explained_by_the_named_gate_that_was_frozen():
    empty = {"above": [], "at_or_below": []}
    learned_zero = helpers.Policy(0.5, 0.84)
    for name in helpers.NOUL_NAMES:
        assert helpers.gate_effect(name, learned_zero, SIZE) == empty
        for side in empty:
            note = helpers.zero_effect_note(name, side, learned_zero)
            assert name in note and "is 0" in note and "forced" not in note
    nothing = helpers.Policy(None, None)
    for name in helpers.NOUL_NAMES:
        assert helpers.gate_effect(name, nothing, SIZE) == empty
        assert "no frozen value" in helpers.zero_effect_note(name, "above", nothing)
    forced = helpers.zero_effect_note("unique", "at_or_below", POLICY)
    assert "forced by the rule" in forced and "already goes to review" in forced
    narrow = helpers.Policy(0.505, 0.84)
    assert helpers.gate_effect("unique", narrow, SIZE)["above"] == []
    assert "forced" not in helpers.zero_effect_note("unique", "above", narrow)
    with pytest.raises(ValueError, match="side"):
        helpers.zero_effect_note("unique", "below", POLICY)


def test_noul_report_counts_settled_statements_and_their_accuracy_by_split():
    validation, validation_seen, labels = validation_data()
    test, test_seen, _, _ = scored_test()
    stored = {
        # (split, proposition): (settled, correct) under the frozen policy, of N=12 each.
        ("validation", "present"): (10, 10),
        ("validation", "unique"): (10, 10),
        ("test", "present"): (11, 10),
        ("test", "unique"): (10, 9),
    }
    reports = {
        "validation": helpers.noul_report(validation, validation_seen, labels, POLICY),
        "test": helpers.noul_report(test, test_seen, labels, POLICY),
    }
    for (split, name), (settled, correct) in stored.items():
        line = reports[split][name]
        assert (line["N"], line["settled"], line["correct"]) == (12, settled, correct)
        assert line["abstained"] == 12 - settled
        assert line["accuracy"] == pytest.approx(correct / settled)
        assert line["abstention_rate"] == pytest.approx((12 - settled) / 12)


def test_noul_report_and_summary_are_safe_when_nothing_was_answered():
    test, seen, _, labels = scored_test()
    none = helpers.noul_report(test, seen, labels, helpers.Policy(None, None))
    for name in helpers.NOUL_NAMES:
        assert (none[name]["settled"], none[name]["abstained"]) == (0, 12)
        assert none[name]["accuracy"] is None and none[name]["abstention_rate"] == 1.0
    assert helpers.noul_report([], {}, {}, POLICY)["present"]["abstention_rate"] is None
    reviewed = {e.id: helpers.route(seen[e.id], helpers.Policy(None, None), SIZE) for e in test}
    report, summary = helpers.summarize(test, reviewed, labels)
    assert (summary["N"], summary["answered"], summary["reviewed"]) == (12, 0, 12)
    assert summary["coverage"] == 0.0
    assert summary["answered_accuracy"] is None and summary["answered_risk"] is None
    # Only the two duplicated-tag drawings count as a success when sent to review.
    assert summary["task_success"] == pytest.approx(2 / 12)
    assert report.n_absent == 2 and report.false_positives == 0 and report.correct_absents == 0
    with pytest.raises(ValueError, match="nothing to score"):
        helpers.summarize([], {}, {})


def test_coverage_and_answered_risk_come_from_the_rules_actual_outcomes():
    test, _, outcomes, labels = scored_test()
    _, summary = helpers.summarize(test, outcomes, labels)
    answered = [e for e in test if outcomes[e.id].status != "review"]
    wrong = [e for e in answered if not helpers.success(outcomes[e.id], labels[e.id])]
    assert summary["coverage"] == len(answered) / len(test) == pytest.approx(8 / 12)
    assert summary["answered_risk"] == len(wrong) / len(answered) == pytest.approx(0.25)
    assert summary["answered_accuracy"] == pytest.approx(0.75)


def test_the_replay_errors_tie_between_one_wrong_box_and_one_false_absence():
    test, _, outcomes, labels = scored_test()
    errors = helpers.answered_errors(test, outcomes, labels)
    assert errors == {
        "wrong_box": ["t06"],
        "false_positive": [],
        "false_absence": ["t12"],
        "duplicate_answered": [],
    }


def test_the_first_wrong_located_case_can_be_an_absent_target_with_no_gold_box():
    test, seen, outcomes, labels = scored_test()
    baseline = {e.id: helpers.box_only(seen[e.id], POLICY, SIZE) for e in test}
    errors = helpers.answered_errors(test, baseline, labels)
    assert errors["false_positive"] == ["t04", "t05"]
    first = next(
        e
        for e in test
        if baseline[e.id].status == "located" and not helpers.success(baseline[e.id], labels[e.id])
    )
    assert first.id == "t04" and gold_box(labels["t04"]["target"]) is None
    boxes = helpers.error_boxes(baseline["t04"], labels["t04"])
    assert list(boxes) == ["Used"]
    picture = helpers.open_image(first.fields, RECIPE)
    assert list(draw_boxes(picture, boxes).tobytes()) != list(picture.tobytes())
    # With a gold rectangle both are drawn, and the gold one is the labelled rectangle.
    both = helpers.error_boxes(outcomes["t06"], labels["t06"])
    assert list(both) == ["Used", "Gold"] and both["Gold"] == gold_box(labels["t06"]["target"])


def test_box_only_baseline_reuses_the_one_request_and_ignores_the_noul_answers():
    example = select_split(load_inputs(RECIPE), "demo")[0]
    counting = CountingBackend(replay())
    seen = helpers.observe(counting, example.fields, RECIPE)
    assert counting.calls == 1
    baseline = helpers.box_only(seen, POLICY, SIZE)
    assert counting.calls == 1
    provenance = Provenance.synthetic()
    flipped = helpers.Observation(
        {"present": NoulAnswer(0.0, provenance), "unique": NoulAnswer(0.0, provenance)},
        seen.location,
    )
    assert helpers.box_only(flipped, POLICY, SIZE) == baseline
    assert helpers.route(flipped, POLICY, SIZE).status == "absent"
