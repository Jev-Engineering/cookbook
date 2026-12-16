"""Tests for recipe 73's helpers. They load the helpers by file path."""

import importlib.util
import inspect
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from jev_cookbook import ChoiceAnswer, Provenance, get_backend, load_helpers, replay_key
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import ReviewQueue
from jev_cookbook.vision import IMAGE_LIMITS, image_request_profile

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

OPTIONS = ["selected", "disabled", "active", "hovered", "error", "unknown"]


def load_build_fixtures():
    spec = importlib.util.spec_from_file_location(
        "recipe73_build_fixtures", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def answer(choice, top=0.5):
    """A Choice answer over the six options whose top option is ``choice`` at probability ``top``
    (above 1/6, so it is the largest); the others share the rest equally."""
    others = (1 - top) / (len(OPTIONS) - 1)
    probabilities = {option: others for option in OPTIONS}
    probabilities[choice] = top
    return ChoiceAnswer.from_probabilities(probabilities, Provenance.synthetic())


def stored_answers():
    backend = get_backend(fixtures=responses_path(RECIPE), images=True)
    questions = helpers.build_questions()
    found = {}
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        found[example.id] = backend.decide(state, questions, assets=assets)["state"]
    return found


def frozen_threshold(answers):
    labels = load_labels(RECIPE)
    validation = [e for e in load_inputs(RECIPE) if e.split == "validation"]
    threshold, _ = helpers.choose_threshold(
        [answers[e.id] for e in validation],
        [labels[e.id] for e in validation],
        target_accuracy=1.0,
    )
    assert threshold is not None
    return threshold


# --- the legend and the question ---------------------------------------------------------------


def test_the_options_are_the_five_listed_states_then_unknown():
    assert list(helpers.STATES) == OPTIONS[:-1]
    assert list(helpers.OPTIONS) == OPTIONS
    assert set(helpers.UNLISTED) == {"default", "loading", "focused"}
    assert set(helpers.STATES).isdisjoint(helpers.UNLISTED)


def test_hovered_and_active_differ_only_in_fill_and_border():
    hovered, active = helpers.STYLES["hovered"], helpers.STYLES["active"]
    differ = {key for key in hovered if hovered[key] != active[key]}
    assert differ == {"fill", "border", "width"}


def test_every_drawn_state_has_its_own_example_image_or_none():
    examples = {state: helpers.render_example(state).png() for state in helpers.STATES}
    assert len(set(examples.values())) == len(examples)
    for state in helpers.UNLISTED:
        with pytest.raises(ValueError, match="no example image"):
            helpers.render_example(state)
        with pytest.raises(ValueError, match="no example image"):
            helpers.example_path(state)


def test_the_question_is_one_choice_with_an_example_image_in_every_state_criterion():
    questions = helpers.build_questions()
    assert list(questions) == ["state"]
    question = questions["state"]
    assert list(question.criteria) == OPTIONS
    examples = helpers.example_assets()
    for state in helpers.STATES:
        reference, _asset = examples[state]
        assert question.criteria[state].count(reference) == 1
        for other in helpers.STATES:
            if other != state:
                assert examples[other][0] not in question.criteria[state]
    assert "image:sha256:" not in question.criteria["unknown"]
    assert "image:sha256:" not in question.instructions


def test_the_state_holds_the_component_once_and_the_assets_hold_it_with_the_five_examples():
    example = next(e for e in load_inputs(RECIPE) if e.split == "demo")
    state, assets = helpers.build_request(example.fields)
    assert list(state) == ["component"]
    assert state["component"] in assets
    assert len(assets) == 6
    assert {reference for reference, _ in helpers.example_assets().values()} < set(assets)
    for key in ("image", "condition", "crop_size"):
        assert str(example.fields[key]) not in json.dumps(state)


def test_every_replay_key_in_the_fixtures_matches_the_current_question():
    questions = helpers.build_questions()
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        assert example.replay_keys == (replay_key(state, questions, assets=assets),), example.id


def test_example_assets_returns_equal_but_independent_dicts_each_call():
    first, second = helpers.example_assets(), helpers.example_assets()
    assert first == second
    first["selected"][1]["data_base64"] = "changed"
    assert helpers.example_assets()["selected"][1]["data_base64"] != "changed"


def test_the_gold_label_is_the_listed_state_or_unknown():
    for state in helpers.STATES:
        assert helpers.gold_label(state) == state
    for state in helpers.UNLISTED:
        assert helpers.gold_label(state) == "unknown"
    with pytest.raises(ValueError, match="sparkly"):
        helpers.gold_label("sparkly")


# --- the crop and its size ---------------------------------------------------------------------


@pytest.mark.parametrize("condition", ["plain", "tight", "panel"])
def test_a_crop_keeps_its_conditions_margin_and_is_scaled_up_into_the_limits(condition):
    crop = helpers.render_crop(state="error", label="SAVE", width=160, condition=condition)
    margin = helpers.MARGINS[condition]
    assert crop.crop_size == (160 + 2 * margin, helpers.HEIGHT + 2 * margin)
    width, height = crop.image.size
    assert min(width, height) == IMAGE_LIMITS["min_side"]
    assert max(width, height) <= IMAGE_LIMITS["max_side"]
    assert crop.image.size == helpers.prepared_size(crop.crop_size)
    assert width / height == pytest.approx(crop.crop_size[0] / crop.crop_size[1], rel=0.01)


def test_draw_scene_rejects_widths_shifts_and_labels_that_do_not_fit():
    with pytest.raises(ValueError, match="width"):
        helpers.draw_scene(
            state="error", label="OK", width=100, condition="plain", dx=0, dy=0, seed=0
        )
    with pytest.raises(ValueError, match="shift"):
        helpers.draw_scene(
            state="error", label="OK", width=160, condition="plain", dx=30, dy=0, seed=0
        )
    with pytest.raises(ValueError, match="does not fit"):
        helpers.draw_scene(
            state="error", label="W" * 40, width=120, condition="plain", dx=0, dy=0, seed=0
        )


def test_every_committed_crop_size_gives_its_committed_image_size():
    for example in load_inputs(RECIPE):
        expected = helpers.prepared_size(tuple(example.fields["crop_size"]))
        assert helpers.open_image(example.fields["image"]).size == expected, example.id


# --- the rule ----------------------------------------------------------------------------------


def test_a_confident_state_is_delivered_and_a_less_confident_one_is_reviewed():
    shown = answer("hovered", top=0.8)  # confidence (0.8 - 1/6) / (1 - 1/6) = 0.76
    assert shown.confidence == pytest.approx(0.76)
    delivered = helpers.decide_state("C-1", shown, 0.75)
    assert (delivered.kind, delivered.label, delivered.reason) == (
        "answered",
        "hovered",
        "confident answer",
    )
    reviewed = helpers.decide_state("C-1", shown, 0.77)
    assert (reviewed.kind, reviewed.label, reviewed.reason) == (
        "review",
        None,
        "confidence below the threshold",
    )
    assert reviewed.choice == "hovered"


def test_a_nan_confidence_is_a_review_not_a_delivery():
    shown = SimpleNamespace(choice="active", confidence=float("nan"))
    for threshold in (0.0, 0.5, 1.0):
        found = helpers.decide_state("C-1", shown, threshold)
        assert (found.kind, found.reason) == ("review", "confidence below the threshold")
        assert found.label is None


def test_unknown_is_a_review_at_every_confidence_and_threshold():
    for top in (0.2, 0.5, 0.9, 0.999):
        for threshold in (None, 0.0, 0.5, 1.0):
            found = helpers.decide_state("C-1", answer("unknown", top=top), threshold)
            assert (found.kind, found.label, found.reason) == (
                "review",
                None,
                "the state is unknown",
            )


def test_over_a_grid_the_outcome_is_a_review_exactly_below_the_threshold():
    for step in range(17, 100):
        shown = answer("selected", top=step / 100)
        for threshold in (0.0, 0.25, 0.5, 0.75, 1.0):
            found = helpers.decide_state("C-1", shown, threshold)
            if shown.confidence < threshold:
                assert (found.kind, found.reason) == ("review", "confidence below the threshold")
            else:
                assert found.kind == "answered" and found.label == "selected"


def test_an_option_outside_the_list_or_a_threshold_outside_zero_to_one_raises():
    outside = ChoiceAnswer.from_probabilities(
        {"selected": 0.1, "focused": 0.9}, Provenance.synthetic()
    )
    with pytest.raises(ValueError, match="focused"):
        helpers.decide_state("C-1", outside, 0.5)
    with pytest.raises(ValueError, match="threshold"):
        helpers.decide_state("C-1", answer("error", top=0.9), 1.1)
    with pytest.raises(ValueError, match="threshold"):
        helpers.decide_state("C-1", answer("error", top=0.9), -0.1)


def test_queue_reviews_queues_only_reviews_with_their_reasons():
    outcomes = [
        helpers.decide_state("C-1", answer("selected", top=0.9), 0.5),  # delivered
        helpers.decide_state("C-2", answer("active", top=0.3), 0.5),  # below the threshold
        helpers.decide_state("C-3", answer("unknown", top=0.95), 0.5),  # a deferral
        helpers.decide_state("C-4", answer("error", top=0.9), 0.5),  # delivered, nothing written
    ]
    queue = ReviewQueue()
    routed = helpers.queue_reviews(queue, outcomes)
    assert routed.review_keys == ("C-2", "C-3")
    assert [(i["id"], i["item"], i["reason"]) for i in queue.to_dicts()] == [
        (0, {"component": "C-2", "model_choice": "active"}, "confidence below the threshold"),
        (1, {"component": "C-3", "model_choice": "unknown"}, "the state is unknown"),
    ]


@pytest.mark.parametrize(
    ("answers", "labels", "candidates"),
    [
        ([answer("unknown", top=1.0)], ["unknown"], 0),
        ([answer("active", top=1.0), answer("hovered", top=0.9)], ["hovered", "hovered"], 2),
    ],
)
def test_infeasible_calibration_withholds_even_perfectly_confident_answers(
    answers, labels, candidates
):
    threshold, count = helpers.choose_threshold(answers, labels, target_accuracy=1.0)
    assert threshold is None and count == candidates

    outcomes = [
        helpers.decide_state("listed", answer("selected", top=1.0), threshold),
        helpers.decide_state("defer", answer("unknown", top=1.0), threshold),
    ]
    assert [o.label for o in outcomes] == [None, None]
    queue = ReviewQueue()
    routed = helpers.queue_reviews(queue, outcomes)
    assert routed.review_keys == ("listed", "defer")
    assert [i.reason for i in queue.pending()] == [
        "no validated threshold",
        "the state is unknown",
    ]


def test_calibration_leaves_unknown_answers_out_of_the_selection():
    # An unknown answer, right or wrong, never sets the bar: it is never delivered.
    answers = [answer("selected", top=0.9), answer("unknown", top=0.3)]
    with_unknown, count = helpers.choose_threshold(
        answers, ["selected", "error"], target_accuracy=1.0
    )
    alone, _ = helpers.choose_threshold(answers[:1], ["selected"], target_accuracy=1.0)
    assert count == 1 and with_unknown == alone


def test_calibration_does_not_swallow_unrelated_input_errors():
    with pytest.raises(ValueError, match="zip"):
        helpers.choose_threshold([answer("unknown")], [], target_accuracy=1.0)


# --- the committed fixtures, as the notebook reports them ---------------------------------------


def test_the_review_queue_the_notebook_fills_from_test_holds_these_components_and_reasons():
    # Literals typed from the committed fixtures: with the threshold frozen on validation, six of
    # the sixteen test examples go to review and ten are delivered.
    answers = stored_answers()
    threshold = frozen_threshold(answers)
    assert threshold == pytest.approx(0.5659574468085107)
    test = [e for e in load_inputs(RECIPE) if e.split == "test"]
    outcomes = [helpers.decide_state(e.fields["component"], answers[e.id], threshold) for e in test]
    queue = ReviewQueue()
    helpers.queue_reviews(queue, outcomes)
    assert [(i.item["component"], i.item["model_choice"], i.reason) for i in queue.pending()] == [
        ("C-2003", "active", "confidence below the threshold"),
        ("C-2007", "hovered", "confidence below the threshold"),
        ("C-2009", "unknown", "the state is unknown"),
        ("C-2010", "unknown", "the state is unknown"),
        ("C-2011", "active", "confidence below the threshold"),
        ("C-2014", "active", "confidence below the threshold"),
    ]
    assert sum(o.kind == "answered" for o in outcomes) == 10


def test_split_sizes_and_gold_labels_are_the_ones_the_notebook_reports():
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    assert Counter(e.split for e in examples) == {"validation": 14, "test": 16, "demo": 1}
    demo = next(e for e in examples if e.split == "demo")
    assert demo.id not in labels
    test_gold = Counter(labels[e.id] for e in examples if e.split == "test")
    assert test_gold == {
        "selected": 3,
        "disabled": 2,
        "active": 3,
        "hovered": 3,
        "error": 2,
        "unknown": 3,
    }


def test_the_hard_cases_are_present_with_the_gold_labels_the_notebook_names():
    module = load_build_fixtures()
    rows = {row[0]: row for row in module.ROWS}
    labels = load_labels(RECIPE)
    drawn = {"default": ["v09", "t09"], "loading": ["v10", "t10"], "focused": ["v13", "t11"]}
    for state, idents in drawn.items():
        for ident in idents:
            assert rows[ident][3] == state and labels[ident] == "unknown"
    assert sorted(i for i, r in rows.items() if r[3] == "active" and r[1] != "demo") == [
        "t03",
        "t06",
        "t14",
        "v03",
        "v07",
    ]
    assert sorted(i for i, r in rows.items() if r[3] == "hovered") == [
        "t04",
        "t07",
        "t15",
        "v04",
        "v06",
        "v14",
    ]
    assert sorted(i for i, r in rows.items() if r[6] == "tight") == [
        "t02",
        "t07",
        "t10",
        "t12",
        "t14",
        "t16",
        "v04",
        "v07",
        "v08",
        "v11",
    ]
    assert {r[6] for r in rows.values()} == {"plain", "tight", "panel"}


def test_no_component_has_the_bytes_of_an_example_or_of_another_component():
    examples = {(RECIPE / helpers.example_path(state)).read_bytes() for state in helpers.STATES}
    seen = set()
    for example in load_inputs(RECIPE):
        data = (RECIPE / example.fields["image"]).read_bytes()
        assert data not in examples and data not in seen, example.id
        seen.add(data)


def test_every_image_can_be_redrawn_from_its_manifest_entry():
    # Every entry names helpers.py:render_crop and the arguments that redraw it; the redrawn
    # pixels must be the committed pixels.
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    assert len(manifest["assets"]) == 36
    for entry in manifest["assets"]:
        assert entry["generator"] == "helpers.py:render_crop"
        redrawn = helpers.render_crop(**entry["parameters"])
        committed = (RECIPE / entry["path"]).read_bytes()
        assert si.png_pixels_equal(redrawn.png(), committed), entry["path"]


def test_every_image_is_inside_the_image_limits():
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    for entry in manifest["assets"]:
        sides = (entry["width"], entry["height"])
        assert min(sides) >= IMAGE_LIMITS["min_side"], entry["path"]
        assert max(sides) <= IMAGE_LIMITS["max_side"], entry["path"]


def test_the_gold_labels_follow_from_the_drawn_states():
    # The label of each example is derived from the state that was drawn, by gold_label; this
    # recomputes it from ROWS and compares it with the committed labels.
    module = load_build_fixtures()
    labels = load_labels(RECIPE)
    for row in module.ROWS:
        if row[1] != "demo":
            assert labels[row[0]] == helpers.gold_label(row[3]), row[0]


# --- the request's images ----------------------------------------------------------------------


def test_every_request_carries_six_copies_of_six_distinct_images():
    questions = helpers.build_questions()
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        profile = image_request_profile(state, questions, assets)
        assert (profile.copies, profile.distinct_assets, profile.state_copies) == (6, 6, 1)
        assert dict(profile.per_question) == {"state": 5}


def test_the_declared_budget_is_one_request_per_example_with_six_images_each():
    budget = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))
    main = budget["backends"]["main"]
    examples = load_inputs(RECIPE)
    assert main["requests"] == len(examples) == 31
    assert main["profile"] == {"images": 6 * 31, "distinct_images": 6 * 31}


# --- the stored answers ------------------------------------------------------------------------


def test_stored_answers_are_not_all_right():
    # A wrong answer anywhere is a weak guard: it would still pass even if a confidence gate caught
    # every mistake. Mirror the notebook's own threshold selection (the lowest confidence at which
    # every validation answer that is not `unknown` and clears it is right) and require a wrong
    # `test` answer at or above it: a mistake the frozen rule delivers, which is what evaluating
    # on `test` exists to catch.
    answers = stored_answers()
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)
    validation = [e for e in examples if e.split == "validation"]
    pool = [
        (answers[e.id].choice == labels[e.id], answers[e.id].confidence)
        for e in validation
        if answers[e.id].choice != "unknown"
    ]
    threshold = select_confidence_threshold(
        [ok for ok, _ in pool], [c for _, c in pool], target_accuracy=1.0
    )
    test = [e for e in examples if e.split == "test"]
    wrong_and_confident = [
        e.id
        for e in test
        if answers[e.id].choice not in (labels[e.id], "unknown")
        and answers[e.id].confidence >= threshold
    ]
    assert wrong_and_confident == ["t06"]
    assert (answers["t06"].choice, labels["t06"]) == ("hovered", "active")
    # and a wrong answer that the gate does catch, on a gold `unknown` example
    assert helpers.decide_state("C-2011", answers["t11"], threshold).kind == "review"
    assert answers["t11"].choice == "active" and labels["t11"] == "unknown"


def test_the_notebook_selects_the_threshold_by_target_accuracy_not_min_coverage():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    source = "".join(cell["source"])
    assert source.count("helpers.choose_threshold(") == 1
    assert source.count("target_accuracy=1.0") == 1
    calibration = inspect.getsource(helpers.choose_threshold)
    assert calibration.count("select_confidence_threshold(") == 1
    assert "target_accuracy=target_accuracy" in calibration
    assert "min_coverage" not in source + calibration
