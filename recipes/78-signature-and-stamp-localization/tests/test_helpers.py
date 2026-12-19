"""Interlocks, whole-sample evaluation, and the actual multimodal replay sequence."""

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from jev_cookbook import BoxAnswer, NoulAnswer, Provenance, ReplayBackend, load_helpers, replay_key
from jev_cookbook.evaluation import noul_confidence
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path, select_split
from jev_cookbook.vision import AssetPathError, box_iou, gold_box, resolve_asset_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
POLICY = helpers.Policy(0.9, 0.93)
BOX = {"left": 0.2, "top": 0.3, "right": 0.6, "bottom": 0.5}
# A scan-sized image that is ink everywhere, so geometry tests are not decided by the ink check.
INKED = Image.new("RGB", (384, 512), "#1F3A7A")
BLANK = Image.new("RGB", (384, 512), "#FBFAF6")


def observation(present=0.98, unique=0.98, confidence=0.99, box=None):
    provenance = Provenance.synthetic()
    judgments = {
        "present": NoulAnswer(present, provenance),
        "unique": NoulAnswer(unique, provenance),
    }
    location = BoxAnswer(
        box=BOX if box is None else box, confidence=confidence, provenance=provenance
    )
    return helpers.Observation(judgments, location)


def validation_data():
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    backend = ReplayBackend.from_json(responses_path(RECIPE))
    validation = select_split(examples, "validation")
    observations = {e.id: helpers.observe(backend, e.fields, RECIPE) for e in validation}
    return validation, observations, labels


def validation_policy():
    return helpers.select_policy(*validation_data())


def example_named(ident):
    [example] = [e for e in load_inputs(RECIPE) if e.id == ident]
    return example


@pytest.mark.parametrize(
    ("kwargs", "status"),
    [
        ({"present": 0.01, "unique": 0.01}, "absent"),
        ({"present": 0.50}, "review"),
        ({"unique": 0.02}, "review"),
        ({"unique": 0.85}, "review"),
        ({"confidence": 0.92}, "review"),
        ({"confidence": None}, "review"),
    ],
)
def test_refusals_cannot_create_actions_even_with_an_available_rectangle(kwargs, status):
    example = select_split(load_inputs(RECIPE), "demo")[0]
    result, actions, reviews = helpers.simulate(example, observation(**kwargs), POLICY, RECIPE)
    assert result.status == status
    assert result.box is None and result.pixels is None
    assert len(actions) == 0
    assert len(reviews) == (status == "review")


def test_a_presence_no_conflicting_with_uniqueness_requires_review():
    result = helpers.route(observation(present=0.01, unique=0.99), POLICY, INKED)
    assert result == helpers.Outcome("review", "absence conflicts with uniqueness")


def test_a_confident_no_on_uniqueness_never_picks_one_of_the_regions():
    result = helpers.route(observation(unique=0.02), POLICY, INKED)
    assert result == helpers.Outcome("review", "more than one region fits the request")


def test_missing_confidence_is_not_zero_or_implicit_permission():
    assert (
        helpers.route(observation(confidence=None), helpers.Policy(0.9, 0), INKED).status
        == "review"
    )
    assert (
        helpers.route(observation(confidence=0), helpers.Policy(0.9, 0), INKED).status == "located"
    )


@pytest.mark.parametrize("confidence", [True, float("nan"), float("inf"), -0.1, 1.1, "0.9"])
def test_invalid_box_confidence_requires_review(confidence):
    corrupt = helpers.Observation(
        observation().judgments, SimpleNamespace(box=BOX, confidence=confidence)
    )
    result = helpers.route(corrupt, POLICY, INKED)
    assert result == helpers.Outcome("review", "box confidence invalid")


def test_normalized_box_that_collapses_to_zero_pixel_area_requires_review():
    # At a width of 384, both normalized edges round to pixel column 1.
    thin_box = {**BOX, "left": 0.0026041666666666665, "right": 0.002604166666666667}
    result = helpers.route(observation(box=thin_box), POLICY, INKED)
    assert result == helpers.Outcome("review", "box has no pixel area")


@pytest.mark.parametrize(("probability", "threshold"), [(0.1, 0.9), (0.2, 0.8)])
def test_absence_boundary_is_inclusive(probability, threshold):
    assert (
        helpers.first_gate(
            observation(present=probability, unique=0.02).judgments, threshold
        ).status
        == "absent"
    )


@pytest.mark.parametrize(
    "box",
    [
        {**BOX, "left": -0.01},
        {**BOX, "right": 1.01},
        {**BOX, "right": 0.2},
        {**BOX, "top": 0.7},
        {**BOX, "bottom": float("nan")},
        {**BOX, "right": float("inf")},
        {**BOX, "left": True},
        {"top": 0.1, "bottom": 0.2},
    ],
)
def test_invalid_geometry_cannot_be_clamped_into_a_crop(box):
    original = observation()
    corrupt = helpers.Observation(original.judgments, SimpleNamespace(box=box, confidence=0.99))
    result = helpers.route(corrupt, POLICY, INKED)
    assert result.status == "review"
    assert result.box is None and result.pixels is None


def test_a_confident_rectangle_over_empty_paper_is_refused_by_counting_ink():
    result = helpers.route(observation(confidence=0.99), POLICY, BLANK)
    assert result.status == "review" and result.reason == "crop holds no ink"
    assert result.box is None and result.pixels is None and result.ink_share == 0.0
    assert helpers.ink_share(INKED) == 1.0
    assert helpers.ink_share(BLANK.crop((0, 0, 0, 0))) == 0.0


def test_ink_check_boundary_is_the_declared_minimum_share():
    image = BLANK.copy()
    # 10 x 10 = 100 pixels; one ink pixel is exactly 1%, the minimum share.
    image.putpixel((0, 0), (31, 58, 122))
    crop_box = {"left": 0, "top": 0, "right": 10 / 384, "bottom": 10 / 512}
    located = helpers.route(observation(box=crop_box), POLICY, image)
    assert located.status == "located" and located.ink_share == pytest.approx(0.01)
    image.putpixel((0, 0), (201, 201, 201))
    assert helpers.route(observation(box=crop_box), POLICY, image).reason == "crop holds no ink"


def test_full_page_box_maps_to_the_whole_scan_and_log_is_simulation():
    example = select_split(load_inputs(RECIPE), "demo")[0]
    full = observation(box={"left": 0, "top": 0, "right": 1, "bottom": 1})
    result, actions, reviews = helpers.simulate(example, full, POLICY, RECIPE)
    assert result.pixels == (0, 0, 384, 512)
    assert len(actions) == 1 and len(reviews) == 0
    record = actions.to_dicts()[0]
    assert record["executed"] is False
    assert record["kind"] == "simulate_attach_crop"
    assert set(record["answer"]) == {"present", "unique", "mark_box"}


def test_filing_and_review_records_keep_the_input_and_answer_evidence():
    example = example_named("t02")
    gold = gold_box(load_labels(RECIPE)["t02"]["target"])
    seen = observation(box=gold)
    located, actions, reviews = helpers.simulate(example, seen, POLICY, RECIPE)
    [action] = actions.to_dicts()
    assert located.status == "located" and len(reviews) == 0
    assert action["kind"] == "simulate_attach_crop" and action["executed"] is False
    assert action["payload"] == {"example": "t02", "mark": "stamp", "pixels": list(located.pixels)}
    assert action["answer"]["mark_box"] == seen.location.to_dict()

    seen = observation(present=0.01, unique=0.99)
    result, actions, reviews = helpers.simulate(example, seen, POLICY, RECIPE)
    [review] = reviews.to_dicts()
    assert result.status == "review" and len(actions) == 0
    assert review["item"] == {"example": "t02"} and review["status"] == "pending"
    assert review["reason"] == "absence conflicts with uniqueness"
    assert review["answer"]["present"] == seen.judgments["present"].to_dict()


def test_iou_intersection_and_miss_contribute_to_full_denominator():
    assert box_iou(BOX, BOX) == 1.0
    assert box_iou(BOX, {"left": 0, "top": 0, "right": 0.1, "bottom": 0.1}) == 0.0
    assert box_iou(
        {"left": 0, "top": 0, "right": 0.5, "bottom": 0.5},
        {"left": 0.25, "top": 0.25, "right": 0.75, "bottom": 0.75},
    ) == pytest.approx(1 / 7)
    examples = [SimpleNamespace(id="present"), SimpleNamespace(id="absent")]
    labels = {
        "present": {"target": {"present": True, "box": BOX}, "unique": True},
        "absent": {"target": {"present": False}, "unique": False},
    }
    outcomes = {
        "present": helpers.Outcome("review", "missing"),
        "absent": helpers.Outcome("located", "false positive", BOX),
    }
    report, summary = helpers.summarize(examples, outcomes, labels)
    assert summary["N"] == 2 and report.n_absent == 1
    assert report.mean_iou_present == 0.0 and report.hit_rate == 0.0
    assert report.present_review == 1 and report.present_missed == 0
    assert report.false_positives == 1 and report.ious == (None, None)
    assert summary["abstention"] == 0.5 and summary["answered_risk"] == 1.0
    assert summary["crops_filed"] == summary["wrong_crops"] == 1


def test_a_duplicate_mark_succeeds_only_as_a_review():
    label = {"target": {"present": True, "box": BOX}, "unique": False, "boxes": [BOX, BOX]}
    assert helpers.success(helpers.Outcome("review", "more than one region fits"), label)
    assert not helpers.success(helpers.Outcome("located", "all gates passed", BOX), label)


class TrackingBackend:
    def __init__(self, backend):
        self.backend = backend
        self.keys = []
        self.question_sets = []
        self.requests = []

    def decide(self, state, questions, *, assets):
        self.keys.append(replay_key(state, questions, assets=assets))
        self.question_sets.append(set(questions))
        self.requests.append((state, questions))
        return self.backend.decide(state, questions, assets=assets)


def test_one_request_per_scan_carries_the_noul_questions_and_the_box():
    backend = ReplayBackend.from_json(responses_path(RECIPE))
    examples = load_inputs(RECIPE)
    for example in examples:
        tracking = TrackingBackend(backend)
        seen = helpers.observe(tracking, example.fields, RECIPE)
        assert tuple(tracking.keys) == example.replay_keys
        assert len(tracking.keys) == 1
        assert tracking.question_sets == [{"present", "unique", "mark_box"}]
        # Every scan gets a Box answer, whether or not the mark is there.
        assert seen.location is not None
    assert sum(len(e.replay_keys) for e in examples) == len(examples) == 24


def test_a_confident_box_on_an_absent_mark_is_returned_and_then_suppressed():
    examples = {e.id: e for e in load_inputs(RECIPE)}
    labels = load_labels(RECIPE)
    replay = ReplayBackend.from_json(responses_path(RECIPE))
    policy = validation_policy()
    for ident in ("v06", "t05", "t06", "t12", "d02"):
        example = examples[ident]
        seen = helpers.observe(replay, example.fields, RECIPE)
        assert seen.judgments["present"].noul < 0.5
        assert seen.location.confidence >= policy.box
        assert all(answer.provenance.source == "synthetic" for answer in seen.judgments.values())
        outcome, actions, _ = helpers.simulate(example, seen, policy, RECIPE)
        assert outcome.box is None and outcome.pixels is None and len(actions) == 0
        assert outcome.status == ("review" if ident == "t12" else "absent")
        if ident in labels:
            assert gold_box(labels[ident]["target"]) is None
        assert (seen.judgments["unique"].noul > 0.5) == (ident == "t12")


def test_the_demo_absent_scan_is_a_real_request_with_a_suppressed_box():
    example = example_named("d02")
    assert example.split == "demo" and len(example.replay_keys) == 1
    seen = helpers.observe(ReplayBackend.from_json(responses_path(RECIPE)), example.fields, RECIPE)
    policy = validation_policy()
    assert seen.location.confidence >= policy.box
    outcome, actions, reviews = helpers.simulate(example, seen, policy, RECIPE)
    assert outcome.status == "absent" and outcome.box is None
    assert len(actions) == len(reviews) == 0


def test_the_notebook_demo_uses_the_frozen_policy_not_a_typed_gate():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))
    sources = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    code = "\n".join(sources)
    assert "Policy(" not in code
    freeze = code.index("helpers.select_policy(")
    demo_observe = code.index("helpers.observe(backend, demo.fields")
    # The typed answers come first, then the freeze, then the demo is routed and simulated.
    assert demo_observe < freeze
    assert freeze < code.index("helpers.route(") < code.index("helpers.simulate(")


def test_validation_selection_is_frozen_and_test_contains_accepted_error():
    policy = validation_policy()
    assert policy == POLICY
    backend = ReplayBackend.from_json(responses_path(RECIPE))
    labels = load_labels(RECIPE)
    test = select_split(load_inputs(RECIPE), "test")
    outcomes = {
        e.id: helpers.route(
            helpers.observe(backend, e.fields, RECIPE), policy, helpers.load_image(e.fields, RECIPE)
        )
        for e in test
    }
    wrong = [
        e.id
        for e in test
        if outcomes[e.id].status == "located" and not helpers.success(outcomes[e.id], labels[e.id])
    ]
    assert wrong == ["t04"]
    assert outcomes["t07"].status == "absent" and gold_box(labels["t07"]["target"]) is not None
    report, summary = helpers.summarize(test, outcomes, labels)
    assert summary["N"] == 12 and report.n_absent == 3
    assert report.false_positives == 0 and report.present_review >= 2
    assert report.absent_review == 1
    assert gold_box(labels["t03"]["target"])["right"] == 1.0
    assert outcomes["t03"].status == "located"
    assert outcomes["t08"].reason == "more than one region fits the request"
    assert outcomes["t09"].reason == "crop holds no ink"
    assert outcomes["t11"].reason == "confidence below the threshold"
    assert summary["wrong_crops"] == 1
    assert outcomes["t12"].status == "review"
    assert outcomes["t12"].reason == "absence conflicts with uniqueness"


def test_selector_refuses_test_data_and_pins_both_objectives():
    with pytest.raises(ValueError, match="validation"):
        helpers.select_policy(select_split(load_inputs(RECIPE), "test"), {}, {})
    presence_source = inspect.getsource(helpers.select_noul_gate)
    box_source = inspect.getsource(helpers.select_policy)
    assert "min_coverage=0.7" in presence_source
    assert "min_coverage=0.5" in box_source


def test_stored_answers_are_not_all_right():
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    backend = ReplayBackend.from_json(responses_path(RECIPE))
    validation = select_split(examples, "validation")
    observations = {e.id: helpers.observe(backend, e.fields, RECIPE) for e in validation}
    threshold = helpers.select_noul_gate(validation, observations, labels)
    wrong_and_confident = []
    for example in select_split(examples, "test"):
        state, assets = helpers.request_data(example.fields, RECIPE)
        answer = helpers.image_decide(backend, state, helpers.build_questions(state), assets)[
            "present"
        ]
        present = gold_box(labels[example.id]["target"]) is not None
        confidence = noul_confidence([answer.noul])[0]
        if confidence >= threshold and (answer.noul > 0.5) != present:
            wrong_and_confident.append(example.id)
    assert wrong_and_confident == ["t07"]


def test_actual_noul_gate_ablation_uses_the_committed_validation_judgments():
    validation, observations, labels = validation_data()
    policy = helpers.select_policy(validation, observations, labels)
    assert helpers.measure_noul_gates(validation, observations, policy) == {
        "present": ((0, 1), (2, 9)),
        "unique": ((0, 2), (0, 8)),
    }
    [held_out, *_] = select_split(load_inputs(RECIPE), "test")
    with pytest.raises(ValueError, match="only validation"):
        helpers.measure_noul_gates([*validation, held_out], observations, policy)


def test_asset_paths_reject_absolute_paths_and_parent_traversal(tmp_path):
    root = tmp_path / "recipe"
    root.mkdir()
    external = tmp_path / "synthetic.png"
    Image.new("RGB", (384, 512), "white").save(external)
    absent = helpers.Outcome("absent", "requested mark judged absent")
    for path in (external, "../synthetic.png"):
        fields = {"image": path, "kind": "stamp", "target": helpers.TARGETS["stamp"]}
        with pytest.raises(AssetPathError):
            helpers.request_data(fields, root)
        with pytest.raises(AssetPathError):
            helpers.load_image(fields, root)
        with pytest.raises(AssetPathError):
            helpers.show_location(fields, root, absent)


def test_actual_request_puts_the_mark_in_state_for_the_nouls_and_in_the_box_instructions():
    demo = select_split(load_inputs(RECIPE), "demo")[0]
    backend = TrackingBackend(ReplayBackend.from_json(responses_path(RECIPE)))
    helpers.observe(backend, demo.fields, RECIPE)
    [(state, questions)] = backend.requests
    assert state["requested_mark"] == helpers.TARGETS[demo.fields["kind"]]
    box = questions["mark_box"].to_dict()
    assert state["requested_mark"] in box["instructions"]
    assert "criteria" not in box


def test_each_description_names_the_one_region_meant():
    assert "Approver" in helpers.TARGETS["signature"]
    assert "APPROVED" in helpers.TARGETS["stamp"]
    instructions = helpers.noul_questions()["present"].to_dict()["instructions"]
    assert "differently labelled line" in instructions and "different word" in instructions


def test_state_contains_no_gold_or_coordinate_leaks_and_images_meet_limits():
    for label in load_labels(RECIPE).values():
        if gold_box(label["target"]) is None:
            assert label["boxes"] == [] and not label["unique"]
    for example in load_inputs(RECIPE):
        state, assets = helpers.request_data(example.fields, RECIPE)
        assert set(state) == {"document", "requested_mark"}
        assert list(assets) == [state["document"]]
        assert example.fields["image"].split("/")[-1].endswith(".png")
        with Image.open(resolve_asset_path(example.fields["image"], root=RECIPE)) as image:
            width, height = image.size
            assert (width, height) == (384, 512) and width * height >= 78400
        changed = dict(example.fields, boxes=[BOX], present=False, layout="secret", label="secret")
        assert helpers.request_data(changed, RECIPE) == (state, assets)


def test_form_template_baseline_uses_no_labels_and_fails_shifted_layouts_and_absence():
    labels = load_labels(RECIPE)
    test = select_split(load_inputs(RECIPE), "test")
    outcomes = {e.id: helpers.baseline(e.fields, (384, 512)) for e in test}
    assert helpers.success(outcomes["t01"], labels["t01"])
    assert not helpers.success(outcomes["t02"], labels["t02"])
    assert not helpers.success(outcomes["t03"], labels["t03"])
    assert helpers.summarize(test, outcomes, labels)[0].false_positives == 3
    source = inspect.getsource(helpers.baseline)
    assert "label" not in source and "gold" not in source


def test_suppressed_box_count_is_absent_denominator_minus_false_positives():
    labels = load_labels(RECIPE)
    replay = ReplayBackend.from_json(responses_path(RECIPE))
    policy = validation_policy()
    test = select_split(load_inputs(RECIPE), "test")
    seen = {e.id: helpers.observe(replay, e.fields, RECIPE) for e in test}
    outcomes = {
        e.id: helpers.route(seen[e.id], policy, helpers.load_image(e.fields, RECIPE)) for e in test
    }
    suppressed = [
        e.id
        for e in test
        if gold_box(labels[e.id]["target"]) is None
        and seen[e.id].location is not None
        and outcomes[e.id].box is None
    ]
    report, _ = helpers.summarize(test, outcomes, labels)
    assert len(suppressed) == report.n_absent - report.false_positives == 3
    assert "t12" in suppressed and outcomes["t12"].status == "review"
