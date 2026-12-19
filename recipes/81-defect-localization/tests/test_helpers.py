"""Tests for recipe 81's helpers. They load the helpers by file path."""

import ast
import json
from pathlib import Path

import pytest

from jev_cookbook import BoxAnswer, NoulAnswer, Provenance, get_backend, load_helpers, replay_key
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import noul_confidence, select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import ReviewQueue

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

BOX = {"top": 0.25, "bottom": 0.5, "left": 0.125, "right": 0.5}
SIZE = (480, 360)


def noul(probability):
    return NoulAnswer(probability, Provenance.synthetic())


def answers(present=0.9, unique=0.9, confidence=0.95, box=BOX):
    return {
        "present": noul(present),
        "unique": noul(unique),
        "defect_box": BoxAnswer(box, confidence, Provenance.synthetic()),
    }


def policy(noul_gate=0.3, box_gate=0.8):
    return helpers.Policy(noul_gate, box_gate)


def test_questions_are_built_by_python():
    questions = helpers.build_questions("connector_scratch")
    assert list(questions) == ["present", "unique", "defect_box"]
    assert [q.to_dict()["type"] for q in questions.values()] == ["noul", "noul", "box"]
    assert questions["present"].to_dict()["instructions"] == (
        "The amber connector of the part in `photo` has a scratch across it: a thin, light line "
        "that crosses the connector at an angle."
    )
    assert questions["unique"].to_dict()["instructions"] == (
        "Exactly one scratch crosses the amber connector in `photo`; there is no second scratch "
        "on the connector."
    )
    assert (
        questions["defect_box"]
        .to_dict()["instructions"]
        .endswith("Marks on the metal plate outside the connector are not this target.")
    )
    dent = helpers.build_questions("plate_dent")
    assert dent["unique"].to_dict()["instructions"] == (
        "Exactly one dent is visible on the metal plate in `photo`; there is no second dent."
    )
    pin = helpers.build_questions("broken_pin")
    assert pin["present"].to_dict()["instructions"] == (
        "One of the four dark pins of the amber connector in `photo` is broken off, leaving a "
        "gap in the row of pins."
    )
    with pytest.raises(ValueError, match="unknown target"):
        helpers.build_questions("loose_screw")


def test_the_state_holds_only_the_image_reference():
    example = next(e for e in load_inputs(RECIPE) if e.id == "d01")
    state, assets = helpers.build_request(example.fields)
    assert list(state) == ["photo"]
    assert state["photo"].startswith("image:sha256:")
    assert list(assets) == [state["photo"]]
    assert "K-5301" not in json.dumps(state)


def test_the_fixture_set_has_the_counts_the_notebook_states():
    examples = load_inputs(RECIPE)
    splits = [e.split for e in examples]
    assert (splits.count("validation"), splits.count("test"), splits.count("demo")) == (14, 14, 2)
    labels = load_labels(RECIPE)
    assert sorted(labels) == sorted(e.id for e in examples if e.split != "demo")
    assert {e.fields["target"] for e in examples} == {
        "connector_scratch",
        "plate_dent",
        "broken_pin",
    }


def test_every_replay_key_in_the_fixtures_matches_the_current_question():
    # The fixture validator cannot see question drift; this test can. One request per example,
    # whose questions depend on the example's target. The key covers the image's bytes, so a
    # changed picture fails here.
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        questions = helpers.build_questions(example.fields["target"])
        assert example.replay_keys == (replay_key(state, questions, assets=assets),)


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


def test_a_confident_yes_with_a_confident_rectangle_is_located_in_pixels():
    found = helpers.locate("C-1", answers(), policy(), SIZE)
    assert (found.kind, found.reason) == ("located", "confident rectangle")
    assert found.outcome == ("located", BOX)
    assert found.pixels == (60, 90, 240, 180)


def test_a_confident_no_is_absent_and_drops_the_rectangle():
    found = helpers.locate("C-1", answers(present=0.1, confidence=0.99), policy(), SIZE)
    assert (found.kind, found.reason) == ("absent", "the presence answer is no")
    assert found.outcome == ("absent", None) and found.pixels is None


def test_an_unconfident_presence_answer_is_a_review_never_an_absence():
    # confidence |2p - 1|: 0.6 for p = 0.8, 0.2 for p = 0.4
    weak_no = helpers.locate("C-1", answers(present=0.4), policy(0.3), SIZE)
    assert (weak_no.kind, weak_no.reason) == ("review", "confidence below the threshold")
    assert helpers.locate("C-1", answers(present=0.8), policy(0.7), SIZE).kind == "review"
    assert helpers.locate("C-1", answers(present=0.8), policy(0.6), SIZE).kind == "located"


def test_a_probability_of_exactly_one_half_is_not_a_yes():
    found = helpers.locate("C-1", answers(present=0.5), policy(0.0), SIZE)
    assert found.outcome == ("absent", None)
    duplicate = helpers.locate("C-1", answers(unique=0.5), policy(0.0), SIZE)
    assert (duplicate.kind, duplicate.reason) == (
        "review",
        "more than one mark fits the description",
    )


def test_a_review_is_never_an_absence_over_a_grid_of_probabilities_and_thresholds():
    # 101 probabilities (0.00 to 1.00) by 5 thresholds: below the threshold the outcome is a
    # review; at or above it, an absence is the answer "no" and nothing else.
    for step in range(101):
        probability = step / 100
        confidence = noul_confidence([probability])[0]
        for threshold in (0.0, 0.25, 0.5, 0.75, 1.0):
            found = helpers.locate(
                "C-1", answers(present=probability, unique=1.0), policy(threshold), SIZE
            )
            if confidence < threshold:
                assert found.kind == "review", (probability, threshold)
            elif probability <= 0.5:
                assert found.kind == "absent", (probability, threshold)
            else:
                assert found.kind == "located", (probability, threshold)


def test_more_than_one_mark_is_a_review_whatever_the_uniqueness_confidence():
    for unique in (0.05, 0.2, 0.45):
        found = helpers.locate("C-1", answers(unique=unique), policy(0.0), SIZE)
        assert found.kind == "review", unique
    confident = helpers.locate("C-1", answers(unique=0.1), policy(0.5), SIZE)
    assert confident.reason == "more than one mark fits the description"
    unsure = helpers.locate("C-1", answers(unique=0.6), policy(0.5), SIZE)
    assert unsure.reason == "confidence below the threshold"


def test_a_rectangle_without_enough_confidence_is_a_review():
    missing = helpers.locate("C-1", answers(confidence=None), policy(0.3, 0.0), SIZE)
    assert (missing.kind, missing.reason) == ("review", "the rectangle has no confidence")
    low = helpers.locate("C-1", answers(confidence=0.5), policy(0.3, 0.8), SIZE)
    assert (low.kind, low.reason) == ("review", "confidence below the threshold")
    assert helpers.locate("C-1", answers(confidence=0.8), policy(0.3, 0.8), SIZE).kind == "located"


def test_a_rectangle_outside_the_image_or_covering_no_pixel_is_a_review():
    # A rectangle read straight from a payload, not built as a BoxAnswer, can lie outside 0..1.
    outside = answers()
    outside["defect_box"] = {
        "top": 0.25,
        "bottom": 1.5,
        "left": 0.125,
        "right": 0.5,
        "confidence": 0.95,
    }
    found = helpers.locate("C-1", outside, policy(), SIZE)
    assert (found.kind, found.reason) == ("review", "the rectangle is outside the image or invalid")
    flat = answers()
    flat["defect_box"] = {
        "top": 0.25,
        "bottom": 0.25,
        "left": 0.125,
        "right": 0.5,
        "confidence": 0.95,
    }
    found = helpers.locate("C-1", flat, policy(), SIZE)
    assert found.kind == "review"
    assert found.reason in (
        "the rectangle covers no pixel",
        "the rectangle is outside the image or invalid",
    )


def test_a_gate_outside_zero_to_one_or_a_bad_size_is_an_error():
    with pytest.raises(ValueError, match="noul_gate"):
        helpers.Policy(1.1, 0.8)
    with pytest.raises(ValueError, match="box_gate"):
        helpers.Policy(0.3, -0.1)
    with pytest.raises(ValueError, match="image size"):
        helpers.locate("C-1", answers(), policy(), (0, 360))


def test_gold_propositions_and_expected_outcomes():
    one = {"target": {"present": True, "box": BOX}, "unique": True}
    two = {"target": {"present": True, "box": BOX}, "unique": False}
    none = {"target": {"present": False}, "unique": False}
    assert helpers.noul_gold(one) == {"present": True, "unique": True}
    assert helpers.noul_gold(two) == {"present": True, "unique": False}
    assert helpers.noul_gold(none) == {"present": False, "unique": False}
    assert [helpers.expected_kind(x) for x in (one, two, none)] == ["located", "review", "absent"]


def test_reviews_are_queued_with_their_reasons_and_demonstrations_are_kept_out():
    def decided(example, split, kind, reason):
        return helpers.Decided(
            example, split, "plate_dent", helpers.Localized(f"K-{example}", kind, None, reason)
        )

    queue = ReviewQueue()
    routed = helpers.queue_reviews(
        queue,
        [
            decided("d01", "demo", "review", "confidence below the threshold"),
            decided("t01", "test", "absent", "the presence answer is no"),
            decided("t02", "test", "review", "more than one mark fits the description"),
            decided("t03", "test", "review", "the rectangle has no confidence"),
        ],
    )
    assert routed.review_keys == ("t02", "t03")
    assert routed.review_ids == (0, 1)
    assert routed.excluded_keys == ("d01",)
    assert [(q["id"], q["item"], q["reason"]) for q in queue.to_dicts()] == [
        (
            0,
            {"example": "t02", "capture": "K-t02", "target": "plate_dent"},
            "more than one mark fits the description",
        ),
        (
            1,
            {"example": "t03", "capture": "K-t03", "target": "plate_dent"},
            "the rectangle has no confidence",
        ),
    ]


def test_stored_answers_are_not_all_right():
    # The strong form: re-derive the notebook's Noul gate on validation (the lowest confidence at
    # which every pooled presence and uniqueness answer at or above it is right) and require a
    # wrong `test` presence answer at or above it, a mistake the gate would still let through.
    backend = get_backend(fixtures=responses_path(RECIPE), images=True)
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)

    def answers_of(example):
        state, assets = helpers.build_request(example.fields)
        questions = helpers.build_questions(example.fields["target"])
        return backend.decide(state, questions, assets=assets)

    validation = [e for e in examples if e.split == "validation"]
    val_right, val_confidence = [], []
    for example in validation:
        got = answers_of(example)
        gold = helpers.noul_gold(labels[example.id])
        for name in helpers.NOUL_NAMES:
            val_right.append((got[name].noul > 0.5) == gold[name])
            val_confidence.append(noul_confidence([got[name].noul])[0])
    gate = select_confidence_threshold(val_right, val_confidence, target_accuracy=1.0)

    test = [e for e in examples if e.split == "test"]
    wrong_and_confident = []
    for example in test:
        presence = answers_of(example)["present"].noul
        expected = helpers.noul_gold(labels[example.id])["present"]
        if (presence > 0.5) != expected and noul_confidence([presence])[0] >= gate:
            wrong_and_confident.append(example.id)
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
