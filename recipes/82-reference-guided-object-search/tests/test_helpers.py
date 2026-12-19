"""Tests for recipe 82's helpers. They load the helpers by file path."""

import ast
import inspect
import json
from pathlib import Path

import pytest

from jev_cookbook import BoxAnswer, NoulAnswer, Provenance, get_backend, load_helpers, replay_key
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import noul_confidence, select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.vision import box_iou, gold_box, image_request_profile

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

BOX = {"top": 0.25, "bottom": 0.5, "left": 0.125, "right": 0.5}
REF = "image:sha256:" + "ab" * 32
POLICY = helpers.Policy(0.6, 0.8)


def noul(probability):
    return NoulAnswer(probability, Provenance.synthetic())


def box(confidence, edges=BOX):
    return BoxAnswer(edges, confidence, Provenance.synthetic())


def answers(present=0.95, unique=0.95, confidence=0.95, edges=BOX):
    return {"present": noul(present), "unique": noul(unique), "location": box(confidence, edges)}


def test_questions_are_built_by_python_and_carry_the_reference_photo():
    questions = helpers.build_questions(REF)
    assert list(questions) == ["present", "unique", "location"]
    assert [q.to_dict()["type"] for q in questions.values()] == ["noul", "noul", "box"]
    match = (
        f"the product shown alone in the reference photo {REF}, matching it in body colour, "
        "top band colour and front emblem"
    )
    assert questions["present"].to_dict()["instructions"] == (
        f"The shelf in `scene` holds {match}. An item that differs from the reference photo in "
        "any one of those three features is not that product."
    )
    assert questions["unique"].to_dict()["instructions"] == (
        f"Exactly one item on the shelf in `scene` is {match}; no second item matches the "
        "reference photo in all three features."
    )
    assert questions["location"].to_dict()["instructions"] == (
        f"The item on the shelf in `scene` that is {match}. Ignore items that differ from the "
        "reference photo in any one of those features. Return the rectangle around the part of "
        "the item that is visible, not the part hidden behind other items."
    )


def test_the_scene_is_in_the_state_once_and_the_reference_only_in_the_instructions():
    fields = {
        "capture": "C-1",
        "image": "assets/scene-v01.png",
        "reference": "assets/reference-rizox.png",
    }
    state, assets = helpers.build_request(fields)
    assert list(state) == ["scene"] and len(assets) == 2
    reference = helpers.reference_of(fields)
    assert reference in assets and reference != state["scene"]
    assert reference not in json.dumps(state)
    profile = image_request_profile(state, helpers.build_questions(reference), assets)
    assert (profile.copies, profile.distinct_assets, profile.state_copies) == (4, 2, 1)
    assert profile.per_question == {"present": 1, "unique": 1, "location": 1}


def test_each_target_has_exactly_one_look_alike_that_differs_in_one_feature():
    for name in helpers.TARGETS:
        twin = helpers.lookalike(name)
        assert twin != name
        assert len(helpers.differing_features(name, twin)) == 1
    assert helpers.lookalike("RIZOX") == "GEBIM"
    assert helpers.differing_features("RIZOX", "GEBIM") == ["emblem"]
    assert helpers.differing_features("DALEM", "ZILIS") == ["band"]
    assert helpers.differing_features("PUBAM", "DIZON") == ["body"]


def test_every_replay_key_in_the_fixtures_matches_the_current_question():
    # One request per example. The key covers both images' bytes, so a changed picture fails here.
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        questions = helpers.build_questions(helpers.reference_of(example.fields))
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


def test_a_confident_present_and_unique_target_with_a_confident_rectangle_is_located():
    found = helpers.locate("C-1", answers(), POLICY)
    assert (found.kind, found.reason) == ("located", "confident, present and unique")
    assert found.box == BOX and found.outcome == ("located", BOX)
    assert set(found.evidence) == {"present", "unique", "location"}


def test_a_confident_no_is_absent_and_ignores_the_rectangle():
    found = helpers.locate("C-1", answers(present=0.05, unique=0.05, confidence=0.99), POLICY)
    assert (found.outcome, found.reason) == (("absent", None), "the presence answer is no")


def test_a_confident_no_beside_a_confident_unique_yes_is_a_contradiction_for_review():
    found = helpers.locate("C-1", answers(present=0.05, unique=0.95), POLICY)
    assert (found.kind, found.reason) == ("review", "absence contradicts uniqueness")


def test_an_unsure_uniqueness_beside_a_confident_no_is_still_an_absence():
    found = helpers.locate("C-1", answers(present=0.05, unique=0.6), POLICY)
    assert found.kind == "absent"


def test_an_unconfident_presence_answer_is_a_review_never_an_absence():
    # confidence |2p - 1|: 0.2 for p = 0.4 and p = 0.6, 0.6 for p = 0.8
    for probability in (0.4, 0.6):
        found = helpers.locate("C-1", answers(present=probability), POLICY)
        assert (found.kind, found.reason) == ("review", "presence confidence below the threshold")
    assert helpers.locate("C-1", answers(present=0.8), POLICY).kind == "located"


def test_a_uniqueness_answer_that_is_unsure_or_no_sends_a_present_target_to_review():
    unsure = helpers.locate("C-1", answers(unique=0.6), POLICY)
    assert (unsure.kind, unsure.reason) == ("review", "uniqueness confidence below the threshold")
    twice = helpers.locate("C-1", answers(unique=0.05), POLICY)
    assert (twice.kind, twice.reason) == ("review", "more than one item may match")


def test_a_probability_of_exactly_one_half_is_not_a_yes():
    found = helpers.locate("C-1", answers(present=0.5, unique=0.5), helpers.Policy(0.0, 0.0))
    assert found.outcome == ("absent", None)


def test_a_review_is_never_an_absence_over_a_grid_of_probabilities_and_gates():
    # 101 presence probabilities by 5 gates, uniqueness a confident no: below the gate the outcome
    # is a review; at or above it, a no is an absence and a yes is a review (more than one match).
    for step in range(101):
        probability = step / 100
        confidence = noul_confidence([probability])[0]
        for gate in (0.0, 0.25, 0.5, 0.75, 1.0):
            found = helpers.locate(
                "C-1", answers(present=probability, unique=0.0), helpers.Policy(gate, 0.0)
            )
            if confidence < gate:
                assert found.reason == "presence confidence below the threshold"
            elif probability <= 0.5:
                assert found.kind == "absent", (probability, gate)
            else:
                assert found.reason == "more than one item may match", (probability, gate)


def test_a_rectangle_without_enough_confidence_is_a_review():
    missing = helpers.locate("C-1", answers(confidence=None), POLICY)
    assert (missing.kind, missing.reason) == ("review", "the rectangle has no confidence")
    low = helpers.locate("C-1", answers(confidence=0.5), POLICY)
    assert (low.kind, low.reason) == ("review", "box confidence below the threshold")
    assert helpers.locate("C-1", answers(confidence=0.8), POLICY).kind == "located"
    no_box = helpers.locate("C-1", {**answers(), "location": None}, POLICY)
    assert (no_box.kind, no_box.reason) == ("review", "the rectangle has no confidence")


def test_a_rectangle_is_never_read_when_the_noul_answers_block_it():
    # A rectangle with no confidence would be a review; an absence says the Box was never read.
    blocked = helpers.locate("C-1", answers(present=0.05, unique=0.05, confidence=None), POLICY)
    assert blocked.kind == "absent"


def test_a_gate_outside_zero_to_one_is_an_error():
    with pytest.raises(ValueError, match="noul"):
        helpers.Policy(1.1, 0.8)
    with pytest.raises(ValueError, match="box"):
        helpers.Policy(0.6, -0.1)
    with pytest.raises(ValueError, match="noul"):
        helpers.Policy(True, 0.8)


def test_the_rectangle_only_comparison_uses_every_rectangle():
    found = helpers.locate_without_companion("C-1", answers(present=0.01, unique=0.01))
    assert found.outcome == ("located", BOX)


def test_success_needs_the_right_outcome_and_enough_overlap():
    present = {"target": {"present": True, "box": BOX}, "unique": True, "case": "normal"}
    absent = {"target": {"present": False}, "unique": False, "case": "absent"}
    twice = {"target": {"present": True, "box": BOX}, "unique": False, "case": "twice"}
    shifted = {"top": 0.25, "bottom": 0.5, "left": 0.375, "right": 0.75}
    assert box_iou(BOX, shifted) < helpers.IOU_TARGET
    assert helpers.success(helpers.Localized("C", "located", BOX, ""), present)
    assert not helpers.success(helpers.Localized("C", "located", shifted, ""), present)
    assert not helpers.success(helpers.Localized("C", "review", None, ""), present)
    assert helpers.success(helpers.Localized("C", "absent", None, ""), absent)
    assert not helpers.success(helpers.Localized("C", "located", BOX, ""), absent)
    assert helpers.success(helpers.Localized("C", "review", None, ""), twice)
    assert [helpers.expected_kind(g) for g in (present, absent, twice)] == [
        "located",
        "absent",
        "review",
    ]


def test_the_fixtures_hold_every_hard_case_on_both_splits():
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)
    for split in ("validation", "test"):
        cases = {labels[e.id]["case"] for e in examples if e.split == split}
        assert cases == {
            "normal",
            "absent",
            "lookalike_only",
            "lookalike_pair",
            "occluded",
            "twice",
        }
    for example in examples:
        if example.split == "demo":
            continue
        label = labels[example.id]
        present = gold_box(label["target"]) is not None
        assert present == (label["case"] not in ("absent", "lookalike_only"))
        assert label["unique"] == (present and label["case"] != "twice")


def test_an_occluded_target_s_gold_box_is_its_visible_part():
    labels = load_labels(RECIPE)
    heights = {
        e.id: (labels[e.id]["case"], gold_box(labels[e.id]["target"]))
        for e in load_inputs(RECIPE)
        if e.id in labels and gold_box(labels[e.id]["target"]) is not None
    }
    full = {round(b["bottom"] - b["top"], 4) for c, b in heights.values() if c != "occluded"}
    hidden = {round(b["bottom"] - b["top"], 4) for c, b in heights.values() if c == "occluded"}
    assert full == {0.22} and hidden and max(hidden) < 0.22


def test_queue_reviews_queues_reviews_and_nothing_else():
    from jev_cookbook.simulation import ReviewQueue

    outcomes = [
        helpers.locate("C-1", answers(), POLICY),
        helpers.locate("C-2", answers(present=0.05, unique=0.05), POLICY),
        helpers.locate("C-3", answers(unique=0.05), POLICY),
    ]
    queue = ReviewQueue()
    helpers.queue_reviews(queue, outcomes)
    items = queue.to_dicts()
    assert [(i["item"], i["reason"]) for i in items] == [
        ({"capture": "C-3"}, "more than one item may match")
    ]
    assert set(items[0]["answer"]) == {"present", "unique", "location"}


def test_stored_answers_are_not_all_right():
    # Mirror the notebook's own gate selection (the lowest confidence at which every validation
    # Noul judgment is right) and require a wrong test judgment at or above it: a mistake the
    # gate would still let through, which is what evaluating on test exists to catch.
    backend = get_backend(fixtures=responses_path(RECIPE), images=True)
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)

    def judgments(example):
        result = helpers.decide(backend, example.fields)
        gold = helpers.noul_gold(labels[example.id])
        return [(result[name].noul, gold[name]) for name in helpers.NOUL_NAMES]

    validation = [j for e in examples if e.split == "validation" for j in judgments(e)]
    gate = select_confidence_threshold(
        [(p > 0.5) == expected for p, expected in validation],
        noul_confidence([p for p, _ in validation]),
        target_accuracy=1.0,
    )
    assert gate == helpers.select_noul_gate(
        [helpers.decide(backend, e.fields) for e in examples if e.split == "validation"],
        [labels[e.id] for e in examples if e.split == "validation"],
    )
    test = [j for e in examples if e.split == "test" for j in judgments(e)]
    wrong_and_confident = [
        p for p, expected in test if (p > 0.5) != expected and noul_confidence([p])[0] >= gate
    ]
    assert wrong_and_confident, "expected at least one confidently wrong test judgment"


def test_the_policy_frozen_on_validation_is_the_one_the_notebook_prints():
    backend = get_backend(fixtures=responses_path(RECIPE), images=True)
    labels = load_labels(RECIPE)
    validation = [e for e in load_inputs(RECIPE) if e.split == "validation"]
    policy = helpers.select_policy(
        [helpers.decide(backend, e.fields) for e in validation], [labels[e.id] for e in validation]
    )
    assert policy == helpers.Policy(0.76, 0.78)


def test_both_gates_are_chosen_by_target_accuracy_not_min_coverage():
    # The value a test re-derives pins an objective only if no other objective reaches the same
    # value on this pool, so the committed source is what pins it.
    noul_source = inspect.getsource(helpers.select_noul_gate)
    assert noul_source.count("select_confidence_threshold(") == 1
    assert "target_accuracy=1.0" in noul_source
    box_source = inspect.getsource(helpers.select_policy)
    assert box_source.count("select_confidence_threshold(") == 1
    assert "target_accuracy=1.0" in box_source
    assert "min_coverage" not in noul_source + box_source
