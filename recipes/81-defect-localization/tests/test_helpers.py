"""Tests for recipe 81's helpers. They load the helpers by file path."""

import ast
import importlib.util
import json
from pathlib import Path

import pytest

from jev_cookbook import (
    AuditedBackend,
    BoxAnswer,
    DecisionResult,
    Noul,
    NoulAnswer,
    Provenance,
    get_backend,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import evaluate_outcomes, noul_confidence, select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import ReviewQueue
from jev_cookbook.vision import image_request_profile, preflight_image_request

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


def stored_answers(examples):
    """The stored (replayed) answers of ``examples``, one plain dict of answers each."""
    backend = get_backend(fixtures=responses_path(RECIPE), images=True)
    found = []
    for example in examples:
        state, assets = helpers.build_request(example.fields)
        questions = helpers.build_questions(example.fields["target"])
        found.append(dict(backend.decide(state, questions, assets=assets).answers))
    return found


def split_of(name):
    return [e for e in load_inputs(RECIPE) if e.split == name]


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
            example,
            split,
            "plate_dent",
            helpers.Localized(f"K-{example}", kind, None, reason),
            DecisionResult(answers(), model="synthetic"),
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


@pytest.mark.parametrize("live", [False, True])
def test_review_cell_keeps_each_original_result_and_reports_only_replay_counts(live, capsys):
    # Exercise both reporting paths with synthetic replay. No live backend is involved.
    backend = get_backend(fixtures=responses_path(RECIPE), images=True)
    validation = split_of("validation")
    frozen = helpers.freeze_policy(validation, stored_answers(validation), load_labels(RECIPE))
    example, absent = split_of("demo")
    test = split_of("test")
    results = [helpers.decide(backend, e.fields) for e in test]
    original = {e.id: r.to_dict() for e, r in zip(test, results, strict=True)}
    namespace = {
        "helpers": helpers,
        "ReviewQueue": ReviewQueue,
        "policy": frozen.policy,
        "example": example,
        "result": helpers.decide(backend, example.fields),
        "absent_example": absent,
        "absent_result": helpers.decide(backend, absent.fields),
        "test_examples": test,
        "test_results": results,
        "test_outcomes": [
            helpers.locate(e.fields["capture"], r, frozen.policy, helpers.image_size(e.fields))
            for e, r in zip(test, results, strict=True)
        ],
        "live": live,
        "n_test": len(test),
        "check": " (a pipeline check, not a Jev result)",
        "selection": " (a selection step, not a reported result)",
    }
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c["id"] == "evaluation-review")
    exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
    pending = namespace["queue"].pending()
    assert [item.item["example"] for item in pending] == ["t06", "t10", "t12"]
    for item in pending:
        assert item.answer == original[item.item["example"]]
    lines = [s for s in capsys.readouterr().out.splitlines() if s.startswith("Simulated review")]
    assert lines == (
        []
        if live
        else ["Simulated review queue: 3 of 14 test examples (a pipeline check, not a Jev result)"]
    )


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


def test_both_thresholds_are_selected_by_target_accuracy_not_min_coverage():
    # The value a test re-derives pins an objective only if no other objective reaches the same
    # value on this pool, so the committed source is what pins it. helpers.py makes the one real
    # select_confidence_threshold call that freezes both gates, with target_accuracy=1.0, and the
    # notebook's python-rule cell reaches it only through helpers.freeze_policy.
    assert helpers.GATE_TARGET_ACCURACY == 1.0
    source = (RECIPE / "helpers.py").read_text("utf-8")
    assert source.count("select_confidence_threshold(") == 1
    assert source.count("target_accuracy=GATE_TARGET_ACCURACY") == 1
    assert source.count("= _cut(") == 2
    assert "min_coverage" not in source
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    cell_source = "".join(cell["source"])
    assert cell_source.count("helpers.freeze_policy(") == 1
    assert "select_confidence_threshold" not in cell_source


def test_the_frozen_gates_on_the_committed_validation_split():
    validation = split_of("validation")
    chosen = helpers.freeze_policy(validation, stored_answers(validation), load_labels(RECIPE))
    # 14 examples with two propositions each; the rectangles that reach the box gate are those
    # the frozen Noul gate lets through with a confidence. The values are the printed ones.
    assert (len(validation), chosen.n_noul, chosen.n_reaching) == (14, 28, 6)
    assert chosen.policy.noul_gate == pytest.approx(0.4, abs=0.005)
    assert chosen.policy.box_gate == pytest.approx(0.9, abs=0.005)
    assert "lowest confidence" in chosen.noul_note and "lowest confidence" in chosen.box_note


def test_gate_selection_is_validation_only_and_needs_examples():
    labels = load_labels(RECIPE)
    test = split_of("test")
    with pytest.raises(ValueError, match="only validation"):
        helpers.freeze_policy(test, stored_answers(test), labels)
    mixed = split_of("validation")[:2] + test[:1]
    with pytest.raises(ValueError, match="only validation"):
        helpers.freeze_policy(mixed, stored_answers(mixed), labels)
    with pytest.raises(ValueError, match="needs validation examples"):
        helpers.freeze_policy([], [], labels)
    with pytest.raises(ValueError, match="one result per example"):
        helpers.freeze_policy(split_of("validation"), [], labels)


def _every_decision_completes(frozen):
    """Run the rule over the whole test split with ``frozen``'s policy: it finishes."""
    test = split_of("test")
    outcomes = [
        helpers.locate(e.fields["capture"], a, frozen.policy, helpers.image_size(e.fields))
        for e, a in zip(test, stored_answers(test), strict=True)
    ]
    assert len(outcomes) == len(test)
    return outcomes


def test_an_infeasible_noul_gate_is_none_and_the_rule_defers_everything():
    # Every answer is a certain yes, so the only candidate cut-off keeps wrong answers: no
    # cut-off reaches a perfect target on this pool.
    validation = split_of("validation")
    sure = [answers(present=1.0, unique=1.0) for _ in validation]
    chosen = helpers.freeze_policy(validation, sure, load_labels(RECIPE))
    assert chosen.policy == helpers.Policy(None, None)
    assert (chosen.n_noul, chosen.n_reaching) == (28, 0)
    assert "no Noul gate was chosen" in chosen.noul_note
    outcomes = _every_decision_completes(chosen)
    assert {o.kind for o in outcomes} == {"review"}
    assert {o.reason for o in outcomes} == {helpers.NO_GATE}
    # A confident no is not an absence and a confident yes with a confident rectangle is not
    # located when there is no gate to compare them with.
    for given in (answers(present=0.0), answers(present=1.0, confidence=1.0)):
        found = helpers.locate("C-1", given, chosen.policy, SIZE)
        assert (found.kind, found.reason) == ("review", helpers.NO_GATE)


def test_no_validation_positive_reaching_the_box_leaves_the_box_gate_none():
    # Only the absent-target examples: every answer is right, so a Noul gate exists, but no
    # rectangle is ever located on validation and the box has nothing to be chosen from.
    labels = load_labels(RECIPE)
    absent = [e for e in split_of("validation") if not labels[e.id]["target"]["present"]]
    assert absent
    chosen = helpers.freeze_policy(absent, stored_answers(absent), labels)
    assert chosen.policy.noul_gate is not None and chosen.policy.box_gate is None
    assert chosen.n_reaching == 0
    assert "no validation rectangle" in chosen.box_note
    # A confident yes whose rectangle is confident is then a review, not a rectangle.
    found = helpers.locate("C-1", answers(), chosen.policy, SIZE)
    assert (found.kind, found.reason) == ("review", helpers.NO_GATE)
    # The Noul gate still decides: a confident no is an absence and nothing is silently lost.
    assert helpers.locate("C-1", answers(present=0.0), chosen.policy, SIZE).kind == "absent"
    assert len(_every_decision_completes(chosen)) == 14


def test_missing_box_confidence_on_every_reaching_rectangle_leaves_no_box_gate():
    validation = split_of("validation")
    kept = stored_answers(validation)
    unsure = BoxAnswer(BOX, None, Provenance.synthetic())
    for given in kept:
        given["defect_box"] = unsure
    chosen = helpers.freeze_policy(validation, kept, load_labels(RECIPE))
    assert chosen.policy.noul_gate == pytest.approx(0.4, abs=0.005)
    assert chosen.policy.box_gate is None and chosen.n_reaching == 0
    found = helpers.locate("C-1", answers(confidence=None), chosen.policy, SIZE)
    assert (found.kind, found.reason) == ("review", "the rectangle has no confidence")


def test_an_infeasible_perfect_box_target_leaves_no_box_gate_and_rectangles_are_deferred():
    # Every rectangle is confident and none overlaps its gold rectangle, so no cut-off reaches
    # a perfect target over the rectangles that reach the gate.
    validation = split_of("validation")
    kept = stored_answers(validation)
    away = BoxAnswer(
        {"top": 0.9, "bottom": 0.95, "left": 0.9, "right": 0.95}, 0.9, Provenance.synthetic()
    )
    for given in kept:
        given["defect_box"] = away
    chosen = helpers.freeze_policy(validation, kept, load_labels(RECIPE))
    assert chosen.policy.noul_gate == pytest.approx(0.4, abs=0.005)
    assert chosen.policy.box_gate is None and chosen.n_reaching > 0
    assert "no cut-off reached accuracy" in chosen.box_note
    found = helpers.locate("C-1", answers(confidence=0.99), chosen.policy, SIZE)
    assert (found.kind, found.reason) == ("review", helpers.NO_GATE)


def test_a_missing_gate_defers_and_a_gate_outside_zero_to_one_is_still_an_error():
    assert helpers.Policy(None, None).box_gate is None
    with pytest.raises(ValueError, match="noul_gate"):
        helpers.Policy(1.1, None)
    with pytest.raises(ValueError, match="box_gate"):
        helpers.Policy(None, float("nan"))
    assert helpers.gate_text(None) == "none" and helpers.gate_text(0.4) == "0.40"
    # A gate that exists still wins where it applies: the presence answer is gated first.
    weak = helpers.locate("C-1", answers(present=0.55), helpers.Policy(0.5, None), SIZE)
    assert (weak.kind, weak.reason) == ("review", "confidence below the threshold")


def test_every_request_holds_one_copy_of_one_image_and_the_bytes_are_the_files():
    examples = load_inputs(RECIPE)
    assert len(examples) == 30
    profiles = []
    for example in examples:
        profile = helpers.request_image_profile(example.fields)
        size = (RECIPE / example.fields["image"]).stat().st_size
        counts = (profile.copies, profile.distinct_assets, profile.state_copies)
        assert counts == (1, 1, 1), example.id
        assert dict(profile.per_question) == {"present": 0, "unique": 0, "defect_box": 0}
        assert profile.distinct_bytes == profile.expanded_bytes == size, example.id
        preflight_image_request(profile)
        profiles.append(profile)
    totals = helpers.image_totals(profiles)
    sizes = [(RECIPE / e.fields["image"]).stat().st_size for e in examples]
    assert totals == {
        "requests": 30,
        "copies": 30,
        "distinct_images": 30,
        "distinct_bytes": sum(sizes),
        "expanded_bytes": sum(sizes),
    }
    declared = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))["backends"]["main"]
    assert declared["requests"] == totals["requests"]
    assert declared["profile"] == {"images": 30, "distinct_images": 30}


def test_a_reference_repeated_in_a_question_adds_a_copy_for_each_use():
    example = next(e for e in load_inputs(RECIPE) if e.id == "d01")
    state, assets = helpers.build_request(example.fields)
    reference = state["photo"]
    questions = helpers.build_questions(example.fields["target"])
    base = image_request_profile(state, questions, assets)
    assert base.copies == 1
    repeated = dict(questions)
    repeated["present"] = Noul(instructions=f"Look at {reference}, then answer: is it scratched?")
    repeated["unique"] = Noul(instructions=f"Look again at {reference}: is there only one?")
    more = image_request_profile(state, repeated, assets)
    assert (more.copies, more.state_copies, more.distinct_assets) == (3, 1, 1)
    assert more.per_question["present"] == more.per_question["unique"] == 1
    assert more.expanded_bytes == 3 * base.distinct_bytes


def test_the_audit_ledger_counts_match_the_recomputed_profile():
    replayed = get_backend(fixtures=responses_path(RECIPE), images=True)
    backend = AuditedBackend(replayed, label="main")
    chosen = load_inputs(RECIPE)[:3]
    for example in chosen:
        helpers.decide(backend, example.fields)
    calls = backend.audit()["calls"]
    assert len(calls) == 3
    for example, call in zip(chosen, calls, strict=True):
        assert call["replay_key"] == example.replay_keys[0]
        assert helpers.audit_matches(helpers.request_image_profile(example.fields), call)
    one = helpers.request_image_profile(chosen[0].fields)
    assert not helpers.audit_matches(one, {"profile": {"images": 2, "distinct_images": 1}})
    assert not helpers.audit_matches(one, {"replay_key": "k", "returned": True})


def test_the_task_predicate_includes_ambiguity_not_iou_alone():
    labels = load_labels(RECIPE)
    two = labels["t10"]  # two scratches on the connector: the example needs a review
    assert helpers.expected_kind(two) == "review"
    gold = two["target"]["box"]
    perfect = helpers.Localized("K-5210", "located", gold, "confident rectangle", (0, 0, 1, 1))
    # The rectangle is exactly the gold one (IoU 1.0) and the answer is still wrong.
    assert helpers.answered_correct(two, perfect) is False
    assert helpers.matches_expected(two, perfect) is False
    reason = "more than one mark fits the description"
    reviewed = helpers.Localized("K-5210", "review", None, reason)
    assert helpers.matches_expected(two, reviewed) is True
    assert helpers.answered_correct(two, reviewed) is False  # a review is not an answer
    assert helpers.describe_located_error(two, perfect) == (
        "two marks of the kind, a review was needed; per-example IoU 1.00 with the first mark"
    )
    # One mark: right only at IoU >= 0.5; absent: a rectangle is never right, an absence is.
    one = labels["t12"]
    right = helpers.Localized("K-5212", "located", one["target"]["box"], "confident rectangle")
    wrong_box = {"top": 0.9, "bottom": 0.95, "left": 0.1, "right": 0.15}
    wrong = helpers.Localized("K-5212", "located", wrong_box, "confident rectangle")
    assert helpers.answered_correct(one, right) and not helpers.answered_correct(one, wrong)
    assert helpers.describe_located_error(one, wrong) == "per-example IoU 0.00"
    nothing = labels["t05"]
    seen = helpers.Localized("K-5205", "located", BOX, "confident rectangle")
    assert helpers.describe_located_error(nothing, seen) == "target absent"
    assert not helpers.answered_correct(nothing, seen)
    gone = helpers.Localized("K-5205", "absent", None, "the presence answer is no")
    assert helpers.answered_correct(nothing, gone) and helpers.matches_expected(nothing, gone)
    assert not helpers.answered_correct(one, gone)  # a present target called absent is a miss


def test_the_composed_rule_and_the_gate_alone_report_different_counts_on_test():
    labels = load_labels(RECIPE)
    validation = split_of("validation")
    policy_ = helpers.freeze_policy(validation, stored_answers(validation), labels).policy
    test = split_of("test")
    results = stored_answers(test)
    outcomes = [
        helpers.locate(e.fields["capture"], r, policy_, helpers.image_size(e.fields))
        for e, r in zip(test, results, strict=True)
    ]
    kinds = [o.kind for o in outcomes]
    assert (kinds.count("located"), kinds.count("absent"), kinds.count("review")) == (6, 5, 3)
    composed = evaluate_outcomes(
        [k != "review" for k in kinds],
        [helpers.answered_correct(labels[e.id], o) for e, o in zip(test, outcomes, strict=True)],
    )
    assert (composed.n_total, composed.n_answered) == (14, 11)
    assert round(composed.accuracy * composed.n_answered) == 8
    assert composed.risk == pytest.approx(3 / 11)
    # The rule defers 3 of 14 for every reason together; a proposition's gate alone abstains on
    # fewer, so the two counts answer different questions.
    for name in helpers.NOUL_NAMES:
        gold = [helpers.noul_gold(labels[e.id])[name] for e in test]
        probability = [r[name].noul for r in results]
        right = [(p > 0.5) == g for p, g in zip(probability, gold, strict=True)]
        passed = [c >= policy_.noul_gate for c in noul_confidence(probability)]
        alone = evaluate_outcomes(passed, right)
        assert alone.n_answered == 13 and round(alone.accuracy, 4) == 0.8462, name
    # Counting a correct deferral as right, the rule matches what a correct rule would do 9/14.
    matched = sum(
        helpers.matches_expected(labels[e.id], o) for e, o in zip(test, outcomes, strict=True)
    )
    assert matched == 9


def test_a_confident_false_positive_on_the_test_split_gets_a_rectangle():
    # The rule drops the rectangle of a confident no, not of a wrong confident yes: t05 is a
    # harmless seam the stored answers call a scratch, and the frozen gates let it through.
    labels = load_labels(RECIPE)
    validation = split_of("validation")
    frozen = helpers.freeze_policy(validation, stored_answers(validation), labels).policy
    example = next(e for e in split_of("test") if e.id == "t05")
    assert labels["t05"]["target"] == {"present": False}
    (given,) = stored_answers([example])
    found = helpers.locate("K-5205", given, frozen, helpers.image_size(example.fields))
    assert found.kind == "located" and given["present"].noul > 0.5
    assert helpers.matches_expected(labels["t05"], found) is False


def _fixture_builder():
    path = RECIPE / "build_fixtures.py"
    spec = importlib.util.spec_from_file_location("recipe81_builder_for_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_four_screws_and_four_pins_are_the_intact_design_not_every_photograph():
    builder = _fixture_builder()
    assert builder.PINS == 4
    assert builder.LOOKALIKES == ("seam", "paint_dot", "pin_shadow")
    assert len(helpers.TARGETS) == 3
    intact = builder.inspection_photo(base="a", unit="0000")
    assert sorted(n for n in intact.objects if n.startswith("screw_")) == [
        "screw_bl",
        "screw_br",
        "screw_tl",
        "screw_tr",
    ]
    assert sorted(n for n in intact.objects if n.startswith("pin_")) == [
        f"pin_{i}" for i in range(4)
    ]
    # A photograph that draws a broken pin or a missing screw has one fewer, by what it draws.
    for row in builder.ROWS:
        canvas = builder.draw(row)
        marks = row[4]
        seed = row[6]
        names = list(canvas.objects)
        # The shadow is a lookalike named "pin_shadow", so a prefix alone would count it as a pin:
        # the real pins are the exact names pin_0 .. pin_3, and anything else with the prefix must
        # be exactly that lookalike, present exactly when the row draws it.
        real_pins = [n for n in names if n in {f"pin_{i}" for i in range(4)}]
        other_pins = [n for n in names if n.startswith("pin_") and n not in real_pins]
        assert other_pins == (["pin_shadow"] if "pin_shadow" in marks else []), row[0]
        expected_pins = {f"pin_{i}" for i in range(4)}
        if "broken_pin" in marks:
            expected_pins.discard(f"pin_{seed % 4}")
        assert sorted(real_pins) == sorted(expected_pins), row[0]
        assert len(real_pins) == 4 - ("broken_pin" in marks), row[0]
        screws = [n for n in names if n.startswith("screw_")]
        expected_screws = {"screw_tl", "screw_tr", "screw_bl", "screw_br"}
        if "missing_screw" in marks:
            expected_screws.discard("screw_br")
        assert sorted(screws) == sorted(expected_screws), row[0]
        assert len(screws) == 4 - ("missing_screw" in marks), row[0]
    assert [r[0] for r in builder.ROWS if "broken_pin" in r[4]] == [
        "v03",
        "v13",
        "t03",
        "t09",
        "t13",
    ]
    assert [r[0] for r in builder.ROWS if "missing_screw" in r[4]] == ["v09", "t11"]


def test_the_readme_states_the_claims_the_tests_pin():
    readme = (RECIPE / "README.md").read_text("utf-8")
    assert "intact" in readme and "five photographs" in readme and "two photographs" in readme
    assert "one copy" in readme
    assert "withheld" in readme and "not measured live" in readme.lower()
