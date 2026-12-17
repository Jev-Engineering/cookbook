"""Tests for recipe 80's helpers. They load the helpers by file path."""

import ast
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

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
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path, select_split
from jev_cookbook.simulation import ActionLog, ReviewQueue
from jev_cookbook.vision import box_iou, gold_box, image_request_profile

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

BOX = {"top": 0.25, "bottom": 0.5, "left": 0.125, "right": 0.5}
POLICY = helpers.Policy(0.5, 0.7)
CARD = {"capture": "H-0", "image": "assets/hud-d01.png", "kind": "card", "name": "SURGE"}


def choice(present=0.0, absent=0.0, ambiguous=0.0):
    probabilities = {"present": present, "absent": absent, "ambiguous": ambiguous}
    return ChoiceAnswer.from_probabilities(probabilities, Provenance.synthetic())


def rectangle(confidence=0.9, box=None):
    return BoxAnswer(BOX if box is None else box, confidence, Provenance.synthetic())


def seen(presence, location=None):
    return helpers.Observation(presence, rectangle() if location is None else location)


def replayed():
    """Every example's observation from the committed answers, one request each."""
    backend = get_backend(fixtures=responses_path(RECIPE), images=True)
    examples = load_inputs(RECIPE)
    return examples, {e.id: helpers.observe(backend, e.fields) for e in examples}


# --- the request ---------------------------------------------------------------------------------


def test_the_questions_are_built_by_python_from_the_element_kind_and_name():
    questions = helpers.build_questions(CARD)
    assert list(questions) == ["presence", "location"]
    presence, location = (q.to_dict() for q in questions.values())
    assert (presence["type"], location["type"]) == ("choice", "box")
    assert list(presence["criteria"]) == ["present", "absent", "ambiguous"]
    assert presence["instructions"] == (
        "The image `screenshot` is a screenshot of a deck-building game's interface. Does the "
        "card titled SURGE in the player's hand appear in it once, not at all, or more than once?"
    )
    assert location["instructions"] == (
        "Locate the card titled SURGE in the player's hand in the image `screenshot`. Return the "
        "visible outer rectangle of the element itself."
    )
    button = helpers.build_questions({**CARD, "kind": "action_button", "name": "END TURN"})
    assert "the END TURN button" in button["location"].to_dict()["instructions"]


def test_no_question_asks_jev_to_read_or_compare_a_number():
    for example in load_inputs(RECIPE):
        for question in helpers.build_questions(example.fields).values():
            text = json.dumps(question.to_dict()).lower()
            for word in ("energy is", "cost", "afford", "how many", "count", "greater", "less"):
                assert word not in text, (example.id, word)


def test_the_state_holds_only_the_screenshot_reference_and_python_keeps_the_rest():
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        assert list(state) == ["screenshot"]
        assert list(assets) == [state["screenshot"]]
        text = json.dumps(state)
        for kept in (example.fields["capture"], example.fields["image"], "energy"):
            assert kept not in text


def test_every_replay_key_in_the_fixtures_matches_the_current_question():
    # The fixture validator cannot see question drift; this test can. One request per example
    # carries both questions. The key covers the image's bytes, so a changed picture fails here.
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        questions = helpers.build_questions(example.fields)
        assert example.replay_keys == (replay_key(state, questions, assets=assets),)


def test_every_request_carries_one_image_copy_and_passes_the_preflight():
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        profile = image_request_profile(state, helpers.build_questions(example.fields), assets)
        assert (profile.distinct_assets, profile.copies) == (1, 1)


def test_every_scene_can_be_redrawn_from_its_manifest_entry():
    # Every entry names build_fixtures.py:hud_screen. That function is covered by the emitted
    # test that reruns the script and compares every fixture, manifest and image byte.
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    assert manifest["assets"], "the image recipe must have manifest entries"
    for entry in manifest["assets"]:
        module, separator, function = entry["generator"].partition(":")
        assert separator and function, "each entry must name a generator function"
        if module == "jev_cookbook.synthetic_images":
            assert si.check_reproducible(RECIPE, entry) in ("unchanged", "kept-committed-bytes")
        else:
            assert (module, function) == ("build_fixtures.py", "hud_screen")
            definitions = ast.parse((RECIPE / module).read_text("utf-8")).body
            assert any(
                isinstance(node, ast.FunctionDef) and node.name == function for node in definitions
            )
            coverage = RECIPE / "tests" / "test_build_fixtures.py"
            checks = ast.parse(coverage.read_text("utf-8")).body
            assert any(
                isinstance(node, ast.FunctionDef)
                and node.name == "test_the_generator_reproduces_the_committed_fixtures_and_images"
                for node in checks
            )


def test_the_gold_labels_cover_each_presence_outcome_in_both_scored_splits():
    labels = load_labels(RECIPE)
    for split in ("validation", "test"):
        kinds = {labels[e.id]["presence"] for e in select_split(load_inputs(RECIPE), split)}
        assert kinds == {"present", "absent", "ambiguous"}, split
    for label in labels.values():
        if label["presence"] == "absent":
            assert label["target"] == {"present": False} and label["boxes"] == []
        elif label["presence"] == "ambiguous":
            assert len(label["boxes"]) >= 2 and label["target"]["box"] == label["boxes"][0]
        else:
            assert label["boxes"] == [label["target"]["box"]]


# --- Python's rule -------------------------------------------------------------------------------


def test_a_confident_present_with_a_confident_rectangle_is_located():
    found = helpers.locate("H-0", seen(choice(present=0.9, absent=0.05, ambiguous=0.05)), POLICY)
    assert (found.kind, found.box) == ("located", BOX)
    assert found.outcome == ("located", BOX)


@pytest.mark.parametrize("box_confidence", [0.99, 0.0, None])
def test_a_confident_absent_discards_the_rectangle_whatever_its_confidence(box_confidence):
    observation = seen(choice(absent=0.9, present=0.05, ambiguous=0.05), rectangle(box_confidence))
    found = helpers.locate("H-0", observation, POLICY)
    assert (found.kind, found.box, found.reason) == (
        "absent",
        None,
        "the requested element is absent",
    )


def test_a_confident_ambiguous_answer_is_a_review_and_discards_the_rectangle():
    found = helpers.locate("H-0", seen(choice(ambiguous=0.9, present=0.05, absent=0.05)), POLICY)
    assert (found.kind, found.box) == ("review", None)
    assert found.reason == "ambiguous target: more than one element fits"


@pytest.mark.parametrize("winner", ["present", "absent", "ambiguous"])
def test_an_unconfident_presence_answer_is_a_review_never_an_absence(winner):
    # 0.6 of three options is a confidence of (0.6 - 1/3) / (2/3) = 0.4, below POLICY's 0.5.
    probabilities = {"present": 0.2, "absent": 0.2, "ambiguous": 0.2, winner: 0.6}
    found = helpers.locate("H-0", seen(choice(**probabilities)), POLICY)
    assert (found.kind, found.reason) == ("review", "confidence below the threshold")


def test_a_review_is_never_an_absence_over_a_grid_of_answers_and_thresholds():
    for step in range(34, 101):
        top = step / 100
        rest = (1 - top) / 2
        for winner in ("present", "absent", "ambiguous"):
            answer = choice(**{"present": rest, "absent": rest, "ambiguous": rest, winner: top})
            for threshold in (0.0, 0.25, 0.5, 0.75, 1.0):
                found = helpers.locate("H-0", seen(answer), helpers.Policy(threshold, 0.0))
                if answer.confidence < threshold:
                    assert found.kind == "review", (top, winner, threshold)
                elif winner == "absent":
                    assert found.kind == "absent" and found.box is None
                else:
                    assert found.kind != "absent", (top, winner, threshold)


def test_a_rectangle_without_enough_confidence_is_a_review():
    sure = choice(present=0.9, absent=0.05, ambiguous=0.05)
    missing = helpers.locate("H-0", seen(sure, rectangle(None)), POLICY)
    assert (missing.kind, missing.reason) == ("review", "the rectangle has no confidence")
    low = helpers.locate("H-0", seen(sure, rectangle(0.69)), POLICY)
    assert (low.kind, low.reason) == ("review", "confidence below the threshold")
    assert helpers.locate("H-0", seen(sure, rectangle(0.7)), POLICY).kind == "located"


def test_an_unusable_rectangle_or_presence_option_is_a_review():
    sure = choice(present=0.9, absent=0.05, ambiguous=0.05)
    no_box = helpers.Observation(sure, None)
    assert helpers.locate("H-0", no_box, POLICY).reason == "no rectangle was returned"
    other = SimpleNamespace(choice="maybe", confidence=1.0)
    found = helpers.locate("H-0", helpers.Observation(other, rectangle()), POLICY)
    assert (found.kind, found.reason) == ("review", "unknown presence option")


def test_a_threshold_outside_zero_to_one_is_an_error():
    with pytest.raises(ValueError, match="presence"):
        helpers.Policy(1.1, 0.5)
    with pytest.raises(ValueError, match="box"):
        helpers.Policy(0.5, -0.1)


# --- the game rules ------------------------------------------------------------------------------


def located(box=BOX):
    return helpers.Localized("H-0", "located", box, "confident present answer and rectangle")


def test_a_card_is_played_only_when_python_s_energy_covers_its_cost():
    size = (800, 450)
    affordable = helpers.plan_action({**CARD, "game": {"energy": 2}}, located(), size)
    assert (affordable.action, affordable.point) == ("simulate_play_card", (249, 168))
    short = helpers.plan_action({**CARD, "game": {"energy": 1}}, located(), size)
    assert short.action is None
    assert short.reason == "not enough energy: the card costs 2, energy is 1"
    free = {**CARD, "name": "PARRY", "game": {"energy": 0}}
    assert helpers.plan_action(free, located(), size).action == "simulate_play_card"


def test_the_card_costs_are_python_s_own_table():
    assert helpers.CARD_COSTS == {"JAB": 1, "BRACE": 1, "SURGE": 2, "PARRY": 0, "VOLLEY": 2}


def test_each_element_kind_maps_to_one_simulated_action():
    size = (800, 450)
    for kind, action in (
        ("energy_meter", "simulate_inspect_energy"),
        ("action_button", "simulate_press_button"),
        ("enemy_indicator", "simulate_target_enemy"),
    ):
        fields = {**CARD, "kind": kind, "game": {"energy": 0}}
        assert helpers.plan_action(fields, located(), size).action == action


def test_nothing_is_planned_for_an_absence_or_a_review():
    for kind in ("absent", "review"):
        outcome = helpers.Localized("H-0", kind, None, "any")
        plan = helpers.plan_action({**CARD, "game": {"energy": 3}}, outcome, (800, 450))
        assert (plan.action, plan.point) == (None, None)


# --- simulation ----------------------------------------------------------------------------------


def test_simulate_writes_one_action_or_one_review_and_nothing_for_an_absence():
    examples, observations = replayed()
    policy = helpers.select_policy(
        select_split(examples, "validation"), observations, load_labels(RECIPE)
    )
    by_id = {e.id: e for e in examples}
    actions, reviews = ActionLog(), ReviewQueue()
    for ident in ("d01", "d02", "t01", "t04"):
        helpers.simulate(by_id[ident], observations[ident], policy, actions, reviews)
    logged = actions.to_dicts()
    assert [(a["kind"], a["payload"], a["executed"]) for a in logged] == [
        (
            "simulate_play_card",
            {
                "example": "d01",
                "capture": "H-3001",
                "element": "the card titled SURGE in the player's hand",
                "point": [399, 371],
            },
            False,
        )
    ]
    assert logged[0]["answer"]["presence"]["choice"] == "present"
    queued = reviews.to_dicts()
    assert [(r["item"], r["reason"]) for r in queued] == [
        ({"example": "t04", "capture": "H-2004"}, "confidence below the threshold")
    ]


def test_the_absent_demo_returns_a_confident_rectangle_that_python_discards():
    examples, observations = replayed()
    labels = load_labels(RECIPE)
    policy = helpers.select_policy(select_split(examples, "validation"), observations, labels)
    demo = observations["d02"]
    assert demo.presence.choice == "absent"
    assert demo.location.confidence >= 0.95
    outcome, plan, actions, reviews = helpers.simulate(
        next(e for e in examples if e.id == "d02"), demo, policy
    )
    assert (outcome.kind, outcome.box, plan.action) == ("absent", None, None)
    assert actions.to_dicts() == [] and reviews.to_dicts() == []


# --- selection and evaluation --------------------------------------------------------------------


def test_the_policy_is_chosen_on_validation_only_and_pins_both_objectives():
    with pytest.raises(ValueError, match="validation"):
        helpers.select_policy(select_split(load_inputs(RECIPE), "test"), {}, {})
    source = inspect.getsource(helpers.select_policy)
    assert source.count("select_confidence_threshold(") == 2
    assert source.count("target_accuracy=1.0") == 2
    assert "min_coverage" not in source


def test_the_frozen_thresholds_on_the_committed_validation_answers():
    examples, observations = replayed()
    policy = helpers.select_policy(
        select_split(examples, "validation"), observations, load_labels(RECIPE)
    )
    assert policy.presence == pytest.approx(0.475)
    assert policy.box == pytest.approx(0.72)


def test_stored_answers_are_not_all_right():
    # A wrong answer at or above the frozen presence threshold: the gate lets it through, which
    # is what evaluating on `test` exists to catch.
    examples, observations = replayed()
    labels = load_labels(RECIPE)
    validation = select_split(examples, "validation")
    rows = [
        (
            observations[e.id].presence.choice == labels[e.id]["presence"],
            observations[e.id].presence.confidence,
        )
        for e in validation
    ]
    threshold = select_confidence_threshold(
        [ok for ok, _ in rows], [c for _, c in rows], target_accuracy=1.0
    )
    assert threshold == helpers.select_policy(validation, observations, labels).presence
    wrong_and_confident = [
        e.id
        for e in select_split(examples, "test")
        if observations[e.id].presence.choice != labels[e.id]["presence"]
        and observations[e.id].presence.confidence >= threshold
    ]
    assert wrong_and_confident == ["t07"]


def test_a_confident_rectangle_on_the_wrong_element_is_accepted_on_test():
    examples, observations = replayed()
    labels = load_labels(RECIPE)
    policy = helpers.select_policy(select_split(examples, "validation"), observations, labels)
    accepted_misses = [
        e.id
        for e in select_split(examples, "test")
        if labels[e.id]["presence"] == "present"
        and helpers.locate(e.fields["capture"], observations[e.id], policy).kind == "located"
        and box_iou(observations[e.id].location, gold_box(labels[e.id]["target"])) < 0.5
    ]
    assert accepted_misses == ["t12"]


def test_the_test_split_figures_with_the_frozen_policy_and_the_baseline():
    examples, observations = replayed()
    labels = load_labels(RECIPE)
    policy = helpers.select_policy(select_split(examples, "validation"), observations, labels)
    test = select_split(examples, "test")
    gated = {e.id: helpers.locate(e.fields["capture"], observations[e.id], policy) for e in test}
    spatial, figures = helpers.summarize(test, gated, labels)
    assert (spatial.n_total, spatial.n_present, spatial.n_absent) == (10, 6, 4)
    assert (spatial.hits, spatial.false_positives, spatial.correct_absents) == (4, 1, 3)
    assert spatial.present_review == 1 and spatial.absent_review == 0
    assert figures["N"] == 12 and figures["answered"] == 9
    assert (figures["ambiguous"], figures["ambiguous_reviewed"]) == (2, 2)
    assert figures["task_success"] == pytest.approx(9 / 12)
    alone = {e.id: helpers.box_alone(e.fields["capture"], observations[e.id]) for e in test}
    spatial, figures = helpers.summarize(test, alone, labels)
    assert (spatial.hits, spatial.false_positives, spatial.correct_absents) == (5, 4, 0)
    assert figures["reviewed"] == 0 and figures["ambiguous_reviewed"] == 0
    assert figures["task_success"] == pytest.approx(5 / 12)


def test_success_needs_the_outcome_each_gold_presence_calls_for():
    target = {"present": True, "box": BOX}
    present = {"presence": "present", "target": target, "boxes": [BOX]}
    absent = {"presence": "absent", "target": {"present": False}, "boxes": []}
    ambiguous = {"presence": "ambiguous", "target": target, "boxes": [BOX, BOX]}
    review = helpers.Localized("H-0", "review", None, "any")
    gone = helpers.Localized("H-0", "absent", None, "any")
    assert helpers.success(located(), present) and not helpers.success(review, present)
    assert helpers.success(gone, absent) and not helpers.success(located(), absent)
    assert helpers.success(review, ambiguous) and not helpers.success(located(), ambiguous)
    far = {"top": 0.6, "bottom": 0.9, "left": 0.6, "right": 0.9}
    assert not helpers.success(located(far), present)


def test_a_partly_covered_card_is_scored_against_the_part_that_can_be_seen():
    # The Box question asks for the visible outer rectangle, so the gold box of a card the
    # tooltip covers from the right ends where the tooltip starts: 60 of the card's 100 pixels.
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    covered = {
        Path(entry["path"]).stem.removeprefix("hud-")
        for entry in manifest["assets"]
        if entry["parameters"]["cover"] is not None
    }
    labels = load_labels(RECIPE)
    assert covered == {"v09", "t09"}
    for ident in sorted(covered):
        box = labels[ident]["target"]["box"]
        assert box["right"] - box["left"] == pytest.approx(60 / 800)
        assert labels[ident]["boxes"] == [box]
