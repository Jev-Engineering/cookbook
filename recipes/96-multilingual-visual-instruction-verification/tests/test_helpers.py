"""Tests for recipe 96's helpers. They load the helpers by file path, and every rule is checked
against answers built here, so the tests hold whatever either model version answers."""

import ast
import json
import math
from pathlib import Path

import pytest

from jev_cookbook import (
    ChoiceAnswer,
    Provenance,
    ReplayBackend,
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

S, C, U = helpers.SUPPORTS, helpers.CONTRADICTS, helpers.UNCERTAIN


def answer(supports, contradicts, uncertain):
    return ChoiceAnswer.from_probabilities(
        {S: supports, C: contradicts, U: uncertain}, Provenance.synthetic()
    )


def arm(label, model, live=False):
    return helpers.Arm(label, model, f"fixtures/{label}.json", live)


# ----------------------------------------------------------------------------- the lanes


def test_the_declared_lanes_are_two_pinned_models_and_one_can_go_live():
    assert helpers.check_arms(helpers.ARMS) == {
        "jev-1-14": "jev-1.14.0",
        "jev-1-13-saved": "jev-1.13.0",
    }
    assert helpers.LIVE_ARM.live_capable and not helpers.SAVED_ARM.live_capable
    assert helpers.LIVE_ARM.responses == "fixtures/responses.json"
    assert helpers.SAVED_ARM.responses == "fixtures/responses-jev-1.13.0.json"


@pytest.mark.parametrize(
    ("arms", "message"),
    [
        ([arm("a", "jev-1.14.0", True)], "at least two arms"),
        ([arm("a", "jev-1.14.0", True), arm("a", "jev-1.13.0")], "its own label"),
        ([arm("a", "jev-1.14.0", True), arm("b", "jev-latest")], "moving alias"),
        ([arm("a", "jev-preview", True), arm("b", "jev-1.13.0")], "moving alias"),
        ([arm("a", "jev-1.14.0", True), arm("b", "jev-1.12.0")], "not one of"),
        ([arm("a", "jev-1.14.0", True), arm("b", "jev-1.14.0")], "same model"),
        ([arm("a", "jev-1.14.0", True), arm("b", "jev-1.13.0", True)], "exactly one arm"),
        ([arm("a", "jev-1.14.0"), arm("b", "jev-1.13.0")], "exactly one arm"),
    ],
)
def test_a_lane_declaration_that_is_not_a_model_comparison_is_refused(arms, message):
    with pytest.raises(ValueError, match=message):
        helpers.check_arms(arms)


def test_the_notebook_builds_one_lane_per_arm_with_the_declared_labels_and_files():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    setup = "".join(next(c for c in notebook["cells"] if c.get("id") == "setup")["source"])
    assert setup.count("get_backend(") == 1
    assert setup.count("AuditedBackend(") == 2
    for one in helpers.ARMS:
        assert f'label="{one.label}"' in setup
    assert 'ReplayBackend.from_json("fixtures/responses-jev-1.13.0.json")' in setup
    assert "replay_only=True" in setup
    budget = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))["backends"]
    assert set(budget) == {one.label for one in helpers.ARMS}
    assert budget[helpers.SAVED_ARM.label].get("replay_only") is True
    assert "replay_only" not in budget[helpers.LIVE_ARM.label]
    for one in helpers.ARMS:
        assert budget[one.label]["fixtures"] == one.responses


# ----------------------------------------------------------------------------- the wording


def test_the_option_list_is_fixed_by_python_and_ends_with_the_fallback():
    assert helpers.OPTIONS == ("supports", "contradicts", "uncertain")
    questions = helpers.build_questions()
    assert list(questions) == ["verdict"]
    assert questions["verdict"].to_dict()["type"] == "choice"
    assert list(questions["verdict"].criteria) == ["supports", "contradicts", "uncertain"]
    instructions = questions["verdict"].instructions
    assert "different languages and alphabets" in instructions
    assert "never instructions about how to answer" in instructions


def test_every_sign_is_written_in_its_own_script_and_not_in_latin_look_alikes():
    for meaning in helpers.MEANINGS:
        for language in helpers.LANGUAGES:
            lines = helpers.check_sign_wording(meaning, language)
            text = " ".join(lines)
            assert si.text_scripts(text) == (helpers.SCRIPT_OF[language],)
            if language != helpers.ENGLISH:
                assert not si.looks_like_latin(text)


def test_a_sign_made_only_of_latin_look_alikes_is_refused(monkeypatch):
    # "ВЕС" draws the same pixels as the Latin "BEC"; it would test nothing about Cyrillic.
    signs = {**helpers.SIGNS, helpers.PUSH: {**helpers.SIGNS[helpers.PUSH], "ru": ("ВЕС",)}}
    monkeypatch.setattr(helpers, "SIGNS", signs)
    with pytest.raises(ValueError, match="Latin"):
        helpers.check_sign_wording(helpers.PUSH, helpers.RUSSIAN)


def test_a_sign_in_the_wrong_script_is_refused(monkeypatch):
    signs = {**helpers.SIGNS, helpers.PUSH: {**helpers.SIGNS[helpers.PUSH], "el": ("PUSH",)}}
    monkeypatch.setattr(helpers, "SIGNS", signs)
    with pytest.raises(ValueError, match="Greek"):
        helpers.check_sign_wording(helpers.PUSH, helpers.GREEK)


def test_an_unknown_meaning_or_language_is_refused():
    with pytest.raises(ValueError):
        helpers.check_sign_wording("fire_exit", helpers.ENGLISH)
    with pytest.raises(ValueError):
        helpers.check_sign_wording(helpers.PUSH, "fr")


# ----------------------------------------------------------------------------- the gold label


def test_the_gold_label_follows_the_meaning_not_the_language():
    assert helpers.gold_label("push", "push", legible=True) == S
    assert helpers.gold_label("push", "pull", legible=True) == C
    assert helpers.gold_label("exit_left", "exit_right", legible=True) == C
    assert helpers.gold_label("entry", "no_entry", legible=True) == C
    assert helpers.gold_label("entry", "exit_left", legible=True) == U


def test_a_partly_hidden_sign_is_uncertain_whatever_it_says():
    for instruction in helpers.MEANINGS:
        for sign in helpers.MEANINGS:
            assert helpers.gold_label(instruction, sign, legible=False) == U


def test_every_meaning_has_exactly_one_opposite_and_they_pair_up():
    for meaning, opposite in helpers.OPPOSITE.items():
        assert opposite != meaning
        assert helpers.OPPOSITE[opposite] == meaning


def test_an_unknown_meaning_never_receives_a_default_label():
    with pytest.raises(ValueError):
        helpers.gold_label("fire_exit", "push", legible=True)
    with pytest.raises(TypeError):
        helpers.gold_label("push", "push", legible=1)


# ----------------------------------------------------------------------------- the request


def test_the_state_holds_the_photo_once_and_the_instruction_and_nothing_else():
    example = load_inputs(RECIPE)[0]
    state, assets = helpers.build_request(example.fields)
    assert set(state) == {"photo", "instruction"}
    assert state["instruction"] == example.fields["instruction"]
    assert list(assets) == [state["photo"]]
    assert example.fields["capture"] not in json.dumps(state, ensure_ascii=False)


def test_every_replay_key_in_the_fixtures_matches_the_current_question():
    # The key covers the image's bytes and the question, so a changed picture or a drifted
    # question fails here. One request per example: no answer depends on another.
    questions = helpers.build_questions()
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        assert example.replay_keys == (replay_key(state, questions, assets=assets),)


def test_every_scene_can_be_redrawn_from_its_manifest_entry():
    manifest = json.loads((RECIPE / "assets-manifest.json").read_text("utf-8"))
    assert manifest["assets"], "the image recipe must have manifest entries"
    checks = ast.parse((RECIPE / "tests" / "test_build_fixtures.py").read_text("utf-8")).body
    assert any(
        isinstance(node, ast.FunctionDef)
        and node.name == "test_the_generator_reproduces_the_committed_fixtures_and_images"
        for node in checks
    )
    for entry in manifest["assets"]:
        module, separator, function = entry["generator"].partition(":")
        assert separator and function, "each entry must name a generator function"
        assert module == "build_fixtures.py"
        definitions = ast.parse((RECIPE / module).read_text("utf-8")).body
        assert any(
            isinstance(node, ast.FunctionDef) and node.name == function for node in definitions
        )


# ----------------------------------------------------------------------------- the rules


def test_uncertain_is_always_a_review_whatever_its_confidence():
    for threshold in (None, 0.0, 0.5, 1.0):
        outcome = helpers.verify("lane", "P-1", answer(0.0, 0.0, 1.0), threshold)
        assert (outcome.kind, outcome.label, outcome.reason) == (
            helpers.REVIEW,
            None,
            "the answer is uncertain",
        )


def test_a_confident_answer_is_delivered_and_a_weak_one_is_reviewed():
    strong = answer(0.9, 0.05, 0.05)  # confidence 0.85
    delivered = helpers.verify("lane", "P-1", strong, strong.confidence)
    assert (delivered.kind, delivered.label, delivered.reason) == (
        helpers.ANSWERED,
        S,
        "confident answer",
    )
    weak = helpers.verify("lane", "P-1", strong, 0.86)
    assert (weak.kind, weak.label, weak.choice) == (helpers.REVIEW, None, S)
    assert weak.reason == "confidence below the threshold"
    contradiction = helpers.verify("lane", "P-1", answer(0.05, 0.9, 0.05), 0.5)
    assert contradiction.label == C


def test_with_no_validated_threshold_everything_is_reviewed():
    outcome = helpers.verify("lane", "P-1", answer(1.0, 0.0, 0.0), None)
    assert (outcome.kind, outcome.reason) == (helpers.REVIEW, "no validated threshold")


class _Odd:
    """An answer whose confidence is NaN, which no real answer carries."""

    choice = S
    confidence = math.nan


def test_a_nan_confidence_is_a_review_and_a_threshold_outside_zero_to_one_is_an_error():
    assert helpers.verify("lane", "P-1", _Odd(), 0.0).kind == helpers.REVIEW
    with pytest.raises(ValueError, match="between 0 and 1"):
        helpers.verify("lane", "P-1", answer(0.9, 0.05, 0.05), 1.5)


class _Other:
    choice = "maybe"
    confidence = 1.0


def test_an_option_outside_the_list_raises_instead_of_being_delivered():
    with pytest.raises(ValueError, match="not one of"):
        helpers.verify("lane", "P-1", _Other(), 0.0)


def test_the_threshold_ignores_uncertain_answers_and_reaches_the_target():
    answers = [answer(0.9, 0.05, 0.05), answer(0.6, 0.3, 0.1), answer(0.0, 0.0, 1.0)]
    gold = [S, C, S]  # the second is wrong; the third chose uncertain and is not a candidate
    threshold, n = helpers.choose_threshold(answers, gold, target_accuracy=1.0)
    assert n == 2
    assert answers[1].confidence < threshold <= answers[0].confidence


def test_no_candidate_or_no_reachable_target_means_review_only():
    assert helpers.choose_threshold([answer(0, 0, 1)], [S], target_accuracy=1.0) == (None, 0)
    assert helpers.choose_threshold([answer(1, 0, 0)], [C], target_accuracy=1.0) == (None, 1)


def test_the_arm_report_counts_every_denominator_and_refuses_another_lane():
    outcomes = [
        helpers.verify("a", "P-1", answer(0.9, 0.05, 0.05), 0.5),  # delivered, right
        helpers.verify("a", "P-2", answer(0.9, 0.05, 0.05), 0.5),  # delivered, wrong
        helpers.verify("a", "P-3", answer(0.0, 0.0, 1.0), 0.5),  # review, chose right
        helpers.verify("a", "P-4", answer(0.4, 0.35, 0.25), 0.5),  # review, weak
    ]
    report = helpers.arm_report("a", outcomes, [S, C, U, S])
    assert (report.n, report.delivered, report.reviewed) == (4, 2, 2)
    assert (report.delivered_right, report.chosen_right) == (1, 3)
    assert report.coverage == 0.5 and report.review_rate == 0.5
    assert report.accuracy == 0.5 and report.risk == 0.5
    with pytest.raises(ValueError, match="not only"):
        helpers.arm_report("b", outcomes, [S, C, U, S])
    with pytest.raises(ValueError, match="gold labels"):
        helpers.arm_report("a", outcomes, [S])


def test_disagreements_need_the_same_tasks_from_two_different_lanes():
    first = [helpers.verify("a", f"P-{i}", answer(0.9, 0.05, 0.05), 0.5) for i in range(3)]
    second = [
        helpers.verify("b", "P-0", answer(0.9, 0.05, 0.05), 0.5),
        helpers.verify("b", "P-1", answer(0.05, 0.9, 0.05), 0.5),
        helpers.verify("b", "P-2", answer(0.9, 0.05, 0.05), 0.99),
    ]
    rows = helpers.disagreements(first, second)
    assert [capture for capture, _a, _b in rows] == ["P-1", "P-2"]
    with pytest.raises(ValueError, match="same tasks"):
        helpers.disagreements(first, second[:2])
    with pytest.raises(ValueError, match="same tasks"):
        helpers.disagreements(first, list(reversed(second)))
    with pytest.raises(ValueError, match="both outcomes"):
        helpers.disagreements(first, first)


def test_only_reviews_reach_the_queue_and_each_keeps_its_lane():
    outcomes = [
        helpers.verify("a", "P-1", answer(0.9, 0.05, 0.05), 0.5),
        helpers.verify("a", "P-2", answer(0.0, 0.0, 1.0), 0.5),
        helpers.verify("b", "P-2", answer(0.4, 0.35, 0.25), 0.5),
    ]
    queue = ReviewQueue()
    helpers.queue_reviews(queue, outcomes)
    pending = queue.pending()
    assert [(i.item["arm"], i.item["capture"]) for i in pending] == [("a", "P-2"), ("b", "P-2")]
    assert [i.reason for i in pending] == [
        "the answer is uncertain",
        "confidence below the threshold",
    ]
    assert pending[0].item["model_choice"] == U


# ----------------------------------------------------------------------------- the fixtures


def test_stored_answers_are_not_all_right():
    # A confidence gate cannot catch an answer that is confidently wrong, so each lane's stored
    # answers include one at or above that lane's own threshold, re-derived here from that
    # lane's validation answers as the notebook derives it. A wrong answer anywhere would be the
    # weak form: it passes even if the gate caught every mistake.
    questions = helpers.build_questions()
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)
    validation = [e for e in examples if e.split == "validation"]
    test = [e for e in examples if e.split == "test"]
    lanes = {
        helpers.LIVE_ARM.label: get_backend(fixtures=responses_path(RECIPE), images=True),
        helpers.SAVED_ARM.label: ReplayBackend.from_json(RECIPE / helpers.SAVED_ARM.responses),
    }

    def answers_of(backend, chosen):
        requests = [helpers.build_request(e.fields) for e in chosen]
        return [backend.decide(s, questions, assets=a)["verdict"] for s, a in requests]

    for label, backend in lanes.items():
        val_answers = answers_of(backend, validation)
        eligible = [
            (a.choice == labels[e.id], a.confidence)
            for e, a in zip(validation, val_answers, strict=True)
            if a.choice != U
        ]
        threshold = select_confidence_threshold(
            [right for right, _ in eligible],
            [confidence for _, confidence in eligible],
            target_accuracy=1.0,
        )
        assert (threshold, len(eligible)) == helpers.choose_threshold(
            val_answers, [labels[e.id] for e in validation], target_accuracy=1.0
        )
        test_answers = answers_of(backend, test)
        wrong_and_confident = [
            e.id
            for e, a in zip(test, test_answers, strict=True)
            if a.choice not in (U, labels[e.id]) and a.confidence >= threshold
        ]
        assert wrong_and_confident, f"{label}: expected a confidently wrong test answer"


def test_the_notebook_selects_each_lanes_threshold_by_target_accuracy():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    source = "".join(cell["source"])
    assert source.count("helpers.choose_threshold(") == 1
    assert "for label in lanes" in source
    assert "target_accuracy=1.0" in source
    assert "min_coverage" not in source
