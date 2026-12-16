"""Tests for recipe 67's helpers. They load the helpers by file path."""

import ast
import inspect
import itertools
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from jev_cookbook import (
    NoulAnswer,
    Provenance,
    ReplayBackend,
    ScoreAnswer,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import ReviewQueue
from jev_cookbook.vision import image_request_profile

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

CRITERIA = ("colour", "material", "finish")
SIMILARITIES = ("colour_similarity", "material_similarity", "finish_similarity")


def noul(probability):
    return NoulAnswer(probability, Provenance.synthetic())


def score(*weights):
    total = 0
    for weight in weights:
        total += weight
    return ScoreAnswer.from_probabilities(
        [weight / total for weight in weights], list(helpers.LEVELS), Provenance.synthetic()
    )


SAME_SURE = score(4, 6, 10, 80)  # most probable the_same, position about 0.89, confident
SLIGHT_SURE = score(4, 6, 80, 10)  # most probable slightly_different, position about 0.65
DIFFERENT_SURE = score(80, 10, 6, 4)  # most probable different, position about 0.11
DIFFERENT_UNSURE = score(44, 40, 12, 4)  # most probable different, position about 0.25, unsure


def answers(**overrides):
    """Six answers: every Noul a clear no and every Score the same, then ``overrides``."""
    result = {name: noul(0.05) for name in CRITERIA}
    result.update({name: SAME_SURE for name in SIMILARITIES})
    result.update(overrides)
    return result


POLICY = helpers.Policy(dict.fromkeys(CRITERIA, 0.5), 0.5, 0.6)
STANDARD = {"colour_temperature_k": 5000, "exposure_ev": 0.0}


def all_results(split):
    """The examples of ``split`` that are asked, their stored answers and their gold labels."""
    backend = ReplayBackend.from_json(responses_path(RECIPE))
    labels = load_labels(RECIPE)
    chosen = [
        e
        for e in load_inputs(RECIPE)
        if e.split == split
        and helpers.precheck(e.fields["capture"], e.fields["conditions"]) is None
    ]
    results = []
    for example in chosen:
        state, assets = helpers.build_request(example.fields)
        questions = helpers.build_questions(example.fields["spec"])
        results.append(backend.decide(state, questions, assets=assets))
    return chosen, results, [labels[e.id] for e in chosen]


def frozen_policy(target_accuracy=1.0):
    _examples, results, golds = all_results("validation")
    thresholds = helpers.choose_noul_thresholds(results, golds)
    cutoff = helpers.choose_tolerance_cutoff(results, golds)
    gate, _candidates = helpers.choose_gate(
        results, golds, thresholds, cutoff, target_accuracy=target_accuracy
    )
    return helpers.Policy(thresholds, cutoff, gate)


def verdicts_of(split, policy):
    """Every verdict of ``split`` in fixture order: retakes from ``precheck``, the rest decided."""
    backend = ReplayBackend.from_json(responses_path(RECIPE))
    verdicts = {}
    for example in load_inputs(RECIPE):
        if example.split != split:
            continue
        capture = example.fields["capture"]
        verdict = helpers.precheck(capture, example.fields["conditions"])
        if verdict is None:
            state, assets = helpers.build_request(example.fields)
            questions = helpers.build_questions(example.fields["spec"])
            verdict = helpers.decide(
                capture, backend.decide(state, questions, assets=assets), policy
            )
        verdicts[example.id] = verdict
    return verdicts


def test_questions_are_built_by_python():
    questions = helpers.build_questions("B")
    assert list(questions) == [*CRITERIA, *SIMILARITIES]
    kinds = [question.to_dict()["type"] for question in questions.values()]
    assert kinds == ["noul"] * 3 + ["score"] * 3
    assert questions["colour"].instructions.endswith(
        "Comparing the product in `photo` with the reference, the colour of the product's "
        "surface: its hue and how light or dark it is differs visibly from the reference."
    )
    assert "judge the product against the card in its own photograph" in (
        questions["finish"].instructions
    )
    assert questions["material_similarity"].criteria == [
        "Clearly different: a person glancing at the two would describe this aspect with "
        "different words, for example a different colour, a different material or a different "
        "kind of finish.",
        "Noticeably different: both would be described with the same words, but the difference "
        "is plain at a glance, at arm's length, without placing the two side by side.",
        "Slightly different: a small difference is visible only when the two are compared side "
        "by side and closely; a person looking at the product on its own would not notice it.",
        "The same: no difference in this aspect can be seen, even with the two side by side.",
    ]
    assert helpers.LEVEL_NAMES == (
        "different",
        "noticeably_different",
        "slightly_different",
        "the_same",
    )
    assert (helpers.TOLERANCE, helpers.THE_SAME) == (2, 3)


def test_every_question_names_the_specification_reference_once():
    for spec in helpers.SPECS:
        reference, _asset = helpers.reference_asset(spec)
        for question in helpers.build_questions(spec).values():
            assert question.instructions.count(reference) == 1
            assert reference not in " ".join(getattr(question, "criteria", None) or [])
    assert helpers.reference_asset("A")[0] != helpers.reference_asset("B")[0]


def test_no_question_carries_a_colour_value_or_a_number():
    # The colour check stays visual: no hex value, RGB value or computed colour distance
    # in any question, option or criterion. The image reference holds a hash, so it is removed
    # before the check.
    for spec in helpers.SPECS:
        reference, _asset = helpers.reference_asset(spec)
        for question in helpers.build_questions(spec).values():
            text = " ".join(
                [question.instructions, *(getattr(question, "criteria", None) or [])]
            ).replace(reference, "")
            assert not re.search(r"\d", text), text
            assert not re.search(r"\b(rgb|hex)\b", text, re.IGNORECASE), text


def test_no_proposition_is_worded_negatively():
    # A high noul must mean the difference is there: no "free of", "matches", "no difference".
    for criterion in CRITERIA:
        statement = helpers.build_questions("A")[criterion].instructions.rsplit(". ", 1)[-1]
        assert "differs visibly" in statement
        for wording in ("free of", "matches", "no difference", "does not", "not differ"):
            assert wording not in statement


def test_every_replay_key_in_the_fixtures_matches_the_current_question():
    # One request per capture: the six questions are independent, so they share it. A capture
    # outside the controlled range is never asked and has no key.
    for example in load_inputs(RECIPE):
        if helpers.precheck(example.fields["capture"], example.fields["conditions"]) is not None:
            assert example.replay_keys == ()
            continue
        state, assets = helpers.build_request(example.fields)
        questions = helpers.build_questions(example.fields["spec"])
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


def test_a_request_carries_the_photo_once_and_the_reference_six_times():
    fields = {
        "capture": "C-1",
        "spec": "C",
        "photo": "assets/photo-v06.png",
        "conditions": STANDARD,
    }
    state, assets = helpers.build_request(fields)
    profile = image_request_profile(state, helpers.build_questions("C"), assets)
    assert (profile.copies, profile.distinct_assets, profile.state_copies) == (7, 2, 1)
    assert sum(profile.per_question.values()) == 6
    with pytest.raises(ValueError, match="the reference itself"):
        helpers.build_request(dict(fields, photo="assets/reference-C.png"))


def test_the_imaging_record_is_checked_against_the_controlled_range():
    assert helpers.imaging_problem(STANDARD) is None
    assert helpers.imaging_problem({"colour_temperature_k": 4800, "exposure_ev": -0.5}) is None
    assert helpers.imaging_problem({"colour_temperature_k": 5200, "exposure_ev": 0.5}) is None
    assert helpers.imaging_problem({"colour_temperature_k": 3400, "exposure_ev": 0.0}) == (
        "colour_temperature_k 3400 is outside 4800 to 5200"
    )
    assert helpers.imaging_problem({"colour_temperature_k": 5000, "exposure_ev": 0.6}) == (
        "exposure_ev 0.6 is outside -0.5 to 0.5"
    )
    assert helpers.imaging_problem({"colour_temperature_k": 5000}) == (
        "exposure_ev was not recorded"
    )
    with pytest.raises(ValueError, match="must be a number"):
        helpers.imaging_problem({"colour_temperature_k": True, "exposure_ev": 0.0})


def test_a_capture_outside_the_range_is_a_retake_review_and_asks_nothing():
    verdict = helpers.precheck("C-1", {"colour_temperature_k": 3400, "exposure_ev": 0.0})
    assert (verdict.kind, verdict.reason, verdict.differences, verdict.result) == (
        "review",
        "imaging condition outside the controlled range",
        (),
        None,
    )
    assert helpers.precheck("C-1", STANDARD) is None


def test_the_gold_label_is_read_from_the_levels_drawn():
    assert helpers.gold_label({"colour": 3, "material": 1, "finish": 2}) == {
        "colour": False,
        "material": True,
        "finish": True,
        "similarity": {"colour": 3, "material": 1, "finish": 2},
    }
    with pytest.raises(ValueError, match="a level for each"):
        helpers.gold_label({"colour": 3, "material": 3})
    with pytest.raises(ValueError, match="an integer from 0 to 3"):
        helpers.gold_label({"colour": 4, "material": 3, "finish": 3})


def test_the_gold_verdict_fails_below_a_slight_difference():
    def verdict(levels):
        return helpers.gold_verdict(helpers.gold_label(dict(zip(CRITERIA, levels, strict=True))))

    assert verdict((3, 3, 3)) == "pass"
    assert verdict((2, 2, 2)) == "pass"
    assert verdict((3, 1, 3)) == "fail"
    assert verdict((2, 3, 0)) == "fail"


def test_a_tag_is_decisive_only_when_no_other_criterion_fails_the_capture():
    def decisive(levels):
        label = helpers.gold_label(dict(zip(CRITERIA, levels, strict=True)))
        return helpers.decisive_criteria(label)

    assert decisive((1, 3, 3)) == ["colour"]
    assert decisive((2, 2, 2)) == []
    assert decisive((3, 1, 1)) == []
    assert decisive((2, 3, 0)) == ["finish"]


def test_nothing_detected_is_a_pass():
    verdict = helpers.decide("C-1", answers(), POLICY)
    assert (verdict.kind, verdict.reason, verdict.differences) == (
        "pass",
        "no difference detected",
        (),
    )


def test_a_similarity_is_ignored_when_its_criterion_is_not_detected():
    verdict = helpers.decide("C-1", answers(finish_similarity=DIFFERENT_SURE), POLICY)
    assert verdict.kind == "pass"


def test_a_confident_difference_outside_the_tolerance_fails_whatever_else_is_unsure():
    result = answers(
        colour=noul(0.9),
        colour_similarity=DIFFERENT_SURE,
        finish=noul(0.9),
        finish_similarity=DIFFERENT_UNSURE,
    )
    verdict = helpers.decide("C-1", result, POLICY)
    assert (verdict.kind, verdict.reason) == (
        "fail",
        "a confident difference outside the tolerance",
    )
    assert [d.criterion for d in verdict.differences] == ["colour", "finish"]


def test_an_unsure_detected_difference_is_a_review_never_a_pass_or_a_fail():
    verdict = helpers.decide(
        "C-1", answers(material=noul(0.9), material_similarity=DIFFERENT_UNSURE), POLICY
    )
    assert (verdict.kind, verdict.reason) == ("review", "confidence below the threshold")
    assert verdict.differences[0].level == 0 and not verdict.differences[0].confident


def test_confident_differences_within_the_tolerance_pass():
    result = answers(material=noul(0.7), material_similarity=SLIGHT_SURE, colour=noul(0.8))
    verdict = helpers.decide("C-1", result, POLICY)
    assert (verdict.kind, verdict.reason) == (
        "pass",
        "every detected difference is within the tolerance",
    )


def test_with_no_validated_gate_every_detected_difference_is_a_review():
    policy = helpers.Policy(dict.fromkeys(CRITERIA, 0.5), 0.5, None)
    verdict = helpers.decide(
        "C-1", answers(colour=noul(0.9), colour_similarity=DIFFERENT_SURE), policy
    )
    assert (verdict.kind, verdict.reason) == ("review", "no validated threshold")


def test_a_setting_outside_zero_to_one_is_an_error():
    with pytest.raises(ValueError, match="gate"):
        helpers.decide("C-1", answers(), helpers.Policy(dict.fromkeys(CRITERIA, 0.5), 0.5, 1.5))
    with pytest.raises(ValueError, match="cutoff"):
        helpers.decide("C-1", answers(), helpers.Policy(dict.fromkeys(CRITERIA, 0.5), -0.1, 0.5))


def test_the_rule_holds_over_a_grid_of_answers():
    # Every combination of three probabilities of yes and four similarities for two criteria
    # (the third held at a clear no): the verdict follows the rule whatever the answers are.
    similarities = (SAME_SURE, SLIGHT_SURE, DIFFERENT_SURE, DIFFERENT_UNSURE)
    for p_colour, p_finish, s_colour, s_finish in itertools.product(
        (0.1, 0.5, 0.9), (0.1, 0.5, 0.9), similarities, similarities
    ):
        result = answers(
            colour=noul(p_colour),
            finish=noul(p_finish),
            colour_similarity=s_colour,
            finish_similarity=s_finish,
        )
        verdict = helpers.decide("grid", result, POLICY)
        detected = [s for p, s in ((p_colour, s_colour), (p_finish, s_finish)) if p >= 0.5]
        if not detected:
            assert verdict.kind == "pass"
        elif any(s is DIFFERENT_SURE for s in detected):
            assert verdict.kind == "fail"
        elif any(s is DIFFERENT_UNSURE for s in detected):
            assert verdict.kind == "review"
        else:
            assert verdict.kind == "pass"


def test_the_gate_is_none_when_no_cutoff_reaches_the_target():
    result = answers(colour=noul(0.9), colour_similarity=DIFFERENT_SURE)
    gold = helpers.gold_label({"colour": 2, "material": 3, "finish": 3})  # slight: ships
    thresholds = dict.fromkeys(CRITERIA, 0.5)
    assert helpers.choose_gate([result], [gold], thresholds, 0.5, target_accuracy=1.0) == (None, 1)
    assert helpers.choose_gate([answers()], [gold], thresholds, 0.5, target_accuracy=1.0) == (
        None,
        0,
    )


def test_queue_reviews_writes_only_the_reviews_of_the_test_split():
    verdicts = verdicts_of("test", frozen_policy())
    queue = ReviewQueue()
    helpers.queue_reviews(queue, verdicts.values())
    pending = [(item.item, item.reason) for item in queue.pending()]
    assert pending == [
        (
            {"capture": "C-2004", "differences": {}},
            "imaging condition outside the controlled range",
        ),
        (
            {"capture": "C-2008", "differences": {"material": "noticeably_different"}},
            "confidence below the threshold",
        ),
        (
            {
                "capture": "C-2012",
                "differences": {
                    "colour": "noticeably_different",
                    "material": "slightly_different",
                },
            },
            "confidence below the threshold",
        ),
    ]


def test_the_fixture_set_covers_every_combination_and_every_decisive_tag():
    labels = load_labels(RECIPE)
    examples = [e for e in load_inputs(RECIPE) if e.split in ("validation", "test")]
    for split in ("validation", "test"):
        rows = [labels[e.id] for e in examples if e.split == split]
        combinations = Counter(helpers.truth_combination(r) for r in rows)
        assert len(combinations) == 8, split  # every truth combination of the three
        for criterion in CRITERIA:
            assert any(r[criterion] for r in rows) and not all(r[criterion] for r in rows)
            assert any(criterion in helpers.decisive_criteria(r) for r in rows), (split, criterion)


def test_the_named_hard_cases_are_in_both_scored_splits():
    labels = load_labels(RECIPE)
    for split in ("validation", "test"):
        examples = [e for e in load_inputs(RECIPE) if e.split == split]
        matching = [e for e in examples if helpers.truth_combination(labels[e.id]) == (False,) * 3]
        in_range = [e for e in matching if helpers.imaging_problem(e.fields["conditions"]) is None]
        exposure = [e for e in in_range if e.fields["conditions"]["exposure_ev"] != 0.0]
        retakes = [e for e in matching if helpers.imaging_problem(e.fields["conditions"])]
        assert in_range and exposure and retakes, split
        colour_only = [
            e
            for e in examples
            if helpers.truth_combination(labels[e.id]) == (False, True, True)
            and helpers.gold_verdict(labels[e.id]) == "fail"
        ]
        assert colour_only, split  # matches colour, not material or finish


def test_stored_answers_are_not_all_right_above_the_frozen_gate():
    # Re-derive the gate on validation with the selection written out, then require a detected
    # test difference on the wrong side of the cutoff at a confidence at or above it: a mistake
    # the gate lets through, which is what evaluating on test exists to catch.
    _examples, val_results, val_golds = all_results("validation")
    thresholds = helpers.choose_noul_thresholds(val_results, val_golds)
    cutoff = helpers.choose_tolerance_cutoff(val_results, val_golds)
    right, confidence = [], []
    for result, gold in zip(val_results, val_golds, strict=True):
        for criterion in CRITERIA:
            if result[criterion].noul >= thresholds[criterion]:
                right.append(helpers.detected_difference_is_right(result, gold, criterion, cutoff))
                confidence.append(result[f"{criterion}_similarity"].confidence)
    gate = select_confidence_threshold(right, confidence, target_accuracy=1.0)

    examples, test_results, test_golds = all_results("test")
    wrong_and_confident = [
        (e.id, criterion)
        for e, result, gold in zip(examples, test_results, test_golds, strict=True)
        for criterion in CRITERIA
        if result[criterion].noul >= thresholds[criterion]
        and not helpers.detected_difference_is_right(result, gold, criterion, cutoff)
        and result[f"{criterion}_similarity"].confidence >= gate
    ]
    assert wrong_and_confident == [("t06", "colour")]


def test_the_selections_use_the_f1_objective_and_the_target_accuracy():
    # The value a test re-derives pins an objective only if no other objective reaches the same
    # value on this pool, so the committed sources are what pin it.
    noul_source = inspect.getsource(helpers.choose_noul_thresholds)
    assert 'objective="f1"' in noul_source
    cutoff_source = inspect.getsource(helpers.choose_tolerance_cutoff)
    assert 'objective="f1"' in cutoff_source
    gate_source = inspect.getsource(helpers.choose_gate)
    assert "target_accuracy=target_accuracy" in gate_source
    assert "min_coverage" not in gate_source
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    source = "".join(cell["source"])
    assert "target_accuracy=1.0" in source
    assert "min_coverage" not in source


def test_the_frozen_rule_errs_only_where_the_notebook_says():
    # The quantities the notebook's prose states: t06 is failed against a gold pass, t09 passes
    # against a gold fail, and the three test reviews are t04 (a retake), t08 and t12.
    labels = load_labels(RECIPE)
    verdicts = verdicts_of("test", frozen_policy())
    wrong = [
        i
        for i, v in verdicts.items()
        if v.kind != "review" and v.kind != helpers.gold_verdict(labels[i])
    ]
    assert wrong == ["t06", "t09"]
    assert [i for i, v in verdicts.items() if v.kind == "review"] == ["t04", "t08", "t12"]
    val = verdicts_of("validation", frozen_policy())
    assert [i for i, v in val.items() if v.kind == "review"] == ["v03", "v05", "v12"]
    assert all(
        v.kind == helpers.gold_verdict(labels[i]) for i, v in val.items() if v.kind != "review"
    )


def test_the_next_steps_exercise_turns_both_gated_test_reviews_into_verdicts():
    # Next steps: target_accuracy 1.0 -> 0.95 lowers the gate, the two gated test reviews become
    # verdicts, coverage rises and so does the risk among delivered verdicts (t08 is failed
    # against a gold pass). The retake stays a review: the gate never sees it.
    labels = load_labels(RECIPE)

    def run(target):
        policy = frozen_policy(target)
        verdicts = {i: v.kind for i, v in verdicts_of("test", policy).items()}
        delivered = [i for i, kind in verdicts.items() if kind != "review"]
        wrong = sum(verdicts[i] != helpers.gold_verdict(labels[i]) for i in delivered)
        return policy.gate, verdicts, len(delivered), wrong

    gate_1, verdicts_1, delivered_1, wrong_1 = run(1.0)
    gate_95, verdicts_95, delivered_95, wrong_95 = run(0.95)
    assert gate_95 < gate_1
    assert (verdicts_95["t04"], verdicts_95["t08"], verdicts_95["t12"]) == (
        "review",
        "fail",
        "fail",
    )
    assert (delivered_1, wrong_1, delivered_95, wrong_95) == (15, 2, 17, 3)
    assert wrong_95 / delivered_95 > wrong_1 / delivered_1
