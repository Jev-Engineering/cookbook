"""Tests for recipe 65's helpers. They load the helpers by file path."""

import ast
import importlib.util
import inspect
import itertools
import json
from collections import Counter
from pathlib import Path

import pytest

from jev_cookbook import Noul, NoulAnswer, Provenance, get_backend, load_helpers, replay_key
from jev_cookbook import synthetic_images as si
from jev_cookbook.evaluation import noul_confidence, select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import ReviewQueue
from jev_cookbook.vision import image_request_profile

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

PROPOSITIONS = ("misplaced_group", "missing_group")


def noul(probability):
    return NoulAnswer(probability, Provenance.synthetic())


def answers(**values):
    """Both answers: a clear no each, then ``values``."""
    result = {name: noul(0.05) for name in PROPOSITIONS}
    result.update({name: noul(value) for name, value in values.items()})
    return result


POLICY = helpers.Policy(dict.fromkeys(PROPOSITIONS, 0.5), 0.6)


def generator():
    script = RECIPE / "build_fixtures.py"
    spec = importlib.util.spec_from_file_location("recipe65_generator", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def all_results(split):
    backend = get_backend(fixtures=responses_path(RECIPE), images=True)
    labels = load_labels(RECIPE)
    chosen = [e for e in load_inputs(RECIPE) if e.split == split]
    results = []
    for example in chosen:
        state, questions, assets = helpers.build_request(example.fields)
        results.append(backend.decide(state, questions, assets=assets))
    return chosen, results, [labels[e.id] for e in chosen]


def frozen_policy(target_accuracy=1.0):
    _examples, results, golds = all_results("validation")
    thresholds = helpers.choose_thresholds(results, golds)
    gate, _n = helpers.choose_gate(results, golds, thresholds, target_accuracy=target_accuracy)
    return helpers.Policy(thresholds, gate)


def findings(split, policy):
    examples, results, golds = all_results(split)
    return {
        e.id: (helpers.decide(e.fields["capture"], r, policy), g)
        for e, r, g in zip(examples, results, golds, strict=True)
    }


def test_questions_are_built_by_python_with_the_bays_planogram_inside():
    questions = helpers.build_questions("a")
    assert list(questions) == list(PROPOSITIONS)
    assert [q.to_dict()["type"] for q in questions.values()] == ["noul", "noul"]
    reference = helpers.image_reference(helpers.image_asset("assets/planogram-a.png", root=RECIPE))
    for name, question in questions.items():
        text = question.instructions
        assert text.startswith(f"The approved planogram for this shelf bay is {reference}.")
        assert text.endswith(helpers.STATEMENTS[name])
        assert "prices printed on the tags are not differences that count here" in text
    assert (
        helpers.build_questions("b")["misplaced_group"].instructions
        != questions["misplaced_group"].instructions
    )
    with pytest.raises(ValueError, match="is not one of"):
        helpers.build_questions("z")


def test_no_proposition_is_worded_negatively_and_none_asks_for_a_count():
    # A high noul must mean the problem is there; and no question asks Jev how many.
    for statement in helpers.STATEMENTS.values():
        assert statement.startswith("Comparing the photograph with the planogram, at least one")
        for phrase in (" not ", " no ", "free of", "how many", "number of", "count"):
            assert phrase not in statement


def test_every_replay_key_in_the_fixtures_matches_the_current_request():
    # One request per photograph: the two questions are independent, so they share it. The key
    # covers the images' bytes, so a changed picture fails here.
    for example in load_inputs(RECIPE):
        state, questions, assets = helpers.build_request(example.fields)
        assert example.replay_keys == (replay_key(state, questions, assets=assets),)


def test_a_request_sends_two_distinct_images_and_three_copies():
    # The photograph once in the state, the planogram once in each question's instructions.
    fields = {"capture": "S-1", "bay": "a", "photo": "assets/shelf-v01.png"}
    state, questions, assets = helpers.build_request(fields)
    assert list(state) == ["photo"]
    assert len(assets) == 2
    profile = image_request_profile(state, questions, assets=assets)
    assert (profile.distinct_assets, profile.copies, profile.state_copies) == (2, 3, 1)
    assert dict(profile.per_question) == {"misplaced_group": 1, "missing_group": 1}
    # The alternative the notebook prints: the planogram once in the state, words in the questions.
    planogram = next(ref for ref in assets if ref != state["photo"])
    words_only = {
        name: Noul(instructions=q.instructions.replace(planogram, "the `planogram` image"))
        for name, q in questions.items()
    }
    moved = {**state, "planogram": planogram}
    alternative = image_request_profile(moved, words_only, assets=assets)
    assert (alternative.distinct_assets, alternative.copies) == (2, 2)


def test_every_scene_can_be_redrawn_from_its_manifest_entry():
    # Every picture is drawn by a function in build_fixtures.py, which the emitted test that
    # reruns that script covers by comparing every fixture, manifest and image byte.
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


def test_the_gold_label_is_read_from_the_changes_drawn():
    assert helpers.gold_label(["swap_neighbours", "empty_top"]) == {
        "misplaced_group": True,
        "missing_group": True,
    }
    # Cosmetic changes alter pixels but are neither problem.
    cosmetic = ["dim_light", "nudged", "turned_package", "price_changed"]
    assert helpers.gold_label(cosmetic) == {"misplaced_group": False, "missing_group": False}
    assert helpers.gold_finding(helpers.gold_label(cosmetic)) == "compliant"
    with pytest.raises(ValueError, match="is not one of"):
        helpers.gold_label(["shelf_collapsed"])
    with pytest.raises(ValueError, match="two changes touch slot 2-3"):
        helpers.gold_label(["swap_neighbours", "price_changed"])


def test_a_proposition_is_decisive_only_when_it_alone_breaks_compliance():
    assert helpers.decisive_propositions(helpers.gold_label(["empty_top"])) == ["missing_group"]
    assert helpers.decisive_propositions(helpers.gold_label(["swap_shelves"])) == [
        "misplaced_group"
    ]
    assert helpers.decisive_propositions(helpers.gold_label(["swap_shelves", "empty_top"])) == []
    assert helpers.decisive_propositions(helpers.gold_label([])) == []


def test_both_confidently_false_is_compliant():
    finding = helpers.decide("S-1", answers(), POLICY)
    assert (finding.kind, finding.issues, finding.reason) == (
        "compliant",
        (),
        "both propositions confidently false",
    )


def test_confident_issues_are_non_compliant_and_all_are_named():
    finding = helpers.decide("S-1", answers(misplaced_group=0.9, missing_group=0.95), POLICY)
    assert finding.kind == "non_compliant"
    assert finding.issues == ("misplaced_group", "missing_group")


def test_an_unsure_proposition_sends_the_photograph_to_review_on_either_side():
    # 0.7 is read as true but its confidence 0.4 is under the gate 0.6; 0.3 is read as false,
    # just as unsure. Either way the finding is a review, keeping what the answers said.
    unsure_yes = helpers.decide("S-1", answers(missing_group=0.7), POLICY)
    assert (unsure_yes.kind, unsure_yes.reason) == ("review", "confidence below the threshold")
    assert unsure_yes.issues == ("missing_group",)
    unsure_no = helpers.decide("S-1", answers(misplaced_group=0.9, missing_group=0.3), POLICY)
    assert (unsure_no.kind, unsure_no.issues) == ("review", ("misplaced_group",))


def test_with_no_validated_gate_every_photograph_is_a_review():
    policy = helpers.Policy(dict.fromkeys(PROPOSITIONS, 0.5), None)
    finding = helpers.decide("S-1", answers(misplaced_group=0.99), policy)
    assert (finding.kind, finding.reason) == ("review", "no validated threshold")


def test_a_setting_outside_zero_to_one_is_an_error():
    with pytest.raises(ValueError, match="gate"):
        helpers.decide("S-1", answers(), helpers.Policy(dict.fromkeys(PROPOSITIONS, 0.5), 1.5))
    with pytest.raises(ValueError, match="misplaced_group threshold"):
        thresholds = {**dict.fromkeys(PROPOSITIONS, 0.5), "misplaced_group": -0.1}
        helpers.decide("S-1", answers(), helpers.Policy(thresholds, 0.5))


def test_the_rule_holds_over_a_grid_of_answers():
    values = [step / 20 for step in range(21)]
    for p_misplaced, p_missing in itertools.product(values, values):
        finding = helpers.decide(
            "grid", answers(misplaced_group=p_misplaced, missing_group=p_missing), POLICY
        )
        confident = all(abs(2 * p - 1) >= 0.6 for p in (p_misplaced, p_missing))
        issues = tuple(
            name
            for name, p in (("misplaced_group", p_misplaced), ("missing_group", p_missing))
            if p >= 0.5
        )
        assert finding.issues == issues
        if not confident:
            assert finding.kind == "review"
        else:
            assert finding.kind == ("non_compliant" if issues else "compliant")


def test_the_confidence_is_the_shared_helpers():
    for p in (0.0, 0.2, 0.5, 0.84, 1.0):
        assert helpers.confidence_of(p) == noul_confidence([p])[0]


def test_the_gate_is_none_when_no_gate_reaches_the_target():
    result = answers(misplaced_group=0.99)
    gold = helpers.gold_label([])  # compliant, so the confident yes is wrong
    thresholds = dict.fromkeys(PROPOSITIONS, 0.5)
    assert helpers.choose_gate([result], [gold], thresholds, target_accuracy=1.0) == (None, 2)
    assert helpers.choose_gate([], [], thresholds, target_accuracy=1.0) == (None, 0)


def test_the_frozen_settings():
    policy = frozen_policy()
    assert policy.thresholds == {"misplaced_group": 0.84, "missing_group": 0.52}
    assert round(policy.gate, 2) == 0.68


def test_queue_reviews_writes_only_the_reviews_of_the_test_split():
    policy = frozen_policy()
    test = findings("test", policy)
    queue = ReviewQueue()
    routed = helpers.queue_reviews(queue, [finding for finding, _gold in test.values()])
    assert routed.review_keys == ("S-2003", "S-2006", "S-2009", "S-2013")
    assert [(item.item, item.reason) for item in queue.pending()] == [
        (
            {"capture": "S-2003", "noul": {"misplaced_group": 0.06, "missing_group": 0.33}},
            "confidence below the threshold",
        ),
        (
            {"capture": "S-2006", "noul": {"misplaced_group": 0.13, "missing_group": 0.58}},
            "confidence below the threshold",
        ),
        (
            {"capture": "S-2009", "noul": {"misplaced_group": 0.52, "missing_group": 0.11}},
            "confidence below the threshold",
        ),
        (
            {"capture": "S-2013", "noul": {"misplaced_group": 0.04, "missing_group": 0.61}},
            "confidence below the threshold",
        ),
    ]


def test_the_fixture_set_covers_every_combination_and_every_decisive_proposition():
    labels = load_labels(RECIPE)
    examples = [e for e in load_inputs(RECIPE) if e.split in ("validation", "test")]
    for split in ("validation", "test"):
        rows = [labels[e.id] for e in examples if e.split == split]
        assert len(Counter(helpers.truth_combination(r) for r in rows)) == 4, split
        for proposition in PROPOSITIONS:
            assert any(r[proposition] for r in rows) and not all(r[proposition] for r in rows)
            assert any(proposition in helpers.decisive_propositions(r) for r in rows), (
                split,
                proposition,
            )


def test_the_named_hard_cases_are_in_both_scored_splits():
    module = generator()
    cosmetic = {name for name, (kind, _slots) in helpers.CHANGES.items() if kind is None}
    for split in ("validation", "test"):
        rows = [row for row in module.ROWS if row[1] == split]
        assert any(row[4] == () for row in rows), split  # a fully compliant shelf
        assert any(set(row[4]) and set(row[4]) <= cosmetic for row in rows), split  # cosmetic only
        both = [row for row in rows if all(helpers.gold_label(row[4]).values())]
        assert both, split  # a misplaced and a missing group at once


def test_stored_answers_are_not_all_right_above_the_frozen_gate():
    # Re-derive the gate on validation with the selection written out, then require a test
    # answer on the wrong side of its business threshold at a confidence at or above the gate:
    # a mistake the gate lets through, which is what evaluating on test exists to catch.
    _examples, val_results, val_golds = all_results("validation")
    thresholds = helpers.choose_thresholds(val_results, val_golds)
    right, confidence = [], []
    for result, gold in zip(val_results, val_golds, strict=True):
        for p in PROPOSITIONS:
            right.append((result[p].noul >= thresholds[p]) == gold[p])
            confidence.append(helpers.confidence_of(result[p].noul))
    gate = select_confidence_threshold(right, confidence, target_accuracy=1.0)

    examples, test_results, test_golds = all_results("test")
    wrong_and_confident = [
        (e.id, p)
        for e, result, gold in zip(examples, test_results, test_golds, strict=True)
        for p in PROPOSITIONS
        if (result[p].noul >= thresholds[p]) != gold[p]
        and helpers.confidence_of(result[p].noul) >= gate
    ]
    assert wrong_and_confident == [("t05", "misplaced_group")]


def test_the_selections_use_the_f1_objective_and_the_target_accuracy():
    threshold_source = inspect.getsource(helpers.choose_thresholds)
    assert 'objective="f1"' in threshold_source
    gate_source = inspect.getsource(helpers.choose_gate)
    assert "target_accuracy=target_accuracy" in gate_source
    assert "min_coverage" not in gate_source
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    source = "".join(cell["source"])
    assert "TARGET_ACCURACY = 1.0" in source
    assert "min_coverage" not in source


def test_the_drawn_quantities_the_notebook_states():
    # Two shelves of four slots, three packages to a slot, and "nudged" moves slot 1-3's
    # packages 6 pixels while they stay inside their 130-pixel slot. Read from the drawing ledger
    # of the generator that wrote the committed pictures.
    module = generator()
    assert len(helpers.PROPOSITIONS) == 2
    assert (helpers.SHELVES, helpers.SLOTS_PER_SHELF, len(helpers.SLOTS)) == (2, 4, 8)
    assert len(helpers.GROUPS) == 8
    plain = module.shelf_photo(bay="a", capture="S-1", stamp="T")
    packages = [name for name in plain.objects if name.startswith("package ")]
    assert len(packages) == 2 * 4 * 3
    nudged = module.shelf_photo(bay="a", capture="S-1", stamp="T", changes=("nudged",))
    moved = [
        nudged.objects[f"package 1-3 {n}"].left - plain.objects[f"package 1-3 {n}"].left
        for n in (1, 2, 3)
    ]
    assert moved == [6, 6, 6]
    slot_left = module.SLOT_X + 2 * module.SLOT_WIDTH
    assert nudged.objects["package 1-3 3"].right <= slot_left + module.SLOT_WIDTH
    changed = module.shelf_photo(bay="a", capture="S-1", stamp="T", changes=("price_changed",))
    assert plain.objects["tag 2-3"].attrs["text"] == "NOTUN 4.20"
    assert changed.objects["tag 2-3"].attrs["text"] == "NOTUN 0.79"
    emptied = module.shelf_photo(bay="a", capture="S-1", stamp="T", changes=("empty_top",))
    assert not [name for name in emptied.objects if name.startswith("package 1-2 ")]
    assert emptied.objects["tag 1-2"].attrs["text"] == plain.objects["tag 1-2"].attrs["text"]


def test_the_next_steps_exercise_lets_the_shadow_through():
    # Next steps: TARGET_ACCURACY 1.0 -> 0.95 lowers the gate from 0.68 to 0.10; three of the
    # four test reviews become findings, and t06 (a shadow read as an empty slot) is delivered
    # as a wrong non-compliant finding.
    strict, loose = frozen_policy(1.0), frozen_policy(0.95)
    assert (round(strict.gate, 2), round(loose.gate, 2)) == (0.68, 0.1)
    test = findings("test", loose)
    reviews = [i for i, (finding, _gold) in test.items() if finding.kind == "review"]
    assert reviews == ["t09"]
    wrong = [
        i
        for i, (finding, gold) in test.items()
        if finding.kind != "review" and not helpers.finding_is_right(finding, gold)
    ]
    assert wrong == ["t05", "t06"]
