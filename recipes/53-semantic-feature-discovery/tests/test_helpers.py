"""Actual budget, split-isolation, frozen-policy and factorial-coverage regressions."""

import inspect
import itertools
import json
import shutil
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from jev_cookbook import NoulAnswer, Provenance, get_backend, load_helpers, replay_key
from jev_cookbook.evaluation import noul_confidence
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def prepared():
    reader = helpers.SplitReader(RECIPE)
    definitions = helpers.candidate_definitions()
    backend = get_backend(fixtures=responses_path(RECIPE))
    train = reader.read("train", backend, definitions)
    validation = reader.read("validation", backend, definitions)
    frozen = helpers.freeze_study(train, validation, definitions)
    return reader, definitions, backend, train, validation, frozen


def evaluated():
    reader, definitions, backend, train, validation, frozen = prepared()
    reader.release(frozen)
    test = reader.read("test", backend, definitions, frozen=frozen)
    metrics, predictions = helpers.evaluate_frozen(frozen, test)
    return reader, train, validation, frozen, test, metrics, predictions


def test_replay_keys_follow_the_supplied_questions():
    questions = helpers.build_questions()
    for example in load_inputs(RECIPE):
        assert example.replay_keys == (replay_key(helpers.build_state(example.fields), questions),)
        assert example.fields["candidate_features"] == helpers.candidate_definitions()
    assert tuple(questions) == (*helpers.FEATURE35, "detail")
    assert set(helpers.build_state(load_inputs(RECIPE)[0].fields)) == {"text"}


def test_validation_budget_reserves_before_scoring_and_cannot_overspend():
    for maximum in range(18):
        budget = helpers.ValidationBudget(maximum)
        invoked = []
        for _ in range(maximum):
            budget.evaluate(
                "adversarial", ("all",), lambda invoked=invoked: invoked.append(True) or 1.0
            )
        for _ in range(3):
            with pytest.raises(RuntimeError, match="exhausted"):
                budget.evaluate(
                    "adversarial", ("all",), lambda invoked=invoked: invoked.append(True) or 0.0
                )
        assert len(invoked) == budget.spent == len(budget.ledger) == maximum
    budget = helpers.ValidationBudget(1)
    with pytest.raises(ZeroDivisionError):
        budget.evaluate("failure", ("x",), lambda: 1 / 0)
    assert budget.spent == 1 and budget.ledger[0].value is None
    with pytest.raises(RuntimeError, match="exhausted"):
        budget.evaluate("retry", ("x",), lambda: 1.0)


def test_real_search_fails_closed_with_insufficient_budget():
    _reader, definitions, _backend, train, validation, frozen = prepared()
    assert frozen.budget_spent == frozen.budget_maximum == 16
    assert [t.stage for t in frozen.ledger].count("classifier_accuracy") == 9
    for maximum in (0, 5, 6, 7, 15):
        with pytest.raises(RuntimeError, match="budget exhausted"):
            helpers.freeze_study(train, validation, definitions, maximum=maximum)


def test_classifier_reservation_precedes_fits_and_recipe35_fit_is_reused(monkeypatch):
    _reader, definitions, _backend, train, validation, _frozen = prepared()
    original = helpers.fit_classifier
    fits = []

    def fit_spy(*args, **kwargs):
        model = original(*args, **kwargs)
        fits.append(model)
        return model

    monkeypatch.setattr(helpers, "fit_classifier", fit_spy)
    for maximum, expected in ((7, 0), (15, 8), (16, 9)):
        fits.clear()
        if maximum < 16:
            with pytest.raises(RuntimeError, match="budget exhausted"):
                helpers.freeze_study(train, validation, definitions, maximum=maximum)
        else:
            frozen = helpers.freeze_study(train, validation, definitions, maximum=maximum)
            assert frozen.recipe35 is next(m for m in fits if m.features == helpers.FEATURE35)
        assert len(fits) == expected


def test_failed_candidate_fit_consumes_reserved_unit_and_cannot_retry(monkeypatch):
    _reader, definitions, _backend, train, validation, _frozen = prepared()
    original_budget = helpers.ValidationBudget
    budgets, fits = [], []

    def capture_budget(maximum):
        budget = original_budget(maximum)
        budgets.append(budget)
        return budget

    def failing_fit(*args, **kwargs):
        fits.append(True)
        raise RuntimeError("injected fitting failure")

    monkeypatch.setattr(helpers, "ValidationBudget", capture_budget)
    monkeypatch.setattr(helpers, "fit_classifier", failing_fit)
    with pytest.raises(RuntimeError, match="injected fitting failure"):
        helpers.freeze_study(train, validation, definitions, maximum=8)
    budget = budgets[0]
    assert len(fits) == 1 and budget.spent == 8 and len(budget.ledger) == 8
    assert budget.ledger[-1].stage == "classifier_accuracy"
    assert budget.ledger[-1].value is None
    with pytest.raises(RuntimeError, match="budget exhausted"):
        budget.evaluate("classifier_accuracy", (), failing_fit)
    assert len(fits) == 1 and budget.spent == 8


def test_test_is_unread_until_release_and_can_be_read_only_once(monkeypatch):
    reader, definitions, backend, _train, _validation, frozen = prepared()
    original = reader._read_span
    reads = []

    def read_spy(split, filename):
        reads.append((split, filename))
        return original(split, filename)

    monkeypatch.setattr(reader, "_read_span", read_spy)
    assert reader.accesses == ["train", "validation"]
    with pytest.raises(RuntimeError, match="requires"):
        reader.read("test", backend, definitions)
    with pytest.raises(RuntimeError, match="requires"):
        reader.read("test", backend, definitions, frozen=frozen)
    assert reads == []
    reader.release(frozen)
    with pytest.raises(RuntimeError, match="requires"):
        reader.read("test", backend, definitions, frozen=replace(frozen, seed=99))
    assert reads == []
    test = reader.read("test", backend, definitions, frozen=frozen)
    assert reads == [("test", "inputs.jsonl"), ("test", "labels.jsonl")]
    assert len(test) == 64
    with pytest.raises(RuntimeError, match="already"):
        reader.read("test", backend, definitions, frozen=frozen)
    with pytest.raises(RuntimeError, match="fresh"):
        reader.release(frozen)


def test_fits_reject_validation_and_test_rows():
    _reader, train, validation, frozen, test, _metrics, _predictions = evaluated()
    for forbidden in (validation, test, (*train, test[0])):
        with pytest.raises(ValueError, match="train"):
            helpers.fit_classifier(
                forbidden,
                frozen.thresholds,
                helpers.FEATURE35,
                score_cut=frozen.score_cut,
                alpha=frozen.alpha,
            )
    definitions = helpers.candidate_definitions()
    with pytest.raises(ValueError, match="validation"):
        helpers.freeze_study(train, test, definitions)
    with pytest.raises(ValueError, match="train"):
        helpers.freeze_study(test, validation, definitions)


def test_corrupt_heldout_bytes_do_not_reach_selection_and_fail_only_after_freeze(tmp_path):
    copied = tmp_path / "recipe53"
    copied.mkdir()
    shutil.copytree(RECIPE / "fixtures", copied / "fixtures")
    shutil.copyfile(RECIPE / "split_index.json", copied / "split_index.json")
    reader = helpers.SplitReader(copied)
    # This is a real invalid JSON byte in the test label span. A loader that scans
    # all labels before choosing a policy would fail while preparing validation.
    span = reader.index["test"]["labels.jsonl"]
    with (copied / "fixtures/labels.jsonl").open("r+b") as stream:
        stream.seek(span["start"])
        stream.write(b"!")
    definitions = helpers.candidate_definitions()
    backend = get_backend(fixtures=responses_path(copied))
    train = reader.read("train", backend, definitions)
    validation = reader.read("validation", backend, definitions)
    frozen = helpers.freeze_study(train, validation, definitions)
    assert frozen == prepared()[-1]
    assert reader.accesses == ["train", "validation"]
    reader.release(frozen)
    with pytest.raises(ValueError, match="hash differs"):
        reader.read("test", backend, definitions, frozen=frozen)
    with pytest.raises(RuntimeError, match="already"):
        reader.read("test", backend, definitions, frozen=frozen)


def test_frozen_study_and_heldout_predictions_reproduce():
    first = evaluated()
    second = evaluated()
    assert first[3] == second[3]
    assert first[3].digest() == second[3].digest()
    assert first[5:] == second[5:]
    assert first[3].selected.features == (*helpers.FEATURE35, "detail")
    with pytest.raises(FrozenInstanceError):
        first[3].seed = 12
    assert first[0].accesses == ["train", "validation", "test"]


def test_score_cutoff_is_frozen_and_module_changes_cannot_drift_policy(monkeypatch):
    _reader, train, validation, frozen, test, metrics, predictions = evaluated()
    digest = frozen.digest()
    witnesses = helpers.sensitivity_witnesses(frozen, test)
    vectors = [helpers.vector(row, frozen.thresholds, frozen.score_cut) for row in test]
    assert frozen.score_cut == 1.0 and frozen.alpha == 1.0
    monkeypatch.setattr(helpers, "SCORE_CUT", 1.9)
    monkeypatch.setattr(helpers, "ALPHA", 2.0)
    assert helpers.evaluate_frozen(frozen, test) == (metrics, predictions)
    assert helpers.sensitivity_witnesses(frozen, test) == witnesses
    assert [helpers.vector(row, frozen.thresholds, frozen.score_cut) for row in test] == vectors
    assert frozen.digest() == digest
    updated = helpers.freeze_study(train, validation, helpers.candidate_definitions())
    assert updated.score_cut == 1.9 and updated.alpha == 2.0
    assert updated.digest() != digest
    assert any(
        helpers.vector(row, updated.thresholds, updated.score_cut)[-1] != old[-1]
        for row, old in zip(test, vectors, strict=True)
    )
    assert helpers.evaluate_frozen(frozen, test) == (metrics, predictions)


def test_no_candidate_can_be_added_by_a_response():
    _reader, _train, validation, frozen, _test, _metrics, _predictions = evaluated()
    answers = dict(validation[0].answers)
    answers["invented_feature"] = NoulAnswer(1.0, Provenance.synthetic())
    with pytest.raises(ValueError, match="exactly"):
        helpers.vector(replace(validation[0], answers=answers), frozen.thresholds, frozen.score_cut)
    definitions = dict(helpers.candidate_definitions())
    definitions["invented_feature"] = {"type": "noul", "instructions": "An invented statement."}
    with pytest.raises(ValueError, match="universe"):
        helpers.build_questions(definitions)
    for subset in helpers.candidate_schedule(helpers.SEED):
        assert set(subset) <= {*helpers.FEATURE35, "detail"}


def test_all_admissible_noul_truth_combinations_and_both_gold_values_per_scored_split():
    labels = load_labels(RECIPE)
    universe = set(itertools.product((False, True), repeat=6))
    for split in ("validation", "test"):
        rows = [e for e in load_inputs(RECIPE) if e.split == split]
        assert len(rows) == 64
        combinations = {tuple(labels[e.id]["features"][f] for f in helpers.FEATURE35) for e in rows}
        assert combinations == universe
        for feature in helpers.FEATURE35:
            assert {labels[e.id]["features"][feature] for e in rows} == {False, True}
    assert helpers.SplitReader(RECIPE).counts() == {"train": 128, "validation": 64, "test": 64}


def downstream_records(rows):
    """Complete observations without identifiers, ordering or cosmetic text wrappers."""
    return Counter(
        json.dumps(
            {
                "response": row.answers.to_dict(),
                "gold": row.gold,
            },
            sort_keys=True,
        )
        for row in rows
    )


def normalized_bodies(rows):
    """Remove the first sentence, whitespace and case, matching the cosmetic clone defect."""
    return {" ".join(row.fields["text"].split(". ", 1)[-1].casefold().split()) for row in rows}


def assert_distinct_scored_observations(validation, test):
    assert downstream_records(validation) != downstream_records(test), "complete records reused"
    assert not (downstream_records(validation) & downstream_records(test)), (
        "complete records reused"
    )
    assert normalized_bodies(validation).isdisjoint(normalized_bodies(test)), (
        "normalized text clone"
    )


def test_scored_splits_do_not_reuse_complete_records_or_normalized_text_clones():
    _reader, train, validation, _frozen, test, _metrics, _predictions = evaluated()
    for left, right in itertools.combinations((train, validation, test), 2):
        assert_distinct_scored_observations(left, right)
    # All truth patterns must repeat; whole observations must not. Reordering and
    # changing identifiers cannot repair a repeated multiset of complete records.
    cloned_records = tuple(
        replace(row, answers=old.answers, gold=old.gold)
        for row, old in zip(test, reversed(validation), strict=True)
    )
    with pytest.raises(AssertionError, match="complete records reused"):
        assert_distinct_scored_observations(validation, cloned_records)
    # Keep the independently authored test answers/gold but duplicate a body after
    # a new first sentence: the separate text-clone regression must still reject it.
    cloned_text = tuple(
        replace(
            row,
            fields={
                **row.fields,
                "text": "Another invented opening. " + old.fields["text"].split(". ", 1)[-1],
            },
        )
        for row, old in zip(test, reversed(validation), strict=True)
    )
    with pytest.raises(AssertionError, match="normalized text clone"):
        assert_distinct_scored_observations(validation, cloned_text)


def test_partial_record_and_text_reuse_is_rejected_for_every_split_pair():
    _reader, train, validation, _frozen, test, _metrics, _predictions = evaluated()
    for left, right in itertools.combinations((train, validation, test), 2):
        partial = (replace(right[0], answers=left[-1].answers, gold=left[-1].gold), *right[1:])
        with pytest.raises(AssertionError, match="complete records reused"):
            assert_distinct_scored_observations(left, partial)
        text = "Another context. " + left[-1].fields["text"].split(". ", 1)[-1]
        partial = (replace(right[0], fields={**right[0].fields, "text": text}), *right[1:])
        with pytest.raises(AssertionError, match="normalized text clone"):
            assert_distinct_scored_observations(left, partial)


def test_split_specific_error_detail_and_target_exception_controls():
    _reader, _train, validation, frozen, test, _metrics, _predictions = evaluated()
    expected_wrong = {
        "validation": ({0}, {4, 62}, {2}, {3}, {4}, {5}),
        "test": ({7, 12}, {18}, {25}, {34}, {45}, {52}),
    }
    for split, rows, exceptions, score_errors in (
        ("validation", validation, {63}, {61}),
        ("test", test, {10, 37, 58}, {6, 11}),
    ):
        targets, scores = set(), set()
        wrong = [set() for _ in helpers.FEATURE35]
        for row in rows:
            mask = int(row.ident[1:3])
            bits = tuple(row.gold["features"][name] for name in helpers.FEATURE35)
            detail = bool(mask % 2) if split == "validation" else (bool(mask & 2) != bool(mask & 8))
            assert row.gold["detail"] == (2 if detail else 0)
            if row.gold["follow_up"] != (sum(bits) + int(detail) >= 4):
                targets.add(mask)
            guessed = helpers.vector(row, frozen.thresholds, frozen.score_cut)
            for j, bit in enumerate(bits):
                if guessed[j] != bit:
                    wrong[j].add(mask)
            if guessed[-1] != detail:
                scores.add(mask)
        assert tuple(wrong) == expected_wrong[split]
        assert targets == exceptions
        assert scores == score_errors


def test_each_noul_changes_the_frozen_selected_classifier_on_an_identified_row():
    _reader, _train, validation, frozen, test, _metrics, _predictions = evaluated()
    for rows in (validation, test):
        witnesses = helpers.sensitivity_witnesses(frozen, rows)
        assert set(witnesses) == set(helpers.FEATURE35)
        for name, witness in witnesses.items():
            assert witness["id"] in {r.ident for r in rows}
            changed = [
                i
                for i, (a, b) in enumerate(
                    zip(witness["bits"], witness["flipped_bits"], strict=True)
                )
                if a != b
            ]
            assert changed == [helpers.FEATURE35.index(name)]
            assert helpers.predict(frozen.selected, witness["bits"]) == witness["before"]
            assert helpers.predict(frozen.selected, witness["flipped_bits"]) == witness["after"]
            assert witness["before"] != witness["after"]
    # Negative control: a dropped Noul cannot have a witness. The main assertion
    # above would fail rather than crediting a changed feature vector as an outcome.
    without = replace(frozen, selected=frozen.recipe35)
    assert "detail" not in without.selected.features
    dropped = replace(
        frozen.selected,
        features=frozen.selected.features[1:],
        likelihoods=tuple(p[1:] for p in frozen.selected.likelihoods),
    )
    assert helpers.FEATURE35[0] not in helpers.sensitivity_witnesses(
        replace(frozen, selected=dropped), test
    )


def test_same_data_baselines_are_meaningful_and_have_literal_predictions():
    _reader, train, _validation, frozen, test, metrics, predictions = evaluated()
    assert frozen.recipe35.features == helpers.FEATURE35
    assert frozen.majority is True
    assert sum(r.gold["follow_up"] for r in train) == 64
    assert predictions["majority"] == [True] * 64
    # Plain Python classifier has no dependency on an estimator library version.
    assert 0 < metrics["majority"] < metrics["recipe35"] < metrics["selected"] < 1
    differing = [i for i in range(64) if predictions["selected"][i] != predictions["recipe35"][i]]
    assert differing
    assert sum(predictions["selected"][i] == test[i].gold["follow_up"] for i in differing) > sum(
        predictions["recipe35"][i] == test[i].gold["follow_up"] for i in differing
    )
    # Mutating held-out gold can change reporting but cannot change a frozen model.
    digest = frozen.digest()
    alternate = tuple(
        replace(r, gold={**r.gold, "follow_up": not r.gold["follow_up"]}) for r in test
    )
    other, other_predictions = helpers.evaluate_frozen(frozen, alternate)
    assert other_predictions == predictions and frozen.digest() == digest
    assert other["selected"] != metrics["selected"]


def test_stored_answers_are_not_all_right_above_the_frozen_gate():
    _reader, _train, validation, frozen, test, _metrics, _predictions = evaluated()
    correct, confidence = [], []
    for row in validation:
        for name, bit in zip(
            helpers.FEATURE35,
            helpers.vector(row, frozen.thresholds, frozen.score_cut)[:-1],
            strict=True,
        ):
            correct.append(bit == row.gold["features"][name])
            confidence.append(noul_confidence([row.answers[name].noul])[0])
    gate = helpers.select_diagnostic_gate(correct, confidence)
    assert gate == frozen.diagnostic_gate
    found = []
    for row in test:
        for name, bit in zip(
            helpers.FEATURE35,
            helpers.vector(row, frozen.thresholds, frozen.score_cut)[:-1],
            strict=True,
        ):
            answer = row.answers[name]
            if bit != row.gold["features"][name] and noul_confidence([answer.noul])[0] >= gate:
                found.append(name)
    assert set(found) == set(helpers.FEATURE35)


def test_threshold_objectives_are_pinned_to_the_committed_helpers_source():
    source = inspect.getsource(helpers.select_feature_threshold)
    assert 'objective="f1"' in source
    source = inspect.getsource(helpers.select_diagnostic_gate)
    assert "min_coverage=0.8" in source


def test_diagnostic_review_does_not_change_classifier_features():
    _reader, _train, validation, frozen, _test, _metrics, _predictions = evaluated()
    reviews = []
    for row in validation:
        before = helpers.vector(row, frozen.thresholds, frozen.score_cut)
        for name in helpers.FEATURE35:
            outcome, reason = helpers.confidence_outcome(
                row.answers[name].noul, frozen.diagnostic_gate
            )
            if outcome == "review":
                assert reason == "confidence below the threshold"
                reviews.append((row.ident, name))
        assert helpers.vector(row, frozen.thresholds, frozen.score_cut) == before
    assert reviews
    for probability in (0, 0.1, 0.5, 0.9, 1):
        for gate in (0, 0.4, 0.8, 1):
            assert (helpers.confidence_outcome(probability, gate)[0] == "review") == (
                noul_confidence([probability])[0] < gate
            )
    for threshold in frozen.thresholds:
        above = below = 0
        for step in range(401):
            p = step / 400
            changed = (
                helpers.confidence_outcome(p, frozen.diagnostic_gate)[0]
                != helpers.confidence_outcome(p, 0.0)[0]
            )
            above += int(changed and p >= threshold)
            below += int(changed and p < threshold)
        assert above == 0 and below > 0


def test_the_committed_notebook_freezes_before_it_requests_test():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    sources = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    freeze = next(i for i, s in enumerate(sources) if "helpers.freeze_study(" in s)
    test = next(i for i, s in enumerate(sources) if 'reader.read("test"' in s)
    assert freeze < test
    assert sum('reader.read("test"' in s for s in sources) == 1
