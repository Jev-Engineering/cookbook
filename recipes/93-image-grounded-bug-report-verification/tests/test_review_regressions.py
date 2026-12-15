"""Alternate valid synthetic answers must not break displays or selective denominators."""

import json
import math
from pathlib import Path

import pytest

from jev_cookbook import DecisionResult, NoulAnswer, Provenance, load_helpers
from jev_cookbook.evaluation import noul_confidence
from jev_cookbook.fixtures import load_inputs, load_labels
from jev_cookbook.simulation import ActionLog, ReviewQueue

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def mock_result(values):
    return DecisionResult(
        {
            name: NoulAnswer(value, Provenance.synthetic())
            for name, value in zip(helpers.CLAIMS, values, strict=True)
        },
        "synthetic",
    )


@pytest.mark.parametrize("value,reviewed", ((0.5, True), (1.0, False)))
def test_demo_display_reads_complete_sinks_when_either_one_is_empty(value, reviewed):
    queue, annotations = ReviewQueue(), ActionLog()
    demos = [e for e in load_inputs(RECIPE) if e.split == "demo"]
    for e in demos:
        state, _questions, _assets = helpers.build_request(e.fields, RECIPE)
        result = mock_result([value] * len(helpers.CLAIMS))
        routing = helpers.route(e.id, e.fields, result.answers, 0.8, state["screenshot"])
        helpers.dispatch(routing, result, queue, annotations, e.fields)
    records = helpers.simulation_records(queue, annotations)
    assert len(records["reviews"]) == (len(demos) if reviewed else 0)
    assert len(records["annotations"]) == (0 if reviewed else len(demos))
    # This is the same pure JSON display value used by the notebook, without executing a cell.
    displayed = json.loads(json.dumps(records))
    for row in displayed["reviews"]:
        assert row["reason"] == "confidence below the threshold"
        assert set(row["item"]["evidence_links"]) == set(helpers.CLAIMS)
        assert set(row["answer"]["answers"]) == set(helpers.CLAIMS)
    for row in displayed["annotations"]:
        assert row["executed"] is False
        assert row["rule"]
        assert set(row["payload"]["evidence_links"]) == set(helpers.CLAIMS)
        assert set(row["answer"]["answers"]) == set(helpers.CLAIMS)
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text())
    source = "".join(next(c for c in notebook["cells"] if c["id"] == "python-rule")["source"])
    assert "helpers.simulation_records(demo_queue, demo_log)" in source
    assert ".to_dicts()[0]" not in source


@pytest.mark.parametrize(
    "values", ((0.5, 0.5, 0.5, 0.5), (1.0, 1.0, 1.0, 1.0), (0.97, 0.5, 0.03, 0.7))
)
def test_selection_counts_follow_alternate_answers_on_the_same_gold_pool(values):
    examples = [e for e in load_inputs(RECIPE) if e.id in helpers.SELECTION_IDS]
    labels = load_labels(RECIPE)
    results = {e.id: mock_result(values) for e in examples}
    correct, confidence = helpers.claim_pool(examples, labels, results)
    gold = [labels[e.id]["claims"][name] for e in examples for name in helpers.CLAIMS]
    gate = 0.6  # Diagnostic mock policy only; production selection remains unchanged.
    report = helpers.selection_report(correct, confidence, gold, gate)
    expected = [
        (noul_confidence([value])[0] >= gate, (value > 0.5) == labels[e.id]["claims"][name])
        for e in examples
        for name, value in zip(helpers.CLAIMS, values, strict=True)
    ]
    answered = sum(accepted for accepted, _right in expected)
    correct_answered = sum(accepted and right for accepted, right in expected)
    assert json.loads(json.dumps(report))["N_total"] == len(expected)
    assert report["N_total"] == len(expected)
    assert report["N_answered"] == answered
    assert report["N_review"] == len(expected) - answered
    assert report["N_correct_answered"] == correct_answered
    assert report["N_gold_true"] == sum(gold)
    assert report["N_gold_false"] == len(gold) - sum(gold)
    assert report["coverage"] == answered / len(expected)
    if answered:
        assert report["accuracy_among_answered"] == correct_answered / answered
    else:
        assert math.isnan(report["accuracy_among_answered"])
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text())
    source = "".join(
        next(c for c in notebook["cells"] if c["id"] == "evaluation-validation")["source"]
    )
    assert "helpers.selection_report(val_correct, val_certainty, val_gold, threshold)" in source
    assert "json.dumps(val_claims, sort_keys=True)" in source


def original_selection_data():
    examples = [e for e in load_inputs(RECIPE) if e.id in helpers.SELECTION_IDS]
    labels = load_labels(RECIPE)
    results = {
        e.id: mock_result([float(labels[e.id]["claims"][name]) for name in helpers.CLAIMS])
        for e in examples
    }
    return examples, labels, results


def replace_answer(result, name, value):
    return mock_result(
        [value if claim == name else result.answers[claim].noul for claim in helpers.CLAIMS]
    )


def assert_selection_matches_claim_gates(examples, labels, results, threshold):
    correct, confidence = helpers.claim_pool(examples, labels, results)
    gold = [labels[e.id]["claims"][name] for e in examples for name in helpers.CLAIMS]
    summary = helpers.selection_report(correct, confidence, gold, threshold)
    claims = helpers.claim_reports(examples, labels, results, threshold)
    accepted = [
        noul_confidence([p])[0] > 0 and noul_confidence([p])[0] >= threshold
        for e in examples
        for name in helpers.CLAIMS
        for p in [results[e.id].answers[name].noul]
    ]
    answered = sum(accepted)
    right = sum(a and c for a, c in zip(accepted, correct, strict=True))
    assert summary["N_total"] == len(gold) == sum(row["N"] for row in claims.values())
    assert summary["N_answered"] == answered == sum(row["answered"] for row in claims.values())
    assert (
        summary["N_review"] == len(gold) - answered == sum(row["review"] for row in claims.values())
    )
    assert summary["N_correct_answered"] == right
    assert summary["N_gold_true"] == sum(gold)
    assert summary["N_gold_false"] == len(gold) - sum(gold)
    assert summary["coverage"] == answered / len(gold)
    if answered:
        assert summary["accuracy_among_answered"] == right / answered
        assert summary["risk_among_answered"] == 1 - right / answered
    else:
        assert math.isnan(summary["accuracy_among_answered"])
        assert math.isnan(summary["risk_among_answered"])
    return summary


def test_selection_excludes_false_tie_that_previously_selected_zero():
    from jev_cookbook.evaluation import select_confidence_threshold

    examples, labels, results = original_selection_data()
    e, name = next(
        (e, name) for e in examples for name in helpers.CLAIMS if not labels[e.id]["claims"][name]
    )
    results[e.id] = replace_answer(results[e.id], name, 0.5)
    correct, confidence = helpers.claim_pool(examples, labels, results)
    # Counting the false tie makes all 48 original validation claims look correct.
    assert len(correct) == 48 and all(correct)
    assert select_confidence_threshold(correct, confidence, target_accuracy=0.95) == 0.0
    threshold = helpers.select_policy(examples, labels, results)
    assert threshold == 1.0  # Only observed eligible certainty; the tie cannot select zero.
    summary = assert_selection_matches_claim_gates(examples, labels, results, threshold)
    assert summary["N_answered"] == 47
    assert summary["N_review"] == 1
    assert summary["accuracy_among_answered"] >= 0.95
    # An explicit zero gate still cannot answer the tied claim.
    assert_selection_matches_claim_gates(examples, labels, results, 0.0)


@pytest.mark.parametrize("threshold", (0.0, 0.6, 1.0))
def test_selection_summary_matches_mixed_uncertainty_at_every_gate(threshold):
    examples, labels, _results = original_selection_data()
    results = {e.id: mock_result((0.5, 0.7, 0.03, 1.0)) for e in examples}
    assert_selection_matches_claim_gates(examples, labels, results, threshold)
    for e in examples:
        assert helpers.route(e.id, e.fields, results[e.id].answers, threshold, "ref").outcome == (
            helpers.REVIEW
        )


def test_all_tie_selection_fails_explicitly_and_reports_full_review_pool():
    examples, labels, _results = original_selection_data()
    results = {e.id: mock_result([0.5] * len(helpers.CLAIMS)) for e in examples}
    with pytest.raises(ValueError, match="no eligible claims"):
        helpers.select_policy(examples, labels, results)
    for threshold in (0.0, 0.6, 1.0):
        summary = assert_selection_matches_claim_gates(examples, labels, results, threshold)
        assert summary["N_answered"] == 0
        assert summary["N_review"] == summary["N_total"] == 48


def test_zero_derived_certainty_near_half_uses_the_same_review_policy():
    examples, labels, _results = original_selection_data()
    near_half = math.nextafter(0.5, 0.0)
    assert near_half != 0.5
    assert noul_confidence([near_half]) == [0.0]
    results = {e.id: mock_result((near_half, 0.0, 0.0, 1.0)) for e in examples}
    e = next(e for e in examples if e.id == "v01")
    assert helpers.compose(e.fields, (False, False, False, True))[0] == helpers.NOT_SUPPORTED
    assert helpers.route(e.id, e.fields, results[e.id].answers, 0.0, "ref").outcome == (
        helpers.REVIEW
    )
    summary = assert_selection_matches_claim_gates(examples, labels, results, 0.0)
    assert summary["N_review"] == len(examples)
    all_zero = {e.id: mock_result([near_half] * len(helpers.CLAIMS)) for e in examples}
    with pytest.raises(ValueError, match="no eligible claims"):
        helpers.select_policy(examples, labels, all_zero)


def test_ties_cannot_dilute_errors_to_meet_selection_accuracy_target():
    from jev_cookbook.evaluation import select_confidence_threshold

    examples, labels, results = original_selection_data()
    remaining_errors = 2
    for e in examples:
        for name in helpers.CLAIMS:
            if not labels[e.id]["claims"][name]:
                results[e.id] = replace_answer(results[e.id], name, 0.5)
            elif remaining_errors:
                results[e.id] = replace_answer(results[e.id], name, 0.25)
                remaining_errors -= 1
    correct, confidence = helpers.claim_pool(examples, labels, results)
    assert select_confidence_threshold(correct, confidence, target_accuracy=0.95) == 0.0
    threshold = helpers.select_policy(examples, labels, results)
    summary = assert_selection_matches_claim_gates(examples, labels, results, threshold)
    assert threshold == 1.0
    assert summary["N_answered"] == 31
    assert summary["N_review"] == 17  # 15 ties and two non-tied low-certainty errors.
    assert summary["accuracy_among_answered"] >= 0.95
