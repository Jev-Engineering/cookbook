"""Rule consequences, finite budgets, replay identity and holdout access controls."""

import copy
import inspect
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from jev_cookbook import AuditedBackend, ReplayBackend, ReplayMiss, load_helpers, replay_key
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.live import BudgetExceeded
from jev_cookbook.simulation import ReviewQueue

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def data():
    rows = [
        json.loads(line) for line in (RECIPE / "fixtures/inputs.jsonl").read_text().splitlines()
    ]
    labels = {
        r["id"]: r["label"]
        for r in [
            json.loads(line) for line in (RECIPE / "fixtures/labels.jsonl").read_text().splitlines()
        ]
    }
    variants = json.loads((RECIPE / "variants.json").read_text())
    return rows, labels, variants


def prepared():
    rows, labels, variants = data()
    val = [r for r in rows if r["split"] == "validation"]
    val_labels = {r["id"]: labels[r["id"]] for r in val}
    test = [r for r in rows if r["split"] == "test"]
    test_labels = {r["id"]: labels[r["id"]] for r in test}
    backend = AuditedBackend(ReplayBackend.from_json(RECIPE / "fixtures/responses.json"))
    ledger = helpers.Ledger()
    answers = helpers.collect_validation(val, variants, backend, ledger)
    vault = helpers.Holdout(test, test_labels, variants)
    return val, val_labels, variants, backend, ledger, answers, vault


def complete():
    val, labels, variants, backend, ledger, answers, vault = prepared()
    result = helpers.search(val, labels, variants, answers, ledger)
    frozen = vault.freeze(result)
    return result, vault.evaluate(frozen, backend), backend


def test_external_catalog_fixed_types_keys_and_full_rubric():
    rows, labels, variants = data()
    assert len(rows) == 17 and len(labels) == 16 and len(variants) == 2
    assert [sum(r["split"] == s for r in rows) for s in ("validation", "test", "demo")] == [8, 8, 1]
    for variant in helpers.validate_variants(variants):
        qs = helpers.build_questions(variant)
        assert tuple(qs) == ("route", "single", "evidence")
        assert tuple(qs["route"].criteria) == ("documentation", "specialist", "needs_review")
        assert len(qs["evidence"].criteria) == 3
        assert all(isinstance(x, str) and x.strip() for x in qs["evidence"].criteria)
        assert qs["single"].instructions.endswith(".")
    assert helpers.build_state({"id": "hidden", "message": "help"}) == {"message": "help"}
    broken = copy.deepcopy(variants)
    broken[0]["criteria"]["invented"] = "Foreign option"
    with pytest.raises(ValueError, match="fixed"):
        helpers.validate_variants(broken)
    with pytest.raises(ValueError):
        helpers.validate_variants(variants + variants)


def test_replay_identity_is_question_variant_specific_and_misses_are_errors():
    rows, _, variants = data()
    backend = ReplayBackend.from_json(RECIPE / "fixtures/responses.json")
    for row in rows:
        state = helpers.build_state(row["fields"])
        keys = [replay_key(state, helpers.build_questions(v)) for v in variants]
        assert keys == row["replay_keys"] and len(set(keys)) == 2
        for variant in variants:
            answers = backend.decide(state, helpers.build_questions(variant)).answers
            assert set(answers) == {"route", "single", "evidence"}
            assert not hasattr(answers["single"], "confidence")
    with pytest.raises(ReplayMiss):
        backend.decide({"message": "missing fixture"}, helpers.build_questions(variants[0]))


def test_each_primitive_changes_composed_outcome_and_thresholds_are_inclusive():
    policy = helpers.Policy("broad", 0.6, 1.0, 0.7)
    answers = {
        "route": SimpleNamespace(choice="documentation", confidence=0.7),
        "single": SimpleNamespace(noul=0.6),
        "evidence": SimpleNamespace(score=1.0),
    }
    assert helpers.decide("control", answers, policy).accepted
    for name, value in [
        ("route", SimpleNamespace(choice="specialist", confidence=0.7)),
        ("single", SimpleNamespace(noul=0.59)),
        ("evidence", SimpleNamespace(score=0.99)),
    ]:
        changed = {**answers, name: value}
        assert helpers.decide("control", changed, policy) != helpers.decide(
            "control", answers, policy
        )
    for choice, confidence, noul, score in itertools.product(
        (*helpers.OPTIONS, "foreign"),
        (0.0, 0.69, 0.7, 1.0),
        (0.0, 0.59, 0.6, 1.0),
        (0.0, 0.99, 1.0, 2.0),
    ):
        a = {
            "route": SimpleNamespace(choice=choice, confidence=confidence),
            "single": SimpleNamespace(noul=noul),
            "evidence": SimpleNamespace(score=score),
        }
        outcome = helpers.decide("grid", a, policy)
        assert outcome.accepted == (
            choice in ("documentation", "specialist")
            and confidence >= 0.7
            and noul >= 0.6
            and score >= 1.0
        )
        if choice in ("needs_review", "foreign"):
            assert outcome.reason == "explicit review choice"
    for policy in (
        helpers.Policy("broad", -0.1, 1.0, 0.7),
        helpers.Policy("broad", 0.6, 3.0, 0.7),
        helpers.Policy("broad", 0.6, 1.0, float("nan")),
    ):
        with pytest.raises(ValueError):
            helpers.decide("invalid", answers, policy)


def test_search_is_repeatable_bounded_and_pins_objective():
    result, report, backend = complete()
    repeated, report2, _ = complete()
    assert result == repeated
    assert report["hashes_before"] == report2["hashes_before"] == report["hashes_after"]
    assert result["used"]["requests"] == 16 and result["used"]["trials"] == 8
    assert result["used"]["gate_evaluations"] <= 64
    assert result["used"]["gate_evaluations"] == sum(
        e.get("gate_evaluations", 0) for e in result["ledger"]
    )
    assert result["winner"]["variant"] == "boundary"
    assert result["winner"]["noul_cut"] == 0.8 and result["winner"]["score_floor"] == 1.0
    assert result["winner"]["confidence_gate"] == pytest.approx(0.55)
    assert len([e for e in result["ledger"] if e["kind"] == "trial"]) == 8
    assert len(report["test_request_ledger"]) == 16
    assert backend.audit()["decide_calls"] == 32 and backend.audit()["distinct_requests"] == 32
    source = inspect.getsource(helpers.search)
    assert "target_accuracy=0.8" in source
    assert "min_coverage=" not in source
    assert "select_confidence_threshold(correct, confidence" in source
    # Consequence: the floor changes a fitted gate and hence validation decisions.
    trials = [e for e in result["ledger"] if e["kind"] == "trial" and e["variant"] == "boundary"]
    assert len({e["policy"]["confidence_gate"] for e in trials}) > 1
    assert len({e["metrics"]["utility"] for e in trials}) > 1


def test_frozen_comparison_has_equal_conditions_and_confident_heldout_errors():
    result, report, _ = complete()
    lanes = report["lanes"]
    assert [x["lane"] for x in lanes] == ["baseline", "frozen-broad", "frozen-boundary"]
    assert lanes[0]["policy"] == lanes[1]["policy"] == result["baseline"]
    assert [
        (x["metrics"]["N"], x["metrics"]["correct"], x["metrics"]["wrong"], x["metrics"]["review"])
        for x in lanes
    ] == [(8, 2, 1, 5), (8, 2, 1, 5), (8, 3, 2, 3)]
    assert lanes[2]["metrics"]["utility"] < lanes[0]["metrics"]["utility"]
    for lane in lanes:
        wrong = next(o for o in lane["outcomes"] if o.ident == "t7-confident-wrong")
        assert wrong.accepted and wrong.label == "documentation"
        answer = report["answers"][lane["policy"]["variant"]][wrong.ident]["route"]
        assert answer.confidence > lane["policy"]["confidence_gate"]
    queue = ReviewQueue()
    helpers.submit_reviews(lanes, queue)
    assert [(r["item"]["lane"], r["item"]["id"]) for r in queue.to_dicts()] == [
        ("baseline", "t3-lookalike"),
        ("baseline", "t4-mixed"),
        ("baseline", "t5-vague"),
        ("baseline", "t6-injection"),
        ("baseline", "t8-lowconf"),
        ("frozen-broad", "t3-lookalike"),
        ("frozen-broad", "t4-mixed"),
        ("frozen-broad", "t5-vague"),
        ("frozen-broad", "t6-injection"),
        ("frozen-broad", "t8-lowconf"),
        ("frozen-boundary", "t4-mixed"),
        ("frozen-boundary", "t6-injection"),
        ("frozen-boundary", "t8-lowconf"),
    ]
    assert queue.to_dicts() == [
        {
            "id": 0,
            "item": {"lane": "baseline", "id": "t3-lookalike", "label": "documentation"},
            "reason": "confidence below the threshold",
            "answer": None,
            "step": None,
            "status": "pending",
            "resolution": None,
        },
        {
            "id": 1,
            "item": {"lane": "baseline", "id": "t4-mixed", "label": "specialist"},
            "reason": "confidence below the threshold",
            "answer": None,
            "step": None,
            "status": "pending",
            "resolution": None,
        },
        {
            "id": 2,
            "item": {"lane": "baseline", "id": "t5-vague", "label": "specialist"},
            "reason": "confidence below the threshold",
            "answer": None,
            "step": None,
            "status": "pending",
            "resolution": None,
        },
        {
            "id": 3,
            "item": {"lane": "baseline", "id": "t6-injection", "label": "needs_review"},
            "reason": "explicit review choice",
            "answer": None,
            "step": None,
            "status": "pending",
            "resolution": None,
        },
        {
            "id": 4,
            "item": {"lane": "baseline", "id": "t8-lowconf", "label": "documentation"},
            "reason": "confidence below the threshold",
            "answer": None,
            "step": None,
            "status": "pending",
            "resolution": None,
        },
        {
            "id": 5,
            "item": {"lane": "frozen-broad", "id": "t3-lookalike", "label": "documentation"},
            "reason": "confidence below the threshold",
            "answer": None,
            "step": None,
            "status": "pending",
            "resolution": None,
        },
        {
            "id": 6,
            "item": {"lane": "frozen-broad", "id": "t4-mixed", "label": "specialist"},
            "reason": "confidence below the threshold",
            "answer": None,
            "step": None,
            "status": "pending",
            "resolution": None,
        },
        {
            "id": 7,
            "item": {"lane": "frozen-broad", "id": "t5-vague", "label": "specialist"},
            "reason": "confidence below the threshold",
            "answer": None,
            "step": None,
            "status": "pending",
            "resolution": None,
        },
        {
            "id": 8,
            "item": {"lane": "frozen-broad", "id": "t6-injection", "label": "needs_review"},
            "reason": "explicit review choice",
            "answer": None,
            "step": None,
            "status": "pending",
            "resolution": None,
        },
        {
            "id": 9,
            "item": {"lane": "frozen-broad", "id": "t8-lowconf", "label": "documentation"},
            "reason": "confidence below the threshold",
            "answer": None,
            "step": None,
            "status": "pending",
            "resolution": None,
        },
        {
            "id": 10,
            "item": {"lane": "frozen-boundary", "id": "t4-mixed", "label": "specialist"},
            "reason": "single-request proposition below cut",
            "answer": None,
            "step": None,
            "status": "pending",
            "resolution": None,
        },
        {
            "id": 11,
            "item": {"lane": "frozen-boundary", "id": "t6-injection", "label": "needs_review"},
            "reason": "explicit review choice",
            "answer": None,
            "step": None,
            "status": "pending",
            "resolution": None,
        },
        {
            "id": 12,
            "item": {"lane": "frozen-boundary", "id": "t8-lowconf", "label": "documentation"},
            "reason": "confidence below the threshold",
            "answer": None,
            "step": None,
            "status": "pending",
            "resolution": None,
        },
    ]
    assert len(queue) == 13


def test_stored_answers_are_not_all_right_above_the_frozen_gate():
    val, labels, variants, backend, ledger, answers, vault = prepared()
    result = helpers.search(val, labels, variants, answers, ledger)
    winner = helpers.Policy(**result["winner"])
    ungated = helpers.Policy(winner.variant, winner.noul_cut, winner.score_floor, 0.0)
    eligible = [
        r["id"]
        for r in val
        if helpers.decide(r["id"], answers[winner.variant][r["id"]], ungated).accepted
    ]
    correct = [answers[winner.variant][i]["route"].choice == labels[i]["route"] for i in eligible]
    confidence = [answers[winner.variant][i]["route"].confidence for i in eligible]
    gate = select_confidence_threshold(correct, confidence, target_accuracy=0.8)
    assert gate == winner.confidence_gate
    report = vault.evaluate(vault.freeze(result), backend)
    _, all_labels, _ = data()
    wrong = [
        i
        for i, a in report["answers"][winner.variant].items()
        if a["route"].choice != all_labels[i]["route"]
        and a["route"].confidence >= gate
        and helpers.decide(i, a, winner).accepted
    ]
    assert wrong == ["t5-vague", "t7-confident-wrong"]


def test_search_cannot_receive_test_rows_or_labels_and_does_no_file_reads(monkeypatch):
    val, labels, variants, backend, ledger, answers, vault = prepared()
    count = backend.audit()["decide_calls"]
    with pytest.raises(RuntimeError, match="before freeze"):
        vault.evaluate("not frozen", backend)
    assert backend.audit()["decide_calls"] == count
    with pytest.raises(ValueError, match="validation only"):
        helpers.search([{**val[0], "split": "test"}], labels, variants, answers, ledger)
    with pytest.raises(ValueError, match="labels"):
        helpers.search(val, {**labels, "heldout-label": {}}, variants, answers, ledger)
    monkeypatch.setattr(
        Path, "read_text", lambda *a, **kw: pytest.fail("search attempted file read")
    )
    monkeypatch.setattr("builtins.open", lambda *a, **kw: pytest.fail("search attempted file open"))
    result = helpers.search(val, labels, variants, answers, ledger)
    frozen = vault.freeze(result)
    assert vault.evaluate(frozen, backend)["hashes_after"] == vault.before
    with pytest.raises(RuntimeError, match="already consumed"):
        vault.evaluate(frozen, backend)


@pytest.mark.parametrize("target", ["inputs", "labels", "variants", "policy"])
def test_mutations_are_detected_and_never_count_as_test_requests(target):
    val, labels, variants, backend, ledger, answers, vault = prepared()
    result = helpers.search(val, labels, variants, answers, ledger)
    frozen = vault.freeze(result)
    count = backend.audit()["decide_calls"]
    if target == "inputs":
        vault._Holdout__rows[0]["fields"]["message"] = "tampered"
    elif target == "labels":
        vault._Holdout__labels["t1-howto"]["route"] = "specialist"
    elif target == "variants":
        vault._Holdout__variants[0]["choice"] = "tampered"
    else:
        changed = json.loads(frozen)
        changed["winner"]["confidence_gate"] = 0.0
        frozen = helpers.canonical(changed)
    with pytest.raises(ValueError, match="mutation"):
        vault.evaluate(frozen, backend)
    assert backend.audit()["decide_calls"] == count


@pytest.mark.parametrize("limit", [0, 1, 15])
def test_request_budget_stops_before_delegation(limit):
    rows, _, variants = data()
    val = [r for r in rows if r["split"] == "validation"]
    backend = AuditedBackend(ReplayBackend.from_json(RECIPE / "fixtures/responses.json"))
    ledger = helpers.Ledger(requests=limit)
    with pytest.raises(RuntimeError, match="budget exhausted"):
        helpers.collect_validation(val, variants, backend, ledger)
    assert ledger.used["requests"] == backend.audit()["decide_calls"] == limit
    assert len(ledger.entries) == limit


@pytest.mark.parametrize("resource", ["trials", "gate_evaluations"])
def test_search_budget_cannot_overspend_even_with_adversarial_answers(resource):
    val, labels, variants, _, _, answers, _ = prepared()
    for lane in answers.values():
        for ident in lane:
            lane[ident] = {
                "route": SimpleNamespace(choice="documentation", confidence=1.0),
                "single": SimpleNamespace(noul=1.0),
                "evidence": SimpleNamespace(score=2.0),
            }
    limits = {"requests": 16, "trials": 8, "gate_evaluations": 64, resource: 0}
    ledger = helpers.Ledger(**limits)
    with pytest.raises(RuntimeError, match="budget exhausted"):
        helpers.search(val, labels, variants, answers, ledger)
    assert all(ledger.used[k] <= v for k, v in limits.items())


def test_failed_requests_are_charged_and_holdout_cannot_retry():
    val, labels, variants, _, _, answers, vault = prepared()
    ledger = helpers.Ledger()

    class Broken:
        def decide(self, state, questions):
            raise RuntimeError("synthetic failure")

    with pytest.raises(RuntimeError, match="synthetic failure"):
        helpers.collect_validation(val, variants, Broken(), ledger)
    assert ledger.used["requests"] == 1 and ledger.entries[0]["returned"] is False
    result = helpers.search(val, labels, variants, answers, helpers.Ledger())
    frozen = vault.freeze(result)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        vault.evaluate(frozen, Broken())
    with pytest.raises(RuntimeError, match="already consumed"):
        vault.evaluate(frozen, Broken())


def test_mutation_before_freeze_and_refreezing_are_rejected():
    val, labels, variants, backend, ledger, answers, vault = prepared()
    result = helpers.search(val, labels, variants, answers, ledger)
    changed_catalog = copy.deepcopy(result)
    changed_catalog["variants"][0]["rubric"][0] = "Altered semantics"
    with pytest.raises(ValueError, match="mutation"):
        vault.freeze(changed_catalog)
    frozen = vault.freeze(result)
    with pytest.raises(RuntimeError, match="already frozen"):
        vault.freeze(result)
    assert len(vault.evaluate(frozen, backend)["lanes"]) == 3


def test_global_live_cap_propagates_unchanged_without_any_live_call():
    val, labels, variants, _, ledger, answers, vault = prepared()
    exhausted = BudgetExceeded("offline fake of global live cap")

    class Capped:
        def decide(self, state, questions):
            raise exhausted

    attempted = helpers.Ledger()
    with pytest.raises(BudgetExceeded) as validation_failure:
        helpers.collect_validation(val, variants, Capped(), attempted)
    assert validation_failure.value is exhausted
    assert attempted.used["requests"] == 1
    result = helpers.search(val, labels, variants, answers, ledger)
    frozen = vault.freeze(result)
    with pytest.raises(BudgetExceeded) as test_failure:
        vault.evaluate(frozen, Capped())
    assert test_failure.value is exhausted
    with pytest.raises(RuntimeError, match="already consumed"):
        vault.evaluate(frozen, Capped())
