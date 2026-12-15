"""Literal accounting, complete finite answers, reproducibility and split isolation."""

import inspect
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from jev_cookbook import (
    ChoiceAnswer,
    Provenance,
    ScoreAnswer,
    get_backend,
    load_helpers,
    replay_key,
)
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def answer(tier="sprout", level=0, top=1.0):
    p = Provenance.synthetic()
    return {
        "tier": ChoiceAnswer.from_probabilities(
            {t: top if t == tier else (1 - top) / 3 for t in helpers.OPTIONS},
            p,
        ),
        "complexity": ScoreAnswer.from_probabilities(
            [1.0 if i == level else 0.0 for i in range(3)],
            helpers.LEVELS,
            p,
        ),
    }


def example(ident, session="S", level=0):
    return SimpleNamespace(id=ident, split="test", fields={"text": ident, "session": session})


def route(rows, answers, config=None, policy="adaptive"):
    labels = {e.id: {"complexity": 0, "tier": "sprout"} for e in rows}
    return helpers.run_traffic(rows, answers, labels, config or helpers.Frozen(0), policy)


def fixture_answers(rows):
    backend = get_backend(fixtures=responses_path(RECIPE))
    return {
        e.id: backend.decide(helpers.build_state(e.fields), helpers.build_questions()) for e in rows
    }


def test_questions_are_fixed_independent_and_state_hides_python_metadata():
    questions = helpers.build_questions()
    assert list(questions) == ["tier", "complexity"]
    assert list(questions["tier"].criteria) == ["sprout", "branch", "canopy", "review"]
    assert len(questions["complexity"].criteria) == 3
    assert helpers.build_state({"text": "hello", "session": "S", "gold": 2}) == {"request": "hello"}
    for e in load_inputs(RECIPE):
        assert e.replay_keys == (replay_key(helpers.build_state(e.fields), questions),)


def test_literal_session_switch_and_no_switch_accounting_and_sinks():
    rows = [example("a"), example("b"), example("c")]
    answers = {"a": answer("sprout"), "b": answer("branch", 1), "c": answer("branch", 1)}
    result = route(rows, answers)
    assert [
        (r["selected"], r["cost"], r["latency"], r["switch_cost"], r["switch_latency"])
        for r in result["ledger"]
    ] == [
        ("sprout", 2, 3, 0, 0),
        ("branch", 6, 8, 2, 3),
        ("branch", 4, 5, 0, 0),
    ]
    assert result["reviews"] == []
    assert [
        (a["seq"], a["kind"], a["payload"]["id"], a["executed"]) for a in result["actions"]
    ] == [
        (0, "simulated_service", "a", False),
        (1, "simulated_service", "b", False),
        (2, "simulated_service", "c", False),
    ]
    assert helpers.metrics(result) == {
        "N": 3,
        "quality": 278 / 3,
        "cost": 12,
        "latency": 16,
        "served": 3,
        "switch_cost": 2,
    }


def test_request_boundaries_and_interleaved_sessions_do_not_leak_cache_history():
    rows = [example("a", "A"), example("x", None), example("b", "B"), example("c", "A")]
    answers = {
        "a": answer("sprout"),
        "x": answer("canopy", 2),
        "b": answer("canopy", 2),
        "c": answer("branch", 1),
    }
    result = route(rows, answers)
    assert [(r["id"], r["previous"], r["switch_cost"]) for r in result["ledger"]] == [
        ("a", None, 0),
        ("x", None, 0),
        ("b", None, 0),
        ("c", "sprout", 2),
    ]
    independent = route(
        [example("i", None), example("j", None)], {"i": answer(), "j": answer("canopy", 2)}
    )
    assert [r["cost"] for r in independent["ledger"]] == [2, 7]
    assert [r["switch_cost"] for r in independent["ledger"]] == [0, 0]


def test_refused_exhausted_and_confidence_cases_are_literal_reviews_with_no_fake_work():
    rows = [example("a"), example("b"), example("c"), example("d"), example("e")]
    answers = {
        "a": answer("review"),
        "b": answer("sprout", top=0.4),
        "c": answer(),
        "d": answer(),
        "e": answer(),
    }
    result = route(rows, answers, replace(helpers.Frozen(0.6), session_calls=1))
    assert [(r["selected"], r["cost"], r["quality"], r["reason"]) for r in result["ledger"]] == [
        (None, 1, 0, "explicit review or invalid tier"),
        (None, 1, 0, "confidence below the threshold"),
        ("sprout", 2, 90, "served simulation"),
        (None, 0, 0, "session call budget exhausted"),
        (None, 0, 0, "session call budget exhausted"),
    ]
    assert [(q["id"], q["item"], q["reason"]) for q in result["reviews"]] == [
        (0, {"request_id": "a"}, "explicit review or invalid tier"),
        (1, {"request_id": "b"}, "confidence below the threshold"),
        (2, {"request_id": "d"}, "session call budget exhausted"),
        (3, {"request_id": "e"}, "session call budget exhausted"),
    ]
    assert [a["payload"]["id"] for a in result["actions"]] == ["c"]


@pytest.mark.parametrize("tier", helpers.OPTIONS)
@pytest.mark.parametrize("level", range(3))
@pytest.mark.parametrize("policy", helpers.POLICIES)
def test_every_finite_tier_and_rubric_level_preserves_all_budget_boundaries(tier, level, policy):
    # Every whole-credit/tick boundary through the maximum complete single service charge;
    # zero, exact fit and insufficient limits exercise the charge BEFORE selection.
    for limit in range(13):
        config = helpers.Frozen(
            0,
            request_cost=limit,
            request_latency=limit,
            session_cost=limit,
            session_latency=limit,
            session_calls=2,
        )
        rows = [example("a"), example("b"), example("c")]
        result = route(rows, {e.id: answer(tier, level) for e in rows}, config, policy)
        assert sum(r["cost"] for r in result["ledger"]) <= limit
        assert sum(r["latency"] for r in result["ledger"]) <= limit
        assert len(result["actions"]) <= 2
        assert all(0 <= r["cost"] <= limit and 0 <= r["latency"] <= limit for r in result["ledger"])
        assert all(r["selected"] is not None or r["quality"] == 0 for r in result["ledger"])


def test_switch_charge_can_force_fallback_or_stop_and_failed_proposal_keeps_cache():
    rows = [example("a"), example("b"), example("c")]
    answers = {"a": answer(), "b": answer("canopy", 2), "c": answer()}
    config = replace(helpers.Frozen(0), request_cost=4, session_cost=5)
    result = route(rows, answers, config)
    assert [(r["selected"], r["cost"], r["previous"]) for r in result["ledger"]] == [
        ("sprout", 2, None),
        ("sprout", 2, "sprout"),
        (None, 1, "sprout"),
    ]
    assert result["ledger"][1]["reason"] == "affordable lower-tier fallback"
    assert result["ledger"][2]["reason"] == "service budget exhausted"


def test_sticky_is_a_different_policy_and_deterministic_replay_is_exact():
    rows = [example("a"), example("b")]
    answers = {"a": answer("canopy", 2), "b": answer()}
    adaptive = route(rows, answers)
    sticky = route(rows, answers, policy="sticky")
    assert [(r["selected"], r["switch_cost"]) for r in adaptive["ledger"]] == [
        ("canopy", 0),
        ("sprout", 2),
    ]
    assert [(r["selected"], r["switch_cost"]) for r in sticky["ledger"]] == [
        ("canopy", 0),
        ("canopy", 0),
    ]
    assert route(rows, answers) == adaptive
    assert route(rows, answers, policy="sticky") == sticky


def test_both_baseline_totals_are_literal_and_include_identical_fallback_rules():
    rows = [example("a"), example("b"), example("c")]
    answers = {e.id: answer("review") for e in rows}
    cheapest = route(rows, answers, policy="always-cheapest")
    strongest = route(rows, answers, policy="always-strongest")
    assert helpers.metrics(cheapest) == {
        "N": 3,
        "quality": 90.0,
        "cost": 3,
        "latency": 6,
        "served": 3,
        "switch_cost": 0,
    }
    # 2 strong calls use12 credits/14 ticks; third cannot afford a switch+branch,
    # so affordable switch+sprout costs3 credits/5 ticks and fills the same15-credit cap.
    assert [(r["selected"], r["cost"], r["latency"]) for r in strongest["ledger"]] == [
        ("canopy", 6, 7),
        ("canopy", 6, 7),
        ("sprout", 3, 5),
    ]
    assert helpers.metrics(strongest) == {
        "N": 3,
        "quality": 94.0,
        "cost": 15,
        "latency": 19,
        "served": 3,
        "switch_cost": 2,
    }


def test_held_out_is_unread_until_freeze_and_once_only_with_negative_control():
    reads = []
    holdout = helpers.HeldOut(
        lambda: (reads.append("test") or [example("t")], {"t": {"complexity": 0}})
    )
    with pytest.raises(ValueError, match="freeze"):
        holdout.take(None)
    assert reads == []
    validation = [e for e in load_inputs(RECIPE) if e.split == "validation"]
    config = helpers.freeze(validation, fixture_answers(validation), load_labels(RECIPE))
    assert reads == []
    held, _ = holdout.take(config)
    assert held[0].id == "t" and reads == ["test"]
    with pytest.raises(RuntimeError, match="already used"):
        holdout.take(config)
    with pytest.raises(FrozenInstanceError):
        config.threshold = 0
    with pytest.raises(ValueError, match="validation only"):
        helpers.freeze(held, {}, {})


def test_stored_answers_are_not_all_right():
    examples, labels = load_inputs(RECIPE), load_labels(RECIPE)
    validation = [e for e in examples if e.split == "validation"]
    answers = fixture_answers(examples)
    config = helpers.freeze(validation, answers, labels)
    wrong_and_confident = [
        e.id
        for e in examples
        if (
            e.split == "test"
            and answers[e.id]["tier"].choice != labels[e.id]["tier"]
            and answers[e.id]["tier"].confidence >= config.threshold
        )
    ]
    assert wrong_and_confident


def test_threshold_objective_is_pinned_to_committed_helper_source():
    source = inspect.getsource(helpers.freeze)
    assert "min_coverage=0.75" in source


def test_global_live_request_cap_is_never_swallowed_as_a_simulated_service_fallback():
    from jev_cookbook.live import BudgetExceeded

    class CappedBackend:
        def __init__(self):
            self.calls = 0

        def decide(self, state, questions):
            self.calls += 1
            raise BudgetExceeded("offline fake global cap")

    backend = CappedBackend()
    with pytest.raises(BudgetExceeded, match="offline fake global cap"):
        helpers.collect([example("a"), example("b")], backend)
    assert backend.calls == 1


def test_split_loader_has_only_selected_objects_and_gold_labels():
    rows, labels = helpers.load_split("validation", RECIPE)
    assert [e.id for e in rows] == ["v01", "v02", "v03", "v04", "v05", "v06", "v07", "v08"]
    assert list(labels) == ["v01", "v02", "v03", "v04", "v05", "v06", "v07", "v08"]


@pytest.mark.parametrize(
    "mix,policy,expected",
    [
        (
            "independent",
            "always-cheapest",
            {"N": 6, "quality": 240 / 6, "cost": 6, "latency": 12, "served": 6, "switch_cost": 0},
        ),
        (
            "independent",
            "always-strongest",
            {"N": 6, "quality": 450 / 6, "cost": 36, "latency": 42, "served": 6, "switch_cost": 0},
        ),
        (
            "sessions",
            "always-cheapest",
            {"N": 7, "quality": 365 / 7, "cost": 6, "latency": 12, "served": 6, "switch_cost": 0},
        ),
        (
            "sessions",
            "always-strongest",
            {"N": 7, "quality": 448 / 7, "cost": 30, "latency": 38, "served": 6, "switch_cost": 4},
        ),
    ],
)
def test_literal_held_out_baseline_totals_per_traffic_mix(mix, policy, expected):
    rows, labels = helpers.load_split("test", RECIPE)
    traffic = [e for e in rows if (e.fields["session"] is None) == (mix == "independent")]
    result = helpers.run_traffic(traffic, {}, labels, helpers.Frozen(0), policy)
    assert helpers.metrics(result) == expected


def test_complete_ledger_charge_components_are_exact_and_no_model_work_is_free():
    rows = [example("a"), example("b")]
    result = route(rows, {"a": answer(), "b": answer("canopy", 2)})
    assert [
        (
            r["judgment_cost"],
            r["service_cost"],
            r["switch_cost"],
            r["judgment_latency"],
            r["service_latency"],
            r["switch_latency"],
            r["session_cost"],
            r["session_latency"],
            r["service_calls"],
        )
        for r in result["ledger"]
    ] == [
        (1, 1, 0, 1, 2, 0, 2, 3, 1),
        (1, 6, 2, 1, 7, 3, 11, 14, 2),
    ]
    for r in result["ledger"]:
        assert r["cost"] == r["judgment_cost"] + r["service_cost"] + r["switch_cost"]
        assert r["latency"] == r["judgment_latency"] + r["service_latency"] + r["switch_latency"]


@pytest.mark.parametrize("tier", helpers.OPTIONS)
@pytest.mark.parametrize("level", range(3))
def test_low_confidence_all_tiers_and_rubric_extremes_cannot_create_service(tier, level):
    result = route([example("a")], {"a": answer(tier, level, 0.4)}, helpers.Frozen(0.6))
    assert result["actions"] == []
    assert [(r["selected"], r["cost"], r["latency"], r["quality"]) for r in result["ledger"]] == [
        (None, 1, 1, 0)
    ]


def test_defensive_foreign_tier_is_review_before_any_catalog_lookup():
    odd = answer()
    odd["tier"] = ChoiceAnswer.from_probabilities(
        {"invented": 1.0, "review": 0.0}, Provenance.synthetic()
    )
    result = route([example("a")], {"a": odd})
    assert result["actions"] == []
    assert result["ledger"][0]["reason"] == "explicit review or invalid tier"


@pytest.mark.parametrize(
    "axis", ["request_cost", "request_latency", "session_cost", "session_latency", "session_calls"]
)
def test_independent_budget_axes_stop_work_without_borrowing_other_allowances(axis):
    config = replace(helpers.Frozen(0), **{axis: 0})
    result = route([example("a")], {"a": answer("canopy", 2)}, config)
    assert result["actions"] == []
    assert result["ledger"][0]["cost"] == 0
    assert result["ledger"][0]["latency"] == 0
