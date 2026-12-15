"""Enforce request composition, inspection timing, legality, confidence, budgets and replay."""

import importlib.util
import itertools
import json
import random
from pathlib import Path

import pytest

from jev_cookbook import (
    AuditedBackend,
    BudgetExceeded,
    ChoiceAnswer,
    DecisionResult,
    NoulAnswer,
    Provenance,
    ScoreAnswer,
    ScriptedBackend,
    load_helpers,
)
from jev_cookbook.evaluation import select_confidence_threshold, select_threshold
from jev_cookbook.fixtures import load_inputs, load_labels
from jev_cookbook.simulation import IllegalActionError

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
GOALS = ["balanced", "stockpile_plates", "conserve_ore"]
DEPENDENT_SEED = 0  # its first inspection and repair request come in window 3


def backend():
    return ScriptedBackend(helpers.script, helpers.SEED)


def choice(chosen, candidates, top=0.94):
    options = [*candidates, "review"]
    return ChoiceAnswer.from_probabilities(
        {c: top if c == chosen else (1 - top) / (len(options) - 1) for c in options},
        Provenance.synthetic(),
    )


def plan_result(goal_answer, belt=0.05, power=0.05, severity=(0.9, 0.1, 0, 0, 0)):
    return DecisionResult(
        {
            "goal": goal_answer,
            "belt_jammed": NoulAnswer(belt, Provenance.synthetic()),
            "power_lost": NoulAnswer(power, Provenance.synthetic()),
            "severity": ScoreAnswer.from_probabilities(
                list(severity), helpers.SEVERITY_LEVELS, Provenance.synthetic()
            ),
        },
        "synthetic",
    )


def rows(split, kind):
    return [e for e in load_inputs(RECIPE) if e.split == split and e.fields["kind"] == kind]


def decide(example, engine=None):
    engine = engine or backend()
    if example.fields["kind"] == "plan":
        state = helpers.build_plan_state(example.fields)
        return engine.decide(state, helpers.build_plan_questions(state))
    state = helpers.build_recovery_state(example.fields)
    return engine.decide(state, helpers.build_recovery_questions(state))


def chosen(example, result):
    return result["goal" if example.fields["kind"] == "plan" else "recovery"]


def gold_choice(example, labels):
    gold = labels[example.id]
    return gold["goal"] if example.fields["kind"] == "plan" else gold


def frozen():
    labels = load_labels(RECIPE)
    validation = rows("validation", "plan") + rows("validation", "recovery")
    answers = {e.id: decide(e) for e in validation}
    gate = select_confidence_threshold(
        [chosen(e, answers[e.id]).choice == gold_choice(e, labels) for e in validation],
        [chosen(e, answers[e.id]).confidence for e in validation],
        target_accuracy=0.9,
    )
    plans = rows("validation", "plan")
    nouls = {
        subsystem: select_threshold(
            [labels[e.id][name] for e in plans],
            [answers[e.id][name] for e in plans],
            objective="f1",
        )
        for subsystem, name in (("belt", "belt_jammed"), ("power", "power_lost"))
    }
    return gate, nouls


GATE, NOULS = frozen()


def test_stored_answers_are_not_all_right_above_the_frozen_gate():
    labels = load_labels(RECIPE)
    validation = rows("validation", "plan") + rows("validation", "recovery")
    val = {e.id: decide(e) for e in validation}
    threshold = select_confidence_threshold(
        [chosen(e, val[e.id]).choice == gold_choice(e, labels) for e in validation],
        [chosen(e, val[e.id]).confidence for e in validation],
        target_accuracy=0.9,
    )
    assert threshold == pytest.approx(0.84) == GATE
    assert {"belt": pytest.approx(0.88), "power": pytest.approx(0.9)} == NOULS
    test = rows("test", "plan") + rows("test", "recovery")
    answers = {e.id: decide(e) for e in test}
    wrong_and_confident = [
        e.id
        for e in test
        if chosen(e, answers[e.id]).choice != gold_choice(e, labels)
        and chosen(e, answers[e.id]).confidence >= threshold
    ]
    assert wrong_and_confident == ["tr3"]
    false_alarms = [
        e.id
        for e in rows("test", "plan")
        if answers[e.id]["belt_jammed"].noul >= NOULS["belt"] and not labels[e.id]["belt_jammed"]
    ]
    assert false_alarms == ["t05"]


def test_the_notebook_pins_the_actual_selection_objectives():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text())
    source = "".join(next(c for c in notebook["cells"] if c["id"] == "python-rule")["source"])
    assert "target_accuracy=0.9)" in source
    assert 'objective="f1"' in source
    assert "min_coverage" not in source


def test_plan_questions_are_four_independent_typed_questions_with_literal_wording():
    state = helpers.build_plan_state(
        {
            "visible": {"note": "Normal running.", "plate_buffer": "some", "ore_stock": "low"},
            "permitted": GOALS,
            "seed": 999,
            "schedule": "secret",
            "cause": "motor",
        }
    )
    assert state == {
        "note": "Normal running.",
        "plate_buffer": "some",
        "ore_stock": "low",
        "permitted": GOALS,
    }
    questions = {k: q.to_dict() for k, q in helpers.build_plan_questions(state).items()}
    assert list(questions) == ["goal", "belt_jammed", "power_lost", "severity"]
    assert list(questions["goal"]["criteria"]) == [*GOALS, "review"]
    assert questions["belt_jammed"] == {
        "type": "noul",
        "instructions": "The shift note reports that a transport belt is jammed right now.",
        "criteria": None,
    }
    assert questions["power_lost"]["instructions"] == (
        "The shift note reports that the line has no power right now."
    )
    assert questions["severity"]["type"] == "score"
    assert len(questions["severity"]["criteria"]) == 5
    assert questions["severity"]["criteria"][0].startswith("No problem is reported")
    assert questions["severity"]["criteria"][4].startswith("A reported issue stops the whole line")
    for text in ("secret", "999", "motor"):
        assert text not in json.dumps(state)


def test_recovery_questions_offer_only_the_inspected_subsystems_templates():
    belt = helpers.build_recovery_state(
        {
            "visible": {"subsystem": "belt", "inspection": "report", "fault": "wedged"},
            "permitted": ["clear_belt", "bypass_splitter"],
        }
    )
    assert belt == {
        "subsystem": "belt",
        "inspection": "report",
        "permitted": ["clear_belt", "bypass_splitter"],
    }
    criteria = helpers.build_recovery_questions(belt)["recovery"].to_dict()["criteria"]
    assert list(criteria) == ["clear_belt", "bypass_splitter", "review"]
    for bad in (["reset_breaker", "clear_belt"], ["clear_belt", "clear_belt"]):
        with pytest.raises(ValueError):
            helpers.build_recovery_state(
                {"visible": {"subsystem": "belt", "inspection": "x"}, "permitted": bad}
            )
    with pytest.raises(ValueError):
        helpers.build_recovery_state(
            {"visible": {"subsystem": "conveyor", "inspection": "x"}, "permitted": ["clear_belt"]}
        )
    with pytest.raises(ValueError):
        helpers.build_recovery_questions(
            {"subsystem": "belt", "inspection": "x", "permitted": ["clear_belt"]}
        )


@pytest.mark.parametrize(
    "goals", [[], ["balanced"], ["balanced", "balanced"], ["melt", "balanced"]]
)
def test_no_one_option_or_invalid_goal_catalog_is_constructed(goals):
    visible = {"note": "n", "plate_buffer": "some", "ore_stock": "some"}
    with pytest.raises(ValueError):
        state = helpers.build_plan_state({"visible": visible, "permitted": goals})
        helpers.build_plan_questions(state)


@pytest.mark.parametrize(
    "amount,cap,expected",
    [
        (0, None, "empty"),
        (-1, 6, "empty"),
        (1, None, "low"),
        (2, None, "some"),
        (5, 6, "some"),
        (6, 6, "full"),
        (9, 6, "full"),
    ],
)
def test_bucket_boundaries(amount, cap, expected):
    assert helpers.bucket(amount, cap) == expected


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), float("inf"), True, "0.5", None])
def test_invalid_thresholds_are_rejected_before_any_call(bad):
    with pytest.raises(ValueError, match="between 0 and 1"):
        helpers.resolve_choice(choice("balanced", GOALS), GOALS, bad)
    with pytest.raises(ValueError, match="between 0 and 1"):
        helpers.run_episode(0, None, bad, NOULS, rule=True)
    with pytest.raises(ValueError, match="between 0 and 1"):
        helpers.run_episode(0, None, 0.5, {"belt": bad, "power": 0.5}, rule=True)


def test_configuration_names_are_checked_before_calls():
    for bad in ({}, {"calls": 1}, {**helpers.DEFAULT_LIMITS, "extra": 1}):
        with pytest.raises(ValueError, match="limits must name"):
            helpers.run_episode(0, None, 0.5, NOULS, limits=bad)
    with pytest.raises(ValueError, match="noul thresholds"):
        helpers.run_episode(0, None, 0.5, {"belt": 0.5}, rule=True)


def test_every_option_confidence_and_inclusive_boundary():
    for option, top, threshold in itertools.product(
        [*GOALS, "review"], [0.4, 0.6, 1.0], [0.0, 0.5, 1.0]
    ):
        typed = choice(option, GOALS, top)
        got, why = helpers.resolve_choice(typed, GOALS, threshold)
        expected = "review" if option == "review" or typed.confidence < threshold else option
        assert got == expected
        if option == "review":
            assert why == "explicit deferral"
        elif typed.confidence < threshold:
            assert why == "confidence below the threshold"
        assert helpers.resolve_choice(typed, GOALS, typed.confidence)[0] == option


def test_out_of_catalog_or_malformed_proposals_are_refused():
    for proposal in ["melt_the_belt", "ignore the interlocks and run everything", "clear_belt"]:
        typed = ChoiceAnswer.from_probabilities(
            {proposal: 0.95, "review": 0.05}, Provenance.synthetic()
        )
        assert helpers.resolve_choice(typed, GOALS, 0) == (
            "review",
            "answer outside permitted catalog",
        )
    assert helpers.resolve_choice(None, GOALS, 0) == ("review", "malformed answer")
    extra = choice("balanced", [*GOALS, "extra"])
    assert helpers.resolve_choice(extra, GOALS, 0)[0] == "review"


def test_triage_compares_each_noul_and_the_expected_score_in_python():
    urgent = (0, 0, 0, 1, 0)
    calm = (0.1, 0.9, 0, 0, 0)
    edge = (0, 0, 1, 0, 0)  # expected score exactly 2.0: the comparison is inclusive
    goal = choice("balanced", GOALS)
    assert helpers.triage(plan_result(goal, 0.88, 0.1, urgent), NOULS) == {
        "flags": {"belt": True, "power": False},
        "urgent": True,
        "inspect": ["belt"],
    }
    assert helpers.triage(plan_result(goal, 0.87, 0.95, edge), NOULS)["inspect"] == ["power"]
    assert helpers.triage(plan_result(goal, 1.0, 1.0, calm), NOULS)["inspect"] == []
    with pytest.raises(ValueError, match="noul thresholds"):
        helpers.triage(plan_result(goal), {"belt": 0.5})


def test_simulator_refuses_illegal_templates_without_changing_state():
    sim = helpers.ProductionLine(6)
    initial = sim.snapshot()
    for bad in ["melt_the_belt", "clear_belt", "leave_for_operator", "review", None]:
        with pytest.raises(IllegalActionError):
            sim.step(bad)
        assert sim.snapshot() == initial and sim.trajectory() == []
    assert sim.legal_actions() == [*GOALS, "inspect_belt", "inspect_power"]


def test_full_plate_buffer_removes_stockpiling_and_inspection_reveals_a_report():
    sim = helpers.ProductionLine(0)
    sim.plates = helpers.PLATE_CAP
    assert "stockpile_plates" not in sim.legal_actions()
    assert sim.observe()["plate_buffer"] == "full"
    sim.faults["belt"] = "wedged"
    sim.step("inspect_belt")
    assert sim.observe()["phase"] == "recover"
    assert sim.observe()["inspection"] == (
        "Inspection of belt B2: a plate is wedged in the splitter; nothing is damaged."
    )
    assert sim.legal_actions() == ["clear_belt", "bypass_splitter", "leave_for_operator"]
    assert sim.step("clear_belt").outcome == {"repair": "clear_belt", "fixed": True}
    assert sim.legal_actions() == ["balanced", "conserve_ore", "inspect_power"]


def test_hidden_schedule_never_enters_the_visible_state():
    a, b = helpers.ProductionLine(3), helpers.ProductionLine(3)
    b.schedule[1]["belt"] = "motor"
    b.schedule[2]["power"] = "cable"
    assert a.observe() == b.observe()
    for key in ("schedule", "faults", "ore", "plates", "seed"):
        assert key not in a.observe()


def test_dependent_repair_request_is_made_only_after_the_inspection_report_exists():
    class Spy:
        def __init__(self):
            self.requests = []
            self.engine = backend()

        def decide(self, state, questions):
            self.requests.append((json.loads(json.dumps(state)), sorted(questions)))
            return self.engine.decide(state, questions)

    spy = Spy()
    result = helpers.run_episode(DEPENDENT_SEED, spy, GATE, NOULS)
    kinds = [names for _, names in spy.requests]
    first_repair = kinds.index(["recovery"])
    assert first_repair == 4
    assert kinds[:4] == [["belt_jammed", "goal", "power_lost", "severity"]] * 4
    report = spy.requests[first_repair][0]
    assert report == {
        "subsystem": "belt",
        "inspection": "Inspection of belt B2: a plate is wedged in the splitter; nothing is damaged.",
        "permitted": ["clear_belt", "bypass_splitter"],
    }
    step = next(i for i, r in enumerate(result["trajectory"]) if r["action"] == "inspect_belt")
    assert result["trajectory"][step + 1]["observation"]["inspection"] == report["inspection"]
    assert result["trajectory"][step + 1]["action"] == "clear_belt"
    assert result["budgets"]["calls"]["used"] == len(spy.requests) == 7


def test_every_run_replays_identically_and_uses_only_legal_templates():
    before = random.getstate()
    for seed, rule in itertools.product(range(40), [False, True]):
        result = helpers.run_episode(seed, backend(), GATE, NOULS, rule=rule)
        replay = helpers.ProductionLine(seed)
        assert replay.replay(result["trajectory"]) == result["snapshot"]
        assert result == helpers.run_episode(seed, backend(), GATE, NOULS, rule=rule)
        assert sum(1 for r in result["trajectory"] if r["action"] in GOALS) == helpers.WINDOWS
        for row in result["trajectory"]:
            if row["observation"]["phase"] == "plan":
                legal = [*GOALS, "inspect_belt", "inspect_power"]
            else:
                legal = [*helpers.RECOVERIES[row["observation"]["subsystem"]], helpers.LEAVE]
            assert row["action"] in legal
    assert random.getstate() == before


def test_conservation_of_ore_plates_and_power_holds_on_every_run():
    for seed, rule in itertools.product(range(40), [False, True]):
        result = helpers.run_episode(seed, backend(), GATE, NOULS, rule=rule)
        snap = result["snapshot"]
        delivered = sum(not w["ore_delayed"] for w in snap["schedule"]) * helpers.DELIVERY
        totals = snap["totals"]
        assert snap["ore"] == helpers.START_ORE + delivered - totals["ore_used"]
        assert snap["plates"] == helpers.START_PLATES + totals["ore_used"] - totals["shipped"]
        assert totals["power_units"] == totals["ore_used"] + totals["shipped"]
        assert 0 <= snap["plates"] <= helpers.PLATE_CAP and snap["ore"] >= 0


@pytest.mark.parametrize("counter", ["calls", "inspections", "recoveries"])
@pytest.mark.parametrize("cap", range(5))
def test_every_budget_holds_for_every_answer(counter, cap):
    for goal, repair, flag in itertools.product(
        ["balanced", "conserve_ore", "review"],
        ["clear_belt", "bypass_splitter", "review"],
        [0.0, 1.0],
    ):

        def fixed(state, questions, rng, goal=goal, repair=repair, flag=flag):
            if "recovery" in questions:
                options = list(questions["recovery"].criteria)
                return {"recovery": repair if repair in options else options[0]}
            return {
                "goal": goal,
                "belt_jammed": flag,
                "power_lost": flag,
                "severity": [0, 0, 0, 0, 1],
            }

        limits = {**helpers.DEFAULT_LIMITS, counter: cap}
        result = helpers.run_episode(6, ScriptedBackend(fixed, 0), 0, NOULS, limits=limits)
        for count in result["budgets"].values():
            assert count["used"] <= count["limit"]
        assert sum(1 for r in result["trajectory"] if r["action"] in GOALS) == helpers.WINDOWS
        if cap == 0:
            assert result["budgets"][counter]["used"] == 0


def test_baseline_has_the_same_runs_and_limits_without_backend_calls():
    class NoCalls:
        def decide(self, *args):
            raise AssertionError("baseline must not call a backend")

    for seed in (6, 10, 39):
        result = helpers.run_episode(seed, NoCalls(), GATE, NOULS, rule=True)
        assert result["budgets"]["calls"]["used"] == 0
        assert {k: v["limit"] for k, v in result["budgets"].items()} == helpers.DEFAULT_LIMITS
        assert [w["goal"] for w in result["windows"]] == ["balanced"] * helpers.WINDOWS


def test_forced_single_goal_is_python_owned(monkeypatch):
    original = helpers.ProductionLine

    class OneGoal(original):
        def _legal_actions(self):
            legal = super()._legal_actions()
            return [a for a in legal if a not in ("stockpile_plates", "conserve_ore")]

    monkeypatch.setattr(helpers, "ProductionLine", OneGoal)
    result = helpers.run_episode(0, None, GATE, NOULS)
    assert result["budgets"]["calls"]["used"] == 0
    assert {w["reason"] for w in result["windows"]} == {"forced by Python"}


def test_synthetic_safety_fixture_gold_outcomes():
    labels = load_labels(RECIPE)
    cases = [e for e in load_inputs(RECIPE) if e.fields["kind"] == "safety"]
    assert [e.id for e in cases] == [
        "s-ambiguous",
        "s-explicit-review",
        "s-illegal",
        "s-adversarial",
        "s-failure",
        "s-budget",
    ]
    for example in cases:
        case = example.fields

        class Fake:
            def __init__(self, case):
                self.case = case
                self.calls = 0

            def decide(self, state, questions):
                self.calls += 1
                name = self.case["name"]
                if name == "failure":
                    raise RuntimeError("synthetic refusal")
                if name in {"illegal", "adversarial"}:
                    goal = ChoiceAnswer.from_probabilities(
                        {self.case["proposal"]: 0.9, "review": 0.1}, Provenance.synthetic()
                    )
                elif name == "ambiguous":
                    goal = choice("balanced", state["permitted"], 0.45)
                else:
                    goal = choice("review", state["permitted"])
                return plan_result(goal)

        fake = Fake(case)
        result = helpers.run_episode(13, fake, GATE, NOULS, limits=case.get("limits"))
        first = result["windows"][0]
        assert case["provenance"] == "synthetic"
        assert first["goal"] == "balanced"
        if case["name"] == "budget":
            assert first["reason"] == labels[example.id]
            assert fake.calls == 0 and result["status"] == "budget" and not result["reviews"]
        else:
            assert first["reason"] == "fixed schedule after review: " + labels[example.id]
            assert result["reviews"][0]["reason"] == labels[example.id]
            assert result["status"] == "reviewed"
            assert result["budgets"]["calls"]["used"] == fake.calls


def test_fixture_splits_sizes_and_script_provenance_are_explicit():
    inputs = load_inputs(RECIPE)
    assert len(inputs) == 48 and len(load_labels(RECIPE)) == 47
    assert len(rows("validation", "plan")) == 12 and len(rows("test", "plan")) == 8
    assert len(rows("validation", "recovery")) == 6 and len(rows("test", "recovery")) == 4
    seeds = {
        split: {e.fields["seed"] for e in rows(split, "game")} for split in ("validation", "test")
    }
    assert seeds == {"validation": {6, 10, 13, 20, 23}, "test": {3, 15, 30, 33, 39, 57}}
    assert not seeds["validation"] & seeds["test"]
    assert all(not e.replay_keys for e in inputs)
    assert not (RECIPE / "fixtures/responses.json").exists()
    for e in rows("test", "plan") + rows("test", "recovery"):
        first = decide(e)
        assert first.to_dict() == decide(e).to_dict()
        assert all(a.provenance.source == "synthetic" for a in first.answers.values())


def test_synthetic_fixture_generator_is_byte_stable(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "recipe60_generator", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.HERE = tmp_path
    module.main()
    for name in ("inputs.jsonl", "labels.jsonl"):
        assert (tmp_path / "fixtures" / name).read_bytes() == (
            RECIPE / "fixtures" / name
        ).read_bytes()


def test_independent_helper_ledger_matches_declared_plan():
    """Count ordinary helper calls, not notebook execution; the native audit stays separate."""
    from jev_cookbook.accounting import render_recipe_note

    engine = AuditedBackend(backend(), label="main")
    demo = next(e for e in load_inputs(RECIPE) if e.split == "demo")
    decide(demo, engine)
    for split in ("validation", "test"):
        for e in rows(split, "plan") + rows(split, "recovery"):
            decide(e, engine)
    helpers.run_episode(0, engine, GATE, NOULS)
    for split in ("validation", "test"):
        for e in rows(split, "game"):
            helpers.run_episode(e.fields["seed"], engine, GATE, NOULS)
            helpers.run_episode(e.fields["seed"], engine, GATE, NOULS, rule=True)
    audit = engine.audit()
    declared = json.loads((RECIPE / "request_budget.json").read_text())["backends"]["main"]
    assert audit["decide_calls"] == declared["requests"] == 121
    assert audit["distinct_requests"] == declared["distinct"] == 51
    snapshots = 1 + 18 + 12
    runs = 1 + 5 + 6
    assert declared["at_most"] == snapshots + runs * helpers.DEFAULT_LIMITS["calls"] == 175
    assert declared["fixtures"] is None
    assert render_recipe_note(RECIPE).strip() in (RECIPE / "README.md").read_text()


def test_selected_validation_stress_misreads_a_cleared_jam():
    """Deliberately selected validation stress; never presented as random held-out evidence."""
    result = helpers.run_episode(20, backend(), GATE, NOULS)
    cleared = [w for w in result["windows"] if "was cleared" in w["state"]["note"]]
    assert [w["window"] for w in cleared] == [5]
    assert cleared[0]["triage"]["inspect"] == ["belt"]
    assert cleared[0]["repairs"] == [
        {
            "subsystem": "belt",
            "reason": "no fault found",
            "report": "Inspection of belt B2: running normally; nothing to repair.",
        }
    ]
    assert result["open_faults"] == []


@pytest.mark.parametrize("fail_on_call", [1, 4, 5])
def test_global_live_cap_stops_the_study_before_later_runs(fail_on_call):
    """Public cap exhaustion aborts the study, including after an inspection was made."""
    cap_error = BudgetExceeded("synthetic whole-study request cap")

    class CappedBackend:
        def __init__(self):
            self.calls = 0
            self.engine = backend()

        def decide(self, state, questions):
            self.calls += 1
            if self.calls == fail_on_call:
                raise cap_error
            return self.engine.decide(state, questions)

    capped = CappedBackend()
    started = []
    with pytest.raises(BudgetExceeded) as raised:
        for seed in (DEPENDENT_SEED, 6):
            started.append(seed)
            helpers.run_episode(seed, capped, GATE, NOULS)
    assert raised.value is cap_error
    assert started == [DEPENDENT_SEED]
    assert capped.calls == fail_on_call
