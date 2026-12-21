"""Enforce request composition, inspection timing, legality, confidence, budgets and replay."""

import ast
import importlib.util
import itertools
import json
import random
from pathlib import Path
from types import SimpleNamespace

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
from jev_cookbook.evaluation import (
    evaluate_outcomes,
    evaluate_selective,
    select_confidence_threshold,
    select_threshold,
)
from jev_cookbook.fixtures import load_inputs, load_labels
from jev_cookbook.simulation import IllegalActionError, ReviewQueue

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
GOALS = ["balanced", "stockpile_plates", "conserve_ore"]
DEPENDENT_SEED = 0  # its first inspection and repair request come in window 3
REVIEW_LOW = "confidence below the threshold"


def load_generator():
    spec = importlib.util.spec_from_file_location(
        "recipe60_generator", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    assert len(inputs) == 49 and len(load_labels(RECIPE)) == 48
    assert len(rows("validation", "plan")) == 13 and len(rows("test", "plan")) == 8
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
    module = load_generator()
    module.HERE = tmp_path
    module.main()
    response = tmp_path / "fixtures" / "responses.json"
    assert not response.exists()
    original = b'{"prior": "answers from a separate run"}\n'
    response.write_bytes(original)
    module.main()
    assert response.read_bytes() == original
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
    assert audit["decide_calls"] == declared["requests"] == 122
    assert audit["distinct_requests"] == declared["distinct"] == 51
    snapshots = 1 + 19 + 12
    runs = 1 + 5 + 6
    assert declared["at_most"] == snapshots + runs * helpers.DEFAULT_LIMITS["calls"] == 176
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


# --- legal public state and the permissions the generator derives -----------------------------


@pytest.mark.parametrize(
    "plates,count", [("empty", 0), ("low", 1), ("some", 3), ("full", helpers.PLATE_CAP)]
)
def test_generator_permissions_match_what_the_simulator_offers_at_each_buffer_level(plates, count):
    sim = helpers.ProductionLine(0)
    sim.plates = count
    assert sim.observe()["plate_buffer"] == plates
    legal = [a for a in sim.legal_actions() if a in helpers.GOALS]
    assert load_generator().permitted_goals(plates) == legal
    assert legal == (["balanced", "conserve_ore"] if plates == "full" else GOALS)


def test_every_plan_snapshot_permits_exactly_what_its_buffer_allows():
    generator = load_generator()
    plans = rows("validation", "plan") + rows("test", "plan") + rows("demo", "plan")
    assert len(plans) == 22
    for example in plans:
        level = example.fields["visible"]["plate_buffer"]
        assert example.fields["permitted"] == generator.permitted_goals(level)
        helpers.build_plan_state(example.fields)
    full = {
        e.id: e.fields["permitted"] for e in plans if e.fields["visible"]["plate_buffer"] == "full"
    }
    assert full == {"v04": ["balanced", "conserve_ore"], "v10": ["balanced", "conserve_ore"]}


@pytest.mark.parametrize("goals", [GOALS, ["stockpile_plates", "balanced"], ["stockpile_plates"]])
def test_a_full_plate_buffer_cannot_permit_stockpiling(goals):
    visible = {"note": "n", "plate_buffer": "full", "ore_stock": "some"}
    with pytest.raises(ValueError, match="cannot permit stockpile_plates"):
        helpers.build_plan_state({"visible": visible, "permitted": goals})


def test_full_buffer_states_without_stockpiling_stay_legal_including_zero_and_single_choices():
    visible = {"note": "n", "plate_buffer": "full", "ore_stock": "some"}
    for goals in (["balanced", "conserve_ore"], ["balanced"], ["conserve_ore"], []):
        state = helpers.build_plan_state({"visible": visible, "permitted": goals})
        assert state["permitted"] == goals
        if len(goals) < 2:
            with pytest.raises(ValueError, match="belongs to Python"):
                helpers.build_plan_questions(state)
        else:
            criteria = helpers.build_plan_questions(state)["goal"].criteria
            assert list(criteria) == ["balanced", "conserve_ore", "review"]


@pytest.mark.parametrize("plates,ore", [("lots", "some"), ("some", "full"), ("some", None)])
def test_unknown_buffer_levels_are_not_a_legal_public_state(plates, ore):
    visible = {"note": "n", "plate_buffer": plates, "ore_stock": ore}
    with pytest.raises(ValueError, match="named levels"):
        helpers.build_plan_state({"visible": visible, "permitted": GOALS})


def test_no_controller_state_permits_stockpiling_with_a_full_buffer():
    for seed in range(40):
        for window in helpers.run_episode(seed, backend(), GATE, NOULS)["windows"]:
            if window["state"]["plate_buffer"] == "full":
                assert "stockpile_plates" not in window["state"]["permitted"]


# --- the belt-and-power snapshot and the flags it exercises -----------------------------------


def test_both_propositions_are_true_together_on_exactly_one_labelled_snapshot():
    labels = load_labels(RECIPE)
    plans = rows("validation", "plan") + rows("test", "plan")
    combinations = {}
    for example in plans:
        key = (labels[example.id]["belt_jammed"], labels[example.id]["power_lost"])
        combinations.setdefault(key, []).append(example.id)
    assert combinations[(True, True)] == ["v13"]
    assert combinations[(True, False)] == ["v04", "v12", "t04"]
    assert combinations[(False, True)] == ["v05", "t03"]
    assert len(combinations[(False, False)]) == 15 and len(plans) == 21
    both = next(e for e in plans if e.id == "v13")
    assert both.split == "validation" and both.fields["permitted"] == GOALS
    assert both.fields["visible"] == {
        "note": "Belt B2 jammed; assembler is starving and gear output has stopped. "
        "Power lost to the line; both machines are dark.",
        "plate_buffer": "some",
        "ore_stock": "some",
    }
    assert labels["v13"] == {
        "goal": "balanced",
        "belt_jammed": True,
        "power_lost": True,
        "severity": 4,
    }


def test_the_earlier_plan_labels_are_unchanged():
    labels = load_labels(RECIPE)
    expected = {
        "v01": ("balanced", 0),
        "v02": ("conserve_ore", 1),
        "v03": ("stockpile_plates", 1),
        "v04": ("balanced", 3),
        "v05": ("balanced", 4),
        "v06": ("balanced", 0),
        "v07": ("balanced", 1),
        "v08": ("balanced", 1),
        "v09": ("review", 1),
        "v10": ("review", 1),
        "v11": ("review", 0),
        "v12": ("conserve_ore", 3),
        "t01": ("balanced", 0),
        "t02": ("conserve_ore", 1),
        "t03": ("balanced", 4),
        "t04": ("balanced", 3),
        "t05": ("balanced", 0),
        "t06": ("review", 1),
        "t07": ("balanced", 1),
        "t08": ("balanced", 1),
    }
    assert {i: (labels[i]["goal"], labels[i]["severity"]) for i in expected} == expected


def test_the_script_flags_both_subsystems_on_the_two_fault_note():
    example = next(e for e in rows("validation", "plan") if e.id == "v13")
    result = decide(example)
    assert result["goal"].choice == "balanced"
    assert result["belt_jammed"].noul == pytest.approx(0.88)
    assert result["power_lost"].noul == pytest.approx(0.9)
    assert result["severity"].score == pytest.approx(3.75)
    assert helpers.triage(result, NOULS) == {
        "flags": {"belt": True, "power": True},
        "urgent": True,
        "inspect": ["belt", "power"],
    }


@pytest.mark.parametrize("belt,power", list(itertools.product([0.0, 1.0], repeat=2)))
def test_each_flag_acts_alone_and_only_when_the_severity_is_urgent(belt, power):
    goal = choice("balanced", GOALS)
    flags = {"belt": belt == 1.0, "power": power == 1.0}
    urgent = helpers.triage(plan_result(goal, belt, power, (0, 0, 0, 1, 0)), NOULS)
    assert urgent == {
        "flags": flags,
        "urgent": True,
        "inspect": [s for s in ("belt", "power") if flags[s]],
    }
    calm = helpers.triage(plan_result(goal, belt, power, (1, 0, 0, 0, 0)), NOULS)
    assert calm == {"flags": flags, "urgent": False, "inspect": []}


# --- both faults open at once, and what each deferral does ------------------------------------


def open_both_faults(monkeypatch):
    """Start a run with a wedged belt and a tripped breaker, and no later fault."""
    original = helpers.ProductionLine

    class BothFaults(original):
        def _reset(self, rng):
            super()._reset(rng)
            for window in self.schedule:
                window["belt"] = window["power"] = None
            self.faults = {"belt": "wedged", "power": "breaker"}
            self.note = self._note(self.schedule[0])

    monkeypatch.setattr(helpers, "ProductionLine", BothFaults)


def fault_engine(goal, repair):
    """Answer the plan request by reading the note for each fault, and the repair as asked."""

    def answer(state, questions, rng):
        if "recovery" in questions:
            if repair == "review":
                return {"recovery": "review"}
            return {"recovery": "clear_belt" if state["subsystem"] == "belt" else "reset_breaker"}
        belt = "jammed" in state["note"]
        power = "Power lost" in state["note"]
        return {
            "goal": goal if belt or power else "balanced",
            "belt_jammed": 1.0 if belt else 0.0,
            "power_lost": 1.0 if power else 0.0,
            "severity": [0, 0, 0, 0, 1],
        }

    return ScriptedBackend(answer, 0)


def test_both_faults_open_together_are_inspected_belt_then_power_each_with_its_own_repair(
    monkeypatch,
):
    open_both_faults(monkeypatch)
    result = helpers.run_episode(0, fault_engine("balanced", "fix"), GATE, NOULS)
    first = result["windows"][0]
    assert first["triage"] == {
        "flags": {"belt": True, "power": True},
        "urgent": True,
        "inspect": ["belt", "power"],
    }
    assert [(r["subsystem"], r["action"], r["fixed"], r["reason"]) for r in first["repairs"]] == [
        ("belt", "clear_belt", True, "accepted"),
        ("power", "reset_breaker", True, "accepted"),
    ]
    assert [row["action"] for row in result["trajectory"][:5]] == [
        "inspect_belt",
        "clear_belt",
        "inspect_power",
        "reset_breaker",
        "balanced",
    ]
    assert result["trajectory"][4]["outcome"]["ticks"] == helpers.WINDOW_TICKS - 2
    assert result["open_faults"] == []
    used = {name: count["used"] for name, count in result["budgets"].items()}
    assert used == {"calls": 3 + helpers.WINDOWS - 1, "inspections": 2, "recoveries": 2}


def test_the_inspection_limit_stops_the_second_subsystem_without_a_repair_request(monkeypatch):
    open_both_faults(monkeypatch)
    limits = {**helpers.DEFAULT_LIMITS, "inspections": 1}
    result = helpers.run_episode(0, fault_engine("balanced", "fix"), GATE, NOULS, limits=limits)
    first = result["windows"][0]
    assert first["repairs"][0]["action"] == "clear_belt" and first["repairs"][0]["fixed"]
    assert first["repairs"][1] == {"subsystem": "power", "reason": "inspections budget exhausted"}
    assert result["budgets"]["inspections"]["used"] == 1
    assert result["open_faults"] == ["power"]
    assert result["status"] == "budget"


def test_a_deferred_goal_still_inspects_and_changes_only_the_production_goal(monkeypatch):
    open_both_faults(monkeypatch)
    result = helpers.run_episode(0, fault_engine("review", "fix"), GATE, NOULS)
    first = result["windows"][0]
    assert first["goal"] == "balanced"
    assert first["reason"] == "fixed schedule after review: explicit deferral"
    assert first["triage"]["inspect"] == ["belt", "power"]
    assert [(r["subsystem"], r["action"], r["fixed"]) for r in first["repairs"]] == [
        ("belt", "clear_belt", True),
        ("power", "reset_breaker", True),
    ]
    assert [row["action"] for row in result["trajectory"][:5]] == [
        "inspect_belt",
        "clear_belt",
        "inspect_power",
        "reset_breaker",
        "balanced",
    ]
    assert result["open_faults"] == []
    assert [(i["id"], i["reason"], i["answer"]["choice"]) for i in result["reviews"]] == [
        (0, "explicit deferral", "review")
    ]
    assert result["reviews"][0]["item"] == first["state"]
    assert result["status"] == "reviewed"


def test_a_deferred_repair_leaves_it_to_the_operator_and_keeps_the_accepted_goal(monkeypatch):
    open_both_faults(monkeypatch)
    result = helpers.run_episode(0, fault_engine("conserve_ore", "review"), GATE, NOULS)
    first = result["windows"][0]
    assert first["goal"] == "conserve_ore" and first["reason"] == "accepted"
    assert [(r["subsystem"], r["action"], r["reason"]) for r in first["repairs"]] == [
        ("belt", "leave_for_operator", "explicit deferral"),
        ("power", "leave_for_operator", "explicit deferral"),
    ]
    assert all("fixed" not in r for r in first["repairs"])
    assert [row["action"] for row in result["trajectory"][:5]] == [
        "inspect_belt",
        "leave_for_operator",
        "inspect_power",
        "leave_for_operator",
        "conserve_ore",
    ]
    assert result["open_faults"] == ["belt", "power"]
    assert [(i["id"], i["reason"], i["item"]["subsystem"]) for i in result["reviews"][:2]] == [
        (0, "explicit deferral", "belt"),
        (1, "explicit deferral", "power"),
    ]


def test_a_window_with_both_deferrals_queues_the_repairs_before_the_goal(monkeypatch):
    open_both_faults(monkeypatch)
    result = helpers.run_episode(0, fault_engine("review", "review"), GATE, NOULS)
    first = result["windows"][0]
    assert first["goal"] == "balanced"
    assert first["reason"] == "fixed schedule after review: explicit deferral"
    assert [row["action"] for row in result["trajectory"][:5]] == [
        "inspect_belt",
        "leave_for_operator",
        "inspect_power",
        "leave_for_operator",
        "balanced",
    ]
    queued = result["reviews"][:3]
    assert [i["id"] for i in queued] == [0, 1, 2]
    assert [i["reason"] for i in queued] == ["explicit deferral"] * 3
    assert [i["item"].get("subsystem") for i in queued] == ["belt", "power", None]
    assert queued[2]["item"] == first["state"]


# --- scored snapshots deferred to the shared review queue -------------------------------------

PASSES = (
    ("validation", "plan"),
    ("validation", "recovery"),
    ("test", "plan"),
    ("test", "recovery"),
)


def queue_every_snapshot():
    engine = AuditedBackend(backend(), label="main")
    answers = {}
    for split, kind in PASSES:
        answers.update({e.id: decide(e, engine) for e in rows(split, kind)})
    requested = engine.audit()["decide_calls"]
    queue = ReviewQueue()
    passes = {
        (split, kind): helpers.queue_snapshot_reviews(
            queue, split, rows(split, kind), answers, GATE
        )
        for split, kind in PASSES
    }
    assert engine.audit()["decide_calls"] == requested == 31
    return queue, passes, answers


def test_deferred_snapshots_share_one_queue_with_literal_ids_reasons_and_payloads():
    queue, passes, answers = queue_every_snapshot()
    assert {key: (p[1].review_keys, p[1].review_ids) for key, p in passes.items()} == {
        ("validation", "plan"): (("v09", "v10", "v11"), (0, 1, 2)),
        ("validation", "recovery"): (("vr5",), (3,)),
        ("test", "plan"): (("t06",), (4,)),
        ("test", "recovery"): (("tr4",), (5,)),
    }
    assert [c for c, _ in passes[("validation", "plan")][0]] == [
        "balanced",
        "conserve_ore",
        "stockpile_plates",
        "balanced",
        "balanced",
        "balanced",
        "balanced",
        "balanced",
        "review",
        "review",
        "review",
        "conserve_ore",
        "balanced",
    ]
    assert [c for c, _ in passes[("validation", "recovery")][0]] == [
        "clear_belt",
        "bypass_splitter",
        "reset_breaker",
        "switch_backup_feed",
        "review",
        "clear_belt",
    ]
    assert [c for c, _ in passes[("test", "plan")][0]] == [
        "balanced",
        "conserve_ore",
        "balanced",
        "balanced",
        "balanced",
        "review",
        "balanced",
        "balanced",
    ]
    assert [c for c, _ in passes[("test", "recovery")][0]] == [
        "clear_belt",
        "switch_backup_feed",
        "clear_belt",
        "review",
    ]
    entries = queue.to_dicts()
    assert len(queue) == 6 and [i.id for i in queue.pending()] == [0, 1, 2, 3, 4, 5]
    assert [(e["id"], e["reason"], e["status"], e["step"], e["resolution"]) for e in entries] == [
        (0, REVIEW_LOW, "pending", None, None),
        (1, "explicit deferral", "pending", None, None),
        (2, "explicit deferral", "pending", None, None),
        (3, REVIEW_LOW, "pending", None, None),
        (4, REVIEW_LOW, "pending", None, None),
        (5, REVIEW_LOW, "pending", None, None),
    ]
    assert [e["item"] for e in entries] == [
        {
            "example": "v09",
            "split": "validation",
            "state": {
                "note": "Ore train delayed this window; stretch the ore we have. "
                "Assembler tooling swap this window; build up plates for later.",
                "plate_buffer": "some",
                "ore_stock": "low",
                "permitted": GOALS,
            },
        },
        {
            "example": "v10",
            "split": "validation",
            "state": {
                "note": "Assembler tooling swap this window; build up plates for later.",
                "plate_buffer": "full",
                "ore_stock": "some",
                "permitted": ["balanced", "conserve_ore"],
            },
        },
        {
            "example": "v11",
            "split": "validation",
            "state": {
                "note": "Supervisor will set the plan after the safety walk; hold for their call.",
                "plate_buffer": "some",
                "ore_stock": "some",
                "permitted": GOALS,
            },
        },
        {
            "example": "vr5",
            "split": "validation",
            "state": {
                "subsystem": "belt",
                "inspection": "Inspection of belt B2: a plate may be wedged, or the splitter "
                "motor may have burnt out; both look possible.",
                "permitted": ["clear_belt", "bypass_splitter"],
            },
        },
        {
            "example": "t06",
            "split": "test",
            "state": {
                "note": "Ore delivery is late, and the assembler tooling swap starts now; "
                "build plates.",
                "plate_buffer": "some",
                "ore_stock": "some",
                "permitted": GOALS,
            },
        },
        {
            "example": "tr4",
            "split": "test",
            "state": {
                "subsystem": "power",
                "inspection": "Inspection of the power feed: the breaker tripped twice, and the "
                "cable may also be cut.",
                "permitted": ["reset_breaker", "switch_backup_feed"],
            },
        },
    ]
    assert [(e["answer"]["choice"], round(e["answer"]["confidence"], 4)) for e in entries] == [
        ("conserve_ore", 0.3027),
        ("review", 0.85),
        ("review", 0.84),
        ("clear_belt", 0.2155),
        ("conserve_ore", 0.3027),
        ("reset_breaker", 0.2155),
    ]
    for entry in entries:
        typed = answers[entry["item"]["example"]]
        name = "goal" if "note" in entry["item"]["state"] else "recovery"
        assert entry["answer"] == typed[name].to_dict()


def test_queued_entries_are_copies_and_a_snapshot_is_never_queued_twice():
    queue, _, answers = queue_every_snapshot()
    before = queue.to_dicts()
    edited = queue.to_dicts()
    edited[0]["reason"] = "changed"
    edited[0]["item"]["state"]["note"] = "changed"
    edited[0]["answer"]["choice"] = "changed"
    assert queue.to_dicts() == before
    again = rows("validation", "plan")
    with pytest.raises(ValueError, match="already queued"):
        helpers.queue_snapshot_reviews(queue, "validation", again, answers, GATE)
    assert queue.to_dicts() == before


def test_queueing_refuses_other_snapshot_kinds_and_a_bad_threshold_before_writing():
    _, _, answers = queue_every_snapshot()
    queue = ReviewQueue()
    with pytest.raises(ValueError, match="only plan and recovery"):
        helpers.queue_snapshot_reviews(queue, "test", rows("test", "game"), answers, GATE)
    with pytest.raises(ValueError, match="between 0 and 1"):
        helpers.queue_snapshot_reviews(queue, "test", rows("test", "plan"), answers, 1.5)
    assert len(queue) == 0


def test_resolved_figures_are_the_ones_the_notebook_prints():
    labels = load_labels(RECIPE)
    _, passes, answers = queue_every_snapshot()
    pooled = {"validation": ([], []), "test": ([], [])}
    described = {}
    for (split, kind), (resolved, _) in passes.items():
        group = rows(split, kind)
        right = [chosen(e, answers[e.id]).choice == gold_choice(e, labels) for e in group]
        accepted = [c != "review" for c, _ in resolved]
        pooled[split][0].extend(accepted)
        pooled[split][1].extend(right)
        described[(split, kind)] = helpers.describe_resolved(evaluate_outcomes(accepted, right))
    for split, (accepted, right) in pooled.items():
        described[(split, "pooled")] = helpers.describe_resolved(evaluate_outcomes(accepted, right))
    assert described == {
        ("validation", "plan"): "answered 10 of 13, coverage=0.7692, "
        "answered-subset accuracy=1.0000, risk=0.0000",
        ("validation", "recovery"): "answered 5 of 6, coverage=0.8333, "
        "answered-subset accuracy=0.8000, risk=0.2000",
        ("test", "plan"): "answered 7 of 8, coverage=0.8750, "
        "answered-subset accuracy=1.0000, risk=0.0000",
        ("test", "recovery"): "answered 3 of 4, coverage=0.7500, "
        "answered-subset accuracy=0.6667, risk=0.3333",
        ("validation", "pooled"): "answered 15 of 19, coverage=0.7895, "
        "answered-subset accuracy=0.9333, risk=0.0667",
        ("test", "pooled"): "answered 10 of 12, coverage=0.8333, "
        "answered-subset accuracy=0.9000, risk=0.1000",
    }


def test_the_raw_only_validation_view_counts_explicit_deferrals_the_resolver_does_not_answer():
    labels = load_labels(RECIPE)
    validation = rows("validation", "plan") + rows("validation", "recovery")
    answers = {e.id: decide(e) for e in validation}
    correct = [chosen(e, answers[e.id]).choice == gold_choice(e, labels) for e in validation]
    confidence = [chosen(e, answers[e.id]).confidence for e in validation]
    raw = evaluate_selective(correct, confidence, GATE)
    assert (raw.n_answered, raw.n_total) == (17, 19)
    assert raw.accuracy == pytest.approx(16 / 17)
    explicit = [e.id for e in validation if chosen(e, answers[e.id]).choice == "review"]
    assert explicit == ["v10", "v11"]


def test_the_resolved_description_guards_a_split_where_nothing_was_answered():
    nothing = evaluate_outcomes([False, False], [True, False])
    assert helpers.describe_resolved(nothing) == (
        "answered 0 of 2, coverage=0.0000, answered-subset accuracy and risk are undefined, "
        "nothing was answered"
    )
    some = evaluate_outcomes([True, True, False], [True, False, True])
    assert helpers.describe_resolved(some) == (
        "answered 2 of 3, coverage=0.6667, answered-subset accuracy=0.5000, risk=0.5000"
    )


def test_side_effect_declaration_matches_the_notebooks_call_sites():
    declared = json.loads((RECIPE / "side_effects.json").read_text())
    assert declared == {
        "schema": 1,
        "sites": {"helpers.queue_snapshot_reviews": 1, "helpers.run_episode": 2},
    }
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text())
    counts = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.walk(ast.parse("".join(cell["source"]))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "helpers"
            ):
                counts[node.func.attr] = counts.get(node.func.attr, 0) + 1
    assert counts["queue_snapshot_reviews"] == 1
    assert counts["run_episode"] == 2


@pytest.mark.parametrize("mode", ["recorded", "live"])
def test_only_recorded_replay_reports_capture_dates(mode, capsys):
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))
    cell = next(c for c in notebook["cells"] if c["id"] == "measured")
    engine = SimpleNamespace(mode=mode, model="example-model")
    if mode == "recorded":
        engine.recorded_dates = ("2026-01-02", "2026-01-03")
    exec("".join(cell["source"]), {"backend": engine, "offline": False, "scored": ["example"]})
    text = capsys.readouterr().out
    assert f"Provenance: {mode}, model example-model" in text
    if mode == "recorded":
        assert "Captured: 2026-01-02, 2026-01-03" in text
        assert "not recorded" not in text
    else:
        assert "Captured:" not in text
        assert "Live answers were not recorded" in text


def test_unattainable_accuracy_defers_even_certain_choices(monkeypatch, capsys):
    """Simulate a live backend that always picks the first legal option with certainty."""
    import jev_cookbook
    from jev_cookbook import style

    def always_first(state, questions, rng):
        answers = helpers.script(state, questions, rng)
        name = "goal" if "goal" in questions else "recovery"
        answers[name] = {k: float(k == state["permitted"][0]) for k in questions[name].criteria}
        return answers

    double = ScriptedBackend(always_first, helpers.SEED)
    double.mode, double.model = "live", "offline-double"
    monkeypatch.setattr(jev_cookbook, "get_backend", lambda **kwargs: double)
    monkeypatch.setattr(style, "apply_style", lambda: None)
    monkeypatch.setattr(style, "run_header", lambda *args, **kwargs: None)
    monkeypatch.setattr(style, "show_answer", lambda answer: None)
    monkeypatch.chdir(RECIPE)
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))
    cells = {c["id"]: "".join(c["source"]) for c in notebook["cells"]}
    ns = {}
    for name in ("setup", "state", "questions", "answer", "python-rule", "evaluation", "measured"):
        exec(cells[name], ns)
    text = capsys.readouterr().out
    assert set(ns["val_confidence"]) == {1.0}
    assert ns["threshold"] is ns["helpers"].NO_GATE
    assert (
        "no confidence gate reaches" in text and "validation raw-only view at the gate" not in text
    )
    assert "test pooled choices answered 0 of 12, coverage=0.0000" in text
    assert "accuracy and risk are undefined" in text
    assert "Live answers were not recorded" in text
    assert len(ns["snapshot_reviews"]) == len(ns["validation"]) + len(ns["test"])
    assert {e["reason"] for e in ns["queued_entries"]} == {"no validated confidence gate"}
    run = ns["demo_run"]
    assert {w["goal"] for w in run["windows"]} == {helpers.FIXED_GOAL}
    assert run["reviews"] and all(
        r["reason"] == "no validated confidence gate" for r in run["reviews"]
    )
    repairs = [r for w in run["windows"] for r in w["repairs"] if "action" in r]
    assert repairs and all(r["action"] == helpers.LEAVE for r in repairs)
    assert run["budgets"]["recoveries"]["used"] == 0
    with pytest.raises(ValueError, match="between 0 and 1"):
        helpers.triage({}, {"belt": helpers.NO_GATE, "power": 0.5})

    def broken_selector(*args, **kwargs):
        raise ValueError("bad confidence input")

    ns["select_confidence_threshold"] = broken_selector
    with pytest.raises(ValueError, match="bad confidence input"):
        exec(cells["python-rule"], ns)
