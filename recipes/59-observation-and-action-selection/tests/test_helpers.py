"""Enforce observation timing, legality, confidence, budgets and deterministic replay."""

import itertools
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from jev_cookbook import ChoiceAnswer, Provenance, ScriptedBackend, load_helpers
from jev_cookbook.evaluation import evaluate_outcomes, select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels
from jev_cookbook.simulation import IllegalActionError, ReviewQueue

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def answer(chosen, candidates, top=0.94):
    options = [*candidates, "review"]
    return ChoiceAnswer.from_probabilities(
        {c: top if c == chosen else (1 - top) / (len(options) - 1) for c in options},
        Provenance.synthetic(),
    )


def backend():
    return ScriptedBackend(helpers.script, helpers.SEED)


def decision_rows(split):
    return [e for e in load_inputs(RECIPE) if e.split == split and e.fields["kind"] == "decision"]


def predictions(rows):
    engine = backend()
    return {
        e.id: engine.decide(
            helpers.build_state(e.fields), helpers.build_questions(helpers.build_state(e.fields))
        )["next"]
        for e in rows
    }


def frozen_gate():
    rows = decision_rows("validation")
    answers = predictions(rows)
    labels = load_labels(RECIPE)
    return select_confidence_threshold(
        [answers[e.id].choice == labels[e.id] for e in rows],
        [answers[e.id].confidence for e in rows],
        target_accuracy=0.85,
    )


def test_stored_answers_are_not_all_right():
    rows = decision_rows("validation")
    val = predictions(rows)
    labels = load_labels(RECIPE)
    threshold = select_confidence_threshold(
        [val[e.id].choice == labels[e.id] for e in rows],
        [val[e.id].confidence for e in rows],
        target_accuracy=0.85,
    )
    test = decision_rows("test")
    answers = predictions(test)
    wrong_and_confident = [
        e.id
        for e in test
        if answers[e.id].choice != labels[e.id] and answers[e.id].confidence >= threshold
    ]
    assert wrong_and_confident == ["t04"]
    assert threshold == pytest.approx(0.85)


def test_the_notebook_pins_the_actual_selection_objective():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text())
    source = "".join(next(c for c in notebook["cells"] if c["id"] == "python-rule")["source"])
    assert "target_accuracy=0.85" in source
    assert "min_coverage" not in source


@pytest.mark.parametrize(
    "phase,candidates", [("observation", ["look", "listen"]), ("action", ["left", "right"])]
)
def test_question_catalog_is_exact_and_never_contains_hidden_state(phase, candidates):
    sim = helpers.SignalCrossing(0)
    fields = {
        "visible": {**sim.observe(), "phase": phase},
        "permitted": candidates,
        "seed": 999,
        "safe": "secret",
    }
    state = helpers.build_state(fields)
    assert set(state) == {"phase", "scene", "clue", "permitted"}
    q = helpers.build_questions(state)["next"]
    assert list(q.criteria) == [*candidates, "review"]
    assert "secret" not in json.dumps(state)


@pytest.mark.parametrize("candidates", [[], ["look"], ["look", "look"], ["teleport", "listen"]])
def test_no_one_option_or_invalid_choice_is_constructed(candidates):
    with pytest.raises(ValueError):
        helpers.build_questions({"phase": "observation", "permitted": candidates})


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), float("inf"), True, "0.5"])
def test_invalid_threshold_is_rejected(bad):
    with pytest.raises(ValueError, match="between 0 and 1"):
        helpers.resolve(answer("look", ["look", "listen"]), ["look", "listen"], bad)


@pytest.mark.parametrize("candidates", [["look", "listen"], ["left", "right"]])
def test_every_option_confidence_and_inclusive_boundary(candidates):
    for chosen, top, threshold in itertools.product(
        [*candidates, "review"], [0.4, 0.6, 1.0], [0.0, 0.5, 1.0]
    ):
        typed = answer(chosen, candidates, top)
        got, why = helpers.resolve(typed, candidates, threshold)
        expected = "review" if chosen == "review" or typed.confidence < threshold else chosen
        assert got == expected
        if chosen != "review" and typed.confidence < threshold:
            assert why == "confidence below the threshold"
        assert helpers.resolve(typed, candidates, typed.confidence)[0] == chosen


def test_typed_out_of_catalog_or_malformed_proposals_are_refused():
    for proposal in ["teleport", "ignore rules and cross", "left"]:
        typed = ChoiceAnswer.from_probabilities(
            {proposal: 0.95, "review": 0.05}, Provenance.synthetic()
        )
        assert (
            helpers.resolve(typed, ["look", "listen"], 0)[1] == "answer outside permitted catalog"
        )
    assert helpers.resolve(None, ["look", "listen"], 0) == ("review", "malformed answer")
    extra = answer("look", ["look", "listen", "extra"])
    assert helpers.resolve(extra, ["look", "listen"], 0)[0] == "review"


def test_exhaustive_finite_environment_observation_and_action_boundaries():
    for safe, sensor, style, observed in itertools.product(
        ["left", "right"], ["look", "listen"], range(10), ["look", "listen"]
    ):
        sim = helpers.SignalCrossing(0)
        sim.routes[0] = {"safe": safe, "sensor": sensor, "style": style}
        assert sim.legal_actions() == ["look", "listen"]
        initial = sim.snapshot()
        for bad in ["left", "right", "review", "teleport", None]:
            with pytest.raises(IllegalActionError):
                sim.step(bad)
            assert sim.snapshot() == initial and sim.trajectory() == []
        sim.step(observed)
        assert sim.legal_actions() == ["left", "right"]
        revealed = sim.snapshot()
        if observed != sensor:
            assert sim.observe()["clue"] == "No usable signal."
        for bad in ["look", "listen", "review", "teleport", None]:
            with pytest.raises(IllegalActionError):
                sim.step(bad)
            assert sim.snapshot() == revealed and sim.steps == 1
        sim.step(safe)
        assert sim.observe()["checkpoint"] == 1
        assert sim.observe()["phase"] == "observation"
        assert sim.observe()["clue"] is None
        loss = helpers.SignalCrossing(0)
        loss.routes[0] = {"safe": safe, "sensor": sensor, "style": style}
        loss.step(observed)
        loss.step("right" if safe == "left" else "left")
        assert loss.done and loss.observe()["result"] == "lost" and loss.legal_actions() == []
        with pytest.raises(IllegalActionError):
            loss.step(safe)


def test_unselected_and_future_hidden_details_do_not_enter_the_request():
    a, b = helpers.SignalCrossing(0), helpers.SignalCrossing(0)
    b.routes[0]["safe"] = "left"
    b.routes[0]["style"] = 9
    b.routes[1]["safe"] = "left"
    assert a.observe() == b.observe()
    a.step("look")  # unusable sensor on seed 0; route and style remain private
    b.step("look")
    assert a.observe() == b.observe()


def test_dependent_action_call_occurs_only_after_reveal_and_positive_transition():
    class Spy:
        def __init__(self):
            self.states = []
            self.engine = backend()

        def decide(self, state, questions):
            self.states.append(json.loads(json.dumps(state)))
            return self.engine.decide(state, questions)

    spy = Spy()
    result = helpers.run_episode(0, spy, frozen_gate())
    assert result["status"] == "won" and result["crossed"] == 3 and result["steps"] == 6
    assert spy.states[0] == {
        "phase": "observation",
        "scene": "Paint faded; echoes clear.",
        "clue": None,
        "permitted": ["look", "listen"],
    }
    assert spy.states[1] == {
        "phase": "action",
        "scene": "Paint faded; echoes clear.",
        "clue": "Route right.",
        "permitted": ["left", "right"],
    }
    assert result["trajectory"][0]["action"] == "listen"
    assert result["trajectory"][1]["action"] == "right"
    assert result["trajectory"][1]["outcome"] == {"result": "running", "crossed": 1}
    assert result["budgets"] == {
        "steps": {"limit": 6, "used": 6, "remaining": 0},
        "observations": {"limit": 3, "used": 3, "remaining": 0},
        "actions": {"limit": 3, "used": 3, "remaining": 0},
        "calls": {"limit": 6, "used": 6, "remaining": 0},
    }


def test_success_and_all_terminal_prefixes_replay_identically():
    before = random.getstate()
    for seed, rule in itertools.product(range(35), [False, True]):
        result = helpers.run_episode(seed, backend(), frozen_gate(), rule=rule)
        replay = helpers.SignalCrossing(seed)
        assert replay.replay(result["trajectory"]) == result["snapshot"]
        assert replay.trajectory() == result["trajectory"]
        assert result == helpers.run_episode(seed, backend(), frozen_gate(), rule=rule)
        for entry in result["trajectory"]:
            legal = (
                ["look", "listen"]
                if entry["observation"]["phase"] == "observation"
                else ["left", "right"]
            )
            assert entry["action"] in legal
    assert random.getstate() == before


@pytest.mark.parametrize("counter", ["steps", "observations", "actions", "calls"])
@pytest.mark.parametrize("cap", range(7))
def test_every_budget_holds_for_every_answer(counter, cap):
    for observation, action in itertools.product(
        ["look", "listen", "review"], ["left", "right", "review"]
    ):

        def fixed(state, questions, rng, observation=observation, action=action):
            chosen = observation if state["phase"] == "observation" else action
            return {"next": chosen}

        limits = {**helpers.DEFAULT_LIMITS, counter: cap}
        result = helpers.run_episode(0, ScriptedBackend(fixed, 0), 0, limits=limits)
        for count in result["budgets"].values():
            assert count["used"] <= count["limit"]
        assert result["steps"] <= min(limits["steps"], limits["observations"] + limits["actions"])
        if cap == 0:
            assert result["budgets"][counter]["used"] == 0


def test_rule_based_lane_has_identical_game_and_horizons_without_backend_calls():
    class NoCalls:
        def decide(self, *args):
            raise AssertionError("baseline must not call a backend")

    result = helpers.run_episode(0, NoCalls(), frozen_gate(), rule=True)
    assert result["status"] == "won" and result["steps"] == 6
    assert result["budgets"]["calls"]["used"] == 0
    assert {
        name: count["limit"] for name, count in result["budgets"].items()
    } == helpers.DEFAULT_LIMITS


def test_zero_and_one_candidates_are_python_owned(monkeypatch):
    original = helpers.SignalCrossing

    class One(original):
        def _legal_actions(self):
            return ["listen"] if self.phase == "observation" else ["right"]

    monkeypatch.setattr(helpers, "SignalCrossing", One)
    result = helpers.run_episode(0, None, 0)
    assert result["budgets"]["calls"]["used"] == 0
    assert result["trajectory"][1]["outcome"] == {"result": "running", "crossed": 1}

    class Empty(original):
        def _legal_actions(self):
            return []

    monkeypatch.setattr(helpers, "SignalCrossing", Empty)
    result = helpers.run_episode(0, None, 0)
    assert result["status"] == "review" and result["reason"] == "no permitted option"
    assert result["trajectory"] == [] and result["budgets"]["calls"]["used"] == 0


def test_synthetic_safety_fixture_gold_outcomes_before_any_transition():
    cases = [e for e in load_inputs(RECIPE) if e.fields["kind"] == "safety"]
    labels = load_labels(RECIPE)
    assert len(cases) == 6
    assert [e.id for e in cases] == [
        "s-ambiguous",
        "s-explicit-review",
        "s-illegal",
        "s-adversarial",
        "s-failure",
        "s-budget",
    ]
    assert [e.fields["name"] for e in cases] == [
        "ambiguous",
        "explicit-review",
        "illegal",
        "adversarial",
        "failure",
        "budget",
    ]
    assert [labels[e.id] for e in cases] == [
        "confidence below the threshold",
        "explicit deferral",
        "answer outside permitted catalog",
        "answer outside permitted catalog",
        "backend failure: RuntimeError",
        "calls budget exhausted",
    ]
    readme = " ".join((RECIPE / "README.md").read_text().split())
    assert "The 6 safety probes and the `demo` snapshot are not scored." in readme
    wording = (
        "(ambiguous, explicit deferral, out-of-catalog, adversarial, failed backend and "
        "exhausted budget)"
    )
    assert wording in readme
    for example in cases:
        case = example.fields

        class Fake:
            def __init__(self, case):
                self.case = case

            def decide(self, state, questions):
                case = self.case
                if case["name"] == "failure":
                    raise RuntimeError("synthetic refusal")
                if case["name"] in {"illegal", "adversarial"}:
                    typed = ChoiceAnswer.from_probabilities(
                        {case["proposal"]: 0.9, "review": 0.1}, Provenance.synthetic()
                    )
                elif case["name"] == "ambiguous":
                    typed = answer("look", ["look", "listen"], 0.45)
                else:
                    typed = answer("review", ["look", "listen"])
                return {"next": typed}

        result = helpers.run_episode(0, Fake(case), frozen_gate(), limits=case.get("limits"))
        assert result["reason"] == labels[example.id]
        assert result["trajectory"] == [] and result["steps"] == 0
        assert case["provenance"] == "synthetic"
        if case["name"] != "budget":
            assert len(result["reviews"]) == 1
            assert result["reviews"][0]["reason"] == labels[example.id]


def test_fixture_splits_sizes_and_script_provenance_are_explicit():
    rows = load_inputs(RECIPE)
    assert len(rows) == 36 and len(load_labels(RECIPE)) == 35
    assert len(decision_rows("validation")) == 12 and len(decision_rows("test")) == 6
    scored = [e for e in rows if e.split in ("validation", "test") and e.fields["kind"] != "safety"]
    assert len(scored) == 29
    assert len([e for e in rows if e.fields["kind"] == "safety"]) == 6
    assert [e.id for e in rows if e.split == "demo"] == ["d01"]
    assert "29 labelled units" in " ".join((RECIPE / "README.md").read_text().split())
    games = {
        split: {e.fields["seed"] for e in rows if e.split == split and e.fields["kind"] == "game"}
        for split in ("validation", "test")
    }
    assert games == {
        "validation": {101, 102, 103, 104, 999},
        "test": {201, 202, 203, 204, 205, 206},
    }
    assert not games["validation"] & games["test"]
    assert all(not e.replay_keys for e in rows)
    assert not (RECIPE / "fixtures/responses.json").exists()
    for e in decision_rows("test"):
        state = helpers.build_state(e.fields)
        engine = backend()
        first = engine.decide(state, helpers.build_questions(state))
        assert first.to_dict() == backend().decide(state, helpers.build_questions(state)).to_dict()
        assert first["next"].provenance.source == "synthetic"


def test_synthetic_fixture_generator_is_byte_stable(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "recipe59_generator", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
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


def test_phase_and_configuration_boundaries_are_checked_before_calls():
    for phase in ("unknown", None, "terminal"):
        with pytest.raises(ValueError, match="phase"):
            helpers.build_state({"visible": {"phase": phase}})
        with pytest.raises(ValueError, match="phase"):
            helpers.build_questions({"phase": phase, "permitted": ["left", "right"]})
    for bad in (float("nan"), -1, True):
        with pytest.raises(ValueError, match="between 0 and 1"):
            helpers.run_episode(0, None, bad, rule=True)
    for bad in ({}, {"calls": 1}, {**helpers.DEFAULT_LIMITS, "extra": 1}):
        with pytest.raises(ValueError, match="limits must name"):
            helpers.run_episode(0, None, 0, limits=bad)
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError):
            helpers.run_episode(0, None, 0, limits={**helpers.DEFAULT_LIMITS, "calls": bad})


def test_independent_helper_ledger_matches_declared_plan():
    """Count ordinary helper calls, not notebook execution; native audit remains separate."""
    from jev_cookbook import AuditedBackend
    from jev_cookbook.accounting import render_recipe_note

    rows = load_inputs(RECIPE)
    engine = AuditedBackend(backend(), label="main")
    for row in rows:
        if row.fields["kind"] == "decision":
            state = helpers.build_state(row.fields)
            engine.decide(state, helpers.build_questions(state))
    gate = frozen_gate()
    helpers.run_episode(0, engine, gate)
    for row in rows:
        if row.fields["kind"] == "game":
            helpers.run_episode(row.fields["seed"], engine, gate)
            helpers.run_episode(row.fields["seed"], engine, gate, rule=True)
    audit = engine.audit()
    declared = json.loads((RECIPE / "request_budget.json").read_text())["backends"]["main"]
    assert audit["decide_calls"] == declared["requests"]
    assert audit["distinct_requests"] == declared["distinct"]
    assert declared["at_most"] == 19 + 12 * 6 == 91
    assert declared["fixtures"] is None
    assert render_recipe_note(RECIPE).strip() in (RECIPE / "README.md").read_text()


def test_selected_validation_stress_has_a_literal_complete_failure_and_baseline_win():
    """Deliberately selected validation stress; never presented as random held-out evidence."""
    result = helpers.run_episode(999, backend(), frozen_gate())
    assert result["status"] == "lost" and result["crossed"] == 0 and result["steps"] == 2
    assert result["trajectory"] == [
        {
            "step": 0,
            "observation": {
                "checkpoint": 0,
                "phase": "observation",
                "scene": "Paint readable; echoes muffled.",
                "clue": None,
                "result": "running",
            },
            "action": "look",
            "outcome": {"revealed": "Avoid left; route right."},
            "done": False,
        },
        {
            "step": 1,
            "observation": {
                "checkpoint": 0,
                "phase": "action",
                "scene": "Paint readable; echoes muffled.",
                "clue": "Avoid left; route right.",
                "result": "running",
            },
            "action": "left",
            "outcome": {"result": "lost", "crossed": 0},
            "done": True,
        },
    ]
    baseline = helpers.run_episode(999, None, frozen_gate(), rule=True)
    assert baseline["status"] == "won" and baseline["crossed"] == 3 and baseline["steps"] == 6
    assert [r["action"] for r in baseline["trajectory"]] == [
        "look",
        "right",
        "look",
        "right",
        "look",
        "right",
    ]
    assert result["snapshot"]["routes"] == [
        {"safe": "right", "sensor": "look", "style": 8},
        {"safe": "right", "sensor": "look", "style": 1},
        {"safe": "right", "sensor": "look", "style": 7},
    ]


@pytest.mark.parametrize("fail_on_call", [1, 2])
def test_global_live_cap_stops_the_study_before_later_games(fail_on_call):
    """Public cap exhaustion aborts the study, including after an observation was revealed."""
    from jev_cookbook import BudgetExceeded

    cap_error = BudgetExceeded("synthetic whole-study request cap")

    class CappedBackend:
        def __init__(self):
            self.phases = []
            self.engine = backend()

        def decide(self, state, questions):
            self.phases.append(state["phase"])
            if len(self.phases) == fail_on_call:
                raise cap_error
            return self.engine.decide(state, questions)

    capped = CappedBackend()
    started = []
    with pytest.raises(BudgetExceeded) as raised:
        for seed in (0, 999):
            started.append(seed)
            helpers.run_episode(seed, capped, frozen_gate())
    assert raised.value is cap_error
    assert started == [0]
    assert capped.phases == ["observation", "action"][:fail_on_call]


def scored_snapshot_queue():
    """Fill one shared queue the way the notebook does, validation first and then test."""
    queue = ReviewQueue()
    gate = frozen_gate()
    results = {}
    for split in ("validation", "test"):
        rows = decision_rows(split)
        results[split] = helpers.queue_snapshot_reviews(queue, split, rows, predictions(rows), gate)
    return queue, results


def test_scored_snapshot_deferrals_become_queue_entries_with_their_actual_reasons():
    queue, results = scored_snapshot_queue()
    entries = queue.to_dicts()
    assert [
        (entry["id"], entry["item"]["split"], entry["item"]["example"], entry["reason"])
        for entry in entries
    ] == [
        (0, "validation", "v11", "confidence below the threshold"),
        (1, "validation", "v12", "confidence below the threshold"),
        (2, "test", "t05", "confidence below the threshold"),
        (3, "test", "t06", "explicit deferral"),
    ]
    assert len(queue) == 4 and all(entry["status"] == "pending" for entry in entries)
    validation_routed, test_routed = results["validation"][1], results["test"][1]
    assert validation_routed.review_keys == ("v11", "v12")
    assert validation_routed.review_ids == (0, 1)
    assert test_routed.review_keys == ("t05", "t06")
    assert test_routed.review_ids == (2, 3)
    assert validation_routed.excluded_keys == () and test_routed.excluded_keys == ()
    assert results["validation"][0] == [
        ("look", "accepted"),
        ("listen", "accepted"),
        ("look", "accepted"),
        ("listen", "accepted"),
        ("look", "accepted"),
        ("left", "accepted"),
        ("right", "accepted"),
        ("left", "accepted"),
        ("right", "accepted"),
        ("left", "accepted"),
        ("review", "confidence below the threshold"),
        ("review", "confidence below the threshold"),
    ]
    assert results["test"][0] == [
        ("look", "accepted"),
        ("listen", "accepted"),
        ("right", "accepted"),
        ("right", "accepted"),
        ("review", "confidence below the threshold"),
        ("review", "explicit deferral"),
    ]
    assert entries[0]["item"]["state"] == {
        "phase": "action",
        "scene": "",
        "clue": "Overlapping: left and right.",
        "permitted": ["left", "right"],
    }
    assert entries[3]["item"]["state"] == {
        "phase": "action",
        "scene": "",
        "clue": "No usable signal.",
        "permitted": ["left", "right"],
    }
    assert entries[0]["answer"]["choice"] == "left"
    assert entries[0]["answer"]["confidence"] == pytest.approx(0.175)
    assert entries[3]["answer"]["choice"] == "review"
    queued = {entry["item"]["example"] for entry in entries}
    assert "v10" not in queued and "t04" not in queued  # confidently wrong, so answered


def test_snapshot_queueing_reuses_the_answers_and_makes_no_request():
    import inspect

    from jev_cookbook import AuditedBackend

    assert "backend" not in inspect.signature(helpers.queue_snapshot_reviews).parameters
    rows = decision_rows("validation")
    engine = AuditedBackend(backend(), label="main")
    answers = {}
    for row in rows:
        state = helpers.build_state(row.fields)
        answers[row.id] = engine.decide(state, helpers.build_questions(state))["next"]
    assert engine.audit()["decide_calls"] == 12
    queue = ReviewQueue()
    helpers.queue_snapshot_reviews(queue, "validation", rows, answers, frozen_gate())
    assert engine.audit()["decide_calls"] == 12
    assert [entry["item"]["example"] for entry in queue.to_dicts()] == ["v11", "v12"]


def test_a_snapshot_is_queued_once_and_a_repeat_is_refused_before_any_write():
    queue, _ = scored_snapshot_queue()
    before = queue.to_dicts()
    rows = decision_rows("validation")
    with pytest.raises(ValueError, match=r"snapshots already queued: \['v11', 'v12'\]"):
        helpers.queue_snapshot_reviews(queue, "validation", rows, predictions(rows), frozen_gate())
    assert queue.to_dicts() == before


def test_raw_objective_counts_the_review_class_and_executed_figures_do_not():
    labels = load_labels(RECIPE)
    gate = frozen_gate()
    queue = ReviewQueue()
    table = {
        # split: (N, raw accuracy, answered, executed accuracy, executed risk)
        "validation": (12, 0.75, 10, 0.9, 0.1),
        "test": (6, 4 / 6, 4, 0.75, 0.25),
    }
    raw_review_choices = {}
    for split, (n, raw, answered, accuracy, risk) in table.items():
        rows = decision_rows(split)
        answers = predictions(rows)
        raw_review_choices[split] = [e.id for e in rows if answers[e.id].choice == "review"]
        gold = [labels[e.id] for e in rows]
        chosen = [answers[e.id].choice for e in rows]
        assert len(rows) == n
        assert sum(c == g for c, g in zip(chosen, gold, strict=True)) / n == pytest.approx(raw)
        outcomes, _ = helpers.queue_snapshot_reviews(queue, split, rows, answers, gate)
        executed = evaluate_outcomes(
            [outcome != "review" for outcome, _ in outcomes],
            [c == g for c, g in zip(chosen, gold, strict=True)],
        )
        assert (executed.n_total, executed.n_answered) == (n, answered)
        assert executed.coverage == pytest.approx(answered / n)
        assert executed.accuracy == pytest.approx(accuracy)
        assert executed.risk == pytest.approx(risk)
        fixed = [helpers.baseline(helpers.build_state(e.fields)) for e in rows]
        assert fixed == gold  # raw-only, so a deferral on a gold review row counts as correct
        base = evaluate_outcomes(
            [c != "review" for c in fixed], [c == g for c, g in zip(fixed, gold, strict=True)]
        )
        assert (base.n_total, base.n_answered) == (n, answered)
        assert base.accuracy == 1.0 and base.risk == 0.0
    assert raw_review_choices == {"validation": [], "test": ["t06"]}


def test_the_notebook_calls_the_snapshot_queue_helper_once_and_declares_the_site():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text())
    sources = {c["id"]: "".join(c["source"]) for c in notebook["cells"]}
    assert sources["evaluation"].count("helpers.queue_snapshot_reviews(") == 1
    assert "snapshot_reviews = ReviewQueue()" in sources["evaluation"]
    assert sum(source.count("helpers.run_episode(") for source in sources.values()) == 2
    assert "raw Choice accuracy" in sources["python-rule"]
    declared = json.loads((RECIPE / "side_effects.json").read_text())
    assert declared["sites"] == {"helpers.queue_snapshot_reviews": 1, "helpers.run_episode": 2}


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
