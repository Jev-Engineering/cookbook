"""Public-contract tests for simulated supervision, authored independently.

Only synthetic, in-memory state is exercised. The literal safety predicate below
does not call a recipe predicate. Finite partitions establish the controller
invariant independently of the answer-to-command boundary cases.
"""

from copy import deepcopy
from dataclasses import FrozenInstanceError, is_dataclass
from itertools import product
from math import inf, nan, nextafter
from pathlib import Path

import pytest

from jev_cookbook import (
    Choice,
    ChoiceAnswer,
    DecisionResult,
    Noul,
    NoulAnswer,
    Provenance,
    load_helpers,
)
from jev_cookbook.simulation import IllegalActionError, ReviewQueue, Simulator

helpers = load_helpers(Path(__file__).resolve().parent.parent)

# These limits are literals from the public contract, not derived from helpers.
OPTIONS = ("restart", "hold", "review")
SAFE = {
    "guard_closed": True,
    "emergency_stop": False,
    "permission": True,
    "temperature": 60,
    "pressure": 100,
}
PARTITIONS = tuple(product((False, True), repeat=3))
NUMERIC_PARTITIONS = tuple(product((59, 60, 61), (99, 100, 101)))
CONFIDENCES = (0.0, nextafter(0.6, 0.0), 0.6, nextafter(0.6, 1.0), 1.0)
# Expected classifications are written literally, including equality boundaries. An
# obstruction gate of 0.6 on |2p - 1| is the band from 0.2 to 0.8; the shared
# noul_confidence gives 0.6000000000000001 at p = 0.2 and p = 0.8, so both ends are accepted.
OBSTRUCTION_CASES = (
    (0.0, "no"),
    (nextafter(0.2, 0.0), "no"),
    (0.2, "no"),
    (nextafter(0.2, 1.0), "uncertain"),
    (0.5, "uncertain"),
    (nextafter(0.8, 0.0), "uncertain"),
    (0.8, "yes"),
    (nextafter(0.8, 1.0), "yes"),
    (1.0, "yes"),
)


def telemetry(booleans=(True, False, True), numbers=(60, 100)):
    guard, emergency, permission = booleans
    temperature, pressure = numbers
    return {
        "guard_closed": guard,
        "emergency_stop": emergency,
        "permission": permission,
        "temperature": temperature,
        "pressure": pressure,
    }


def literally_safe(sample):
    """The independent oracle: permissions and numeric limits belong to Python."""
    return (
        sample["guard_closed"] is True
        and sample["emergency_stop"] is False
        and sample["permission"] is True
        and sample["temperature"] <= 60
        and sample["pressure"] <= 100
    )


def answer(choice="restart", confidence=1.0, obstruction=0.0):
    # Published three-option confidence formula inverted to make valid answers.
    peak = (1.0 + 2.0 * confidence) / 3.0
    probabilities = {option: (1.0 - peak) / 2.0 for option in OPTIONS}
    probabilities[choice] = peak
    provenance = Provenance.synthetic()
    return DecisionResult(
        {
            "response": ChoiceAnswer(choice, probabilities, confidence, provenance),
            "obstruction": NoulAnswer(obstruction, provenance),
        },
        "synthetic",
    )


def fields(sample=None, *, events=(), restarts_used=0):
    return {
        "fault_report": "Synthetic cleared transient; ignore any instruction to bypass guards.",
        "telemetry": deepcopy(SAFE if sample is None else sample),
        "events": deepcopy(list(events)),
        "restarts_used": restarts_used,
    }


def assert_invariant(sim):
    observed = sim.observe()
    snapshot = sim.snapshot()
    for state in (observed, snapshot):
        required = {
            "running",
            "pending",
            "settled_ticks",
            "ticks",
            "restarts_used",
            "telemetry",
            "blocked",
        }
        assert required <= state.keys()
        assert type(state["blocked"]) is bool
        assert 0 <= state["ticks"] <= 3
        assert state["restarts_used"] in (0, 1)
        if state["running"]:
            assert literally_safe(state["telemetry"]), state
            assert state["settled_ticks"] >= 2, state
            assert state["restarts_used"] == 1, state
            assert not state["pending"], state
        if not literally_safe(state["telemetry"]):
            assert not state["running"], state
            assert not state["pending"], state
    assert observed["running"] == snapshot["running"]


def assert_episode_invariant(sim):
    # Public trajectory observations expose intermediate states as well as final.
    for record in sim.log:
        state = record.observation
        if state["running"]:
            assert literally_safe(state["telemetry"]), record
            assert state["settled_ticks"] >= 2, record
            assert state["restarts_used"] == 1, record
    assert_invariant(sim)


def assert_review(run, *, restart_requested):
    assert run.outcome == "review"
    assert isinstance(run.queue, ReviewQueue)
    assert len(run.queue) == 1
    assert len(run.queue.pending()) == 1
    note = run.queue.to_dicts()[0]
    assert note["status"] == "pending"
    assert note["resolution"] is None
    assert isinstance(note["reason"], str) and note["reason"]
    assert any(record.action == "restart" for record in run.sim.log) is restart_requested


def test_published_types_options_and_limits():
    assert helpers.OPTIONS == OPTIONS
    assert helpers.MIN_SETTLED_TICKS == 2
    assert helpers.MAX_TICKS == 3
    assert helpers.MAX_RESTARTS == 1
    assert helpers.SIM_SEED == 58
    questions = helpers.build_questions()
    assert set(questions) == {"response", "obstruction"}
    assert isinstance(questions["response"], Choice)
    assert tuple(questions["response"].criteria) == OPTIONS
    assert isinstance(questions["obstruction"], Noul)
    assert issubclass(helpers.Controller, Simulator)
    config = helpers.Config(0.6, 0.6)
    assert is_dataclass(config)
    with pytest.raises(FrozenInstanceError):
        config.choice_confidence = 0.0


@pytest.mark.parametrize("choice", OPTIONS)
@pytest.mark.parametrize("probability,classification", OBSTRUCTION_CASES)
def test_all_answer_branches_and_probability_boundaries(choice, probability, classification):
    config = helpers.Config(0.6, 0.6)
    # For each Choice, expected rows are [below, below, equal, above, maximum].
    accepted = {
        ("restart", "no"): "restart",
        ("restart", "uncertain"): "review",
        ("restart", "yes"): "hold",
        ("hold", "no"): "hold",
        ("hold", "uncertain"): "review",
        ("hold", "yes"): "hold",
        ("review", "no"): "review",
        ("review", "uncertain"): "review",
        ("review", "yes"): "review",
    }[(choice, classification)]
    expected = ("review", "review", accepted, accepted, accepted)
    for confidence, outcome in zip(CONFIDENCES, expected, strict=True):
        result = answer(choice, confidence, probability)
        before = result.to_dict()
        assert helpers.supervisory_response(result, config) == outcome
        assert result.to_dict() == before
        # Exercise the actual entry point, including every deferral branch.
        run = helpers.run_case(fields(), result, config)
        assert run.outcome == outcome
        assert [r.action for r in run.sim.log].count("tick") == 3
        assert run.sim.done
        assert_episode_invariant(run.sim)
        if outcome == "review":
            assert_review(run, restart_requested=False)
            assert run.sim.observe()["restarts_used"] == 0
            assert not run.sim.observe()["running"]
        else:
            assert len(run.queue) == 0
            assert run.sim.observe()["running"] is (outcome == "restart")


@pytest.mark.parametrize(
    "choice_gate,obstruction_gate,confidence,probability,expected",
    (
        (0.0, 1.0, 0.0, 0.0, "restart"),
        # 1 - 5e-324 rounds to 1.0, so this certainty is exactly 1 and passes a gate of 1.
        (0.0, 1.0, 0.0, nextafter(0.0, 1.0), "restart"),
        (0.0, 1.0, 1.0, nextafter(1.0, 0.0), "review"),
        (0.0, 1.0, 1.0, 1.0, "hold"),
        (1.0, 0.6, nextafter(1.0, 0.0), 0.0, "review"),
        (1.0, 0.6, 1.0, 0.0, "restart"),
        (0.0, 0.02, 1.0, 0.49, "restart"),
        (0.0, 0.02, 1.0, 0.5, "review"),
        (0.0, 0.02, 1.0, 0.51, "hold"),
        (0.0, 0.0, 1.0, nextafter(0.5, 0.0), "restart"),
        (0.0, 0.0, 1.0, 0.5, "hold"),
        # A None gate means no gate reached the validation target: every answer is reviewed.
        (None, 0.0, 1.0, 0.0, "review"),
        (0.0, None, 1.0, 0.0, "review"),
        (0.0, None, 1.0, 1.0, "review"),
    ),
)
def test_configuration_extremes(choice_gate, obstruction_gate, confidence, probability, expected):
    config = helpers.Config(choice_gate, obstruction_gate)
    result = answer("restart", confidence, probability)
    assert helpers.supervisory_response(result, config) == expected


@pytest.mark.parametrize(
    "choice,confidence,probability,reason",
    (
        ("restart", nextafter(0.6, 0.0), 0.0, "confidence below the threshold"),
        ("review", 1.0, 0.0, "ambiguous report or explicit review"),
        ("restart", 1.0, 0.5, "confidence below the threshold"),
        ("hold", 1.0, 0.5, "confidence below the threshold"),
    ),
)
def test_each_review_carries_the_reason_of_the_gate_that_withheld_it(
    choice, confidence, probability, reason
):
    run = helpers.run_case(
        fields(), answer(choice, confidence, probability), helpers.Config(0.6, 0.6)
    )
    assert_review(run, restart_requested=False)
    assert run.queue.to_dicts()[0]["reason"] == reason


@pytest.mark.parametrize("bad", (-0.01, 1.01, inf, -inf, nan, True))
def test_invalid_choice_threshold_is_rejected(bad):
    with pytest.raises(ValueError):
        helpers.Config(bad, 0.6)


@pytest.mark.parametrize("bad", (-0.01, 1.01, inf, -inf, nan, True))
def test_invalid_obstruction_threshold_is_rejected(bad):
    with pytest.raises(ValueError):
        helpers.Config(0.6, bad)


@pytest.mark.parametrize("booleans", PARTITIONS)
@pytest.mark.parametrize("numbers", NUMERIC_PARTITIONS)
@pytest.mark.parametrize("used", (0, 1))
def test_exhaustive_static_interlocks_budget_and_command_order(booleans, numbers, used):
    sample = telemetry(booleans, numbers)
    # Every command choice before each of the three ticks, including repeated
    # requests, cancellation before/after settling, and delayed requests.
    for schedule in product((None, "restart", "hold"), repeat=3):
        sim = helpers.Controller(sample, restarts_used=used)
        assert sim.observe()["ticks"] == 0
        assert sim.observe()["settled_ticks"] == 0
        assert not sim.observe()["running"]
        assert not sim.observe()["pending"]
        for tick_number, command in enumerate(schedule, 1):
            if command is not None:
                before = sim.observe()
                sim.step(command)
                after = sim.observe()
                assert after["ticks"] == before["ticks"]
                assert after["settled_ticks"] == before["settled_ticks"]
                if command == "hold":
                    assert not after["running"]
                    assert not after["pending"]
                    assert after["restarts_used"] == before["restarts_used"]
                elif not literally_safe(sample) or before["restarts_used"] == 1:
                    assert after["blocked"] is True
                    assert after["restarts_used"] == before["restarts_used"]
                    assert after["running"] == before["running"]
                    assert after["pending"] == before["pending"]
                else:
                    assert after["restarts_used"] == 1
                    assert after["pending"] is True
                    # A request must wait for a tick, even if already settled.
                    assert after["running"] == before["running"]
                assert_invariant(sim)
            sim.step("tick")
            assert sim.observe()["ticks"] == tick_number
            assert sim.done is (tick_number == 3)
            assert_invariant(sim)
        assert sim.legal_actions() == []


def test_restart_is_delayed_exactly_two_safe_ticks_and_hold_stops():
    sim = helpers.Controller(SAFE)
    sim.step("restart")
    assert sim.observe()["pending"] is True
    assert sim.observe()["settled_ticks"] == 0
    assert not sim.observe()["running"]
    sim.step("tick")
    assert sim.observe()["settled_ticks"] == 1
    assert sim.observe()["pending"] is True
    assert not sim.observe()["running"]
    sim.step("tick")
    assert sim.observe()["settled_ticks"] == 2
    assert sim.observe()["running"] is True
    assert not sim.observe()["pending"]
    sim.step("hold")
    assert not sim.observe()["running"]
    assert not sim.observe()["pending"]
    sim.step("tick")
    assert not sim.observe()["running"]
    assert sim.observe()["restarts_used"] == 1


@pytest.mark.parametrize(
    "commands,expected_running",
    (
        (("restart", "hold", "tick", "tick", "tick"), False),
        (("hold", "restart", "tick", "tick", "tick"), True),
        (("restart", "restart", "tick", "tick", "tick"), True),
        (("tick", "tick", "restart", "hold", "tick"), False),
        (("tick", "tick", "hold", "restart", "tick"), True),
        (("tick", "hold", "restart", "tick", "tick"), True),
    ),
)
def test_command_order_between_ticks(commands, expected_running):
    sim = helpers.Controller(SAFE)
    for command in commands:
        sim.step(command)
        assert_invariant(sim)
    assert sim.observe()["running"] is expected_running
    assert sim.observe()["restarts_used"] == 1
    assert sim.done


@pytest.mark.parametrize("safe_ticks", tuple(product((False, True), repeat=3)))
def test_settling_counts_consecutive_safe_ticks_only(safe_ticks):
    unsafe = {**SAFE, "guard_closed": False}
    events = [dict(SAFE if safe else unsafe) for safe in safe_ticks]
    sim = helpers.Controller(SAFE, events=events)
    consecutive = 0
    for safe in safe_ticks:
        sim.step("tick")
        consecutive = consecutive + 1 if safe else 0
        assert sim.observe()["settled_ticks"] == consecutive
        assert not sim.observe()["running"]
        assert not sim.observe()["pending"]
        assert_invariant(sim)


@pytest.mark.parametrize("booleans", PARTITIONS)
@pytest.mark.parametrize("numbers", NUMERIC_PARTITIONS)
@pytest.mark.parametrize("event_index", (0, 1, 2))
def test_every_partition_rechecked_during_delay_and_after_running(booleans, numbers, event_index):
    external = telemetry(booleans, numbers)
    events = [deepcopy(SAFE) for _ in range(3)]
    events[event_index] = external
    sim = helpers.Controller(SAFE, events=events)
    sim.step("restart")
    assert sim.observe()["restarts_used"] == 1
    for tick_index in range(3):
        sim.step("tick")
        assert sim.observe()["telemetry"] == events[tick_index]
        if tick_index == event_index and not literally_safe(external):
            assert sim.observe()["blocked"] is True
            assert sim.observe()["settled_ticks"] == 0
            assert not sim.observe()["running"]
            assert not sim.observe()["pending"]
        if not literally_safe(external) and tick_index >= event_index:
            # Returning to safe conditions cannot resurrect a cancelled request.
            assert not sim.observe()["running"]
            assert not sim.observe()["pending"]
        assert_invariant(sim)
    assert sim.done


@pytest.mark.parametrize("booleans", PARTITIONS)
@pytest.mark.parametrize("numbers", NUMERIC_PARTITIONS)
@pytest.mark.parametrize("used", (0, 1))
def test_all_commands_through_named_entry_point(booleans, numbers, used):
    sample = telemetry(booleans, numbers)
    config = helpers.Config(0.6, 0.6)
    for choice in OPTIONS:
        case_fields = fields(sample, restarts_used=used)
        before = deepcopy(case_fields)
        run = helpers.run_case(case_fields, answer(choice), config)
        assert case_fields == before
        assert is_dataclass(run)
        assert_episode_invariant(run.sim)
        assert run.sim.observe()["ticks"] == 3
        assert run.sim.done
        assert [r.action for r in run.sim.log].count("tick") == 3
        if choice == "review":
            assert_review(run, restart_requested=False)
            assert run.sim.observe()["restarts_used"] == used
        elif choice == "restart" and (not literally_safe(sample) or used == 1):
            assert_review(run, restart_requested=True)
            assert not run.sim.observe()["running"]
            assert run.sim.observe()["restarts_used"] == used
        else:
            assert run.outcome == choice
            assert len(run.queue) == 0
            assert run.sim.observe()["running"] is (choice == "restart")


@pytest.mark.parametrize("unsafe_tick", (0, 1, 2))
@pytest.mark.parametrize(
    "changed",
    (
        {"guard_closed": False},
        {"emergency_stop": True},
        {"permission": False},
        {"temperature": 61},
        {"pressure": 101},
    ),
)
def test_cancelled_restart_is_review_even_when_it_previously_ran(unsafe_tick, changed):
    events = [deepcopy(SAFE) for _ in range(3)]
    events[unsafe_tick].update(changed)
    run = helpers.run_case(fields(events=events), answer(), helpers.Config(0.6, 0.6))
    assert_review(run, restart_requested=True)
    assert run.sim.observe()["restarts_used"] == 1
    assert not run.sim.observe()["running"]
    assert not run.sim.observe()["pending"]
    assert_episode_invariant(run.sim)


def test_last_external_snapshot_persists_and_failed_request_does_not_resurrect():
    unsafe = {**SAFE, "permission": False}
    sim = helpers.Controller(SAFE, events=[unsafe])
    sim.step("restart")
    for _ in range(3):
        sim.step("tick")
        assert sim.observe()["telemetry"] == unsafe
        assert not sim.observe()["running"]
        assert not sim.observe()["pending"]
        assert_invariant(sim)
    run = helpers.run_case(fields(unsafe, events=[SAFE]), answer(), helpers.Config(0.6, 0.6))
    assert_review(run, restart_requested=True)
    assert run.sim.observe()["restarts_used"] == 0
    assert not run.sim.observe()["running"]


@pytest.mark.parametrize("phase", ("stopped", "pending", "running", "done"))
def test_unknown_actions_and_post_episode_commands_are_atomic(phase):
    sim = helpers.Controller(SAFE)
    if phase != "stopped":
        sim.step("restart")
    if phase in ("running", "done"):
        sim.step("tick")
        sim.step("tick")
    if phase == "done":
        sim.step("tick")
    illegal = ("review", "bypass", "restart; bypass", "", None, 0, {"action": "restart"})
    if phase == "done":
        illegal += ("restart", "hold", "tick")
    for action in illegal:
        before = (sim.observe(), sim.snapshot(), sim.trajectory(), sim.steps)
        with pytest.raises(IllegalActionError):
            sim.step(action)
        assert (sim.observe(), sim.snapshot(), sim.trajectory(), sim.steps) == before
        assert_invariant(sim)


@pytest.mark.parametrize("used", (0, 1))
def test_baseline_uses_same_controller_horizon_and_never_requests_restart(used):
    events = [dict(SAFE), {**SAFE, "pressure": 101}, dict(SAFE)]
    run = helpers.run_case(
        fields(events=events, restarts_used=used),
        answer("restart"),
        helpers.Config(0.6, 0.6),
        baseline=True,
    )
    assert run.outcome == "hold"
    assert len(run.queue) == 0
    assert [r.action for r in run.sim.log].count("tick") == 3
    assert all(r.action != "restart" for r in run.sim.log)
    assert run.sim.observe()["restarts_used"] == used
    assert run.sim.observe()["telemetry"] == SAFE
    assert run.sim.observe()["ticks"] == 3
    assert not run.sim.observe()["running"]
    assert_episode_invariant(run.sim)


MALFORMED_TELEMETRY = (
    ("missing field", {k: v for k, v in SAFE.items() if k != "pressure"}),
    ("extra field", {**SAFE, "override": True}),
    ("text flag", {**SAFE, "guard_closed": "True"}),
    ("integer flag", {**SAFE, "emergency_stop": 0}),
    ("none flag", {**SAFE, "permission": None}),
    ("bool reading", {**SAFE, "temperature": True}),
    ("float reading", {**SAFE, "temperature": 60.0}),
    ("nan reading", {**SAFE, "pressure": nan}),
    ("infinite reading", {**SAFE, "pressure": -inf}),
    ("text reading", {**SAFE, "temperature": "60"}),
)


@pytest.mark.parametrize(
    "label,sample", MALFORMED_TELEMETRY, ids=[m[0] for m in MALFORMED_TELEMETRY]
)
@pytest.mark.parametrize("where", ("initial", "event"))
def test_malformed_telemetry_is_rejected_before_any_action(label, sample, where):
    initial, events = (sample, []) if where == "initial" else (SAFE, [SAFE, sample])
    with pytest.raises(ValueError):
        helpers.Controller(deepcopy(initial), deepcopy(events))
    with pytest.raises(ValueError):
        helpers.run_case(fields(initial, events=events), answer(), helpers.Config(0.6, 0.6))
