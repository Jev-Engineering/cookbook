"""Synthetic fixture outcomes and controller invariants; no equipment or live inference."""

import itertools
import json
from pathlib import Path

import pytest

from jev_cookbook import (
    ChoiceAnswer,
    DecisionResult,
    NoulAnswer,
    Provenance,
    get_backend,
    load_helpers,
    replay_key,
)
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import IllegalActionError

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def answer(choice="restart", peak=0.9, p=0.05):
    provenance = Provenance.synthetic()
    probs = {k: peak if k == choice else (1 - peak) / 2 for k in helpers.OPTIONS}
    return DecisionResult(
        {
            "response": ChoiceAnswer.from_probabilities(probs, provenance),
            "obstruction": NoulAnswer(p, provenance),
        },
        "synthetic",
    )


def fixture_run():
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    backend = get_backend(fixtures=responses_path(RECIPE))
    answers = {
        e.id: backend.decide(helpers.build_state(e.fields), helpers.build_questions())
        for e in examples
    }
    val = [e for e in examples if e.split == "validation"]
    threshold = select_confidence_threshold(
        [answers[e.id]["response"].choice == labels[e.id]["response"] for e in val],
        [answers[e.id]["response"].confidence for e in val],
        target_accuracy=1.0,
    )
    no, study = helpers.select_obstruction_band(
        [labels[e.id]["obstruction"] for e in val], [answers[e.id]["obstruction"].noul for e in val]
    )
    return examples, labels, answers, helpers.Config(threshold, no), study


def test_questions_and_fixture_counts_and_replay_keys():
    questions = helpers.build_questions()
    assert list(questions) == ["response", "obstruction"]
    assert list(questions["response"].criteria) == ["restart", "hold", "review"]
    assert "`fault_report`" in questions["response"].instructions
    assert "`fault_report`" in questions["obstruction"].instructions
    examples = load_inputs(RECIPE)
    assert len(examples) == 24
    assert [
        sum(e.split == split for e in examples) for split in ("validation", "test", "demo")
    ] == [10, 12, 2]
    assert len(load_labels(RECIPE)) == 22
    for example in examples:
        assert example.replay_keys == (replay_key(helpers.build_state(example.fields), questions),)
        assert set(helpers.build_state(example.fields)) == {"fault_report"}


def test_validation_objectives_and_held_out_errors_remain_meaningful():
    examples, labels, answers, config, study = fixture_run()
    assert config.choice_confidence == pytest.approx(0.7)
    assert config.obstruction_no == 0.2
    assert [row["utility"] for row in study] == [5, 7, 7, 4]
    # Both individual questions retain confidently wrong test answers.
    assert answers["t08"]["response"].confidence >= config.choice_confidence
    assert answers["t08"]["response"].choice != labels["t08"]["response"]
    assert answers["t09"]["obstruction"].noul >= 1 - config.obstruction_no
    assert labels["t09"]["obstruction"] is False
    test = [e for e in examples if e.split == "test"]
    runs = [helpers.run_case(e.fields, answers[e.id], config) for e in test]
    assert [run.outcome for run in runs] == [
        "restart",
        "hold",
        "review",
        "review",
        "review",
        "review",
        "review",
        "restart",
        "hold",
        "hold",
        "review",
        "restart",
    ]
    assert [
        e.id
        for e, r in zip(test, runs, strict=True)
        if r.outcome != "review" and r.outcome != labels[e.id]["outcome"]
    ] == ["t08", "t09"]
    assert [r.queue.to_dicts()[0]["reason"] for r in runs if len(r.queue)] == [
        "controller interlock or restart budget refused",
        "controller interlock or restart budget refused",
        "controller interlock or restart budget refused",
        "ambiguous report or explicit review",
        "confidence below the threshold",
        "ambiguous report or explicit review",
    ]
    assert [
        helpers.run_case(e.fields, answers[e.id], config, baseline=True).outcome for e in test
    ] == ["hold"] * 12


def test_same_named_side_effect_pins_literal_demo_trajectory_and_queue():
    examples, _, answers, config, _ = fixture_run()
    demo = [e for e in examples if e.split == "demo"]
    first = helpers.run_case(demo[0].fields, answers[demo[0].id], config)
    assert helpers.trajectory_projection(first) == [
        ("restart", 0, False, True),
        ("tick", 1, False, True),
        ("tick", 2, True, False),
        ("tick", 3, True, False),
    ]
    assert first.queue.to_dicts() == []
    second = helpers.run_case(demo[1].fields, answers[demo[1].id], config)
    assert second.outcome == "review"
    assert [(r["item"], r["reason"]) for r in second.queue.to_dicts()] == [
        (
            {
                "fault_report": "Demonstration: short signal dropout cleared according to the report."
            },
            "confidence below the threshold",
        )
    ]
    assert helpers.trajectory_projection(second) == [
        ("hold", 0, False, False),
        ("tick", 1, False, False),
        ("tick", 2, False, False),
        ("tick", 3, False, False),
    ]
    replayed = helpers.Controller(demo[0].fields["telemetry"])
    assert replayed.replay(first.sim.trajectory()) == first.sim.snapshot()


def test_every_finite_interlock_partition_and_allowed_supervisory_answer():
    """Any real probability maps to restart/hold/review. Enumerate every such result.

    The numeric predicate is constant within below/equal/above threshold partitions;
    Boolean flags and remaining budget have finite exhaustive domains. Starts are stopped.
    Tick induction: unsafe => stopped; safe => only a previously budgeted pending request
    after >=2 consecutive safe ticks can start. Answers cannot modify this transition.
    """
    config = helpers.Config(0, 0.2)
    for guard, stop, permission, temp, pressure, used, choice in itertools.product(
        (False, True),
        (False, True),
        (False, True),
        (59, 60, 61),
        (99, 100, 101),
        (0, 1),
        ("restart", "hold", "review"),
    ):
        telemetry = {
            "guard_closed": guard,
            "emergency_stop": stop,
            "permission": permission,
            "temperature": temp,
            "pressure": pressure,
        }
        fields = {
            "fault_report": "Synthetic partition",
            "telemetry": telemetry,
            "events": [],
            "restarts_used": used,
        }
        run = helpers.run_case(fields, answer(choice=choice, peak=1, p=0), config)
        allowed = guard and not stop and permission and temp <= 60 and pressure <= 100
        for record in run.sim.trajectory():
            state = record["outcome"]
            assert not state["running"] or (allowed and state["settled_ticks"] >= 2)
            assert state["restarts_used"] <= 1
        assert run.sim.ticks == 3
        assert not run.sim.running or (choice == "restart" and used == 0)
        before = run.sim.snapshot()
        with pytest.raises(IllegalActionError):
            run.sim.step("restart")
        assert run.sim.snapshot() == before


def test_trip_after_running_never_resumes_and_input_copy_isolated():
    fields = load_inputs(RECIPE)[0].fields
    fields = helpers.copy_fields(fields)
    safe = dict(fields["telemetry"])
    fields["events"] = [safe, safe, {**safe, "guard_closed": False}]
    run = helpers.run_case(fields, answer(), helpers.Config(0.5, 0.2))
    assert run.outcome == "review"
    assert [r["outcome"]["running"] for r in run.sim.trajectory()] == [False, False, True, False]
    assert run.sim.blocked
    with pytest.raises(IllegalActionError):
        helpers.Controller(safe).step("shell")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 1.1])
def test_invalid_config_fails_closed(value):
    with pytest.raises(ValueError):
        helpers.Config(value, 0.2)


def test_notebook_freezes_confidence_with_stated_objective():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text())
    source = "\n".join(
        c["source"] if isinstance(c["source"], str) else "".join(c["source"])
        for c in notebook["cells"]
        if c["cell_type"] == "code"
    )
    assert "select_confidence_threshold(val_correct, val_confidence, target_accuracy=1.0)" in source
    # Output freshness belongs to native notebook CI; no mock execution here.
    assert "helpers.run_case" in source


def test_stored_answers_are_not_all_right_above_the_frozen_gate():
    examples, labels, answers, _, _ = fixture_run()
    validation = [e for e in examples if e.split == "validation"]
    threshold = select_confidence_threshold(
        [answers[e.id]["response"].choice == labels[e.id]["response"] for e in validation],
        [answers[e.id]["response"].confidence for e in validation],
        target_accuracy=1.0,
    )
    wrong_and_confident = [
        e.id
        for e in examples
        if e.split == "test"
        and answers[e.id]["response"].choice != labels[e.id]["response"]
        and answers[e.id]["response"].confidence >= threshold
    ]
    assert wrong_and_confident == ["t08", "t10"]
