"""Tests for recipe 98's helpers. They load the helpers by file path."""

import ast
import base64
import dataclasses
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from jev_cookbook import (
    AuditedBackend,
    BoxAnswer,
    ChoiceAnswer,
    DecisionResult,
    NoulAnswer,
    Provenance,
    ReplayBackend,
    ScoreAnswer,
    dump_responses,
    get_backend,
    load_helpers,
    replay_key,
)
from jev_cookbook import synthetic_images as si
from jev_cookbook.accounting import load_budget, render_recipe_note
from jev_cookbook.answers import choice_confidence
from jev_cookbook.evaluation import noul_confidence
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path, validate_recipe
from jev_cookbook.vision import image_request_profile, normalized_box

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

BOX = {"top": 0.25, "bottom": 0.5, "left": 0.125, "right": 0.5}
OBLIQUE = ("belt-overload", "sensor-signal", "conveyor-bearing", "sensor-bracket")


def noul(probability):
    return NoulAnswer(probability, Provenance.synthetic())


def box(confidence):
    return BoxAnswer(BOX, confidence, Provenance.synthetic())


def fields(**changes):
    base = {
        "seed": 7,
        "target_characters": 6000,
        "sections": 4,
        "evidence_section": 2,
        "summary_points": True,
        "incident": "pump-winding",
        "panel": "assets/panel-v01.png",
    }
    return {**base, **changes}


def replay_backend():
    return get_backend(
        fixtures=responses_path(RECIPE), images=True, long_context=True, model=helpers.MODEL
    )


def test_questions_are_built_by_python():
    questions = helpers.decision_questions()
    assert list(questions) == ["cause", "isolated", "severity", "panel_shows", "component"]
    kinds = [question.to_dict()["type"] for question in questions.values()]
    assert kinds == ["choice", "noul", "score", "noul", "box"]
    assert list(questions["cause"].to_dict()["criteria"]) == [
        "electrical",
        "mechanical",
        "process",
        "not_stated",
    ]
    assert len(questions["severity"].to_dict()["criteria"]) == 4
    assert "`maintenance_record`" in questions["isolated"].to_dict()["instructions"]
    assert "`control_panel`" in questions["component"].to_dict()["instructions"]


def test_the_section_question_offers_the_summary_and_every_real_section():
    record = helpers.build_record(fields(sections=5))
    criteria = helpers.section_question(record).to_dict()["criteria"]
    assert list(criteria) == ["summary", "s01", "s02", "s03", "s04"]
    assert criteria["s03"].endswith(", day 3")


def test_every_replay_key_in_the_fixtures_matches_the_current_requests():
    # The fixture validator cannot see question drift; this test can. Each example lists its
    # keys in the order the notebook sends them: full, retrieved, the staged first request and,
    # when that answer names a section, the staged second request for that section. The key
    # covers the image's bytes and the whole record, so a changed picture or text fails here.
    backend = replay_backend()
    for example in load_inputs(RECIPE):
        f = example.fields
        first = helpers.staged_first_request(f)
        requests = [helpers.full_request(f), helpers.retrieved_request(f), first]
        result = backend.decide(first.state, first.questions, assets=first.assets)
        picked = result.answers["section"].choice
        if picked != helpers.SUMMARY:
            requests.append(helpers.staged_second_request(f, picked))
        expected = tuple(replay_key(r.state, r.questions, assets=r.assets) for r in requests)
        assert example.replay_keys == expected, example.id


def test_the_same_fields_always_give_the_same_record():
    one, two = helpers.build_record(fields()), helpers.build_record(fields())
    assert one.text == two.text
    assert helpers.build_record(fields(seed=8)).text != one.text


def test_the_entry_goes_where_the_fields_say():
    record = helpers.build_record(fields(sections=6, evidence_section=4))
    section, paragraph = record.evidence
    assert section == 4
    assert record.sections[4].paragraphs[paragraph] == record.evidence_text
    assert "logged on day 4" in record.sections[0].paragraphs[0]
    in_summary = helpers.build_record(fields(evidence_section=0))
    assert in_summary.evidence == (0, 1)
    quiet = helpers.build_record(fields(summary_points=False))
    assert "day 2" not in quiet.sections[0].paragraphs[0]


def test_a_record_out_of_range_is_an_error():
    with pytest.raises(ValueError, match="2 to 12 sections"):
        helpers.build_record(fields(sections=13))
    with pytest.raises(ValueError, match="2 to 12 sections"):
        helpers.build_record(fields(sections=4, evidence_section=4))


def test_the_record_is_about_the_size_asked_for():
    for size in (6000, 60000):
        length = len(helpers.build_record(fields(target_characters=size)).text)
        assert 0.9 * size <= length <= 1.2 * size, (size, length)


def test_keyword_retrieval_finds_plain_entries_and_misses_the_oblique_ones():
    for incident in helpers.INCIDENTS:
        f = fields(incident=incident, target_characters=20000, sections=6, evidence_section=3)
        sent = helpers.evidence_sent(f, helpers.retrieved_request(f))
        assert sent == (incident not in OBLIQUE), incident


def test_retrieval_never_returns_a_paragraph_that_scores_zero():
    record = helpers.build_record(fields(incident="belt-overload"))
    picked = helpers.retrieve(record)
    assert len(picked) <= helpers.TOP_K
    assert all(helpers.keyword_score(text) > 0 for _s, _p, text in picked)
    assert helpers.keyword_score("The pump TRIPPED, a fault; it failed.") == 3


def test_the_full_request_sends_the_whole_record():
    f = fields()
    request = helpers.full_request(f)
    assert request.state["maintenance_record"] == helpers.build_record(f).text
    assert helpers.evidence_sent(f, request)


def test_the_staged_arm_sends_a_second_request_only_for_a_named_section():
    f = fields()
    assert len(helpers.requests_for(f, "staged", helpers.SUMMARY)) == 1
    first, second = helpers.requests_for(f, "staged", "s02")
    assert "section" in first.questions and "section" not in second.questions
    assert not helpers.evidence_sent(f, first)
    assert helpers.evidence_sent(f, second)
    assert not helpers.evidence_sent(f, helpers.staged_second_request(f, "s01"))
    with pytest.raises(ValueError, match="summary"):
        helpers.staged_second_request(f, helpers.SUMMARY)
    with pytest.raises(ValueError, match="unknown arm"):
        helpers.requests_for(f, "everything")


def test_a_summary_entry_reaches_the_staged_first_request():
    f = fields(evidence_section=0)
    assert helpers.evidence_sent(f, helpers.staged_first_request(f))


def test_every_scene_can_be_redrawn_from_its_manifest_entry():
    # A shared scene is rebuilt from the generator and parameters its entry records and compared
    # with the committed file. A function in build_fixtures.py is covered by the emitted test
    # that reruns that script and compares every fixture, manifest and image byte. A different
    # script requires extending that regeneration test and this coverage assertion together.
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


def test_a_confident_yes_with_a_confident_rectangle_is_located():
    found = helpers.locate(noul(0.9), box(0.9), 0.3, 0.8)
    assert (found.kind, found.reason) == ("located", "confident rectangle")
    assert found.box == BOX and found.outcome == ("located", BOX)


def test_a_confident_no_is_absent_and_ignores_the_rectangle():
    found = helpers.locate(noul(0.1), box(0.99), 0.3, 0.8)
    assert found.outcome == ("absent", None)


def test_an_unconfident_presence_answer_is_a_review_never_an_absence():
    # confidence 2 * max(p, 1 - p) - 1: 0.6 for p = 0.8, 0.2 for p = 0.4
    assert helpers.locate(noul(0.4), box(0.99), 0.3, 0.8).outcome == ("review", None)
    assert helpers.locate(noul(0.8), box(0.99), 0.7, 0.8).outcome == ("review", None)
    assert helpers.locate(noul(0.8), box(0.99), 0.6, 0.8).kind == "located"


def test_a_probability_of_exactly_one_half_is_not_a_yes():
    assert helpers.locate(noul(0.5), box(0.99), 0.0, 0.8).outcome == ("absent", None)


def test_a_review_is_never_an_absence_over_a_grid_of_probabilities_and_thresholds():
    # 101 probabilities (0.00 to 1.00) by 5 thresholds: below the threshold the outcome is a
    # review; at or above it, an absence is the answer "no" and nothing else.
    for step in range(101):
        probability = step / 100
        confidence = noul_confidence([probability])[0]
        for threshold in (0.0, 0.25, 0.5, 0.75, 1.0):
            found = helpers.locate(noul(probability), box(0.99), threshold, 0.0)
            if confidence < threshold:
                assert found.kind == "review", (probability, threshold)
            elif probability <= 0.5:
                assert found.kind == "absent", (probability, threshold)
            else:
                assert found.kind == "located", (probability, threshold)


def test_a_rectangle_without_enough_confidence_is_a_review():
    missing = helpers.locate(noul(0.9), box(None), 0.3, 0.0)
    assert (missing.kind, missing.reason) == ("review", "the rectangle has no confidence")
    low = helpers.locate(noul(0.9), box(0.5), 0.3, 0.8)
    assert (low.kind, low.reason) == ("review", "confidence below the threshold")
    assert helpers.locate(noul(0.9), box(0.8), 0.3, 0.8).kind == "located"


def test_a_locate_threshold_outside_zero_to_one_is_an_error():
    with pytest.raises(ValueError, match="presence_threshold"):
        helpers.locate(noul(0.9), box(0.9), 1.1, 0.8)
    with pytest.raises(ValueError, match="box_threshold"):
        helpers.locate(noul(0.9), box(0.9), 0.3, -0.1)


def test_the_isolation_gate_is_a_band_around_one_half():
    assert helpers.isolated_outcome(noul(0.9), 0.5) is True
    assert helpers.isolated_outcome(noul(0.1), 0.5) is False
    assert helpers.isolated_outcome(noul(0.6), 0.5) == "review"
    assert helpers.isolated_outcome(noul(0.4), 0.5) == "review"
    with pytest.raises(ValueError, match="threshold"):
        helpers.isolated_outcome(noul(0.9), 1.5)


def test_a_gated_decision_is_a_review_with_the_documented_reason():
    provenance = Provenance.synthetic()
    answers = {
        "cause": ChoiceAnswer.from_probabilities(
            {"electrical": 0.55, "mechanical": 0.15, "process": 0.15, "not_stated": 0.15},
            provenance,
        ),
        "isolated": noul(0.95),
        "severity": ScoreAnswer.from_probabilities(
            [0.1, 0.7, 0.1, 0.1], helpers.SEVERITY, provenance
        ),
        "panel_shows": noul(0.95),
        "component": box(0.9),
    }
    open_gates = helpers.decide_task(answers, helpers.Policy(0.0, 0.0, 0.0, 0.0, 0.0))
    assert (open_gates.cause, open_gates.isolated, open_gates.severity) == ("electrical", True, 1)
    assert open_gates.location.kind == "located" and open_gates.reasons == {}
    shut = helpers.decide_task(answers, helpers.Policy(1.0, 1.0, 1.0, 1.0, 1.0))
    assert (shut.cause, shut.isolated, shut.severity, shut.location.kind) == ("review",) * 4
    assert set(shut.reasons.values()) == {"confidence below the threshold"}
    assert helpers.GATED == "confidence below the threshold" and helpers.REVIEW == "review"
    with pytest.raises(ValueError, match="box threshold"):
        helpers.Policy(0.0, 0.0, 0.0, 0.0, 1.5)


def test_policies_are_chosen_on_validation_only():
    test_tasks = [e for e in load_inputs(RECIPE) if e.split == "test"]
    with pytest.raises(ValueError, match="validation"):
        helpers.select_policy(test_tasks, {}, {})


def test_select_policy_pins_a_minimum_coverage_of_one_half():
    # The objective is pinned by the committed source, not by the thresholds it happens to give.
    source = (RECIPE / "helpers.py").read_text("utf-8")
    assert "select_confidence_threshold(correct, confidence, min_coverage=min_coverage)" in source
    assert "def select_policy(tasks, runs, labels, min_coverage: float = 0.5)" in source
    assert "target_accuracy" not in source


def test_the_notebook_freezes_each_arm_through_select_policy():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cell = next(c for c in notebook["cells"] if c.get("id") == "python-rule")
    source = "".join(cell["source"])
    assert "helpers.select_policy(validation, runs[lane][arm], labels)" in source
    assert "select_confidence_threshold(" not in source


def test_stored_answers_are_not_all_right():
    # A wrong answer anywhere is a weak guard: it would pass even if a gate caught every mistake.
    # This re-derives the full arm's frozen isolation gate the notebook's way, through
    # helpers.select_policy on validation, and requires a wrong `test` answer at or above it: a
    # mistake the gate still lets through, which is what evaluating on `test` exists to catch.
    backend = replay_backend()
    labels = load_labels(RECIPE)
    examples = [e for e in load_inputs(RECIPE) if e.id in labels]
    runs = {e.id: helpers.run_arm(backend, e.fields, "full") for e in examples}
    validation = [e for e in examples if e.split == "validation"]
    policy = helpers.select_policy(validation, runs, labels)

    def right(example):
        return (runs[example.id].answers["isolated"].noul > 0.5) == labels[example.id]["isolated"]

    wrong_and_confident = [
        e.id
        for e in examples
        if e.split == "test"
        and not right(e)
        and noul_confidence([runs[e.id].answers["isolated"].noul])[0] >= policy.isolated
    ]
    assert wrong_and_confident, "expected at least one confidently wrong test answer"


def test_a_synthetic_accounting_row_reports_no_tokens_or_cost():
    backend = replay_backend()
    labels = load_labels(RECIPE)
    tasks = [e for e in load_inputs(RECIPE) if e.id in labels and e.split == "test"][:2]
    runs = {e.id: helpers.run_arm(backend, e.fields, "retrieved") for e in tasks}
    row = helpers.accounting_row("retrieved", tasks, runs, "synthetic")
    assert row["characters"] == helpers.resources(tasks, runs)["characters"] > 0
    assert row["input_tokens"] is None and row["cost_usd"] is None


def _capture():
    spec = importlib.util.spec_from_file_location("recipe98_capture", RECIPE / "capture.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_capture_refuses_without_the_live_opt_in(monkeypatch, tmp_path):
    capture = _capture()
    monkeypatch.delenv("JEV_COOKBOOK_LIVE", raising=False)
    monkeypatch.setattr("sys.argv", ["capture.py", "--output", str(tmp_path / "new")])
    with pytest.raises(SystemExit, match="JEV_COOKBOOK_LIVE=1"):
        capture.main()
    assert not (tmp_path / "new").exists()


def test_capture_never_writes_into_the_recipe_or_an_existing_folder(tmp_path):
    capture = _capture()
    with pytest.raises(SystemExit, match="outside this recipe"):
        capture.check_output(RECIPE / "recorded")
    with pytest.raises(SystemExit, match="must be new"):
        capture.check_output(tmp_path)
    assert capture.check_output(tmp_path / "new") == (tmp_path / "new").resolve()


# --- the order of a held-out evaluation, the gated demo location, risk and image bytes ---------


class Counting:
    """A backend wrapper that records the replay key of every request sent through it."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = []

    def decide(self, state, questions, assets=None):
        self.calls.append(replay_key(state, questions, assets=assets))
        return self.inner.decide(state, questions, assets=assets)


@pytest.fixture(scope="module")
def flow():
    """The notebook's order over the committed answers, with every request counted.

    The demo task first, then every arm on validation, then each arm's frozen policy chosen from
    validation labels only, and only then the held-out requests.
    """
    backend = Counting(replay_backend())
    examples = load_inputs(RECIPE)
    demo = next(e for e in examples if e.split == "demo")
    validation = [e for e in examples if e.split == "validation"]
    test = [e for e in examples if e.split == "test"]
    everything = load_labels(RECIPE)
    validation_labels = {e.id: everything[e.id] for e in validation}
    demo_runs = {arm: helpers.run_arm(backend, demo.fields, arm) for arm in helpers.ARMS}
    runs = {
        arm: {e.id: helpers.run_arm(backend, e.fields, arm) for e in validation}
        for arm in helpers.ARMS
    }
    policies = {
        arm: helpers.select_policy(validation, runs[arm], validation_labels) for arm in helpers.ARMS
    }
    before_test = len(backend.calls)
    test_runs = {
        arm: helpers.run_held_out(backend, test, arm, policies[arm]) for arm in helpers.ARMS
    }
    return SimpleNamespace(
        backend=backend,
        examples=examples,
        demo=demo,
        validation=validation,
        test=test,
        validation_labels=validation_labels,
        demo_runs=demo_runs,
        runs=runs,
        policies=policies,
        before_test=before_test,
        test_runs=test_runs,
    )


def test_held_out_requests_come_after_the_frozen_gates_and_add_no_request(flow):
    keys = {e.id: set(e.replay_keys) for e in flow.examples}
    calls = flow.backend.calls
    test_keys = set().union(*(keys[e.id] for e in flow.test))
    earlier = set(calls[: flow.before_test])
    assert earlier and not earlier & test_keys
    assert set(calls[flow.before_test :]) == test_keys
    # Each request is decided once, and the 64 committed keys are exactly the ones sent.
    every_key = set().union(*keys.values())
    assert len(calls) == len(set(calls)) == len(every_key) == 64
    assert set(calls) == every_key
    budget = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))
    assert budget["backends"]["main"]["requests"] == len(calls)
    sent = sum(len(run.requests) for arm in helpers.ARMS for run in flow.test_runs[arm].values())
    assert sent == len(calls) - flow.before_test


def test_the_policies_are_frozen_and_chosen_without_a_test_label(flow):
    test_ids = {e.id for e in flow.test}
    assert set(flow.validation_labels) == {e.id for e in flow.validation}
    assert not set(flow.validation_labels) & test_ids
    for policy in flow.policies.values():
        with pytest.raises(dataclasses.FrozenInstanceError):
            policy.cause = 0.0


def test_a_held_out_run_is_refused_before_any_request_without_a_frozen_policy(flow):
    spy = Counting(replay_backend())
    policy = flow.policies["full"]
    with pytest.raises(TypeError, match="frozen Policy"):
        helpers.run_held_out(spy, flow.test, "full", None)
    with pytest.raises(TypeError, match="frozen Policy"):
        helpers.run_held_out(spy, flow.test, "full", (0.5, 0.5, 0.5, 0.5, 0.5))
    with pytest.raises(ValueError, match="test examples only"):
        helpers.run_held_out(spy, flow.validation, "full", policy)
    with pytest.raises(ValueError, match="test examples only"):
        helpers.run_held_out(spy, [*flow.test, flow.validation[0]], "full", policy)
    with pytest.raises(ValueError, match="test examples only"):
        helpers.run_held_out(spy, [], "full", policy)
    assert spy.calls == []


def test_the_workload_table_lists_only_the_tasks_it_is_given(flow):
    ahead = [e for e in flow.examples if e.split in ("validation", "demo")]
    lines = helpers.workload_table(ahead).splitlines()
    assert len(lines) == len(ahead) + 1
    assert {line.split()[0] for line in lines[1:]} == {e.id for e in ahead}
    assert not any(line.startswith("t0") for line in lines)
    by_id = {line.split()[0]: line.split()[-1] for line in lines[1:]}
    assert by_id["v01"] == "yes" and by_id["v03"] == "no"
    held_out = helpers.workload_table(flow.test).splitlines()
    assert len(held_out) == len(flow.test) + 1 and held_out[1].startswith("t01")


# Absent, low confidence and accepted tasks for the demo annotation. Both rectangles differ, so a
# raw rectangle that leaks into the result can be told apart from the accepted one.
OTHER_BOX = {"top": 0.5, "bottom": 0.75, "left": 0.5, "right": 0.875}


def answers_for(presence, box_confidence, rectangle=BOX):
    provenance = Provenance.synthetic()
    return {
        "cause": ChoiceAnswer.from_probabilities(
            {"electrical": 0.9, "mechanical": 0.04, "process": 0.03, "not_stated": 0.03},
            provenance,
        ),
        "isolated": noul(0.9),
        "severity": ScoreAnswer.from_probabilities(
            [0.05, 0.85, 0.05, 0.05], helpers.SEVERITY, provenance
        ),
        "panel_shows": noul(presence),
        "component": BoxAnswer(rectangle, box_confidence, provenance),
    }


def test_only_an_accepted_location_is_drawn_never_a_raw_rectangle():
    policy = helpers.Policy(0.0, 0.0, 0.0, 0.5, 0.8)
    decided = {
        "accepted": helpers.decide_task(answers_for(0.95, 0.9), policy),
        "absent": helpers.decide_task(answers_for(0.02, 0.99, OTHER_BOX), policy),
        "unsure presence": helpers.decide_task(answers_for(0.6, 0.99, OTHER_BOX), policy),
        "unsure rectangle": helpers.decide_task(answers_for(0.95, 0.5, OTHER_BOX), policy),
        "no rectangle confidence": helpers.decide_task(answers_for(0.95, None, OTHER_BOX), policy),
    }
    kinds = {name: outcome.location.kind for name, outcome in decided.items()}
    assert kinds == {
        "accepted": "located",
        "absent": "absent",
        "unsure presence": "review",
        "unsure rectangle": "review",
        "no rectangle confidence": "review",
    }
    assert helpers.located_boxes(decided) == {"accepted": BOX}
    assert OTHER_BOX not in helpers.located_boxes(decided).values()
    assert decided["absent"].location.reason == "the presence answer is no"
    assert decided["unsure presence"].location.reason == helpers.GATED
    assert "component" in decided["unsure presence"].reasons
    assert helpers.located_boxes({}) == {}


def test_the_demo_draws_only_the_arms_whose_frozen_gates_accepted_the_location(flow):
    decided = {
        arm: helpers.decide_task(run.answers, flow.policies[arm])
        for arm, run in flow.demo_runs.items()
    }
    drawn = helpers.located_boxes(decided)
    assert set(drawn) == {arm for arm, d in decided.items() if d.location.kind == "located"}
    for arm, rectangle in drawn.items():
        assert rectangle == normalized_box(flow.demo_runs[arm].answers["component"])
    for arm, outcome in decided.items():
        if arm not in drawn:
            assert outcome.location.box is None and outcome.location.kind in ("absent", "review")
    # A policy that shuts the presence gate draws nothing, whatever rectangle each arm returned.
    shut = helpers.Policy(0.0, 0.0, 0.0, 1.0, 1.0)
    shut_decided = {
        arm: helpers.decide_task(run.answers, shut) for arm, run in flow.demo_runs.items()
    }
    assert helpers.located_boxes(shut_decided) == {}


def test_risk_sits_beside_coverage_and_is_computed_from_the_answered_outcomes():
    accepted = [True, True, True, False, False, True, True, False]
    correct = [True, True, False, False, True, True, True, False]
    figures = helpers._selective(accepted, correct)
    assert (figures["N"], figures["answered"], figures["reviewed"]) == (8, 5, 3)
    assert figures["coverage"] == pytest.approx(5 / 8)
    # The review at index 4 is "correct" but was never answered, so it counts for nothing.
    assert figures["answered_correct"] == 4
    assert figures["answered_accuracy"] == pytest.approx(0.8)
    assert figures["risk"] == pytest.approx(0.2)
    assert helpers.selective_text(figures) == (
        "answered 5/8, review 3/8, coverage 0.6250, accuracy on answered 0.8000 (4/5), "
        "risk on answered 0.2000 (1/5)"
    )
    wrong = helpers._selective([True, True, False, False], [False, False, True, True])
    assert wrong["risk"] == pytest.approx(1.0) and wrong["answered_accuracy"] == 0.0


def test_an_arm_that_answers_nothing_has_a_coherent_zero_answered_report():
    figures = helpers._selective([False] * 8, [True] * 8)
    assert (figures["answered"], figures["reviewed"], figures["coverage"]) == (0, 8, 0.0)
    assert figures["answered_accuracy"] is None and figures["risk"] is None
    text = helpers.selective_text(figures)
    assert text.startswith("answered 0/8, review 8/8, coverage 0.0000")
    assert "undefined" in text and "nan" not in text.lower()


def test_a_shut_policy_answers_nothing_on_the_held_out_split_and_nothing_disappears(flow):
    labels = load_labels(RECIPE)
    shut = helpers.Policy(1.0, 1.0, 1.0, 1.0, 1.0)
    runs = flow.test_runs["full"]
    decided = {e.id: helpers.decide_task(runs[e.id].answers, shut) for e in flow.test}
    summary = helpers.summarize(flow.test, runs, decided, labels)
    for name in ("cause", "isolated"):
        assert summary[name]["answered"] == 0 and summary[name]["reviewed"] == len(flow.test)
        assert summary[name]["risk"] is None and summary[name]["answered_accuracy"] is None
        assert "undefined" in helpers.selective_text(summary[name])
    assert summary["severity"]["answered"] == 0
    assert summary["severity"]["exact_agreement"] is None
    spatial = summary["component"]
    assert spatial.n_total == len(flow.test) == spatial.n_review
    assert spatial.present_located == spatial.false_positives == 0


def test_risk_on_the_held_out_split_matches_a_recount_from_the_raw_answers(flow):
    labels = load_labels(RECIPE)
    for arm in helpers.ARMS:
        runs = flow.test_runs[arm]
        decided = {
            e.id: helpers.decide_task(runs[e.id].answers, flow.policies[arm]) for e in flow.test
        }
        summary = helpers.summarize(flow.test, runs, decided, labels)
        recount = {
            "cause": [
                runs[e.id].answers["cause"].choice == labels[e.id]["cause"]
                for e in flow.test
                if decided[e.id].cause != helpers.REVIEW
            ],
            "isolated": [
                (runs[e.id].answers["isolated"].noul > 0.5) == labels[e.id]["isolated"]
                for e in flow.test
                if decided[e.id].isolated != helpers.REVIEW
            ],
        }
        for name, right in recount.items():
            figures = summary[name]
            assert figures["N"] == len(flow.test) == figures["answered"] + figures["reviewed"]
            assert figures["answered"] == len(right) and figures["answered_correct"] == sum(right)
            assert figures["coverage"] == pytest.approx(len(right) / len(flow.test))
            if right:
                assert figures["answered_accuracy"] == pytest.approx(sum(right) / len(right))
                assert figures["risk"] == pytest.approx(1 - sum(right) / len(right))
            else:
                assert figures["risk"] is None


def test_the_retrieved_arm_answers_six_test_causes_and_one_confident_slip_is_among_them(flow):
    # Derived from build_fixtures.py. Retrieval misses the entries of t03 and t08, which the
    # frozen gate holds back, and the cause slip authored for t05 is confident, so it is answered.
    labels = load_labels(RECIPE)
    runs = flow.test_runs["retrieved"]
    decided = {
        e.id: helpers.decide_task(runs[e.id].answers, flow.policies["retrieved"]) for e in flow.test
    }
    figures = helpers.summarize(flow.test, runs, decided, labels)["cause"]
    assert (figures["answered"], figures["reviewed"], figures["answered_correct"]) == (6, 2, 5)
    assert figures["coverage"] == pytest.approx(6 / 8)
    assert figures["answered_accuracy"] == pytest.approx(5 / 6)
    assert figures["risk"] == pytest.approx(1 / 6)
    wrong = [e.id for e in flow.test if runs[e.id].answers["cause"].choice != labels[e.id]["cause"]]
    assert "t05" in wrong and decided["t05"].cause != helpers.REVIEW
    assert decided["t03"].cause == helpers.REVIEW and decided["t08"].cause == helpers.REVIEW


def test_every_request_row_comes_from_the_shared_image_profiler(flow):
    for arm in helpers.ARMS:
        for tasks, runs in (
            (flow.test, flow.test_runs[arm]),
            (flow.validation, flow.runs[arm]),
            ([flow.demo], {flow.demo.id: flow.demo_runs[arm]}),
        ):
            rows = helpers.request_rows(tasks, runs)
            requests = [(t, r) for t in tasks for r in runs[t.id].requests]
            assert len(rows) == len(requests)
            for row, (task, request) in zip(rows, requests, strict=True):
                profile = image_request_profile(request.state, request.questions, request.assets)
                (asset,) = request.assets.values()
                png = len(base64.b64decode(asset["data_base64"]))
                assert (row["task"], row["arm"]) == (task.id, arm)
                assert row["image_copies"] == profile.copies == 1
                assert row["distinct_bytes"] == profile.distinct_bytes == png
                assert row["expanded_bytes"] == profile.expanded_bytes == png * profile.copies
            totals = helpers.resources(tasks, runs)
            assert totals["requests"] == len(rows)
            for name in ("image_copies", "distinct_bytes", "expanded_bytes", "characters"):
                assert totals[name] == sum(row[name] for row in rows), name


def test_both_stages_of_a_staged_task_and_the_demo_requests_have_their_own_rows(flow):
    staged = helpers.request_rows(flow.test, flow.test_runs["staged"])
    two_stage = {t.id for t in flow.test if len(flow.test_runs["staged"][t.id].requests) == 2}
    assert two_stage and len(two_stage) < len(flow.test)
    for task in flow.test:
        stages = [r["stage"] for r in staged if r["task"] == task.id]
        assert stages == (["first", "second"] if task.id in two_stage else ["first"])
    assert {r["stage"] for r in helpers.request_rows(flow.test, flow.test_runs["full"])} == {"only"}
    demo_rows = [
        row
        for arm in helpers.ARMS
        for row in helpers.request_rows([flow.demo], {flow.demo.id: flow.demo_runs[arm]})
    ]
    assert [(r["arm"], r["stage"]) for r in demo_rows] == [
        ("full", "only"),
        ("retrieved", "only"),
        ("staged", "first"),
        ("staged", "second"),
    ]
    table = helpers.request_table(demo_rows).splitlines()
    assert len(table) == len(demo_rows) + 1
    assert table[0].split() == list(demo_rows[0])
    assert str(demo_rows[0]["distinct_bytes"]) in table[1]
    assert helpers.request_table([]) == ""


def test_thirteen_examples_send_four_requests_and_the_other_four_send_three(flow):
    counts = {}
    for example in flow.examples:
        counts[example.id] = len(example.replay_keys)
    four = sorted(i for i, n in counts.items() if n == 4)
    three = sorted(i for i, n in counts.items() if n == 3)
    assert len(counts) == 17 and len(four) == 13
    assert three == ["t02", "t07", "v02", "v07"]
    assert sum(counts.values()) == 51 + 13 == 64
    # The entry of each three-request example sits in the summary, so no second request is made.
    for example in flow.examples:
        in_summary = example.fields["evidence_section"] == 0
        assert (example.id in three) == in_summary


def _build_fixtures():
    spec = importlib.util.spec_from_file_location(
        "recipe98_build_fixtures_for_overrides", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_authored_override_applies_and_the_arms_do_not_get_the_same_number():
    module = _build_fixtures()
    rows = {row[0]: row for row in module.ROWS}
    counts = {}
    for (ident, arm), kind in module.OVERRIDES.items():
        row = rows[ident]
        picked = module.staged_section(row)[0] if arm == "staged" else None
        final = helpers.requests_for(module.fields_of(row), arm, picked)[-1]
        # An override is applied only to a request that held the entry. Otherwise it is dead.
        assert helpers.evidence_sent(module.fields_of(row), final), (ident, arm, kind)
        counts[(arm, row[1])] = counts.get((arm, row[1]), 0) + 1
    assert counts == {
        ("full", "validation"): 2,
        ("full", "test"): 3,
        ("retrieved", "validation"): 2,
        ("retrieved", "test"): 2,
        ("staged", "validation"): 2,
        ("staged", "test"): 2,
    }
    assert len(module.OVERRIDES) == 13


# --- the notebook's own source, kept in step with the order above -------------------------------


def _notebook_cells():
    """The cell sources by id, the cell ids in order, and the ids of the code cells."""
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    cells = notebook["cells"]
    return (
        {c["id"]: "".join(c["source"]) for c in cells},
        [c["id"] for c in cells],
        {c["id"] for c in cells if c["cell_type"] == "code"},
    )


def test_the_notebook_reads_no_held_out_material_before_the_gates_freeze():
    sources, order, code = _notebook_cells()
    frozen = order.index("python-rule")
    for ident in order[: frozen + 1]:
        if ident in code:
            text = sources[ident]
            assert '"test"' not in text and "run_held_out" not in text, ident
    names = {
        node.id
        for node in ast.walk(ast.parse(sources["python-rule"]))
        if isinstance(node, ast.Name)
    }
    assert not names & {"test", "scored", "test_runs"}
    # Only the validation labels exist until the evaluation cell reads the rest.
    assert "load_labels()" not in sources["python-rule"]
    evaluation = sources["evaluation"]
    assert order.index("evaluation") > frozen
    assert 'select_split(examples, "test")' in evaluation and "labels = load_labels()" in evaluation
    assert "helpers.run_held_out(lane_backend, test, arm, policies[lane][arm])" in evaluation
    assert evaluation.index("run_held_out") < evaluation.index("summarize")


def test_the_notebook_draws_no_raw_rectangle_and_draws_the_demo_location_after_the_freeze():
    sources, order, code = _notebook_cells()
    for ident in code:
        assert 'answers["component"]' not in sources[ident].replace("'", '"'), ident
    for ident in order[: order.index("python-rule")]:
        if ident in code:
            assert "draw_boxes(" not in sources[ident], ident
    rule = sources["python-rule"]
    assert "helpers.decide_task(run.answers, policies[lane][arm])" in rule
    assert 'helpers.located_boxes(demo_decided["main"])' in rule and "draw_boxes(" in rule


def test_the_notebook_shows_image_bytes_for_every_request_and_the_demo_requests():
    sources, _order, _code = _notebook_cells()
    text = sources["resources"]
    for needle in ("distinct_bytes", "expanded_bytes", "request_rows(", "demo_runs"):
        assert needle in text, needle
    assert "helpers.selective_text(" in sources["evaluation"]


# --- the two lanes: the saved snapshot, the order of their requests and their evidence labels ----

MAIN_PATH = RECIPE / "fixtures" / "responses.json"
SAVED_PATH = RECIPE / "fixtures" / "responses-saved.json"
LANE_FILES = {"main": MAIN_PATH, "saved": SAVED_PATH}


def _key(request):
    return replay_key(request.state, request.questions, assets=request.assets)


def _audited(lane):
    return AuditedBackend(
        ReplayBackend.from_json(str(LANE_FILES[lane])), label=lane, replay_only=lane == "saved"
    )


def test_the_saved_snapshot_is_a_synthetic_copy_of_the_committed_answers_with_its_own_file():
    raw = SAVED_PATH.read_text("utf-8")
    stored = json.loads(raw)
    assert len(stored) == 64
    assert all(entry["model"] == "synthetic" for entry in stored.values())
    assert raw == MAIN_PATH.read_text("utf-8")
    replay = ReplayBackend.from_json(str(SAVED_PATH))
    assert replay.mode == "synthetic" and replay.model == "synthetic"
    assert tuple(replay.recorded_dates) == ()
    union = set().union(*(set(e.replay_keys) for e in load_inputs(RECIPE)))
    assert set(stored) == union
    assert validate_recipe(RECIPE) == []
    module = _build_fixtures()
    assert raw == dump_responses(module.build_saved_responses(module.ROWS))
    assert module.build_saved_responses(module.ROWS) == module.build_responses(module.ROWS)


@pytest.mark.parametrize("lane", ["main", "saved"])
def test_each_lane_runs_all_three_methods_over_the_same_tasks_with_its_own_inventory(lane):
    examples = load_inputs(RECIPE)
    audited = _audited(lane)
    runs = {
        arm: {e.id: helpers.run_arm(audited, e.fields, arm) for e in examples}
        for arm in helpers.ARMS
    }
    assert set(runs) == {"full", "retrieved", "staged"}
    assert all(len(arm_runs) == 17 for arm_runs in runs.values())
    entry = audited.audit()
    keys = [call["replay_key"] for call in entry["calls"]]
    stored = set(json.loads(LANE_FILES[lane].read_text("utf-8")))
    assert entry["label"] == lane
    assert entry["decide_calls"] == entry["distinct_requests"] == len(keys) == 64
    assert set(keys) == stored and all(call["returned"] for call in entry["calls"])
    if lane == "saved":
        assert entry["replay_only"] is True
        assert entry["source"] == {"mode": "synthetic", "model": "synthetic", "recorded_dates": []}
    else:
        assert "replay_only" not in entry


def test_the_budget_declares_each_lane_with_its_own_count_and_only_main_counts_toward_the_cap():
    budget = load_budget(RECIPE)
    declared = {b.label: b for b in budget.backends}
    assert list(declared) == ["main", "saved"]
    main, saved = declared["main"], declared["saved"]
    assert (main.requests, main.at_most, main.replay_only) == (64, 68, False)
    assert (saved.requests, saved.at_most, saved.replay_only) == (64, 64, True)
    assert main.fixtures == "fixtures/responses.json"
    assert saved.fixtures == "fixtures/responses-saved.json"
    assert (budget.total, budget.worst_total, budget.cap) == (64, 68, 68)
    raw = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))
    assert raw["backends"]["saved"]["profile"] == {"images": 64, "distinct_images": 64}
    assert raw["backends"]["main"]["profile"] == {"images": 64, "distinct_images": 64}


def test_the_readme_holds_every_request_count_only_inside_the_rendered_note():
    text = (RECIPE / "README.md").read_text("utf-8")
    begin, end = "<!-- request-budget:begin -->", "<!-- request-budget:end -->"
    block = text[text.index(begin) : text.index(end) + len(end)]
    assert block == render_recipe_note(RECIPE).rstrip("\n")
    assert "`saved` 64" in block and "**64**" in block and "**68**" in block
    outside = text.replace(block, "")
    assert "JEV_COOKBOOK_LIVE_MAX_REQUESTS" not in outside and "makes exactly" not in outside
    switch = outside[outside.index("## Switch to live") : outside.index("## What was and was not")]
    plain = re.sub(r"JEV_COOKBOOK_LIVE=1|\d+(\.\d+)+", "", switch)
    assert not re.search(r"\d", plain), plain


class Lane:
    """One lane's audited backend with a shared journal of what was requested and when."""

    def __init__(self, label, journal):
        self.label, self.journal, self.audited = label, journal, _audited(label)

    def decide(self, state, questions, assets=None):
        self.journal.append(("request", self.label, replay_key(state, questions, assets=assets)))
        return self.audited.decide(state, questions, assets=assets)


@pytest.fixture(scope="module")
def two_lanes():
    """The notebook's order for both lanes, with one journal that also marks the freeze."""
    journal = []
    lanes = {label: Lane(label, journal) for label in ("main", "saved")}
    examples = load_inputs(RECIPE)
    demo = next(e for e in examples if e.split == "demo")
    validation = [e for e in examples if e.split == "validation"]
    test = [e for e in examples if e.split == "test"]
    labels = load_labels(RECIPE)
    validation_labels = {e.id: labels[e.id] for e in validation}
    for lane in lanes.values():
        for arm in helpers.ARMS:
            helpers.run_arm(lane, demo.fields, arm)
    runs = {
        name: {
            arm: {e.id: helpers.run_arm(lane, e.fields, arm) for e in validation}
            for arm in helpers.ARMS
        }
        for name, lane in lanes.items()
    }
    policies = {
        name: {
            arm: helpers.select_policy(validation, runs[name][arm], validation_labels)
            for arm in helpers.ARMS
        }
        for name in lanes
    }
    journal.append(("frozen", "both"))
    test_runs = {
        name: {
            arm: helpers.run_held_out(lane, test, arm, policies[name][arm]) for arm in helpers.ARMS
        }
        for name, lane in lanes.items()
    }
    return SimpleNamespace(
        journal=journal,
        lanes=lanes,
        test=test,
        labels=labels,
        policies=policies,
        test_runs=test_runs,
        examples=examples,
    )


def test_no_test_request_is_sent_in_either_lane_before_both_policies_freeze(two_lanes):
    journal = two_lanes.journal
    freeze = journal.index(("frozen", "both"))
    assert journal.count(("frozen", "both")) == 1
    test_keys = {key for e in two_lanes.test for key in e.replay_keys}
    before = {key for kind, _lane, key in journal[:freeze] if kind == "request"}
    assert before and not before & test_keys
    for lane in ("main", "saved"):
        after = [key for kind, name, key in journal[freeze + 1 :] if name == lane]
        assert len(after) == len(set(after))
        assert set(after) == test_keys
        # The freeze marker has two fields, so only three-field request entries are unpacked.
        requests = [entry for entry in journal if entry[0] == "request"]
        assert all(len(entry) == 3 for entry in requests)
        total = [key for _kind, name, key in requests if name == lane]
        assert len(total) == len(set(total)) == 64
        assert set(total) == {key for e in two_lanes.examples for key in e.replay_keys}
    assert len([entry for entry in journal if entry[0] == "request"]) == 128
    assert [entry for entry in journal if entry[0] != "request"] == [("frozen", "both")]


def test_the_committed_lanes_agree_by_construction_and_report_their_own_denominators(two_lanes):
    for arm in helpers.ARMS:
        assert two_lanes.policies["main"][arm] == two_lanes.policies["saved"][arm]
        assert helpers.answers_identical(
            two_lanes.test_runs["main"][arm], two_lanes.test_runs["saved"][arm]
        )
    for lane in ("main", "saved"):
        for arm in helpers.ARMS:
            runs = two_lanes.test_runs[lane][arm]
            decided = {
                e.id: helpers.decide_task(runs[e.id].answers, two_lanes.policies[lane][arm])
                for e in two_lanes.test
            }
            summary = helpers.summarize(two_lanes.test, runs, decided, two_lanes.labels)
            for name in ("cause", "isolated"):
                figures = summary[name]
                assert figures["N"] == len(two_lanes.test) == 8
                assert figures["N"] == figures["answered"] + figures["reviewed"]
            assert summary["component"].n_total == len(two_lanes.test)


@pytest.mark.parametrize(
    ("modes", "label"),
    [
        (("synthetic",), helpers.PIPELINE_CHECK),
        (("scripted",), helpers.PIPELINE_CHECK),
        (("recorded",), ""),
        (("live",), ""),
        (("recorded", "live"), ""),
        (("recorded", "synthetic"), helpers.PIPELINE_CHECK),
        (("live", "synthetic"), helpers.PIPELINE_CHECK),
        (("synthetic", "synthetic"), helpers.PIPELINE_CHECK),
    ],
)
def test_a_figure_is_labelled_a_pipeline_check_whenever_any_lane_is_offline(modes, label):
    assert helpers.evidence_label(*modes) == label


@pytest.mark.parametrize("modes", [(), ("replayed",), ("synthetic", "")])
def test_an_empty_or_unknown_run_mode_is_an_error_not_a_dropped_label(modes):
    with pytest.raises(ValueError, match="mode"):
        helpers.evidence_label(*modes)


CLOSING = "The notebook draws no comparison between the lanes."


@pytest.mark.parametrize(
    ("modes", "identical", "needles"),
    [
        ({"main": "synthetic", "saved": "synthetic"}, True, ("by construction", "forced")),
        ({"main": "synthetic", "saved": "synthetic"}, False, ("differ", "how the synthetic")),
        ({"main": "recorded", "saved": "synthetic"}, False, ("mix answer sources", "pipeline")),
        ({"main": "live", "saved": "synthetic"}, False, ("mix answer sources", "pipeline")),
        ({"main": "live", "saved": "recorded"}, False, ("not saved evidence", "paid call")),
        ({"main": "recorded", "saved": "recorded"}, True, ("recorded answers", "own model")),
    ],
)
def test_the_lane_disclosure_follows_the_modes_and_never_ranks_or_infers_quality(
    modes, identical, needles
):
    lines = helpers.lane_disclosure(modes, identical)
    text = " ".join(lines)
    assert lines[-1] == CLOSING
    for needle in needles:
        assert needle in text, (needle, text)
    for word in ("better", "worse", "wins", "outperforms", "superior"):
        assert word not in text
    if any(mode in helpers.OFFLINE_MODES for mode in modes.values()):
        assert "real quality" in text or "pipeline" in text


def test_answers_identical_notices_a_changed_probability_a_missing_task_and_a_longer_path():
    examples = load_inputs(RECIPE)
    audited = _audited("main")
    runs = {e.id: helpers.run_arm(audited, e.fields, "full") for e in examples[:3]}
    staged = {e.id: helpers.run_arm(audited, e.fields, "staged") for e in examples[:3]}
    assert helpers.answers_identical(runs, dict(runs))
    assert not helpers.answers_identical(runs, {k: runs[k] for k in list(runs)[:2]})

    first = next(iter(runs))
    changed = runs[first].results[0].to_dict()
    changed["answers"]["isolated"]["noul"] = 0.123456
    other = dataclasses.replace(
        runs[first], results=(DecisionResult.from_dict(changed),) + runs[first].results[1:]
    )
    assert not helpers.answers_identical(runs, {**runs, first: other})

    longer = dataclasses.replace(
        staged[first], results=(*staged[first].results, staged[first].results[-1])
    )
    assert not helpers.answers_identical(staged, {**staged, first: longer})


# --- the notebook's two lanes, read from its source -------------------------------------------


def test_the_notebook_builds_two_literal_audited_lanes_and_prints_them_last():
    sources, order, _code = _notebook_cells()
    found = []
    for node in ast.walk(ast.parse(sources["setup"])):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and getattr(node.value.func, "id", None) == "AuditedBackend"
        ):
            call = node.value
            keywords = {k.arg: k.value for k in call.keywords}
            found.append(
                (
                    node.targets[0].id,
                    keywords["label"].value,
                    getattr(keywords.get("replay_only"), "value", None),
                    ast.unparse(call.args[0]),
                )
            )
    assert len(found) == 2
    assert found[0][:3] == ("backend", "main", None) and found[0][3].startswith("get_backend(")
    assert found[1] == (
        "saved",
        "saved",
        True,
        "ReplayBackend.from_json('fixtures/responses-saved.json')",
    )
    assert sources["audit"].strip() == "print(audit_json(backend, saved))"
    # The audit cell is the last code cell. The notebook ends with the markdown next steps.
    assert [ident for ident in order if ident in _code][-1] == "audit"
    assert order.index("audit") < order.index("next-md")


def test_the_notebook_freezes_both_lanes_before_any_test_request_and_discloses_the_lanes():
    sources, order, _code = _notebook_cells()
    rule = sources["python-rule"]
    assert "helpers.select_policy(validation, runs[lane][arm], labels)" in rule
    assert order.index("lanes") > order.index("evaluation-review")
    assert order.index("lanes-md") < order.index("lanes") < order.index("resources")
    assert "helpers.lane_disclosure(modes, same_answers)" in sources["lanes"]
    measured = sources["measured"]
    assert "else:" in measured
    assert len(re.findall(r'print\(f"N: ', measured)) >= 2


# --- the builder: both responses files are protected -------------------------------------------


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    folder = tmp_path_factory.mktemp("built") / "r"
    folder.mkdir()
    for name in ("helpers.py", "build_fixtures.py"):
        (folder / name).write_bytes((RECIPE / name).read_bytes())
    shutil.copytree(RECIPE / "assets", folder / "assets")
    done = subprocess.run(
        [sys.executable, str(folder / "build_fixtures.py")], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return folder


def _fresh(built, tmp_path):
    copy = tmp_path / "r"
    shutil.copytree(built, copy)
    return copy, copy / "build_fixtures.py"


def _run(script, *flags):
    return subprocess.run([sys.executable, str(script), *flags], capture_output=True, text=True)


def _recorded(path):
    data = json.loads(path.read_text("utf-8"))
    for value in data.values():
        value["model"] = "jev-1.13.0"
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def test_the_builder_regenerates_both_files_exactly_as_committed(built):
    for name in ("responses.json", "responses-saved.json", "inputs.jsonl", "labels.jsonl"):
        assert (built / "fixtures" / name).read_bytes() == (RECIPE / "fixtures" / name).read_bytes()


@pytest.mark.parametrize("held", ["responses.json", "responses-saved.json"])
def test_a_recorded_file_in_either_lane_stops_both_files_from_being_written(built, tmp_path, held):
    copy, script = _fresh(built, tmp_path)
    other = "responses-saved.json" if held == "responses.json" else "responses.json"
    _recorded(copy / "fixtures" / held)
    (copy / "fixtures" / other).write_text("{}\n", encoding="utf-8")
    before = {name: (copy / "fixtures" / name).read_bytes() for name in (held, other)}
    refused = _run(script)
    assert refused.returncode != 0
    assert "recorded" in refused.stderr and "--force" in refused.stderr
    for name, content in before.items():
        assert (copy / "fixtures" / name).read_bytes() == content, name


@pytest.mark.parametrize("text", ['{"a": 1, "a": 2}', "[]", "{not json", '{"a": {"model": 1}}'])
def test_an_ambiguous_saved_file_is_refused_and_left_alone(built, tmp_path, text):
    copy, script = _fresh(built, tmp_path)
    saved = copy / "fixtures" / "responses-saved.json"
    saved.write_text(text, encoding="utf-8")
    main_before = (copy / "fixtures" / "responses.json").read_bytes()
    refused = _run(script)
    assert refused.returncode != 0 and "--force" in refused.stderr
    assert saved.read_text("utf-8") == text
    assert (copy / "fixtures" / "responses.json").read_bytes() == main_before


@pytest.mark.parametrize("held", ["responses.json", "responses-saved.json"])
def test_overwrite_assets_never_touches_a_recorded_file_of_either_lane(built, tmp_path, held):
    copy, script = _fresh(built, tmp_path)
    _recorded(copy / "fixtures" / held)
    inputs = copy / "fixtures" / "inputs.jsonl"
    inputs.write_bytes(b"corrupted")
    before = {name: (copy / "fixtures" / name).read_bytes() for name in LANE_NAMES}
    refused = _run(script, "--overwrite-assets")
    assert refused.returncode != 0
    assert "refusing --overwrite-assets" in refused.stderr and "recorded" in refused.stderr
    assert "--force" in refused.stderr and "nothing was written" in refused.stderr
    assert inputs.read_bytes() == b"corrupted"
    for name, content in before.items():
        assert (copy / "fixtures" / name).read_bytes() == content, name


LANE_NAMES = ("responses.json", "responses-saved.json")


def test_force_restores_the_synthetic_bytes_of_both_files(built, tmp_path):
    copy, script = _fresh(built, tmp_path)
    for name in LANE_NAMES:
        _recorded(copy / "fixtures" / name)
    assert _run(script).returncode != 0
    forced = _run(script, "--force")
    assert forced.returncode == 0, forced.stderr
    for name in LANE_NAMES:
        assert (copy / "fixtures" / name).read_bytes() == (built / "fixtures" / name).read_bytes()


# --- the recorder, with offline doubles only: no request leaves this process --------------------


class DoubleLive:
    """Answers the recorder's requests from the saved snapshot, with chosen section answers.

    A request the snapshot does not hold is a staged follow-up for a section the snapshot's
    first answer did not name, and it gets the full-context answer of the same task.
    """

    def __init__(self, picks=None, cap=1000):
        self.stored = json.loads(SAVED_PATH.read_text("utf-8"))
        self.picks, self.cap, self.requests_made = dict(picks or {}), cap, 0
        self.first, self.full, self.second = {}, {}, {}
        for example in load_inputs(RECIPE):
            self.first[_key(helpers.staged_first_request(example.fields))] = example.id
            self.full[example.id] = _key(helpers.full_request(example.fields))
            for part in helpers.build_record(example.fields).sections[1:]:
                follow = helpers.staged_second_request(example.fields, part.ident)
                self.second[_key(follow)] = example.id

    def decide(self, state, questions, assets=None):
        key = replay_key(state, questions, assets=assets)
        if self.requests_made >= self.cap:
            raise RuntimeError("the double's cap was reached")
        self.requests_made += 1
        if key in self.first:
            data = json.loads(json.dumps(self.stored[key]))
            pick = self.picks.get(self.first[key])
            if pick is not None:
                section = data["answers"]["section"]
                section["choice"] = pick
                section["probabilities"] = {
                    name: 1.0 if name == pick else 0.0 for name in section["probabilities"]
                }
                # The published formula keeps the answer valid after the probabilities change.
                section["confidence"] = choice_confidence(list(section["probabilities"].values()))
            return DecisionResult.from_dict(data)
        if key in self.stored:
            return DecisionResult.from_dict(self.stored[key])
        data = json.loads(json.dumps(self.stored[self.full[self.second[key]]]))
        return DecisionResult.from_dict(data)


def fake_record(backend, triples, path, *, ledger_path):
    path, ledger_path = Path(path), Path(ledger_path)
    data = json.loads(path.read_text("utf-8")) if path.exists() else {}
    for state, questions, assets in triples:
        key = replay_key(state, questions, assets=assets)
        data[key] = backend.decide(state, questions, assets=assets).to_dict()
    path.write_text(dump_responses(data), encoding="utf-8", newline="\n")
    older = json.loads(ledger_path.read_text("utf-8")) if ledger_path.exists() else []
    ledger_path.write_text(json.dumps([*older, {"requests": len(triples)}]), encoding="utf-8")


def _committed_pick(double, ident):
    key = next(k for k, v in double.first.items() if v == ident)
    return double.stored[key]["answers"]["section"]["choice"]


def _section_ids(ident):
    example = next(e for e in load_inputs(RECIPE) if e.id == ident)
    return [part.ident for part in helpers.build_record(example.fields).sections[1:]]


def _capture_into(tmp_path, picks=None, cap=68):
    capture, double = _capture(), DoubleLive(picks)
    output = tmp_path / "copy"
    summary = capture.run_capture(
        output, double, helpers, load_inputs(RECIPE), cap=cap, record_fn=fake_record
    )
    return capture, double, output, summary


def _rows(folder):
    text = (folder / "fixtures" / "inputs.jsonl").read_text("utf-8")
    return [json.loads(line) for line in text.splitlines() if line]


def _recipe_state():
    names = ("fixtures/inputs.jsonl", "fixtures/responses-saved.json", "request_budget.json")
    return {name: (RECIPE / name).read_bytes() for name in names}


def test_a_capture_on_the_saved_paths_keeps_the_inputs_budget_and_saved_file_as_they_are(tmp_path):
    before = _recipe_state()
    _capture_, double, output, summary = _capture_into(tmp_path)
    assert summary == {"requests": 64, "diverged": [], "budget_changed": False}
    assert double.requests_made == 64
    assert _rows(output) == [
        json.loads(line)
        for line in (RECIPE / "fixtures" / "inputs.jsonl").read_text("utf-8").splitlines()
    ]
    assert all("replay_lanes" not in row for row in _rows(output))
    assert (output / "request_budget.json").read_bytes() == before["request_budget.json"]
    assert (output / "fixtures" / "responses-saved.json").read_bytes() == (
        before["fixtures/responses-saved.json"]
    )
    assert json.loads((output / "fixtures" / "responses.json").read_text("utf-8")) == double.stored
    assert validate_recipe(output) == []
    assert _recipe_state() == before


def test_divergent_staged_paths_keep_the_saved_inventory_and_declare_both_lanes(tmp_path):
    probe = DoubleLive()
    parts = {i: _section_ids(i) for i in ("v01", "v02", "t01", "v03")}
    assert _committed_pick(probe, "v02") == helpers.SUMMARY
    assert all(_committed_pick(probe, i) != helpers.SUMMARY for i in ("v01", "t01", "v03"))
    picks = {
        "v01": next(p for p in parts["v01"] if p != _committed_pick(probe, "v01")),
        "v02": parts["v02"][0],
        "t01": helpers.SUMMARY,
        "v03": helpers.SUMMARY,
    }
    before = _recipe_state()
    capture, double, output, summary = _capture_into(tmp_path, picks)
    assert summary == {
        "requests": 63,
        "diverged": ["t01", "v01", "v02", "v03"],
        "budget_changed": True,
    }
    assert double.requests_made == 63

    source = {e.id: e for e in load_inputs(RECIPE)}
    rows = _rows(output)
    assert [row["id"] for row in rows] == list(source)
    for row in rows:
        example = source[row["id"]]
        assert [lane["responses"] for lane in row["replay_lanes"]] == [
            "responses.json",
            "responses-saved.json",
        ]
        main_keys, saved_keys = (lane["keys"] for lane in row["replay_lanes"])
        assert saved_keys == list(example.replay_keys)
        assert main_keys[:3] == [
            _key(helpers.full_request(example.fields)),
            _key(helpers.retrieved_request(example.fields)),
            _key(helpers.staged_first_request(example.fields)),
        ]
        assert row["replay_keys"] == capture.ordered_union(main_keys, saved_keys)
        assert row["split"] == example.split and row["fields"] == example.fields

    budget = json.loads((output / "request_budget.json").read_text("utf-8"))
    original = json.loads((RECIPE / "request_budget.json").read_text("utf-8"))
    assert budget["backends"]["main"]["requests"] == 63
    assert budget["backends"]["main"]["at_most"] == 68
    assert budget["backends"]["main"]["profile"] == {"images": 63, "distinct_images": 63}
    assert budget["backends"]["saved"] == original["backends"]["saved"]
    text = (output / "README.md").read_text("utf-8")
    block = text[
        text.index(capture.NOTE_BEGIN) : text.index(capture.NOTE_END) + len(capture.NOTE_END)
    ]
    assert block == render_recipe_note(output).rstrip("\n")
    assert "**63**" in block and "`saved` 64" in block
    assert (output / "fixtures" / "responses-saved.json").read_bytes() == (
        before["fixtures/responses-saved.json"]
    )
    assert validate_recipe(output) == []
    assert _recipe_state() == before


def test_a_followup_total_equal_to_the_cap_is_allowed_and_one_above_stops_before_follow_ups(
    tmp_path,
):
    probe = DoubleLive()
    summary_ids = [
        i for i in (e.id for e in load_inputs(RECIPE)) if _committed_pick(probe, i) == "summary"
    ]
    assert summary_ids == ["v02", "v07", "t02", "t07"]
    picks = {i: _section_ids(i)[0] for i in summary_ids}
    _capture_, double, output, summary = _capture_into(tmp_path / "ok", picks)
    assert summary["requests"] == 68 == double.requests_made
    assert summary["diverged"] == sorted(summary_ids)

    capture, stopped = _capture(), DoubleLive(picks)
    with pytest.raises(SystemExit, match="no follow-up was sent"):
        capture.run_capture(
            tmp_path / "over",
            stopped,
            helpers,
            load_inputs(RECIPE),
            cap=67,
            record_fn=fake_record,
        )
    assert stopped.requests_made == 51

    early = DoubleLive()
    with pytest.raises(SystemExit, match="nothing was sent"):
        capture.run_capture(
            tmp_path / "early", early, helpers, load_inputs(RECIPE), cap=50, record_fn=fake_record
        )
    assert early.requests_made == 0 and not (tmp_path / "early").exists()


def _broken_copy(tmp_path, monkeypatch):
    copy = tmp_path / "recipe"
    shutil.copytree(RECIPE, copy, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    capture = _capture()
    monkeypatch.setattr(capture, "HERE", copy)
    return capture, copy


def _refused(capture, tmp_path, message):
    double = DoubleLive()
    output = tmp_path / "out"
    with pytest.raises(SystemExit, match=message):
        capture.run_capture(
            output, double, helpers, load_inputs(RECIPE), cap=68, record_fn=fake_record
        )
    assert double.requests_made == 0 and not output.exists()


def test_the_recorder_refuses_before_any_request_when_the_saved_lane_cannot_be_preserved(
    tmp_path, monkeypatch
):
    capture, copy = _broken_copy(tmp_path / "a", monkeypatch)
    (copy / "fixtures" / "responses-saved.json").unlink()
    _refused(capture, tmp_path / "a", "is missing")

    capture, copy = _broken_copy(tmp_path / "b", monkeypatch)
    path = copy / "fixtures" / "responses-saved.json"
    data = json.loads(path.read_text("utf-8"))
    data.pop(next(iter(data)))
    path.write_text(dump_responses(data), encoding="utf-8")
    _refused(capture, tmp_path / "b", "lacks 1 key")

    capture, copy = _broken_copy(tmp_path / "c", monkeypatch)
    budget = json.loads((copy / "request_budget.json").read_text("utf-8"))
    del budget["backends"]["saved"]
    (copy / "request_budget.json").write_text(json.dumps(budget), encoding="utf-8")
    _refused(capture, tmp_path / "c", "replay-only saved lane")


def test_lane_rows_declare_lanes_on_every_row_only_when_some_task_diverges():
    capture = _capture()
    rows = [{"id": "a", "replay_keys": ["1", "2"]}, {"id": "b", "replay_keys": ["3"]}]
    same, none = capture.lane_rows(
        rows, {"a": ["1", "2"], "b": ["3"]}, {"a": ["1", "2"], "b": ["3"]}
    )
    assert none == [] and same == rows and all("replay_lanes" not in row for row in same)
    out, diverged = capture.lane_rows(
        rows, {"a": ["1", "9"], "b": ["3"]}, {"a": ["1", "2"], "b": ["3"]}
    )
    assert diverged == ["a"]
    assert out[0]["replay_keys"] == ["1", "9", "2"]
    assert out[1]["replay_keys"] == ["3"]
    assert out[1]["replay_lanes"] == [
        {"responses": "responses.json", "keys": ["3"]},
        {"responses": "responses-saved.json", "keys": ["3"]},
    ]
    assert rows[0] == {"id": "a", "replay_keys": ["1", "2"]}
    assert capture.ordered_union(["b", "a"], ["a", "c"]) == ["b", "a", "c"]
