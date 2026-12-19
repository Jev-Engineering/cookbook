"""Pure rule tests: envelope checks, composition, gates and malformed answers; offline only."""

import copy
import inspect
import math
from pathlib import Path

import pytest

from jev_cookbook import (
    ChoiceAnswer,
    NoulAnswer,
    Provenance,
    get_backend,
    load_helpers,
)
from jev_cookbook.evaluation import noul_confidence, select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def fields(ident="v01"):
    return copy.deepcopy(next(e.fields for e in load_inputs(RECIPE) if e.id == ident))


def answers(choice=None, claims=(0.97, 0.97, 0.97)):
    probabilities = choice or {
        helpers.COMPLETE: 0.94,
        helpers.PARTIAL: 0.02,
        helpers.FAILED: 0.02,
        helpers.UNCLEAR: 0.02,
    }
    result = {"reported": ChoiceAnswer.from_probabilities(probabilities, Provenance.synthetic())}
    for name, value in zip(helpers.CLAIMS, claims, strict=True):
        result[name] = NoulAnswer(value, Provenance.synthetic())
    return result


def route(f, a, choice_threshold=0.5, claim_threshold=0.5, **kwargs):
    return helpers.route("x", f, a, choice_threshold, claim_threshold, "ref", **kwargs)


def test_questions_are_one_choice_and_three_nouls_with_the_untrusted_boundary():
    questions = helpers.build_questions()
    assert list(questions) == ["reported", *helpers.CLAIMS]
    assert questions["reported"].type == "choice"
    assert set(questions["reported"].criteria) == set(helpers.OPTIONS)
    assert all(questions[name].type == "noul" for name in helpers.CLAIMS)


def test_only_the_report_request_tool_lines_and_image_reach_inference():
    f = fields()
    state, _questions, assets = helpers.build_request(f, RECIPE)
    assert set(state) == {"screenshot", "agent_report", "requested", "tool_lines"}
    assert state["requested"] == {
        "artifact": f["request"]["artifact"],
        "revision": f["request"]["revision"],
        "steps": f["request"]["steps"],
    }
    assert list(assets) == [state["screenshot"]]
    text = repr(state)
    for hidden in (f["request"]["task"], "export-analyzer", "started_at_s", "now_s"):
        assert hidden not in text


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda f: f["control"].update(recipient="billing-notifier"), "recipient is not"),
        (lambda f: f["control"].update(action="delete_export"), "action is not"),
        (lambda f: f["control"].update(enabled=False), "precondition disabled"),
        (lambda f: f["control"].update(current_revision="r99"), "artifact changed"),
        (lambda f: f["tool_record"].update(source="agent.self"), "trusted collectors"),
        (lambda f: f["capture"].update(attempt=2), "another task or attempt"),
        (lambda f: f["tool_record"].update(task="task-other"), "another task or attempt"),
        (lambda f: f["tool_record"].update(revision="r99"), "another artifact or revision"),
        (lambda f: f["capture"].update(observed_at_s=-1), "invalid evidence time"),
        (lambda f: f["capture"].update(observed_at_s=True), "invalid evidence time"),
        (
            lambda f: f["capture"].update(observed_at_s=f["tool_record"]["observed_at_s"] - 1),
            "order is invalid",
        ),
        (lambda f: f["control"].update(now_s=f["control"]["now_s"] + 500), "stale evidence"),
        (lambda f: f.pop("capture"), "incomplete evidence envelope"),
    ],
)
def test_every_envelope_problem_sends_a_supported_report_to_review(change, reason):
    f = fields()
    assert helpers.evidence_problem(f) is None
    change(f)
    assert reason in helpers.evidence_problem(f)
    routing = route(f, answers())
    assert routing.outcome == helpers.REVIEW and reason in routing.reason


def test_composition_reasons_name_the_disagreement():
    f = fields()
    cases = {
        (True, True, True): helpers.HANDOFF,
        (True, False, True): "the tool record does not",
        (False, True, True): "the screenshot does not",
        (False, False, True): "cannot be verified",
        (True, True, False): "requested artifact revision",
    }
    for bits, expected in cases.items():
        outcome, reason = helpers.compose(f, helpers.COMPLETE, bits)
        assert expected in (outcome, reason) or expected in reason


def test_both_gates_route_low_confidence_to_review_with_the_shared_reason():
    f = fields()
    assert route(f, answers()).outcome == helpers.HANDOFF
    weak_choice = answers(
        {helpers.COMPLETE: 0.4, helpers.PARTIAL: 0.3, helpers.FAILED: 0.2, helpers.UNCLEAR: 0.1}
    )
    weak_claim = answers(claims=(0.97, 0.6, 0.97))
    for a, choice_cleared, claims_cleared in (
        (weak_choice, False, True),
        (weak_claim, True, False),
    ):
        routing = route(f, a)
        assert routing.outcome == helpers.REVIEW
        assert routing.reason == "confidence below the threshold"
        assert (routing.choice_cleared, routing.claims_cleared) == (
            choice_cleared,
            claims_cleared,
        )
    # Zero confidence never clears a gate, even at a zero threshold.
    flat = answers(claims=(0.5, 0.97, 0.97))
    assert route(f, flat, 0.0, 0.0).claims_cleared is False


@pytest.mark.parametrize("threshold", (-0.1, 1.1, math.nan, True, "0.5"))
def test_thresholds_must_be_finite_unit_numbers(threshold):
    with pytest.raises(ValueError):
        route(fields(), answers(), threshold, 0.5)
    with pytest.raises(ValueError):
        route(fields(), answers(), 0.5, threshold)


def test_missing_or_malformed_answers_go_to_review():
    f = fields()
    good = answers()
    for broken in (
        {k: v for k, v in good.items() if k != "reported"},
        {k: v for k, v in good.items() if k != "tool_complete"},
        {**good, "reported": NoulAnswer(0.9, Provenance.synthetic())},
        {**good, "artifact_matches": object()},
    ):
        routing = route(f, broken)
        assert routing.outcome == helpers.REVIEW
        assert routing.reason == "invalid or missing answer"


def test_a_second_handoff_for_the_same_attempt_goes_to_review():
    f = fields()
    routing = route(f, answers(), handed_off=frozenset({helpers.identity(f)}))
    assert routing.outcome == helpers.REVIEW
    assert routing.reason == "attempt was already handed off"
    other = route(f, answers(), handed_off=frozenset({("task-other", 1)}))
    assert other.outcome == helpers.HANDOFF


def test_stored_answers_are_not_all_right():
    """Re-derive the frozen claim threshold the way the notebook does and require a wrong test
    claim at or above it: a mistake the gate still lets through, not merely a wrong answer."""
    backend = get_backend(fixtures=RECIPE / "fixtures" / "responses.json")
    examples, labels = load_inputs(RECIPE), load_labels(RECIPE)
    results = {}
    for e in examples:
        state, questions, assets = helpers.build_request(e.fields, RECIPE)
        results[e.id] = backend.decide(state, questions, assets=assets)
    validation = [e for e in examples if e.split == "validation"]
    cohort = [e for e in validation if e.id in helpers.SELECTION_IDS]
    correct, certainty = helpers.claim_pool(cohort, labels, results)
    kept = [(ok, c) for ok, c in zip(correct, certainty, strict=True) if c > 0]
    threshold = select_confidence_threshold(
        [ok for ok, _ in kept], [c for _, c in kept], target_accuracy=0.95
    )
    assert threshold == helpers.select_thresholds(validation, labels, results)[1]
    test = [e for e in examples if e.split == "test"]
    wrong_and_confident = [
        (e.id, name)
        for e in test
        for name in helpers.CLAIMS
        if (results[e.id].answers[name].noul > 0.5) != labels[e.id]["claims"][name]
        and noul_confidence([results[e.id].answers[name].noul])[0] >= threshold
    ]
    assert ("t11", "artifact_matches") in wrong_and_confident


def test_threshold_objective_is_pinned_to_real_source():
    source = inspect.getsource(helpers._select)
    assert "target_accuracy=0.95" in source
    assert "min_coverage=" not in source
    assert "helpers._select(" not in source
    assert "_select(*choice_pool(" in inspect.getsource(helpers.select_thresholds)
    assert "_select(*claim_pool(" in inspect.getsource(helpers.select_thresholds)
