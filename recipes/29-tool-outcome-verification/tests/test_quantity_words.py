"""Quantities the notebook and README state in words about this recipe's committed data and
structure, each re-derived from the fixtures, helpers or constants and checked against a
literal number, with the sentence that states it checked to still say so."""

import json
from collections import Counter
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.evaluation import select_confidence_threshold, selective_curve
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.simulation import ActionLog, ReviewQueue

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _notebook_markdown():
    cells = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))["cells"]
    return "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")


def _readme():
    return (RECIPE / "README.md").read_text("utf-8")


def _assert_phrases(notebook=(), readme=()):
    markdown = _notebook_markdown()
    for phrase in notebook:
        assert phrase in markdown, f"the notebook no longer says {phrase!r}"
    text = _readme()
    for phrase in readme:
        assert phrase in text, f"the README no longer says {phrase!r}"


def _validation_selection():
    """`(correct, confidence, threshold, decide, examples, labels)` on `validation`, selected
    the way the notebook selects the gate."""
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)

    def decide(example):
        return backend.decide(helpers.build_state(example.fields), questions)["outcome"]

    validation = [e for e in examples if e.split == "validation"]
    answers = [decide(e) for e in validation]
    correct = [a.choice == labels[e.id] for a, e in zip(answers, validation, strict=True)]
    confidence = [a.confidence for a in answers]
    threshold = select_confidence_threshold(correct, confidence, target_accuracy=1.0)
    return correct, confidence, threshold, decide, examples, labels


def test_jev_names_one_of_four_outcomes():
    """The option set is four outcomes: complete, partial, failed, unverifiable."""
    assert len(helpers.OUTCOMES) == 4
    assert len(helpers.build_questions()["outcome"].criteria) == 4
    _assert_phrases(
        notebook=(
            "names exactly one of four outcomes",
            "Every one of the four goes through",
            "A `Choice` fits because the four outcomes are exclusive",
            "The option set is fixed to the four outcomes",
            "Python lists the four outcomes in one fixed order",
            "an even quarter-share of the four",
            "an even split across the four",
        ),
        readme=("names one of four outcomes",),
    )


def test_two_outcomes_schedule_a_retry():
    """`partial` and `failed` both schedule a retry, with a reason naming which of the two."""
    retry = [o for o, step in helpers.NEXT_STEP.items() if step == helpers.ACTION_RETRY]
    assert len(retry) == 2
    _assert_phrases(
        notebook=(
            "logged as a scheduled retry, naming which of the two it was",
            "with a reason naming which of the two it was",
        )
    )


def test_the_rule_takes_two_actions():
    """An accepted outcome leads to one of two logged actions: a handoff or a retry."""
    actions = {step for step in helpers.NEXT_STEP.values() if step != helpers.REVIEW}
    assert len(actions) == 2
    _assert_phrases(
        notebook=(
            "name one of the two actionable outcomes",
            "the same two actions split differently",
        )
    )


def test_the_fixtures_show_two_hard_cases_up_close():
    """The two `demo` runs are the two hard cases shown up close: a reported success with no
    evidence, and one the evidence contradicts."""
    demo = [e for e in load_inputs(RECIPE) if e.split == "demo"]
    assert len(demo) == 2
    assert all(e.fields["reported_status"] == "success" for e in demo)
    _assert_phrases(
        notebook=(
            "looked at the two hard cases this use case names up close",
            "look at the two hard cases above answered in full",
        ),
        readme=("including on the two hard cases this use case names",),
    )


def test_test_disagreements_are_of_two_kinds():
    """On `test`, the next-step disagreements are of two kinds: four runs sent to review that
    gold would have acted on, and one wrong action."""
    _correct, _confidence, threshold, decide, examples, labels = _validation_selection()
    kinds = Counter()
    for e in examples:
        if e.split != "test":
            continue
        outcome = helpers.classify(
            e.fields["call_id"],
            decide(e),
            threshold,
            actions=ActionLog(),
            queue=ReviewQueue(),
        )
        actual = helpers.actual_next_step(outcome)
        expected = helpers.NEXT_STEP[labels[e.id]]
        if actual == expected:
            continue
        kinds["cautious" if actual == helpers.REVIEW else "wrong action"] += 1
    assert len(kinds) == 2
    assert kinds == {"cautious": 4, "wrong action": 1}
    _assert_phrases(notebook=("made of two different kinds of disagreement",))


def test_ten_gate_thresholds_have_zero_risk_on_validation():
    """The frozen gate is the lowest of ten thresholds on the `validation` sweep with zero
    risk; nine sit above it."""
    correct, confidence, threshold, *_rest = _validation_selection()
    curve = selective_curve(correct, confidence)
    zero_risk = [t for t, risk in zip(curve.thresholds, curve.risk, strict=True) if risk == 0]
    assert len(zero_risk) == 10
    assert min(zero_risk) == threshold
    assert len([t for t in zero_risk if t > threshold]) == 9
    _assert_phrases(
        notebook=(
            "is the lowest of ten distinct thresholds on this sweep with zero risk",
            "every one of the nine higher than it",
        )
    )
