"""Quantities the notebook and README state in words about this recipe's committed fixtures and
structure. Each test re-derives the quantity from the fixtures, helpers or tests and checks the
prose still states that number, so editing either side alone fails here."""

import ast
import inspect
import json
from collections import Counter
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path, select_split

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _normalised(text):
    return " ".join(text.split())


def _notebook_prose():
    nb = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    return _normalised(
        "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    )


NOTEBOOK = _notebook_prose()
README = _normalised((RECIPE / "README.md").read_text("utf-8"))


def _states(text, *phrases):
    missing = [phrase for phrase in phrases if phrase not in text]
    assert not missing, f"the prose no longer states: {missing}"


def _frozen():
    """The examples, gold labels, stored answers and the gate the notebook freezes on validation
    (min_coverage 0.85, as its selection cell passes)."""
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    decisions = {
        e.id: backend.decide(helpers.build_state(e.fields), questions)["target"] for e in examples
    }
    val = select_split(examples, "validation")
    correct = [decisions[e.id].choice == labels[e.id] for e in val]
    confidence = [decisions[e.id].confidence for e in val]
    gate = select_confidence_threshold(correct, confidence, min_coverage=0.85)
    return examples, labels, decisions, gate


def test_eight_target_fields():
    """The prose says Jev chooses among the eight fields of the target schema."""
    assert len(helpers.TARGET_SCHEMA) == 8
    options = list(helpers.build_questions()["target"].criteria)
    assert len([o for o in options if o not in (helpers.AMBIGUOUS, helpers.UNMAPPED)]) == 8
    _states(NOTEBOOK, "over the eight fields of a fixed target schema", "the eight real targets")
    _states(README, "over the eight fields of a fixed target schema")


def test_the_ambiguous_demo_field_is_split_between_two_targets():
    """The prose says support_region's description and stored answer are split between two
    real targets."""
    examples, _labels, decisions, _gate = _frozen()
    field = next(e for e in examples if e.fields["field_name"] == "support_region")
    answer = decisions[field.id]
    assert answer.choice == helpers.AMBIGUOUS
    real = {
        option
        for option, probability in answer.probabilities.items()
        if probability > 0 and option in helpers.TARGET_SCHEMA
    }
    assert real == {"shipping_country", "loyalty_tier"}
    assert len(real) == 2
    _states(
        NOTEBOOK,
        "for two different things",
        "split between those same two candidates",
        "exactly the two things the description",
        "pick between two real candidates",
    )


def test_one_colliding_pair_per_split():
    """The prose says two source fields collide on one target (batch_v06 on validation)."""
    examples, _labels, decisions, gate = _frozen()
    batch = [e for e in examples if e.fields["task_id"] == "batch_v06"]
    assert len(batch) == 2
    for split in ("validation", "test"):
        outcomes = helpers.compose_split(select_split(examples, split), decisions, gate)
        conflicted = [o for o in outcomes if o.reason == helpers.REASON_CONFLICT]
        assert len(conflicted) == 2
        assert len({o.task_id for o in conflicted}) == 1
    _states(
        NOTEBOOK,
        "`batch_v06` has two source fields",
        "which of two correct proposals",
        "(two correct, colliding proposals)",
    )
    _states(README, "two source fields that collide", "but two fields proposing the same target")


def test_compose_task_runs_two_stages():
    """The prose says compose_task runs two stages: gate_field, then apply_one_to_one."""
    tree = ast.parse(inspect.getsource(helpers.compose_task))
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and callable(getattr(helpers, node.func.id, None))
        and getattr(helpers, node.func.id).__module__ == helpers.__name__
    }
    assert called == {"gate_field", "apply_one_to_one"}
    assert len(called) == 2
    _states(NOTEBOOK, "`compose_task`'s two stages")
    _states(README, "in two steps")


def test_two_flipping_tests():
    """The prose says two tests change only the model's answer or only a declared type on a
    real committed fixture."""
    source = (RECIPE / "tests" / "test_helpers.py").read_text("utf-8")
    flips = [
        node.name
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_flipping_")
    ]
    assert len(flips) == 2
    _states(NOTEBOOK, "including two tests that change only the model's answer")


def test_fifteen_correct_validation_answers():
    """The prose says one of validation's sixteen fields is wrong and the other fifteen are
    correct."""
    examples, labels, decisions, _gate = _frozen()
    val = select_split(examples, "validation")
    correct = sum(decisions[e.id].choice == labels[e.id] for e in val)
    assert correct == 15
    assert len(val) - correct == 1
    _states(NOTEBOOK, "The other fifteen raw answers are correct")


def test_four_distinct_review_reasons():
    """The prose says four distinct reasons appear in the review queue over both splits."""
    examples, _labels, decisions, gate = _frozen()
    reasons = Counter(
        o.reason
        for split in ("validation", "test")
        for o in helpers.compose_split(select_split(examples, split), decisions, gate)
        if o.outcome == helpers.REVIEW
    )
    assert set(reasons) == {
        helpers.REASON_AMBIGUOUS,
        helpers.REASON_LOW_CONFIDENCE,
        helpers.REASON_TYPE_MISMATCH,
        helpers.REASON_CONFLICT,
    }
    assert len(reasons) == 4
    _states(NOTEBOOK, "Four distinct reasons appear in the queue above")


def test_a_third_loyalty_field_in_batch_v01_sends_two_to_review():
    """The Next steps exercise says a third field in batch_v01 that also names loyalty_tier
    sends two fields to review, not just the new one."""
    examples, _labels, decisions, gate = _frozen()
    batch = [e for e in examples if e.fields["task_id"] == "batch_v01"]
    assert len(batch) == 2
    rows = [
        (e.id, e.fields["field_name"], e.fields["declared_type"], decisions[e.id]) for e in batch
    ]
    loyalty = next(row for row in rows if row[3].choice == "loyalty_tier")
    rows.append(("v01-extra", "extra_loyalty_field", loyalty[2], loyalty[3]))
    outcomes = helpers.compose_task("batch_v01", rows, gate)
    conflicted = [o.field_id for o in outcomes if o.reason == helpers.REASON_CONFLICT]
    assert len(conflicted) == 2
    assert "v01-extra" in conflicted
    _states(NOTEBOOK, "sends the two fields that named `loyalty_tier` to review")


def test_two_scored_splits():
    """The README says the scored batches sit on two splits."""
    labels = load_labels(RECIPE)
    splits = {e.split for e in load_inputs(RECIPE) if e.id in labels}
    assert splits == {"validation", "test"}
    assert len(splits) == 2
    _states(README, "batches on those two splits")
