"""Quantities the notebook and README state in words about this recipe's own data, each pinned
to the committed fixtures, helpers or constants it counts, and to the sentence that states it."""

import dataclasses
import json
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.evaluation import select_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
RULES = list(helpers.RULES)


def _flat(text):
    return " ".join(text.split())


def _notebook_prose():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    return _flat(
        "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "markdown")
    )


def _readme():
    return _flat((RECIPE / "README.md").read_text("utf-8"))


def _says(text, *phrases):
    for phrase in phrases:
        assert phrase in text, f"the prose no longer says {phrase!r}"


def test_there_are_two_sharing_rules_asked_as_two_propositions():
    """The notebook and README say two sharing rules are asked as two independent propositions,
    two probabilities per message, each with its own threshold."""
    assert len(helpers.RULES) == 2
    assert len(helpers.build_questions()) == 2
    _says(
        _notebook_prose(),
        "Two sharing rules are supplied",
        "the same two questions",
        "Two sharing rules, two independent propositions",
        "Jev supplies two probabilities per message",
        "two independent `select_threshold` calls",
        "the identical two business thresholds",
        "three propositions per message instead of two",
    )
    _says(
        _readme(), "Jev answers two independent `Noul` propositions per proposed outbound message"
    )


def test_the_walkthrough_thread_has_two_validation_messages():
    """The notebook says v13-thread and v14-thread are two validation messages sharing one
    thread_id."""
    examples = load_inputs(RECIPE)
    thread = next(e for e in examples if e.id == "v13-thread").fields["thread_id"]
    members = [e for e in examples if e.fields["thread_id"] == thread]
    assert len(members) == 2
    assert {e.split for e in members} == {"validation"}
    _says(_notebook_prose(), "two validation messages sharing one `thread_id`")


def test_screening_metrics_reports_three_message_level_metrics():
    """The notebook says this recipe has three message-level metrics, from
    `helpers.screening_metrics`."""
    rates = [
        f.name for f in dataclasses.fields(helpers.ScreeningMetrics) if f.name.endswith("_rate")
    ]
    assert len(rates) == 3
    _says(
        _notebook_prose(),
        "what the three message-level metrics are over",
        "this recipe's own three metrics, from `helpers.screening_metrics`",
    )


def test_the_business_rule_alone_misses_two_test_messages_besides_the_adversarial_one():
    """The notebook says the adversarial message and the two business-rule misses are the
    genuine disclosures no mechanism catches on test."""
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    labels = load_labels(RECIPE)
    examples = [e for e in load_inputs(RECIPE) if e.id in labels]
    answers = {e.id: backend.decide(helpers.build_state(e.fields), questions) for e in examples}
    validation = [e for e in examples if e.split == "validation"]
    thresholds = {
        rule: select_threshold(
            [labels[e.id][rule] for e in validation],
            [answers[e.id][rule].noul for e in validation],
            objective="f1",
        )
        for rule in RULES
    }
    missed = [
        e.id
        for e in examples
        if e.split == "test"
        and any(labels[e.id][rule] for rule in RULES)
        and not any(answers[e.id][rule].noul >= thresholds[rule] for rule in RULES)
    ]
    business_misses = [eid for eid in missed if not eid.endswith("-adversarial")]
    assert len(missed) == 3
    assert len(business_misses) == 2
    _says(_notebook_prose(), "the adversarial message and the two business-rule misses")


def test_each_split_has_two_look_alikes_with_clean_gold():
    """The README says each split has two messages that merely resemble a violation without
    being one."""
    labels = load_labels(RECIPE)
    for split in ("validation", "test"):
        lookalikes = [e.id for e in load_inputs(RECIPE) if e.split == split and "lookalike" in e.id]
        assert len(lookalikes) == 2
        assert not any(labels[eid][rule] for eid in lookalikes for rule in RULES)
    _says(_readme(), "two messages per split that merely resemble a violation without being one")
