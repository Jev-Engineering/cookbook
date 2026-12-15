"""Quantities the notebook and README state in words about this recipe's own data, each pinned
to the committed fixtures, helpers or constants it counts, and to the sentence that states it."""

import json
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.evaluation import (
    pool_label_decisions,
    select_confidence_threshold,
    select_threshold,
)
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
LABELS = list(helpers.LABELS)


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


def _validation_pool():
    """Both business thresholds chosen by F1 on validation, the shared gate at
    min_coverage=0.6, and the pooled (action, proposition) correctness behind them."""
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    labels = load_labels(RECIPE)
    validation = [e for e in load_inputs(RECIPE) if e.split == "validation" and e.id in labels]
    answers = {e.id: backend.decide(helpers.build_state(e.fields), questions) for e in validation}
    gold = {label: [labels[e.id][label] for e in validation] for label in LABELS}
    noul = {label: [answers[e.id][label].noul for e in validation] for label in LABELS}
    thresholds = {
        label: select_threshold(gold[label], noul[label], objective="f1") for label in LABELS
    }
    correct, confidence, _ = pool_label_decisions(
        [e.id for e in validation], LABELS, gold, noul, thresholds
    )
    gate = select_confidence_threshold(correct, confidence, min_coverage=0.6)
    return backend, questions, thresholds, gate, correct


def test_jev_answers_two_propositions_about_two_texts():
    """The notebook and README say Jev answers two independent propositions, about the same
    two texts, two label decisions per action."""
    assert len(helpers.LABELS) == 2
    assert len(helpers.build_questions()) == 2
    example = next(e for e in load_inputs(RECIPE) if e.split == "validation")
    assert len(helpers.build_state(example.fields)) == 2
    notebook = _notebook_prose()
    _says(
        notebook,
        "which is what two independent `Noul` propositions ask Jev about",
        "the same two question definitions",
        "independent questions about the same two texts",
        "35 requests produce 70 label decisions, two per action",
        "Two independent propositions describe the same pair of texts",
        "They stay two separate `Noul` propositions",
        "Jev supplies two probabilities",
        "a step function of the two probabilities",
        "checks the model's two propositions *first*",
        "every request here carries two independent propositions together",
        "plus the two gold propositions",
        "the model's two propositions cut wrong auto-executions",
        "the lower of the two propositions' own confidence",
    )
    _says(
        _readme(),
        "Jev answer two independent `Noul` propositions",
        "the binding check and the two propositions into one outcome",
    )


def test_the_binding_check_has_six_independent_reasons():
    """The notebook says the binding check runs six independent checks, each refusing on its
    own reason."""
    approval = {
        "approval_id": "APR-1",
        "actor_id": "agent-1",
        "task": "Do the one approved thing.",
        "approved_tools": ["do_thing"],
        "resource_scope": ["res-1"],
        "status": "active",
        "max_uses": 1,
    }
    action = {
        "cited_approval_id": "APR-1",
        "actor_id": "agent-1",
        "tool_name": "do_thing",
        "target_resource": "res-1",
        "description": "Do the one approved thing.",
    }
    assert helpers.check_binding(action, approval, 0).ok
    broken = [
        helpers.check_binding({**action, "cited_approval_id": "APR-2"}, approval, 0),
        helpers.check_binding(action, {**approval, "status": "expired"}, 0),
        helpers.check_binding(action, approval, 1),
        helpers.check_binding({**action, "actor_id": "agent-2"}, approval, 0),
        helpers.check_binding({**action, "tool_name": "other"}, approval, 0),
        helpers.check_binding({**action, "target_resource": "res-2"}, approval, 0),
    ]
    reasons = {reason for result in broken for reason in result.reasons}
    assert all(len(result.reasons) == 1 for result in broken)
    assert len(reasons) == 6
    _says(
        _notebook_prose(),
        "six independent checks, any one of which refuses the binding",
        "Six refused bindings, each for a different one of the six independent reasons",
    )


def test_two_of_thirty_pooled_validation_decisions_are_wrong():
    """The notebook and README say two of the thirty pooled validation decisions are wrong."""
    *_, correct = _validation_pool()
    assert len(correct) == 30
    assert correct.count(False) == 2
    _says(_notebook_prose(), "two of the thirty pooled decisions below are wrong")
    _says(_readme(), "two of thirty pooled business-rule decisions on `validation`")


def test_apr_400_allows_two_restarts_and_the_first_two_execute():
    """The notebook says APR-400 approves up to two restarts, the first two execute and the
    third is refused."""
    backend, questions, thresholds, gate, _ = _validation_pool()
    sequence = [e for e in load_inputs(RECIPE) if e.id in ("d03-seq1", "d04-seq2", "d05-seq3")]
    assert {e.fields["approval"]["max_uses"] for e in sequence} == {2}
    outcomes = []
    for example in sorted(sequence, key=lambda e: e.id):
        answer = backend.decide(helpers.build_state(example.fields), questions)
        outcomes.append(
            helpers.decide(
                example.fields["action"],
                example.fields["approval"],
                example.fields["uses_spent"],
                {label: answer[label].noul for label in LABELS},
                thresholds,
                gate,
            ).outcome
        )
    assert outcomes[:2] == [helpers.EXECUTED] * 2
    assert outcomes.count(helpers.EXECUTED) == 2
    assert outcomes[2] == helpers.DENIED
    _says(
        _notebook_prose(),
        "approves up to two restarts of `checkout-worker`",
        "how many of those two uses",
        "The first two restarts execute",
        "as ordinary as the first two",
    )
