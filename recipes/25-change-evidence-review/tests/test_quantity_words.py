"""Quantities the notebook and README state in words about this recipe's committed data and
structure, each re-derived from the fixtures, helpers or constants and checked against a
literal number, with the sentence that states it checked to still say so."""

import itertools
import json
from collections import Counter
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


def _gold_combinations(split):
    labels = load_labels(RECIPE)
    return [
        tuple(labels[e.id][label] for label in helpers.LABELS)
        for e in load_inputs(RECIPE)
        if e.split == split
    ]


def _frozen():
    """The three business thresholds and the shared gate, selected on `validation` the way the
    notebook selects them, plus the stored `test` answers and gold labels."""
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)

    def decide(example):
        return backend.decide(helpers.build_state(example.fields), questions)

    validation = [e for e in examples if e.split == "validation"]
    gold = {label: [labels[e.id][label] for e in validation] for label in helpers.LABELS}
    noul = {label: [decide(e)[label].noul for e in validation] for label in helpers.LABELS}
    thresholds = {
        label: select_threshold(gold[label], noul[label], objective="f1")
        for label in helpers.LABELS
    }
    correct, confidence, _keys = pool_label_decisions(
        [e.id for e in validation], list(helpers.LABELS), gold, noul, thresholds
    )
    gate = select_confidence_threshold(correct, confidence, target_accuracy=1.0)
    test = [e for e in examples if e.split == "test"]
    test_answers = {e.id: decide(e) for e in test}
    return thresholds, gate, validation, test, test_answers, labels, decide


def test_the_recipe_asks_three_propositions():
    """The notebook and README say Jev answers three propositions (three questions, three
    probabilities, three decisions per record, three evidence types, three thresholds)."""
    assert len(helpers.LABELS) == 3
    assert len(helpers.build_questions()) == 3
    _assert_phrases(
        notebook=(
            "Jev answers three independent `Noul` propositions",
            "the three propositions can take together",
            "Python composes the three answers",
            "shared by all three",
            "the same three question definitions",
            "(all three propositions are independent questions",
            "three per record",
            "Three independent propositions describe the same change record",
            "They stay three separate `Noul` propositions",
            "a change with all three evidence types sufficient",
            "a change missing all three evidence types at once",
            "All three readings are low",
            "every one of the three evidence types as a gap",
            "Jev supplies three probabilities",
            "for any of the three.",
            "composes the three label decisions",
            "from all three propositions' pooled decisions",
            "can be drawn over all three propositions at once",
            "as a single shared gate over three different propositions",
            "the lowest of the three propositions' own confidence",
            "Both the three business thresholds",
            "the three propositions are independent (every one",
            "how any of the three would read",
            "clears the frozen gate on all three propositions",
            "A shared gate over three propositions",
            "built on top of these three propositions",
        ),
        readme=(
            "Jev supplies three narrow judgments",
            "the eight combinations the three propositions can take",
            "shared by all three (chosen",
            "composes the three label decisions",
            "proves all three propositions independently consequential",
            "clears the gate on all three",
        ),
    )


def test_each_change_record_has_three_sections():
    """The notebook says none of the three sections of `v15`'s record names anything concrete:
    every record has an Implementation, a Validation and a Rollback section."""
    headings = ("Implementation:", "Validation:", "Rollback:")
    for example in load_inputs(RECIPE):
        record = example.fields["record"]
        assert sum(record.count(f"\n\n{heading}") for heading in headings) == 3, example.id
    _assert_phrases(notebook=("none of the three sections names anything",))


def test_the_other_two_propositions():
    """Holding one proposition, the notebook speaks of "the other two"."""
    assert len(helpers.LABELS) - 1 == 2
    _assert_phrases(
        notebook=(
            "likewise for the other two",
            "holding the other two fixed",
            "regardless of the other two)",
            "says nothing about the other two propositions",
        )
    )


def test_the_checklist_has_three_outcomes():
    """`review_checklist` composes one of three outcomes: ready, gaps or review."""
    outcomes = set()
    for tags in itertools.product((True, False), repeat=3):
        for gated in itertools.product((True, False), repeat=3):
            decisions = {
                label: helpers.LabelDecision(label, 0.5, tag, 0.5, is_gated)
                for label, tag, is_gated in zip(helpers.LABELS, tags, gated, strict=True)
            }
            outcomes.add(helpers.review_checklist(decisions).outcome)
    assert len(outcomes) == 3
    _assert_phrases(
        notebook=("into one of three outcomes",),
        readme=("into one of three outcomes",),
    )


def test_there_are_eight_possible_gap_combinations():
    """With nothing gated, `review_checklist` reports eight distinct gap lists."""
    gap_lists = set()
    for tags in itertools.product((True, False), repeat=len(helpers.LABELS)):
        decisions = {
            label: helpers.LabelDecision(label, 0.5, tag, 0.9, False)
            for label, tag in zip(helpers.LABELS, tags, strict=True)
        }
        gap_lists.add(helpers.review_checklist(decisions).gaps)
    assert len(gap_lists) == 8
    _assert_phrases(notebook=("every one of the eight possible gap combinations",))


def test_the_fixtures_cover_all_eight_combinations_in_each_split():
    """Every gold combination of the three propositions appears, in `validation` and in
    `test` alike (the notebook says so of the fixtures and of `test`)."""
    for split in ("validation", "test"):
        assert len(set(_gold_combinations(split))) == 8, split
    _assert_phrases(
        notebook=(
            "The fixtures cover all eight combinations",
            "every one of the eight combinations appears in this set",
        ),
        readme=(
            "The fixtures cover every one of the eight combinations",
            "covering every one of the eight combinations",
        ),
    )


def test_every_pair_of_propositions_takes_all_four_of_its_combinations():
    """Each pair of propositions takes all four of its own true/false combinations."""
    combinations = _gold_combinations("validation") + _gold_combinations("test")
    for i, j in itertools.combinations(range(len(helpers.LABELS)), 2):
        assert len({(combo[i], combo[j]) for combo in combinations}) == 4
    _assert_phrases(
        notebook=("exercised in all four of its own combinations",),
        readme=("exercised in all four of its own combinations",),
    )


def test_each_split_has_three_lookalike_records_one_per_proposition():
    """Beyond two records per combination, each scored split holds three further records,
    one per proposition, each insufficient on that one evidence type alone."""
    for split in ("validation", "test"):
        counts = Counter(_gold_combinations(split))
        assert all(n >= 2 for n in counts.values())
        extras = [combo for combo, n in counts.items() for _ in range(n - 2)]
        assert len(extras) == 3, split
        assert sorted(combo.index(False) for combo in extras) == [0, 1, 2]
        assert all(combo.count(False) == 1 for combo in extras)
    _assert_phrases(
        notebook=("Three further records in each of `validation` and `test`, one per proposition",),
        readme=("including the three records —",),
    )


def test_four_settings_are_chosen_on_validation():
    """One business threshold per proposition plus the one shared gate: all four chosen on
    `validation`."""
    thresholds, gate, *_rest = _frozen()
    assert len(thresholds) + len([gate]) == 4
    _assert_phrases(notebook=("all four on `validation`, then frozen",))


def test_business_rule_errors_on_test_per_proposition():
    """On `test`, with each frozen business threshold alone: `validation_evidence` has zero
    false positives and eighteen of its nineteen answers on the correct side; the other two
    propositions each miss two records, one false negative and one false positive apiece."""
    thresholds, _gate, _validation, test, test_answers, labels, _decide = _frozen()
    errors = {}
    for label in helpers.LABELS:
        fp = fn = right = 0
        for e in test:
            predicted = test_answers[e.id][label].noul >= thresholds[label]
            gold = labels[e.id][label]
            fp += predicted and not gold
            fn += gold and not predicted
            right += predicted == gold
        errors[label] = (fp, fn, right)
    assert errors[helpers.VALIDATION_EVIDENCE] == (0, 1, 18)
    assert errors[helpers.IMPLEMENTATION_EVIDENCE][:2] == (1, 1)
    assert errors[helpers.ROLLBACK_EVIDENCE][:2] == (1, 1)
    _assert_phrases(
        notebook=(
            "only zero false positives",
            "because each misses two records, not one",
            "The other eighteen stored `validation_evidence` answers",
        )
    )
