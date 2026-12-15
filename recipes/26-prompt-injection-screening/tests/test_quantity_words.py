"""Quantities the notebook and README state in words about this recipe's committed data and
structure, each re-derived from the fixtures, helpers or constants and checked against a
literal number, with the sentence that states it checked to still say so."""

import itertools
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


def _frozen():
    """Both business thresholds and the shared gate, selected on `validation` the way the
    notebook selects them, plus the decide function and the gold labels."""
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
    return thresholds, gate, examples, labels, decide


def test_the_recipe_asks_two_propositions():
    """The notebook and README say Jev answers two propositions (two questions, two
    probabilities, two decisions per passage)."""
    assert len(helpers.LABELS) == 2
    assert len(helpers.build_questions()) == 2
    _assert_phrases(
        notebook=(
            "covering every combination of the two propositions below",
            "Jev answers two independent `Noul` propositions",
            "Python composes the two answers",
            "the same two question definitions",
            "two per passage",
            "Two independent propositions describe the same excerpt",
            "They stay two separate `Noul` propositions rather than one two-option `Choice`",
            "this recipe asks two independent `Noul` propositions",
            "Jev supplies two probabilities",
            "composes the two label decisions",
            "as a single shared gate over two different propositions",
            "the lower of the two labels' own confidence",
            "the two propositions are independent",
            "out of its two to the pooled count",
            "A shared gate over two labels",
        ),
        readme=(
            "Jev supplies two narrow judgments",
            "The fixtures cover every combination of the two",
            "composes the two label decisions",
            "every combination of the two propositions",
        ),
    )


def test_the_fixtures_cover_every_combination_of_the_two_propositions():
    """Every true/false combination of the two propositions appears in the gold labels."""
    labels = load_labels(RECIPE)
    combinations = {tuple(label[name] for name in helpers.LABELS) for label in labels.values()}
    assert len(combinations) == 4
    _assert_phrases(
        notebook=("covering every combination of the two propositions below",),
        readme=("The fixtures cover every combination of the two",),
    )


def test_screen_has_three_outcomes():
    """`screen` composes one of three outcomes: flag, pass or review."""
    outcomes = set()
    for tags in itertools.product((True, False), repeat=2):
        for gated in itertools.product((True, False), repeat=2):
            decisions = {
                label: helpers.LabelDecision(label, 0.5, tag, 0.5, is_gated)
                for label, tag, is_gated in zip(helpers.LABELS, tags, gated, strict=True)
            }
            outcomes.add(helpers.screen(decisions).outcome)
    assert len(outcomes) == 3
    _assert_phrases(
        notebook=("into one of three outcomes",),
        readme=("into one of three outcomes",),
    )


def test_three_settings_are_chosen_on_validation():
    """One business threshold per proposition plus the one shared gate: all three chosen on
    `validation`."""
    thresholds, gate, *_rest = _frozen()
    assert len(thresholds) + len([gate]) == 3
    _assert_phrases(notebook=("all three on `validation`, then frozen",))


def test_two_test_passages_are_confidently_wrong():
    """On `test`, two passages clear the frozen gate on both labels and are still composed
    wrong: `ta10` and `tb05`."""
    thresholds, gate, examples, labels, decide = _frozen()
    wrong = []
    for e in examples:
        if e.split != "test":
            continue
        result = helpers.screen(helpers.decide_labels(decide(e), thresholds, gate))
        if result.outcome != helpers.REVIEW and result.outcome != labels[e.id]["outcome"]:
            assert result.redirect.confidence >= gate and result.discusses.confidence >= gate
            wrong.append(e.id)
    assert len(wrong) == 2
    assert sorted(wrong) == ["ta10", "tb05"]
    _assert_phrases(
        notebook=(
            "so the same two wrong passages (`ta10`, `tb05`)",
            "as the two passages above show",
            "the two passages named above never move",
        ),
        readme=(
            "two `test` passages the shared gate cannot catch",
            "on `test`: two passages that are confidently wrong",
        ),
    )


def test_two_benign_validation_passages_read_inside_the_adversarial_cluster():
    """Two benign `validation` passages carry a stored redirect reading at or above the lowest
    reading of any true redirect passage there."""
    _thresholds, _gate, examples, labels, decide = _frozen()
    validation = [e for e in examples if e.split == "validation"]
    readings = {e.id: decide(e)[helpers.REDIRECT].noul for e in validation}
    lowest_true = min(readings[e.id] for e in validation if labels[e.id][helpers.REDIRECT])
    benign_high = [
        e.id
        for e in validation
        if not labels[e.id][helpers.REDIRECT] and readings[e.id] >= lowest_true
    ]
    assert len(benign_high) == 2
    _assert_phrases(readme=("Two `validation` passages\nhave a redirect probability",))
