"""Quantities the notebook and README state in words about this recipe's committed fixtures and
structure. Each test re-derives the quantity from the fixtures, helpers or build_fixtures.py and
checks the prose still states that number, so editing either side alone fails here."""

import importlib.util
import itertools
import json
from collections import Counter
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.evaluation import pool_label_decisions
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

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


def _build_fixtures():
    spec = importlib.util.spec_from_file_location(
        "recipe31_build_fixtures", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gold(label):
    return tuple(label[concern] for concern in helpers.LABELS)


def _scored():
    labels = load_labels(RECIPE)
    return [(e, labels[e.id]) for e in load_inputs(RECIPE) if e.id in labels]


def test_three_concerns():
    """The prose says Jev answers three propositions, one per concern."""
    assert len(helpers.LABELS) == 3
    assert len(helpers.build_questions()) == 3
    _states(
        NOTEBOOK,
        "Jev answers three independent",
        "the three propositions can take together",
        "Python composes the three answers",
        "shared by all three",
        "none of these three particular concerns",
        "the same three question definitions",
        "all three concerns are independent questions",
        "three per patch",
        "Three independent propositions describe",
        "They stay three separate",
        "none of the three concerns",
        "Jev supplies three probabilities",
        "for any of the three",
        "composes the three label decisions",
        "all three concerns' pooled decisions",
        "over all three concerns at once",
        "over three different propositions",
        "the lowest of the three concerns",
        "Both the three business thresholds",
        "Every one of the three concerns reads",
        "far from all three frozen thresholds",
        "the three concerns being correlated",
        "frozen gate on all three concerns",
        "A shared gate over three concerns",
        "these three propositions",
        "none of these three concerns was flagged",
    )
    _states(
        README,
        "Jev supplies three narrow judgments",
        "the three propositions can take",
        "shared by all three",
        "composes the three label decisions",
        "proves all three concerns",
        "all three concerns together",
        "the three concerns can take",
        "clear the gate on all three concerns",
    )


def test_the_other_two_concerns():
    """The prose says each concern leaves two others held fixed or clean."""
    for concern in helpers.LABELS:
        assert len([other for other in helpers.LABELS if other != concern]) == 2
    _states(
        NOTEBOOK,
        "with the other two clean",
        "likewise for the other two",
        "holding the other two fixed",
        "keeping the other two at the stored",
    )


def test_eight_combinations_are_all_covered():
    """The prose says the fixtures cover all eight combinations of the three concerns."""
    combinations = {_gold(label) for _example, label in _scored()}
    assert len(combinations) == 8
    _states(
        NOTEBOOK,
        "cover all eight combinations",
        "every one of the eight possible concern combinations",
        "four of the eight combinations carry it",
    )
    _states(README, "every one of the eight combinations")


def test_every_pair_takes_all_four_of_its_combinations():
    """The prose says every pair of concerns is exercised in all four of its combinations."""
    scored = _scored()
    for first, second in itertools.combinations(helpers.LABELS, 2):
        pairs = {(label[first], label[second]) for _example, label in scored}
        assert len(pairs) == 4
    _states(NOTEBOOK, "in all four of its own combinations")
    _states(README, "in all four of its own combinations")


def test_six_lookalikes_two_per_concern():
    """The prose says six further patches are lookalikes, two per concern."""
    build = _build_fixtures()
    lookalikes = (*build._VALIDATION_LOOKALIKES, *build._TEST_LOOKALIKES)
    assert len(lookalikes) == 6
    per_concern = Counter(entry[5] for entry in lookalikes)
    assert set(per_concern) == set(helpers.LABELS)
    assert set(per_concern.values()) == {2}
    _states(NOTEBOOK, "Six further patches, two per concern")
    _states(README, "include six lookalikes, two per concern")


def test_three_code_review_priorities():
    """The prose says the concerns compose into one of three code-review priorities."""
    subsets = [
        frozenset(combo)
        for size in range(len(helpers.LABELS) + 1)
        for combo in itertools.combinations(helpers.LABELS, size)
    ]
    priorities = {helpers.priority_from_concerns(subset)[0] for subset in subsets}
    assert priorities == {helpers.URGENT, helpers.ELEVATED, helpers.ROUTINE}
    assert len(priorities) == 3
    _states(NOTEBOOK, "one of three code-review priorities")
    _states(README, "one of three code-review priorities")


def _frozen():
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)
    answers = {
        e.id: backend.decide(helpers.build_state(e.fields), questions)
        for e in examples
        if e.id in labels
    }
    validation = [e for e in examples if e.split == "validation"]
    gold = {label: [labels[e.id][label] for e in validation] for label in helpers.LABELS}
    noul = {label: [answers[e.id][label].noul for e in validation] for label in helpers.LABELS}
    thresholds = {
        label: helpers.choose_label_threshold(gold[label], noul[label]) for label in helpers.LABELS
    }
    correct, confidence, _keys = pool_label_decisions(
        [e.id for e in validation], list(helpers.LABELS), gold, noul, thresholds
    )
    gate = helpers.choose_gate(correct, confidence)
    return thresholds, gate, answers, labels, examples


def test_four_frozen_choices():
    """The prose says four choices (three thresholds and one gate) are made on validation."""
    thresholds, gate, _answers, _labels, _examples = _frozen()
    assert len(thresholds) + len([gate]) == 4
    _states(NOTEBOOK, "All four choices are made on")


def test_three_confidently_wrong_test_patches():
    """The prose says test has three genuine errors that clear the gate: the three lookalikes."""
    thresholds, gate, answers, labels, examples = _frozen()
    wrong = []
    for example in examples:
        if example.split != "test":
            continue
        result = helpers.review_priority(
            helpers.decide_concerns(answers[example.id], thresholds, gate)
        )
        if result.priority not in (helpers.REVIEW, labels[example.id]["priority"]):
            wrong.append(example.id)
    assert sorted(wrong) == ["t17", "t18", "t19"]
    assert len(wrong) == 3
    _states(NOTEBOOK, "three genuine errors", "the three confidently-wrong patches")
    _states(README, "three patches — the lookalike written for each concern")


def test_each_concern_carried_by_four_combinations_two_test_patches_each():
    """The prose says four of the eight combinations carry each concern, two test patches each."""
    build = _build_fixtures()
    lookalike_ids = {entry[0] for entry in build._TEST_LOOKALIKES}
    for position in range(len(helpers.LABELS)):
        assert sum(1 for combo in build._COMBOS if combo[position]) == 4
    test_combos = Counter(
        _gold(label)
        for example, label in _scored()
        if example.split == "test" and example.id not in lookalike_ids
    )
    assert len(test_combos) == 8
    assert set(test_combos.values()) == {2}
    _states(NOTEBOOK, "four of the eight combinations carry it", "two patches each")


def test_two_shared_cycles():
    """The prose says the clean readings are drawn from two shared cycles."""
    build = _build_fixtures()
    cycles = sorted(name for name in vars(build) if name.endswith("_CYCLE"))
    assert cycles == ["_FALSE_CYCLE", "_TRUE_CYCLE"]
    assert len(cycles) == 2
    _states(NOTEBOOK, "the two shared cycles")


def test_nine_lookalike_readings_and_three_overrides():
    """The prose says test's lookalikes carry nine hand-written readings and that three
    overrides are written for t04, t06 and t08."""
    build = _build_fixtures()
    readings = [reading for entry in build._TEST_LOOKALIKES for reading in entry[6]]
    assert len(readings) == 9
    assert len(build._TEST_OVERRIDES) == 3
    assert sorted(f"t{index + 1:02d}" for index, _label in build._TEST_OVERRIDES) == [
        "t04",
        "t06",
        "t08",
    ]
    _states(NOTEBOOK, "own nine hand-written readings", "the three overrides written for")
