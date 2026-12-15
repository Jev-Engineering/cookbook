"""Pins the quantities recipe 04's notebook and README state in words.

Each test re-derives one quantity from the committed fixtures, helpers or stored answers, checks
it against a number written here by hand, and checks that the prose still states that number in
the same words, so neither side can drift without a failing test.
"""

import itertools
import json
import re
from pathlib import Path

from jev_cookbook import ChoiceAnswer, Provenance, get_backend, load_helpers
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
EXAMPLES = {e.id: e for e in load_inputs(RECIPE)}
LABELS = load_labels(RECIPE)
BACKEND = get_backend(fixtures=responses_path(RECIPE))
QUESTIONS = helpers.build_questions()


def _normalize(text):
    return " ".join(text.replace("`", "").split())


def _notebook_prose():
    cells = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))["cells"]
    return _normalize(
        "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
    )


NOTEBOOK = _notebook_prose()
README = _normalize((RECIPE / "README.md").read_text("utf-8"))


def stored_answer(example_id):
    example = EXAMPLES[example_id]
    return BACKEND.decide(helpers.build_state(example.fields), QUESTIONS)["category"]


def split(name):
    return [e for e in EXAMPLES.values() if e.split == name]


def frozen_threshold():
    """The confidence threshold the notebook freezes: the lowest one at which every answered
    validation ticket is right."""
    val = split("validation")
    correct = [stored_answer(e.id).choice == LABELS[e.id] for e in val]
    confidence = [stored_answer(e.id).confidence for e in val]
    return select_confidence_threshold(correct, confidence, target_accuracy=1.0)


def test_the_question_has_five_options():
    """The notebook and README say Jev picks one of five options (the five outcomes, four of
    the five, with five options)."""
    assert len(helpers.OPTIONS) == 5
    assert len(QUESTIONS["category"].criteria) == 5
    for phrase in (
        "picks exactly one of five options",
        "the five outcomes are exclusive",
        "Four of the five are the fixed service categories",
        "with five options, 0 when the top option",
    ):
        assert phrase in NOTEBOOK, phrase
    assert "a typed Choice over five fixed options Python builds" in README


def test_four_of_the_options_are_real_service_categories():
    """The notebook and README say four of the options are real service categories with a
    queue, the fifth being the unclear_request fallback."""
    assert len(helpers.QUEUES) == 4
    assert helpers.UNCLEAR_REQUEST not in helpers.QUEUES
    for phrase in (
        "five options: four fixed service categories",
        "Four of the five are the fixed service categories",
        "every one of the four real categories",
    ):
        assert phrase in NOTEBOOK, phrase
    assert "five fixed options Python builds: four service categories" in README


def test_the_other_options_beside_the_top_one_number_four():
    """The notebook says the remaining probability is spread across the other four options."""
    assert len(helpers.OPTIONS) - 1 == 4
    assert "spread across the other four options" in NOTEBOOK


def test_the_state_has_two_fields():
    """The notebook and README say the subject and description go to Jev as two fields."""
    state = helpers.build_state(EXAMPLES["v01-billing"].fields)
    assert sorted(state) == ["description", "subject"]
    assert len(state) == 2
    assert "as two separate fields rather than one concatenated string" in NOTEBOOK
    assert "two structured fields rather than one concatenated string" in README


def test_the_descriptions_contrast_two_pairs_of_options():
    """The notebook says the descriptions spell out two pairs that are easy to confuse: each
    pair's descriptions send the reader to the other option."""
    pairs = set()
    for name, description in QUESTIONS["category"].criteria.items():
        for other in re.findall(r"belongs? to (\w+)", description):
            pairs.add(frozenset((name, other)))
    assert pairs == {
        frozenset(("billing", "account_access")),
        frozenset(("technical_issue", "feature_request")),
    }
    assert len(pairs) == 2
    assert "for the two pairs that are easiest to confuse" in NOTEBOOK


def test_route_ticket_has_three_outcomes():
    """The notebook says the four shown answers show all three outcomes the rule can produce."""
    outcomes = set()
    for label, top in itertools.product(helpers.OPTIONS, (0.96, 0.24)):
        rest = (1 - top) / 4
        probabilities = {name: (top if name == label else rest) for name in helpers.OPTIONS}
        answer = ChoiceAnswer.from_probabilities(probabilities, Provenance.synthetic())
        outcomes.add(helpers.route_ticket("x", answer, 0.5).outcome)
    assert outcomes == {helpers.ROUTED, helpers.REVIEW, helpers.UNCLEAR}
    assert len(outcomes) == 3
    assert "shows all three outcomes the rule can produce" in NOTEBOOK


def test_two_test_tickets_are_wrong_one_of_them_above_the_threshold():
    """The notebook says two of test's nineteen tickets are wrong, and that risk is not zero
    because one of them clears the frozen threshold."""
    threshold = frozen_threshold()
    wrong = [e.id for e in split("test") if stored_answer(e.id).choice != LABELS[e.id]]
    assert len(wrong) == 2
    answered_wrong = [i for i in wrong if stored_answer(i).confidence >= threshold]
    assert answered_wrong == ["t08-ambiguous-bug-feature"]
    assert "Two of test's nineteen tickets are wrong" in NOTEBOOK
    assert "risk above is not zero" in NOTEBOOK


def test_three_stored_answers_are_wrong_one_of_them_confident():
    """The notebook and README say three stored answers are wrong on purpose: one wrong and
    confident, two wrong but not confident."""
    threshold = frozen_threshold()
    scored = split("validation") + split("test")
    wrong = [e.id for e in scored if stored_answer(e.id).choice != LABELS[e.id]]
    assert len(wrong) == 3
    confident = [i for i in wrong if stored_answer(i).confidence >= threshold]
    assert len(confident) == 1
    assert len(wrong) - len(confident) == 2
    assert "three of them wrong on purpose (one wrong and confident" in NOTEBOOK
    assert "two wrong but not confident, to show what it does" in NOTEBOOK
    assert "three wrong on purpose: one wrong and confident" in README
    assert "and two wrong but not confident" in README
