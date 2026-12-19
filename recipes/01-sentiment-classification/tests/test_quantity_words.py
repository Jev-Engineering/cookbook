"""Pins the quantities recipe 01's notebook and README state in words.

Each test re-derives one quantity from the committed fixtures, helpers or stored answers, checks
it against a number written here by hand, and checks that the prose still states that number in
the same words, so neither side can drift without a failing test.
"""

import json
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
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
    return BACKEND.decide(helpers.build_state(example.fields), QUESTIONS)["sentiment"]


def split(name):
    return [e for e in EXAMPLES.values() if e.split == name]


def frozen_threshold():
    """The confidence threshold the notebook freezes: the lowest one at which every answered
    validation review is right."""
    val = split("validation")
    correct = [stored_answer(e.id).choice == LABELS[e.id] for e in val]
    confidence = [stored_answer(e.id).confidence for e in val]
    return select_confidence_threshold(correct, confidence, target_accuracy=1.0)


def test_the_question_has_four_options():
    """The notebook and README say Jev picks one of four options (the four labels, the four
    classes, an even share of the four, every one of the four labels)."""
    assert len(helpers.OPTIONS) == 4
    assert len(QUESTIONS["sentiment"].criteria) == 4
    for phrase in (
        "picks exactly one of four options",
        "the four outcomes are exclusive",
        "fixed to the four labels",
        "an even share of the four",
        "every one of the four labels",
        "the lowest recall of the four classes",
        "the lowest precision of the four classes",
    ):
        assert phrase in NOTEBOOK, phrase
    assert "a typed Choice over four fixed options" in README


def test_the_other_options_beside_the_top_one_number_three():
    """The notebook says the remaining probability is spread across the other three options."""
    assert len(helpers.OPTIONS) - 1 == 3
    assert "spread across the other three options" in NOTEBOOK


def test_the_short_review_has_three_words():
    """The notebook says the short review ("Fine, I guess.") is three words long."""
    text = EXAMPLES["d02-short"].fields["text"]
    assert text == "Fine, I guess."
    assert len(text.split()) == 3
    assert 'Three words ("Fine, I guess.")' in NOTEBOOK


def test_the_quoted_keyboard_review_matches_its_fixture():
    """The notebook quotes the keyboard review, "two keys stopped registering", word for word."""
    quoted = "The keyboard feels great to type on, but two keys stopped registering within a week."
    assert EXAMPLES["t16-mixed"].fields["text"] == quoted
    assert quoted in NOTEBOOK


def test_the_test_split_has_three_errors_all_called_positive():
    """The notebook says test has three errors (the three misses positive pays for), all
    called positive."""
    wrong = [e.id for e in split("test") if stored_answer(e.id).choice != LABELS[e.id]]
    assert len(wrong) == 3
    assert {stored_answer(i).choice for i in wrong} == {"positive"}
    assert "pays for the three test misses" in NOTEBOOK
    assert "two of test's three errors" in NOTEBOOK


def test_two_of_the_three_test_errors_fall_below_the_frozen_threshold():
    """The notebook says two of test's three errors fall below the frozen threshold."""
    threshold = frozen_threshold()
    wrong = [e.id for e in split("test") if stored_answer(e.id).choice != LABELS[e.id]]
    below = [i for i in wrong if stored_answer(i).confidence < threshold]
    assert len(below) == 2
    assert "two of test's three errors, the sarcastic review and the lukewarm" in NOTEBOOK


def test_four_of_the_six_reviewed_test_reviews_would_have_been_right():
    """The notebook says six of the nineteen test reviews go to review, and four of those six
    would have been right anyway."""
    threshold = frozen_threshold()
    reviewed = [
        e.id
        for e in split("test")
        if helpers.classify(e.id, stored_answer(e.id), threshold).outcome == helpers.REVIEW
    ]
    assert len(reviewed) == 6
    assert sum(stored_answer(i).choice == LABELS[i] for i in reviewed) == 4
    assert "six of the nineteen test reviews go to review" in NOTEBOOK
    assert "four of those six are reviews the rule would have gotten right" in NOTEBOOK
