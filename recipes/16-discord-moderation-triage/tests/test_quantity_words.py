"""Counts the notebook and README state in words, re-derived from the committed fixtures and
helpers, with a check that the prose still states each one."""

import json
from pathlib import Path

from jev_cookbook import ChoiceAnswer, Provenance, get_backend, load_helpers
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path, select_split

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _squash(text):
    return " ".join(text.split())


def _notebook_prose():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))
    return _squash(
        "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "markdown")
    )


NOTEBOOK = _notebook_prose()
README = _squash((RECIPE / "README.md").read_text(encoding="utf-8"))


def _says(text, *phrases):
    for phrase in phrases:
        assert phrase in text, phrase


def _replayed():
    """Every example's stored answer, the gold labels and the frozen gate, as the notebook
    computes them."""
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    answers = {
        e.id: backend.decide(helpers.build_state(e.fields), questions)["triage"] for e in examples
    }
    val = select_split(examples, "validation")
    threshold = select_confidence_threshold(
        [answers[e.id].choice == labels[e.id] for e in val],
        [answers[e.id].confidence for e in val],
        target_accuracy=1.0,
    )
    return examples, labels, answers, threshold


def test_the_question_has_three_categories_two_of_them_flagged():
    """The notebook and README say the choice has three categories, two of them flagged."""
    assert len(helpers.OPTIONS) == 3
    assert len([o for o in helpers.OPTIONS if o != helpers.ALLOWED]) == 2
    _says(
        NOTEBOOK,
        "picks exactly one of three fixed categories",
        "which of three categories does the message belong to?",
        "on equal footing with the other two",
        "The two flagged categories' descriptions",
        "with three options, 0 when the top option",
    )
    _says(README, "a typed `Choice` over three fixed categories")


def test_moderate_turns_a_category_into_one_of_four_actions():
    """The notebook and README say the rule turns a category into one of four actions."""
    actions = set()
    for option in helpers.OPTIONS:
        for top in (0.4, 0.95):
            rest = (1.0 - top) / (len(helpers.OPTIONS) - 1)
            probabilities = {o: (top if o == option else rest) for o in helpers.OPTIONS}
            answer = ChoiceAnswer.from_probabilities(probabilities, Provenance.synthetic())
            actions.add(helpers.moderate("m", answer, 0.5).action)
    assert len(actions) == 4
    _says(NOTEBOOK, "into one of four simulated moderation actions")
    _says(README, "into one of four simulated moderation actions")


def test_two_demo_messages_are_left_out_of_the_log():
    """The notebook says the two demo messages never reach the log or the queue."""
    assert len(select_split(load_inputs(RECIPE), "demo")) == 2
    _says(NOTEBOOK, "The two `demo` messages shown above are illustrations")


def test_review_needed_misses_two_test_messages():
    """The notebook says two of review_needed's test messages were missed by the raw category."""
    examples, labels, answers, _ = _replayed()
    missed = [
        e.id
        for e in select_split(examples, "test")
        if labels[e.id] == helpers.REVIEW_NEEDED and answers[e.id].choice != helpers.REVIEW_NEEDED
    ]
    assert len(missed) == 2
    _says(NOTEBOOK, "means two of its six `test` messages were missed")


def test_test_has_four_wrong_answers_two_caught_and_two_acted_on():
    """The notebook and README say test holds four wrong answers, two caught by the gate and
    two acted on anyway."""
    examples, labels, answers, threshold = _replayed()
    test_wrong = [e for e in select_split(examples, "test") if answers[e.id].choice != labels[e.id]]
    acted_on = [
        e.id
        for e in test_wrong
        if helpers.moderate(e.id, answers[e.id], threshold).action != helpers.ESCALATE
    ]
    assert len(test_wrong) == 4
    assert len(acted_on) == 2
    assert len(test_wrong) - len(acted_on) == 2
    _says(
        NOTEBOOK,
        "two of its thirteen automatically-acted-on messages are wrong, and they are the two "
        "different costs",
    )
    _says(README, "and four more on `test`: two the gate catches", "and two it does not")
