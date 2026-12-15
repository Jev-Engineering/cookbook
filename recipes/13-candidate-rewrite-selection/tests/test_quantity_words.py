"""Counts the notebook and README state in words, re-derived from the committed fixtures and
helpers, with a check that the prose still states each one."""

import json
import re
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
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
        e.id: backend.decide(helpers.build_state(e.fields), questions)["rewrite"] for e in examples
    }
    real_match = [
        (answers[e.id].choice == labels[e.id], answers[e.id].confidence)
        for e in select_split(examples, "validation")
        if answers[e.id].choice != helpers.NO_SUITABLE_REWRITE
    ]
    threshold = select_confidence_threshold(
        [ok for ok, _ in real_match], [c for _, c in real_match], target_accuracy=1.0
    )
    return examples, labels, answers, threshold


def _outcome(example, answer, threshold):
    candidates = dict(zip(helpers.CANDIDATES, example.fields["candidates"], strict=True))
    return helpers.select_rewrite(
        example.fields["item_id"], answer, example.fields["original"], candidates, threshold
    ).outcome


def test_every_item_has_three_candidates():
    """The notebook and README say each item has three candidate rewrites."""
    assert len(helpers.CANDIDATES) == 3
    assert {len(e.fields["candidates"]) for e in load_inputs(RECIPE)} == {3}
    _says(
        NOTEBOOK,
        "Three candidate rewrites of one sentence",
        "and the three candidates, then picks",
        "none of the three both preserves",
        "a tuple of three `candidates`",
        "assigns the three candidates",
        "which of the three candidate rewrites",
        "only picks among the three it is given",
        "none of the three candidates resolves the task",
        "always name the same three positions",
        "none of the three candidates both preserving",
        "None of the three candidates for this item",
        "at every one of the three candidate positions",
        "matched to one of the three candidates",
    )
    _says(
        README,
        "three candidate-rewrite identifiers",
        "none of the three candidates both preserves",
        "The three candidates are generated",
    )


def test_the_question_has_four_options():
    """The notebook and README say the choice has four options, three of them candidates."""
    assert len(helpers.OPTIONS) == 4
    assert len([o for o in helpers.OPTIONS if o in helpers.CANDIDATES]) == 3
    _says(NOTEBOOK, "picks exactly one of four options", "Three of the four options")
    _says(README, "a typed `Choice` over four fixed options")


def test_the_correct_candidate_sits_at_all_three_positions():
    """The notebook says the correct candidate sits at every one of the three positions."""
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    gold_positions = {labels[e.id] for e in examples if e.id in labels} & set(helpers.CANDIDATES)
    assert len(gold_positions) == 3
    _says(NOTEBOOK, "the correct candidate sits at every one of the three positions")


def test_each_candidate_description_is_two_sentences():
    """The notebook says each candidate's description is the same two sentences."""
    criteria = helpers.build_questions()["rewrite"].criteria
    for name in helpers.CANDIDATES:
        assert len(re.findall(r"[.!?](?:\s|$)", criteria[name])) == 2
    _says(NOTEBOOK, "is the same two sentences with only the position's name substituted")


def test_the_quoted_demo_candidate_matches_the_fixture():
    """The notebook quotes the first demo item's first candidate, two weeks and all."""
    demo = {e.id: e for e in load_inputs(RECIPE)}["d01-renewal-date"]
    assert demo.fields["candidates"][0] == "Your renewal date has been moved up by two weeks."
    _says(NOTEBOOK, '("Your renewal date has been moved up by two weeks.")')


def test_validation_reviews_three_items_two_of_them_correct():
    """The notebook and README say three validation items are reviewed, two of them correct
    low-confidence calls swept up with the one wrong answer."""
    examples, labels, answers, threshold = _replayed()
    reviewed = [
        e.id
        for e in select_split(examples, "validation")
        if _outcome(e, answers[e.id], threshold) == helpers.REVIEW
    ]
    correct_reviewed = [i for i in reviewed if answers[i].choice == labels[i]]
    assert len(reviewed) == 3
    assert len(correct_reviewed) == 2
    _says(
        NOTEBOOK,
        "Three `validation` items are reviewed",
        "three items were actually routed to review to get there, not zero",
        "Two correct but low-confidence items (two more pairs",
        "also means giving up two items",
        "and two genuinely correct, low-confidence calls",
        "Those two are the coverage cost",
        "the two lowest-confidence correct calls in the pool",
        "exactly the two items the gate goes on to sacrifice",
        "the two correct-but-cautious items",
    )
    _says(README, "two genuinely correct but low-confidence items are swept up")


def test_four_stored_answers_are_wrong_three_of_them_in_test():
    """The notebook and README say four stored answers are wrong, three of them in test (in
    three different ways, the setup-fee one at the lowest confidence), two of those answered."""
    examples, labels, answers, threshold = _replayed()
    scored = [e for e in examples if e.id in labels]
    wrong = [e for e in scored if answers[e.id].choice != labels[e.id]]
    test_wrong = [e for e in wrong if e.split == "test"]
    assert len(wrong) == 4
    assert len(test_wrong) == 3
    lowest = min(test_wrong, key=lambda e: answers[e.id].confidence)
    assert lowest.id == "t19-setup-fee-wrong"
    answered_wrong = [
        e for e in test_wrong if _outcome(e, answers[e.id], threshold) != helpers.REVIEW
    ]
    assert len(answered_wrong) == 2
    _says(
        NOTEBOOK,
        "The three items listed above are wrong, in three different ways",
        "at the lowest confidence of the three",
        "carries four wrong stored answers in total",
        "The two wrong, answered items",
        "four of them wrong on purpose",
    )
    _says(README, "four of them wrong on purpose", "The other three are in `test`")
