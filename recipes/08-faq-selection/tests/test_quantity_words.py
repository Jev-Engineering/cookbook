"""Pins the quantities recipe 08's prose writes as words.

Each test re-derives one count from the committed helpers or fixtures, compares it with the
number written by hand, and checks that the notebook or the README still states it.
"""

import json
import re
from pathlib import Path

from jev_cookbook import ChoiceAnswer, Provenance, get_backend, load_helpers
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
NOTEBOOK = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))


def _flat(text):
    return " ".join(text.split())


MARKDOWN = _flat(
    "\n".join("".join(c["source"]) for c in NOTEBOOK["cells"] if c["cell_type"] == "markdown")
)
README = _flat((RECIPE / "README.md").read_text(encoding="utf-8"))
_SYNTHETIC = Provenance.synthetic()


def _up_close_ids():
    """The example ids the code cells of "One answer up close" look up."""
    ids, inside = [], False
    for cell in NOTEBOOK["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown" and source.startswith("## "):
            inside = source.startswith("## One answer up close")
        elif inside and cell["cell_type"] == "code":
            ids += re.findall(r'demo\["([^"]+)"\]|e\.id == "([^"]+)"', source)
    return [a or b for a, b in ids]


def _scored():
    """(split, chosen option, gold option, selection) for every validation and test example,
    with the threshold chosen on validation's real-FAQ answers as the notebook chooses it."""
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    labels = load_labels(RECIPE)
    decided = [
        (e, backend.decide(helpers.build_state(e.fields), questions)["faq"])
        for e in load_inputs(RECIPE)
        if e.split in ("validation", "test")
    ]
    real = [
        (a.choice == labels[e.id], a.confidence)
        for e, a in decided
        if e.split == "validation" and a.choice != helpers.NO_MATCH
    ]
    threshold = select_confidence_threshold(
        [ok for ok, _ in real], [c for _, c in real], target_accuracy=1.0
    )
    return [
        (e.split, a.choice, labels[e.id], helpers.select_faq(e.fields["question_id"], a, threshold))
        for e, a in decided
    ]


def test_seven_options_six_faqs_and_no_match():
    options = list(helpers.build_questions()["faq"].criteria)
    assert len(options) == 7
    assert len([o for o in options if o != helpers.NO_MATCH]) == 6
    for phrase in (
        "picks exactly one of seven options: six fixed FAQ identifiers",
        "a question none of the six addresses",
        "Six of the seven options are the FAQ identifiers",
        "does not resolve to one of the six FAQs",
        "with seven options, 0 when the top option",
        "spread across the other six",
        "a question none of the six FAQs addresses",
        "not something any of the six FAQs covers",
        "every one of the six real FAQs",
    ):
        assert phrase in MARKDOWN, phrase
    assert "over seven fixed options Python builds: six FAQ identifiers" in README
    assert "question none of the six addresses" in README


def test_three_pairs_of_options_name_each_other():
    criteria = helpers.build_questions()["faq"].criteria
    pairs = {
        frozenset((a, b))
        for a, description in criteria.items()
        for b in criteria
        if b != a and re.search(rf"\b{b}\b", description)
    }
    assert len(pairs) == 3
    assert "for the three pairs that are easiest to confuse" in MARKDOWN


def test_three_answers_are_shown_up_close_from_demo_and_validation():
    ids = _up_close_ids()
    assert len(ids) == 3
    splits = {e.id: e.split for e in load_inputs(RECIPE)}
    assert {splits[i] for i in ids} == {"demo", "validation"}
    for phrase in (
        "look at three typed answers",
        "These three come from the `demo` and `validation` splits only",
        "to the three answers shown above, plus one",
    ):
        assert phrase in MARKDOWN, phrase
    assert "The notebook shows three typed answers up close" in README


def test_the_rule_has_three_outcomes():
    answers = [
        ChoiceAnswer.from_probabilities({"password_reset": 0.9, "no_match": 0.1}, _SYNTHETIC),
        ChoiceAnswer.from_probabilities({"password_reset": 0.51, "change_email": 0.49}, _SYNTHETIC),
        ChoiceAnswer.from_probabilities({"no_match": 0.9, "export_data": 0.1}, _SYNTHETIC),
    ]
    outcomes = {helpers.select_faq("Q", a, 0.5).outcome for a in answers}
    assert len(outcomes) == 3
    assert "shows all three outcomes the rule can produce" in MARKDOWN


def test_four_stored_answers_are_wrong_one_in_validation_three_in_test():
    wrong = [r for r in _scored() if r[1] != r[2]]
    assert len(wrong) == 4
    assert len([r for r in wrong if r[0] == "test"]) == 3
    assert "four of them wrong on purpose" in MARKDOWN
    assert "four wrong on purpose and in different ways" in README
    assert "The other three are in `test`" in README


def test_three_test_questions_are_wrong_in_three_different_ways():
    wrong = [r for r in _scored() if r[0] == "test" and r[1] != r[2]]
    assert len(wrong) == 3
    assert len({r[3].outcome for r in wrong}) == 3
    assert "Three of `test`'s nineteen questions are wrong, in three different ways" in MARKDOWN


def test_two_answered_test_questions_are_wrong():
    answered = [r for r in _scored() if r[0] == "test" and r[3].outcome != helpers.REVIEW]
    assert len([r for r in answered if r[3].label != r[2]]) == 2
    assert "The two wrong, answered questions are" in MARKDOWN
