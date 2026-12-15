"""Pins the quantities recipe 11's prose writes as words.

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
BACKEND = get_backend(fixtures=responses_path(RECIPE))
QUESTIONS = helpers.build_questions()
EXAMPLES = load_inputs(RECIPE)
LABELS = load_labels(RECIPE)
NONE_NEEDED = helpers.NO_CLARIFICATION_NEEDED


def _decide(example):
    return BACKEND.decide(helpers.build_state(example.fields), QUESTIONS)["clarification"]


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
    """(split, chosen option, gold option, selection) for every validation and test task, with
    the gate chosen on validation's real-catalog answers as the notebook chooses it."""
    decided = [(e, _decide(e)) for e in EXAMPLES if e.split in ("validation", "test")]
    real = [
        (a.choice == LABELS[e.id], a.confidence)
        for e, a in decided
        if e.split == "validation" and a.choice != NONE_NEEDED
    ]
    gate = select_confidence_threshold(
        [ok for ok, _ in real], [c for _, c in real], target_accuracy=1.0
    )
    return [
        (e.split, a.choice, LABELS[e.id], helpers.select_followup(e.fields["task_id"], a, gate))
        for e, a in decided
    ]


def test_seven_options_six_catalog_questions_and_no_clarification_needed():
    options = list(QUESTIONS["clarification"].criteria)
    assert len(options) == 7
    assert len([o for o in options if o != NONE_NEEDED]) == 6
    assert len(helpers.ASK_OPTIONS) == 6
    for phrase in (
        "picks exactly one of seven options: six fixed catalog entries",
        "Six of the seven options are the catalog's follow-up questions",
        "a task that does not need any of the six",
        "with seven options, 0 when the top option",
        "spread across the other six",
        "every one of the six catalog questions",
        "equals the gold label, over all seven options at once",
        "scores all seven options against each other",
        "collapses the six `ask_*` options into one",
        "the same way it gates the six `ask_*` options",
    ):
        assert phrase in MARKDOWN, phrase
    assert "over seven fixed options Python builds: six catalog identifiers" in README
    assert "the selected follow-up across all seven options" in README


def test_two_pairs_of_options_name_each_other():
    criteria = QUESTIONS["clarification"].criteria
    pairs = {
        frozenset((a, b))
        for a, description in criteria.items()
        for b in criteria
        if b != a and re.search(rf"\b{b}\b", description)
    }
    assert len(pairs) == 2
    assert "for the two pairs that are easiest to confuse" in MARKDOWN


def test_three_answers_are_shown_up_close_from_demo_and_validation():
    ids = _up_close_ids()
    assert len(ids) == 3
    splits = {e.id: e.split for e in EXAMPLES}
    assert {splits[i] for i in ids} == {"demo", "validation"}
    for phrase in (
        "look at three typed answers",
        "These three come from the `demo` and `validation` splits only",
        "Applying that frozen gate to the three answers shown above",
    ):
        assert phrase in MARKDOWN, phrase
    assert "three typed answers up close" in README


def test_the_ambiguous_demo_task_could_need_two_different_follow_ups():
    ambiguous = next(e for e in EXAMPLES if e.id == "d01-ambiguous")
    leading = [o for o, p in _decide(ambiguous).probabilities.items() if p >= 0.25]
    assert len(leading) == 2
    assert NONE_NEEDED not in leading
    assert "a task that could plausibly need two different follow-ups" in README


def test_the_rule_has_three_outcomes():
    synthetic = Provenance.synthetic()
    answers = [
        ChoiceAnswer.from_probabilities({"ask_deadline": 0.9, NONE_NEEDED: 0.1}, synthetic),
        ChoiceAnswer.from_probabilities({"ask_deadline": 0.51, "ask_scope": 0.49}, synthetic),
        ChoiceAnswer.from_probabilities({NONE_NEEDED: 0.9, "ask_scope": 0.1}, synthetic),
    ]
    outcomes = {helpers.select_followup("T", a, 0.5).outcome for a in answers}
    assert len(outcomes) == 3
    assert "shows all three outcomes the rule can produce" in MARKDOWN


def test_three_test_tasks_are_wrong_in_three_different_ways():
    wrong = [r for r in _scored() if r[0] == "test" and r[1] != r[2]]
    assert len(wrong) == 3
    assert len({r[3].outcome for r in wrong}) == 3
    assert "Three of `test`'s nineteen tasks are wrong, in three different ways" in MARKDOWN


def test_the_budget_task_quotes_three_engineers():
    budget = next(e for e in EXAMPLES if e.id == "t12-budget-wrong")
    assert "for the three engineers attending" in budget.fields["text"]
    assert '"Book travel for the three engineers attending the vendor summit' in MARKDOWN


def test_four_stored_answers_are_wrong_one_in_validation_three_in_test():
    wrong = [r for r in _scored() if r[1] != r[2]]
    assert len(wrong) == 4
    test_wrong = [r for r in wrong if r[0] == "test"]
    assert len(test_wrong) == 3
    # Of the three in test, two go through the gated branch and one through the un-gated one.
    assert len([r for r in test_wrong if r[1] != NONE_NEEDED]) == 2
    assert "four of them wrong on purpose" in MARKDOWN
    assert "four wrong on purpose and in different ways" in README
    assert "Two are in `test`: one wrong and confident" in README


def test_two_answered_test_tasks_are_wrong():
    answered = [r for r in _scored() if r[0] == "test" and r[3].outcome != helpers.REVIEW]
    assert len([r for r in answered if r[1] != r[2]]) == 2
    assert "The two wrong, answered tasks are" in MARKDOWN
