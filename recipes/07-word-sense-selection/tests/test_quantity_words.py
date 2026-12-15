"""Pins the quantities recipe 07's prose writes as words.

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


def _cells(kind):
    return ["".join(cell["source"]) for cell in NOTEBOOK["cells"] if cell["cell_type"] == kind]


MARKDOWN = _flat("\n".join(_cells("markdown")))
README = _flat((RECIPE / "README.md").read_text(encoding="utf-8"))


def _up_close_ids():
    """The demo ids the code cells of "One answer up close" look up."""
    ids, inside = [], False
    for cell in NOTEBOOK["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown" and source.startswith("## "):
            inside = source.startswith("## One answer up close")
        elif inside and cell["cell_type"] == "code":
            ids += re.findall(r'demo\["([^"]+)"\]', source)
    return ids


def _test_split_results():
    """(word, chosen sense, gold sense, resolution) for every test example, with the threshold
    chosen on validation the way the notebook chooses it."""
    backend = get_backend(fixtures=responses_path(RECIPE))
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)

    def decide(example):
        word = example.fields["word"]
        state = helpers.build_state(example.fields)
        return backend.decide(state, helpers.build_questions(word))["sense"]

    named = []
    for e in examples:
        if e.split != "validation":
            continue
        a = decide(e)
        if a.choice in helpers.SENSE_INVENTORY[e.fields["word"]]:
            named.append((a.choice == labels[e.id], a.confidence))
    threshold = select_confidence_threshold(
        [ok for ok, _ in named], [c for _, c in named], target_accuracy=1.0
    )
    rows = []
    for e in examples:
        if e.split != "test":
            continue
        a = decide(e)
        word = e.fields["word"]
        resolution = helpers.resolve(e.fields["sentence_id"], word, a, threshold)
        rows.append((word, a.choice, labels[e.id], resolution))
    return rows


def _answer(probabilities):
    return ChoiceAnswer.from_probabilities(probabilities, Provenance.synthetic())


def test_the_recipe_covers_four_ambiguous_words():
    assert len(helpers.SENSE_INVENTORY) == 4
    assert "for four ambiguous English words" in MARKDOWN
    assert "each of four ambiguous words" in README
    assert "invented sentences about four ambiguous words" in README


def test_every_word_has_two_senses():
    assert {len(senses) for senses in helpers.SENSE_INVENTORY.values()} == {2}
    for phrase in (
        "each with a fixed, two-sense inventory",
        "one of that word's two senses",
        "one option beyond its own two senses",
        "always writes a word's own two senses first",
        "to decide between `bank`'s two senses",
        "with its own two senses",
    ):
        assert phrase in MARKDOWN, phrase
    assert "one of that word's two senses" in README


def test_every_word_has_three_options_two_senses_plus_unclear():
    for word in helpers.SENSE_INVENTORY:
        options = list(helpers.build_questions(word)["sense"].criteria)
        assert len(options) == 3
        assert len([o for o in options if o != helpers.UNCLEAR]) == 2
    for phrase in (
        "(two senses plus `unclear`)",
        "split between the other two options",
        "(two senses and `unclear`)",
        "across all three options",
        "over the same three options",
    ):
        assert phrase in MARKDOWN, phrase


def test_three_demo_answers_are_shown_up_close():
    ids = _up_close_ids()
    assert len(ids) == 3
    demo = {e.id for e in load_inputs(RECIPE) if e.split == "demo"}
    assert set(ids) <= demo
    assert len(demo - set(ids)) == 1  # the fourth, shown once the rule is introduced
    assert "look at three typed answers" in MARKDOWN
    assert "All three are `demo` examples" in MARKDOWN
    assert "to the three answers shown above, plus a fourth" in MARKDOWN
    assert "The notebook shows three typed answers up close" in README


def test_the_rule_has_three_review_branches_two_of_them_unconditional():
    word = "bank"
    unclear = _answer({helpers.UNCLEAR: 0.9, "river_edge": 0.1})
    foreign = _answer({"not_a_sense": 0.9, "river_edge": 0.1})
    weak = _answer({"river_edge": 0.36, "financial_institution": 0.34, helpers.UNCLEAR: 0.30})
    at_zero = {helpers.resolve("X", word, a, 0.0).reason for a in (unclear, foreign)}
    assert len(at_zero) == 2
    every = {helpers.resolve("X", word, a, 0.5).reason for a in (unclear, foreign, weak)}
    assert len(every) == 3
    assert "Two things send it to review regardless of confidence" in MARKDOWN
    assert "one of the two unconditional-review cases" in MARKDOWN
    assert "checks all three branches" in MARKDOWN


def test_crane_misses_two_of_its_five_test_sentences():
    rows = _test_split_results()
    crane = [r for r in rows if r[0] == "crane"]
    assert len(crane) == 5
    assert len([r for r in crane if r[1] != r[2]]) == 2
    assert "two of its five sentences" in MARKDOWN
    assert "it carries two" in README


def test_the_other_three_words_are_all_right_on_test():
    rows = _test_split_results()
    perfect = {
        word for word in helpers.SENSE_INVENTORY if all(r[1] == r[2] for r in rows if r[0] == word)
    }
    assert perfect == set(helpers.SENSE_INVENTORY) - {"crane"}
    assert len(perfect) == 3
    assert "the other three words are all 1.0000" in MARKDOWN


def test_test_has_two_wrong_raw_choices():
    rows = _test_split_results()
    assert len([r for r in rows if r[1] != r[2]]) == 2
    assert "one of `test`'s two wrong raw choices" in MARKDOWN


def test_three_of_the_four_reviewed_test_answers_were_right():
    rows = _test_split_results()
    reviewed = [r for r in rows if r[3].outcome == helpers.REVIEW]
    assert len(reviewed) == 4
    assert len([r for r in reviewed if r[1] == r[2]]) == 3
    assert "Three of those four would have been right" in MARKDOWN
