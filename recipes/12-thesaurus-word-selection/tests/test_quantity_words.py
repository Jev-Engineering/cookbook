"""Pins the quantities recipe 12's prose writes as words.

Each test re-derives one count from the committed helpers or fixtures, compares it with the
number written by hand, and checks that the notebook or the README still states it.
"""

import json
import re
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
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
EXAMPLES = load_inputs(RECIPE)
LABELS = load_labels(RECIPE)
KEEP = helpers.KEEP_ORIGINAL


def _decide(example):
    fields = example.fields
    questions = helpers.build_questions(fields["word"], fields["candidates"])
    return BACKEND.decide(helpers.build_state(fields), questions)["synonym"]


def _section_ids(heading):
    """The example ids the code cells under a notebook heading look up."""
    ids, inside = [], False
    for cell in NOTEBOOK["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown" and source.startswith("## "):
            inside = source.startswith(heading)
        elif inside and cell["cell_type"] == "code":
            ids += re.findall(r'demo\["([^"]+)"\]|e\.id == "([^"]+)"', source)
    return [a or b for a, b in ids]


def _split_rows(split):
    """(example, answer, gold set, resolution) for one split, with the threshold chosen on
    validation the way the notebook chooses it."""
    val = [e for e in EXAMPLES if e.split == "validation"]
    threshold = select_confidence_threshold(
        [_decide(e).choice in LABELS[e.id] for e in val],
        [_decide(e).confidence for e in val],
        target_accuracy=1.0,
    )
    rows = []
    for e in EXAMPLES:
        if e.split == split:
            a = _decide(e)
            resolution = helpers.resolve(e.id, a, e.fields["candidates"], threshold)
            rows.append((e, a, LABELS[e.id], resolution))
    return rows


def test_the_recipe_covers_four_target_words():
    assert len({e.fields["word"] for e in EXAMPLES}) == 4
    assert "for four target words" in MARKDOWN
    assert "invented sentences about four target words" in README


def test_three_demo_sentences_are_shown_and_never_scored():
    demo = [e for e in EXAMPLES if e.split == "demo"]
    assert len(demo) == 3
    assert all(e.id not in LABELS for e in demo)
    assert "three more are shown in this notebook but never scored" in MARKDOWN


def test_every_sentence_has_three_candidates_plus_keep_original():
    for e in EXAMPLES:
        assert len(e.fields["candidates"]) == 3
        options = helpers.build_questions(e.fields["word"], e.fields["candidates"])["synonym"]
        assert len(options.criteria) == 4
    for phrase in (
        "to permute its three candidates",
        "(three candidates plus `keep_original`)",
        "split among the other three options",
        "The other two candidates, `cheerful` and `glad`",
    ):
        assert phrase in MARKDOWN, phrase


def test_two_sentences_about_big_offer_different_candidate_sets():
    big = {tuple(sorted(e.fields["candidates"])) for e in EXAMPLES if e.fields["word"] == "big"}
    assert len(big) >= 2
    assert "two sentences about `big` can be asked to choose from different sets" in MARKDOWN


def test_three_demo_answers_are_shown_up_close_and_two_more_in_pythons_part():
    up_close = _section_ids("## One answer up close")
    assert len(up_close) == 3
    assert {e.split for e in EXAMPLES if e.id in up_close} == {"demo"}
    assert len(_section_ids("## Python's part")) == 2
    for phrase in (
        "look at three typed answers",
        "All three are `demo` examples",
        "to the three answers shown above, plus two more for contrast",
    ):
        assert phrase in MARKDOWN, phrase
    assert "The notebook shows three typed answers up close" in README


def test_two_validation_sentences_are_wrong():
    rows = _split_rows("validation")
    assert len([r for r in rows if r[1].choice not in r[2]]) == 2
    assert "Two `validation` sentences are wrong" in MARKDOWN
    assert "Two `validation` sentences are wrong" in README


def test_all_four_reviewed_test_sentences_were_right():
    reviewed = [r for r in _split_rows("test") if r[3].outcome == helpers.REVIEW]
    assert len(reviewed) == 4
    assert all(r[1].choice in r[2] for r in reviewed)
    assert "All four would have been right" in MARKDOWN


def test_two_confident_wrong_test_sentences_one_candidate_one_fallback():
    accepted_wrong = [
        r
        for r in _split_rows("test")
        if r[3].outcome == helpers.ACCEPTED and r[1].choice not in r[2]
    ]
    assert len(accepted_wrong) == 2
    assert sorted(r[1].choice == KEEP for r in accepted_wrong) == [False, True]
    assert "The two sentences review does not catch" in MARKDOWN
    assert "including two wrong *and* confident" in MARKDOWN
    assert "On `test`, two sentences are wrong at a confidence" in README
