"""Pins the quantities recipe 09's prose writes as words.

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
QUESTIONS = helpers.build_questions()


def _decide(example):
    return BACKEND.decide(helpers.build_state(example.fields), QUESTIONS)["destination"]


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


def _test_rows():
    """(chosen folder, gold folder, proposal) for every test file, with the threshold chosen on
    validation the way the notebook chooses it."""
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    val = [e for e in examples if e.split == "validation"]
    correct, confidence = helpers.selection_signal(
        [_decide(e) for e in val], [labels[e.id] for e in val]
    )
    threshold = select_confidence_threshold(correct, confidence, target_accuracy=1.0)
    rows = []
    for e in examples:
        if e.split == "test":
            a = _decide(e)
            proposal = helpers.propose_destination(e.fields["file_id"], a, threshold)
            rows.append((a.choice, labels[e.id], proposal))
    return rows


def test_five_options_four_real_folders_and_unsorted():
    options = list(QUESTIONS["destination"].criteria)
    assert len(options) == 5
    assert len(helpers.FOLDERS) == 4
    assert set(options) == {*helpers.FOLDERS, helpers.UNSORTED}
    for phrase in (
        "picks exactly one of five options: the four real destination folders",
        "because the five outcomes are exclusive",
        "Four of the five options are the office's fixed destination folders",
        "belong to any of the other four",
        "a uniform spread over five options reads as 0",
        "a confusion matrix across all five options",
        "every one of the four real folders",
        "the lowest precision of the four real folders",
        "toward one of the four real folders",
    ):
        assert phrase in MARKDOWN, phrase
    assert "over five fixed options Python builds: the four real destination folders" in README
    assert "a confusion matrix across all five options" in README


def test_two_folder_descriptions_say_what_the_other_covers():
    criteria = QUESTIONS["destination"].criteria
    with_a_second_sentence = [
        name for name in helpers.FOLDERS if len(re.findall(r"\.(?:\s|$)", criteria[name])) > 1
    ]
    assert with_a_second_sentence == [helpers.INVOICES, helpers.CONTRACTS]
    assert len(with_a_second_sentence) == 2
    assert "Two folders are easy to confuse" in MARKDOWN


def test_three_answers_are_shown_up_close():
    ids = _up_close_ids()
    assert len(ids) == 3
    assert "look at three typed answers" in MARKDOWN
    assert "to the three answers shown above, plus one" in MARKDOWN
    assert "The notebook shows three typed answers up close" in README


def test_the_mixed_file_points_to_two_folders_at_once():
    mixed = next(e for e in load_inputs(RECIPE) if e.id == "d01-mixed")
    probabilities = _decide(mixed).probabilities
    leading = [o for o, p in probabilities.items() if p >= 0.25]
    assert len(leading) == 2
    assert set(leading) <= set(helpers.FOLDERS)
    assert "a file whose name and content point to two folders at once" in MARKDOWN


def test_invoices_is_right_on_four_of_its_five_test_calls():
    calls = [r for r in _test_rows() if r[0] == helpers.INVOICES]
    assert len(calls) == 5
    assert len([r for r in calls if r[1] == helpers.INVOICES]) == 4
    assert "four of its five calls are right" in MARKDOWN


def test_the_two_unsorted_test_files_are_right_for_two_different_reasons():
    unsorted = [r for r in _test_rows() if r[1] == helpers.UNSORTED]
    assert len(unsorted) == 2
    assert all(r[0] == helpers.UNSORTED for r in unsorted)
    labels = load_labels(RECIPE)
    confidences = sorted(
        _decide(e).confidence
        for e in load_inputs(RECIPE)
        if e.split == "test" and labels[e.id] == helpers.UNSORTED
    )
    assert confidences[0] < 0.1 < 0.5 < confidences[1]
    assert "but for two different reasons" in MARKDOWN


def test_all_eight_files_left_unsorted_on_test_were_already_right():
    left = [r for r in _test_rows() if r[2].outcome == helpers.REVIEW]
    assert len(left) == 8
    assert all(r[0] == r[1] for r in left)
    assert "all eight of the `test` files left `unsorted`" in MARKDOWN
