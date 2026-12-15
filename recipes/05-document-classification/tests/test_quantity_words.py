"""Pins the quantities recipe 05's notebook and README state in words.

Each test re-derives one quantity from the committed fixtures, helpers or stored answers, checks
it against a number written here by hand, and checks that the prose still states that number in
the same words, so neither side can drift without a failing test.
"""

import json
import re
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
    return BACKEND.decide(helpers.build_state(example.fields), QUESTIONS)["doc_type"]


def split(name):
    return [e for e in EXAMPLES.values() if e.split == name]


def frozen_threshold():
    """The confidence threshold the notebook freezes: the lowest one whose accepted validation
    documents reach 90% accuracy."""
    val = split("validation")
    correct = [stored_answer(e.id).choice == LABELS[e.id] for e in val]
    confidence = [stored_answer(e.id).confidence for e in val]
    return select_confidence_threshold(correct, confidence, target_accuracy=0.90)


def test_the_question_has_five_options():
    """The notebook and README say Jev picks one of five options (the five outcomes, with five
    options, every one of the five labels)."""
    assert len(helpers.OPTIONS) == 5
    assert len(QUESTIONS["doc_type"].criteria) == 5
    for phrase in (
        "picks exactly one of five options",
        "the five outcomes are exclusive",
        "with five options, 1/n = 0.2",
        "every one of the five labels",
    ):
        assert phrase in NOTEBOOK, phrase
    assert "a typed Choice over five fixed options Python builds" in README


def test_four_of_the_options_are_named_document_types_before_the_fallback():
    """The notebook and README say other is the fallback for anything that is not one of the
    first four, the four document types the use case names."""
    assert helpers.OPTIONS.index(helpers.OTHER) == 4
    assert len(helpers.OPTIONS[:4]) == 4
    for phrase in (
        "anything that is not one of the first four",
        "fixed to the four document types",
        "into one of the four named types",
    ):
        assert phrase in NOTEBOOK, phrase
    assert "anything that is not one of the first four" in README


def test_the_other_options_beside_the_top_one_number_four():
    """The notebook says the remaining probability is spread across the other four options."""
    assert len(helpers.OPTIONS) - 1 == 4
    assert "spread across the other four options" in NOTEBOOK


def test_the_descriptions_contrast_three_pairs_of_options():
    """The notebook says three pairs of options are easy to confuse, each description sending
    the reader to the other option of its pair."""
    pairs = set()
    for name, description in QUESTIONS["doc_type"].criteria.items():
        for other in re.findall(r"belongs? to (\w+)", description):
            pairs.add(frozenset((name, other)))
    assert pairs == {
        frozenset(("invoice", "other")),
        frozenset(("meeting_note", "policy")),
        frozenset(("policy", "technical_guide")),
    }
    assert len(pairs) == 3
    assert "Three pairs of options are easy to confuse" in NOTEBOOK


def test_both_demo_documents_are_borderline():
    """The notebook and README say the shown answers include two genuinely borderline
    documents: both demo documents store a top pair within 0.1 of each other."""
    demo = split("demo")
    assert len(demo) == 2
    for example in demo:
        top, runner_up = sorted(stored_answer(example.id).probabilities.values())[::-1][:2]
        assert top - runner_up < 0.1
    assert "including two genuinely borderline documents" in NOTEBOOK
    assert "including two genuinely borderline documents" in README


def test_the_memo_puts_its_top_two_options_six_points_apart():
    """The notebook says the borderline memo's answer puts policy and meeting_note within six
    points of each other."""
    probabilities = stored_answer("d01-meeting-vs-policy").probabilities
    assert round(100 * (probabilities["policy"] - probabilities["meeting_note"])) == 6
    assert "within six points of each other" in NOTEBOOK


def test_the_quoted_reset_procedure_matches_its_fixture():
    """The notebook quotes the account-reset procedure, "two forms of ID", word for word."""
    quoted = (
        "Resetting a locked account: verify the requester's identity with two forms of ID, "
        "reset the password in the admin console, then require a new passphrase on next login"
    )
    assert EXAMPLES["t15-reset"].fields["text"] == quoted + "."
    assert quoted in NOTEBOOK


def test_two_stored_answers_are_wrong_and_confident_one_in_each_split():
    """The notebook and README say two answers are wrong and confident anyway, one in each
    split."""
    threshold = frozen_threshold()
    scored = split("validation") + split("test")
    wrong = [e for e in scored if stored_answer(e.id).choice != LABELS[e.id]]
    assert len(wrong) == 2
    assert all(stored_answer(e.id).confidence >= threshold for e in wrong)
    assert sorted(e.split for e in wrong) == ["test", "validation"]
    assert "Two confidently-wrong answers, each moving toward a different option" in NOTEBOOK
    assert "including two wrong *and* confident, one in each split" in NOTEBOOK
    assert "two of them wrong on purpose and confident about it anyway (one in each split" in README


def test_four_test_documents_are_called_policy():
    """The notebook says four test documents are predicted policy, one of them wrongly."""
    called_policy = [e.id for e in split("test") if stored_answer(e.id).choice == "policy"]
    assert len(called_policy) == 4
    assert sum(LABELS[i] != "policy" for i in called_policy) == 1
    assert "one wrong call out of the four documents predicted policy" in NOTEBOOK


def test_the_three_reviewed_test_documents_are_all_right_two_of_them_at_0_375():
    """The notebook says two documents below the review bar sit at confidence 0.375, and that
    all three reviewed documents are correct as stored, so the gate removes three right
    answers."""
    threshold = frozen_threshold()
    reviewed = [
        e.id
        for e in split("test")
        if helpers.classify(e.id, stored_answer(e.id), threshold).outcome == helpers.REVIEW
    ]
    assert len(reviewed) == 3
    assert sum(round(stored_answer(i).confidence, 3) == 0.375 for i in reviewed) == 2
    assert sum(stored_answer(i).choice == LABELS[i] for i in reviewed) == 3
    assert "two documents below the review bar are genuinely hard to read" in NOTEBOOK
    assert "All three are also correct as stored" in NOTEBOOK
    assert "the gate removes three right answers" in NOTEBOOK
