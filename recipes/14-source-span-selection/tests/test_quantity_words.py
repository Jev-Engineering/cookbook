"""Counts the notebook and README state in words, re-derived from the committed fixtures and
helpers, with a check that the prose still states each one."""

import json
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
    """Every asked document's stored answer, the gold labels and the frozen gate, as the
    notebook computes them."""
    backend = get_backend(fixtures=responses_path(RECIPE))
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    answers = {}
    for e in examples:
        if helpers.spans_by_id(e.fields):
            questions = helpers.build_questions(e.fields)
            state = helpers.build_state(e.fields)
            answers[e.id] = backend.decide(state, questions)["supplier_span"]
    named = [
        (
            helpers.matches_gold(answers[e.id].choice, helpers.spans_by_id(e.fields), labels[e.id]),
            answers[e.id].confidence,
        )
        for e in select_split(examples, "validation")
        if e.id in answers and answers[e.id].choice != helpers.NOT_STATED
    ]
    threshold = select_confidence_threshold(
        [ok for ok, _ in named], [c for _, c in named], target_accuracy=1.0
    )
    return examples, labels, answers, threshold


def _result(example, answers, threshold):
    if example.id not in answers:
        return helpers.no_candidates(example.fields["doc_id"])
    spans = helpers.spans_by_id(example.fields)
    return helpers.select_span(example.fields["doc_id"], answers[example.id], spans, threshold)


def test_there_are_three_model_free_baselines():
    """The notebook and README say three model-free baselines are scored."""
    baselines = [name for name in dir(helpers) if name.endswith("_baseline")]
    assert len(baselines) == 3
    _says(
        NOTEBOOK,
        "shows three model-free baselines",
        "### Three baselines with no model at all",
        "Three deterministic, model-free baselines",
    )
    _says(
        README,
        "and three model-free baselines (last span, first span",
        "compares exact-match accuracy with three model-free baselines",
    )


def test_the_organisation_cue_takes_one_to_four_capitalized_words():
    """The notebook says the organisation cue is one to four capitalized words and a suffix."""
    assert "{1,4}" in helpers._ORG_CUE.pattern
    assert helpers.extract_spans("Zeta Inc shipped it.")
    _says(NOTEBOOK, "one to four capitalized words")


def test_the_shown_documents_span_counts():
    """The notebook says the clear demo document has two candidate spans, the bare
    disclosure-free one names the supplier in two spans, the wrong one picks the first of two
    spans, and four of the five documents shown up close ask a question."""
    examples = {e.id: e for e in load_inputs(RECIPE)}
    labels = load_labels(RECIPE)
    assert len(helpers.spans_by_id(examples["d01-clear"].fields)) == 2
    twice = helpers.gold_positions(helpers.spans_by_id(examples["v14"].fields), labels["v14"])
    assert len(twice) == 2
    assert len(helpers.spans_by_id(examples["v20"].fields)) == 2
    shown = ["d01-clear", "v03", "v14", "d02-no-candidates", "v20"]
    assert len([i for i in shown if helpers.spans_by_id(examples[i].fields)]) == 4
    _says(
        NOTEBOOK,
        "`n = 3` (two candidate spans plus `not_stated`)",
        "a document where the supplier's name appears in two different spans",
        "A document whose supplier's name appears in two spans (`v14` above",
        "The four that do ask a question",
        "(`v20`, picking the first of two spans)",
    )
    _says(README, "(`v20`, picking the first of two spans)")


def test_the_gate_catches_two_test_errors_and_two_survive():
    """The notebook says two of the four raw test errors are caught by the gate and two are
    wrong and answered anyway."""
    examples, labels, answers, threshold = _replayed()
    caught, survived = [], []
    for e in select_split(examples, "test"):
        result = _result(e, answers, threshold)
        spans = helpers.spans_by_id(e.fields)
        if result.outcome == helpers.REVIEW:
            if not helpers.matches_gold(result.choice, spans, labels[e.id]):
                caught.append(e.id)
        elif not helpers.is_correct(result, labels[e.id]):
            survived.append(e.id)
    assert len(caught) == 2
    assert len(survived) == 2
    _says(
        NOTEBOOK,
        "and two raw-wrong and caught",
        "Two documents are wrong and answered anyway",
        "by catching two of the four raw errors",
        "only two mistakes are actually caught; two others survive regardless",
    )
