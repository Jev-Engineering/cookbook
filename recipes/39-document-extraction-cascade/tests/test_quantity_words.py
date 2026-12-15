"""Quantities the notebook and README state in words about this recipe's own data, each pinned
to the committed fixtures, helpers or constants it counts, and to the sentence that states it."""

import json
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _flat(text):
    return " ".join(text.split())


def _notebook_prose():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    return _flat(
        "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "markdown")
    )


def _readme():
    return _flat((RECIPE / "README.md").read_text("utf-8"))


def _says(text, *phrases):
    for phrase in phrases:
        assert phrase in text, f"the prose no longer says {phrase!r}"


def _plans():
    """``{example id: request plan}`` for every committed example, decided from the fixtures."""
    backend = get_backend(fixtures=responses_path(RECIPE))
    plans = {}
    for example in load_inputs(RECIPE):
        s1, _a1, s2, _a2 = helpers.decide_document(backend, example.fields)
        plans[example.id] = helpers.plan_requests(s1, s2)
    return plans


def test_a_document_has_two_fields():
    """The notebook and README say a document has two fields."""
    assert len(helpers.FIELDS) == 2
    _says(
        _notebook_prose(),
        "a short purchase document with two fields",
        "The two fields' `Choice` questions never depend on each other",
        "the two fields' stage-2 propositions",
        "The document is composed from its own two fields",
        "A document's own outcome composes its two fields",
    )
    _says(
        _readme(),
        "a short purchase document with two fields",
        "Each document has two fields",
        "up to two fields per document",
    )


def test_the_cascade_has_two_stages_and_asks_up_to_two_questions_per_field():
    """The README says Python composes the two stages, and the cascade asks up to two questions
    per field: across every committed document no request is past stage 2, and no field is in
    more than two requests."""
    plans = _plans()
    assert max(plan.stage for doc in plans.values() for plan in doc) == 2
    most = max(
        sum(field in plan.fields for plan in doc)
        for doc in plans.values()
        for field in helpers.FIELDS
    )
    assert most == 2
    _says(_readme(), "Python composes the two stages", "up to two questions per field")


def test_the_demo_documents_make_two_and_zero_requests_and_t07_two():
    """The notebook says d01-both-fields makes two requests, d02-no-candidates zero, and t07
    two."""
    plans = _plans()
    assert len(plans["d01-both-fields"]) == 2
    assert len(plans["d02-no-candidates"]) == 0
    assert len(plans["t07"]) == 2
    _says(
        _notebook_prose(),
        "`d01-both-fields` makes two requests",
        "`t07` makes two requests",
        "with zero requests",
    )


def test_three_checks_decide_a_verified_field():
    """The notebook says three checks decide one field's result once stage 2 has answered."""
    spans = {"s1": "Invoice #7001."}
    reasons = set()
    for choice in ("s1", "s9"):
        for noul in [i / 100 for i in range(101)]:
            confidence = abs(2 * noul - 1)
            result = helpers.finalize_field(
                "d", "invoice_number", choice, spans, noul, confidence, 0.85, 0.7
            )
            if result.outcome == helpers.REVIEW:
                reasons.add(result.reason)
    assert len(reasons) == 3
    _says(_notebook_prose(), "Three checks, in this order, decide one field's result")


def test_a_real_candidate_goes_to_review_for_one_of_two_reasons():
    """The notebook and README say a field naming a real candidate goes to review for one of
    two named reasons, uncertain or inconsistent."""
    spans = {"s1": "Invoice #7001."}
    reasons = set()
    for noul in [i / 100 for i in range(101)]:
        for gate in (0.0, 0.7, 1.0):
            confidence = abs(2 * noul - 1)
            result = helpers.finalize_field(
                "d", "invoice_number", "s1", spans, noul, confidence, 0.85, gate
            )
            if result.outcome == helpers.REVIEW:
                reasons.add(result.reason)
    assert len(reasons) == 2
    _says(
        _notebook_prose(),
        "the gate names which of those two reasons a review carries",
        "sent to review for one of two named reasons",
        "the first of those two reasons",
    )
    _says(_readme(), "the two review reasons are not two independent safeguards")


def test_v11_has_three_invoice_candidates_two_of_them_decoys():
    """The notebook says v11 has three candidate spans for invoice_number, two decoys and one
    real."""
    example = next(e for e in load_inputs(RECIPE) if e.id == "v11")
    gold = load_labels(RECIPE)["v11"]["invoice_number"]
    spans = helpers.spans_by_id(example.fields, "invoice_number")
    assert len(spans) == 3
    assert len([text for text in spans.values() if gold not in text]) == 2
    _says(
        _notebook_prose(),
        "`v11` has three candidate spans for `invoice_number` (two decoys, one real)",
    )
