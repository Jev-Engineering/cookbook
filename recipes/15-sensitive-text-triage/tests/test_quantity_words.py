"""Counts the notebook and README state in words, re-derived from the committed fixtures and
helpers, with a check that the prose still states each one."""

import json
from pathlib import Path

from jev_cookbook import NoulAnswer, Provenance, get_backend, load_helpers
from jev_cookbook.evaluation import noul_confidence, select_confidence_threshold, select_threshold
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
    """Each split's stored probabilities and gold labels, with both cut-offs chosen on
    validation exactly as the notebook chooses them."""
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)

    def split(name):
        chosen = select_split(examples, name)
        noul = [
            backend.decide(helpers.build_state(e.fields), questions)["contains_pii"].noul
            for e in chosen
        ]
        return chosen, noul, [labels[e.id] for e in chosen]

    _, val_noul, val_gold = split("validation")
    threshold = select_threshold(val_gold, val_noul, objective="f1")
    raw_correct = [(n >= threshold) == g for n, g in zip(val_noul, val_gold, strict=True)]
    gate = select_confidence_threshold(raw_correct, noul_confidence(val_noul), min_coverage=0.80)
    return split, threshold, gate


def test_the_candidate_scan_uses_three_regular_expressions():
    """The notebook says the candidate-span scan is three narrow regular expressions."""
    assert len(helpers._PATTERNS) == 3
    _says(NOTEBOOK, "with three narrow regular expressions")


def test_triage_decides_one_of_three_outcomes():
    """The notebook says triage decides one of three outcomes."""
    outcomes = {
        helpers.triage("d", NoulAnswer(p, Provenance.synthetic()), 0.5, 0.3).outcome
        for p in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0)
    }
    assert len(outcomes) == 3
    _says(NOTEBOOK, "`helpers.triage` decides one of three outcomes")


def test_validation_raw_decision_is_wrong_on_two_documents():
    """The notebook says validation's raw business decision is wrong on two documents."""
    split, threshold, _ = _replayed()
    _, noul, gold = split("validation")
    wrong = [n for n, g in zip(noul, gold, strict=True) if (n >= threshold) != g]
    assert len(wrong) == 2
    _says(NOTEBOOK, "`validation`'s raw business decision is wrong on two documents, not one")


def test_on_test_the_gate_excludes_two_mistakes_and_the_rule_misses_two():
    """The notebook says that on test the gate excludes two genuine mistakes rather than
    validation's one, and the business rule alone misses two gold-true documents rather than
    validation's one."""
    split, threshold, gate = _replayed()
    counts = {}
    for name in ("validation", "test"):
        _, noul, gold = split(name)
        confidence = noul_confidence(noul)
        excluded_wrong = [
            n
            for n, g, c in zip(noul, gold, confidence, strict=True)
            if c < gate and (n >= threshold) != g
        ]
        missed = [n for n, g in zip(noul, gold, strict=True) if g and n < threshold]
        counts[name] = (len(excluded_wrong), len(missed))
    assert counts == {"validation": (1, 1), "test": (2, 2)}
    _says(
        NOTEBOOK,
        "the confidence gate excludes two genuine mistakes rather than one",
        "misses two gold-true documents (`t19-miss` and `t21-adversarial`) rather than "
        "`validation`'s one",
    )


def test_two_demo_documents_join_the_queue_list():
    """The notebook says the two demo documents are passed to the queue alongside the scored
    splits."""
    demo = select_split(load_inputs(RECIPE), "demo")
    assert len(demo) == 2
    _says(NOTEBOOK, "the two `demo` documents above that are not already part of a scored split")
