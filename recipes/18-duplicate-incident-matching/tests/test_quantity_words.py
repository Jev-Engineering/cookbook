"""Counts the notebook and README state in words, re-derived from the committed fixtures and
helpers, with a check that the prose still states each one."""

import json
from pathlib import Path

from jev_cookbook import ChoiceAnswer, Provenance, get_backend, load_helpers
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
    """Every example's shortlist and stored answer, the gold labels and the frozen gate, as the
    notebook computes them."""
    backend = get_backend(fixtures=responses_path(RECIPE))
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    decided = {}
    for e in examples:
        candidates = helpers.shortlist(e.fields["symptoms"])
        questions = helpers.build_questions(candidates)
        answer = backend.decide(helpers.build_state(e.fields), questions)["match"]
        decided[e.id] = (candidates, answer)
    real_match = _real_match(examples, labels, decided)
    gate = select_confidence_threshold(
        [ok for ok, _ in real_match], [c for _, c in real_match], target_accuracy=1.0
    )
    return examples, labels, decided, gate


def _real_match(examples, labels, decided):
    return [
        (decided[e.id][1].choice == labels[e.id], decided[e.id][1].confidence)
        for e in select_split(examples, "validation")
        if decided[e.id][1].choice != helpers.NO_MATCH
    ]


def test_the_pool_holds_eight_incidents_and_the_shortlist_keeps_three():
    """The notebook and README say the pool holds eight open incidents, the shortlist keeps
    three of them, and the question has four options."""
    assert len(helpers.OPEN_INCIDENTS) == 8
    assert helpers.SHORTLIST_SIZE == 3
    for e in load_inputs(RECIPE):
        candidates = helpers.shortlist(e.fields["symptoms"])
        assert len(candidates) == 3
        assert len(helpers.build_questions(candidates)["match"].criteria) == 4
    _says(
        NOTEBOOK,
        "a fixed pool of eight open incidents",
        "retrieves a shortlist of the three whose symptom wording",
        "picks exactly one of four options: one of those three candidate incident identifiers",
        "ranks the eight open incidents by plain word overlap",
        "and keeps the top three",
        "a ticket that matches none of the three candidates",
        "with four options here",
    )
    _says(
        README,
        "a typed `Choice` over four options",
        "three candidate incident identifiers",
    )


def test_the_clean_demo_ticket_overlaps_two_incidents_and_misses_six():
    """The notebook says two incidents share a word with the clean demo ticket and the other
    six share nothing."""
    demo = {e.id: e for e in load_inputs(RECIPE)}["d02-nomatch-clean"]
    scores = helpers.similarity_scores(demo.fields["symptoms"])
    assert len([s for s in scores.values() if s > 0]) == 2
    assert len([s for s in scores.values() if s == 0]) == 6
    _says(
        NOTEBOOK,
        "Two incidents share a single word with this ticket",
        "the pool's two strongest matches here",
        "The other six incidents share nothing with it at all",
    )


def test_the_quoted_incident_returns_zero_results():
    """The notebook paraphrases INC-103 as searches returning zero results."""
    assert "zero results" in helpers.OPEN_INCIDENTS["INC-103"]["symptoms"]
    _says(NOTEBOOK, "(search-index: searches returning zero results)")


def test_the_rule_produces_three_outcomes():
    """The notebook says the shown answers cover all three outcomes the rule can produce."""
    candidates = ["INC-101", "INC-102", "INC-103"]
    outcomes = set()
    for choice in (*candidates, helpers.NO_MATCH):
        for top in (0.3, 0.95):
            options = (*candidates, helpers.NO_MATCH)
            rest = (1.0 - top) / (len(options) - 1)
            probabilities = {o: (top if o == choice else rest) for o in options}
            answer = ChoiceAnswer.from_probabilities(probabilities, Provenance.synthetic())
            outcomes.add(helpers.match_incident("T", candidates, answer, 0.5).outcome)
    assert len(outcomes) == 3
    _says(NOTEBOOK, "shows all three outcomes the rule can produce")


def test_the_validation_gate_sweep():
    """The notebook says the validation pool has four distinct confidences, so four cuts, six
    confident true duplicates, and two correct-but-cautious tickets reviewed with the wrong one."""
    examples, labels, decided, gate = _replayed()
    real_match = _real_match(examples, labels, decided)
    assert len({c for _, c in real_match}) == 4
    assert len([ok for ok, c in real_match if ok and c >= gate]) == 6
    cautious = [ok for ok, c in real_match if ok and c < gate]
    assert len(cautious) == 2
    _says(
        NOTEBOOK,
        "only four distinct confidences among them",
        "so there are only four cuts to sweep",
        "return one of those four, never a value in between",
        "would answer exactly the six confident true duplicates",
        "the only one of the four observed confidences",
        "and two correct-but-cautious tickets",
        "same low band as these two",
    )


def test_four_stored_answers_are_wrong_three_of_them_in_test():
    """The notebook and README say four stored answers are wrong in four different ways, three
    of them in test, and two of the test ones far more confident than the validation one."""
    examples, labels, decided, _ = _replayed()
    scored = [e for e in examples if e.id in labels]
    wrong = [e for e in scored if decided[e.id][1].choice != labels[e.id]]
    test_wrong = [e for e in wrong if e.split == "test"]
    (val_wrong,) = [e for e in wrong if e.split == "validation"]
    val_confidence = decided[val_wrong.id][1].confidence
    assert len(wrong) == 4
    assert len(test_wrong) == 3
    assert len([e for e in test_wrong if decided[e.id][1].confidence > val_confidence]) == 2
    _says(
        NOTEBOOK,
        "four of them wrong on purpose and in four different ways",
        "Two `test` answers shown later are wrong and far more confident still",
        "Three of `test`'s fifteen tickets are wrong, in three different ways",
        "four of them wrong on purpose and in different ways",
    )
    _says(README, "four wrong on purpose and in four different ways", "and three in `test`")
