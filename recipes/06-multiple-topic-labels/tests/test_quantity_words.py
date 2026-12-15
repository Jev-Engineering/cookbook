"""Pins the quantities recipe 06's notebook and README state in words.

Each test re-derives one quantity from the committed fixtures, helpers or stored answers, checks
it against a number written here by hand, and checks that the prose still states that number in
the same words, so neither side can drift without a failing test.
"""

import inspect
import json
from pathlib import Path

from jev_cookbook import NoulAnswer, Provenance, get_backend, load_helpers
from jev_cookbook.evaluation import (
    evaluate_outcomes,
    evaluate_selective,
    noul_confidence,
    pool_label_decisions,
    pool_label_outcomes,
    select_confidence_threshold,
    select_threshold,
)
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
LABEL_NAMES = list(helpers.LABELS)
EXAMPLES = {e.id: e for e in load_inputs(RECIPE)}
GOLD = load_labels(RECIPE)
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


def stored_answers(example_id):
    example = EXAMPLES[example_id]
    return BACKEND.decide(helpers.build_state(example.fields), QUESTIONS)


def split(name):
    return [e for e in EXAMPLES.values() if e.split == name]


def by_label(examples):
    noul = {label: [stored_answers(e.id)[label].noul for e in examples] for label in LABEL_NAMES}
    gold = {label: [label in GOLD[e.id] for e in examples] for label in LABEL_NAMES}
    return noul, gold


def frozen_settings():
    """The per-label thresholds and the pooled confidence gate the notebook freezes on
    validation."""
    val = split("validation")
    noul, gold = by_label(val)
    thresholds = {label: select_threshold(gold[label], noul[label], "f1") for label in LABEL_NAMES}
    correct, confidence, _ = pool_label_decisions(
        [e.id for e in val], LABEL_NAMES, gold, noul, thresholds
    )
    gate = select_confidence_threshold(correct, confidence, target_accuracy=0.97)
    return thresholds, gate


def test_there_are_five_labels_and_five_propositions():
    """The notebook and README say there are five labels, five propositions, five yes-or-no
    answers per example, all five sent in one request."""
    assert len(helpers.LABELS) == 5
    assert len(QUESTIONS) == 5
    for phrase in (
        "from a fixed list of five labels",
        "all five go to the model together",
        "Python builds the five propositions",
        "turns the five yes-or-no answers",
        "the same five question definitions",
        "Five independent Noul propositions",
        "these five outcomes are not exclusive",
        "All five questions describe the same feedback text",
        "raises none of the five predefined topics",
        "Three of the five probabilities",
        "five independent Noul questions report all three at once",
        "because the five labels are different enough",
        "One confidence gate, shared across all five labels",
        "19 examples times five labels, 95 pairs",
        "instead of five unreliable ones",
        "for three of the five labels",
        "A cutoff pooled across all five labels cannot tell",
        "a cutoff pooled across all five labels has no way",
        "this recipe's five independent ones",
    ):
        assert phrase in NOTEBOOK, phrase
    for phrase in (
        "Jev answers five independent Noul propositions",
        "Python turns the five yes-or-no answers",
        "all five labels' propositions together, so one request answers all five",
        "Each scored example carries five label decisions",
    ):
        assert phrase in README, phrase


def test_the_mixed_demo_raises_three_topics_at_once():
    """The notebook and README say the mixed demo feedback raises three topics at once: three
    of its five stored probabilities sit above 0.5."""
    answers = stored_answers("d01-mixed3")
    above = sorted(label for label in LABEL_NAMES if answers[label].noul > 0.5)
    assert above == ["pricing", "support", "usability"]
    assert len(above) == 3
    for phrase in (
        "feedback that raises three at once",
        "one that raises three at once",
        "Three of the five probabilities sit well above 0.5",
        "could only ever report one of these three",
        "report all three at once",
    ):
        assert phrase in NOTEBOOK, phrase
    assert "feedback that raises three at once" in README


def test_the_lookalike_pricing_probability_sits_two_hundredths_below_its_threshold():
    """The notebook says the look-alike's pricing probability is only two hundredths below
    the frozen pricing threshold."""
    thresholds, _ = frozen_settings()
    gap = thresholds["pricing"] - stored_answers("v09-lookalike")["pricing"].noul
    assert round(100 * gap) == 2
    assert 'only two hundredths below the frozen "pricing" threshold, 0.44' in NOTEBOOK


def test_the_test_lookalike_stores_two_hundredths_more_than_its_validation_sibling():
    """The notebook says t16-lookalike-wrong stores two hundredths more than v16."""
    test_noul = stored_answers("t16-lookalike-wrong")["feature_request"].noul
    val_noul = stored_answers("v16-lookalike-wrong")["feature_request"].noul
    assert round(100 * (test_noul - val_noul)) == 2
    assert "stores two hundredths more, which is enough to cross it" in NOTEBOOK


def test_t18_sits_two_hundredths_below_the_feature_request_threshold():
    """The notebook and README say t18's feature_request probability is two hundredths below
    the frozen threshold."""
    thresholds, _ = frozen_settings()
    gap = thresholds["feature_request"] - stored_answers("t18")["feature_request"].noul
    assert round(100 * gap) == 2
    assert "stores 0.80, two hundredths below that same threshold" in NOTEBOOK
    assert "a confident false negative two hundredths below it" in README


def test_python_chooses_two_settings_on_validation():
    """The notebook says two settings are chosen on validation: decide_tags takes the
    per-label thresholds and the shared confidence gate."""
    parameters = list(inspect.signature(helpers.decide_tags).parameters)
    assert parameters == ["answers", "thresholds", "confidence_gate"]
    assert len(parameters[1:]) == 2
    assert "Two settings are chosen here, both on validation" in NOTEBOOK


def test_three_labels_have_an_answered_pair_exactly_at_their_threshold():
    """The notebook says the smallest distance between an answered validation probability and
    its label's threshold is already 0.000 for three of the five labels."""
    thresholds, gate = frozen_settings()
    noul, _ = by_label(split("validation"))
    at_boundary = sorted(
        label
        for label in LABEL_NAMES
        if min(abs(n - thresholds[label]) for n in noul[label] if noul_confidence([n])[0] >= gate)
        < 1e-9
    )
    assert at_boundary == ["feature_request", "pricing", "support"]
    assert len(at_boundary) == 3
    assert "already 0.000 for three of the five labels" in NOTEBOOK


def test_decide_tags_has_three_outcomes_and_the_shown_examples_use_two():
    """The notebook says decide_tags has three outcomes, and that the three shown feedback
    messages produce only two of them."""
    thresholds, gate = frozen_settings()
    grid = [NoulAnswer(step / 100, Provenance.synthetic()) for step in range(101)]
    every = set()
    for answer in grid:
        row = {label: answer for label in LABEL_NAMES}
        every |= {d.outcome for d in helpers.decide_tags(row, thresholds, gate).values()}
    assert every == {helpers.YES, helpers.NO, helpers.REVIEW}
    assert len(every) == 3
    shown = set()
    for example_id in ("d02-none", "v09-lookalike", "d01-mixed3"):
        decisions = helpers.decide_tags(stored_answers(example_id), thresholds, gate)
        shown |= {d.outcome for d in decisions.values()}
    assert shown == {helpers.YES, helpers.NO}
    assert len(shown) == 2
    assert "shows two of the three outcomes decide_tags can produce" in NOTEBOOK
    assert "counted directly from decide_tags's three outcomes" in NOTEBOOK


def test_the_two_selective_counts_agree_to_four_decimals():
    """The notebook says evaluate_selective on the pooled decisions agrees with
    evaluate_outcomes on decide_tags's own outcomes to four decimals."""
    thresholds, gate = frozen_settings()
    for name in ("validation", "test"):
        examples = split(name)
        ids = [e.id for e in examples]
        noul, gold = by_label(examples)
        results = {
            e.id: helpers.decide_tags(stored_answers(e.id), thresholds, gate) for e in examples
        }
        accepted_by_label = {
            label: [results[i][label].outcome != helpers.REVIEW for i in ids]
            for label in LABEL_NAMES
        }
        tag_by_label = {label: [results[i][label].tag for i in ids] for label in LABEL_NAMES}
        accepted, correct, _ = pool_label_outcomes(
            ids, LABEL_NAMES, gold, accepted_by_label, tag_by_label
        )
        from_rule = evaluate_outcomes(accepted, correct)
        pooled_correct, pooled_confidence, _ = pool_label_decisions(
            ids, LABEL_NAMES, gold, noul, thresholds
        )
        selective = evaluate_selective(pooled_correct, pooled_confidence, gate)
        for field in ("coverage", "accuracy", "risk"):
            assert round(getattr(from_rule, field), 4) == round(getattr(selective, field), 4)
    assert "agrees with evaluate_outcomes on pool_label_outcomes's pooled" in NOTEBOOK
    assert "to four decimals" in NOTEBOOK


def test_two_test_examples_get_feature_request_wrong():
    """The notebook says two different test examples, one on each side of the frozen
    feature_request threshold, explain its precision and recall."""
    thresholds, _ = frozen_settings()
    wrong = sorted(
        e.id
        for e in split("test")
        if (stored_answers(e.id)["feature_request"].noul >= thresholds["feature_request"])
        != ("feature_request" in GOLD[e.id])
    )
    assert wrong == ["t16-lookalike-wrong", "t18"]
    assert len(wrong) == 2
    assert "two different examples, one on each side of the frozen 0.82 threshold" in NOTEBOOK


def test_five_lookalikes_two_of_them_stored_on_the_wrong_side():
    """The README lists five benign look-alikes, and the notebook says two look-alikes are
    deliberately wrong: their stored probability sits on the wrong side of 0.5."""
    lookalikes = sorted(i for i in EXAMPLES if "lookalike" in i)
    assert len(lookalikes) == 5
    wrong = sorted(
        i
        for i in lookalikes
        if any(
            (stored_answers(i)[label].noul >= 0.5) != (label in GOLD[i]) for label in LABEL_NAMES
        )
    )
    assert wrong == ["t16-lookalike-wrong", "v16-lookalike-wrong"]
    assert len(wrong) == 2
    assert "several wrong on purpose: five benign look-alikes" in README
    assert all(i in README for i in lookalikes)
    assert "the two literal-reading lookalikes discussed above" in NOTEBOOK
