"""Quantities the notebook and README state in words about this recipe's own data, each pinned
to the committed fixtures, helpers or constants it counts, and to the sentence that states it."""

import json
from pathlib import Path

from jev_cookbook import NoulAnswer, Provenance, get_backend, load_helpers
from jev_cookbook.evaluation import (
    pool_label_decisions,
    select_confidence_threshold,
    select_threshold,
)
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
DOMAINS = list(helpers.DOMAINS)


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


def _replay():
    """The notebook's own pipeline on the committed fixtures: the accessible scored passages
    of each split, each domain's frozen threshold chosen by F1 on validation, the pooled
    confidence gate chosen at min_coverage=0.70, and every stored answer."""
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)
    accessible = helpers.accessible_examples([e for e in examples if e.split != "demo"])
    split = {
        name: [e for e in accessible if e.split == name and e.id in labels]
        for name in ("validation", "test")
    }
    answers = {
        e.id: backend.decide(helpers.build_state(e.fields), questions)
        for name in split
        for e in split[name]
    }
    validation = split["validation"]
    gold = {d: [d in labels[e.id] for e in validation] for d in DOMAINS}
    noul = {d: [answers[e.id][d].noul for e in validation] for d in DOMAINS}
    thresholds = {d: select_threshold(gold[d], noul[d], objective="f1") for d in DOMAINS}
    correct, confidence, _ = pool_label_decisions(
        [e.id for e in validation], DOMAINS, gold, noul, thresholds
    )
    gate = select_confidence_threshold(correct, confidence, min_coverage=0.70)
    return split, labels, answers, thresholds, gate


def test_the_domain_list_has_three_domains():
    """The notebook and README say the fixed domain list, the questions per request, the
    probabilities per passage and the per-domain decisions number three."""
    assert len(helpers.DOMAINS) == 3
    assert len(helpers.build_questions()) == 3
    _says(
        _notebook_prose(),
        "from a fixed list of three",
        "all three sent together in a single request",
        "Python turns the three probabilities",
        "one passage's three answers up close",
        "turns three independent domain decisions into one task-level result",
        "the same three question definitions",
        "Three independent `Noul` propositions, one per domain",
        "these three outcomes are not exclusive",
        "or none of the three",
        "All three questions describe the same passage text",
        "A single three-way `Choice` could only ever report one of these three",
        "three independent `Noul` questions report all three at once",
        "Compose three independent domain decisions into one task-level result",
        "turns the three per-domain decisions into one",
        "The three domains are different enough",
        "One confidence gate, shared across all three domains",
        "instead of three smaller ones",
        "A gate pooled across all three domains",
        "a gate pooled across all three domains",
        "a passage can get two of three domains right",
        "each of the three has at least one real, committed mistake",
    )
    _says(
        _readme(),
        "Jev answers three independent `Noul` propositions",
        "Python turns the three yes-or-no answers",
        "Every request carries all three domains' propositions together",
        "carries three domain decisions",
    )


def test_the_demo_passage_has_three_probabilities_all_above_one_half():
    """The notebook says all three of the demo passage's stored probabilities sit above 0.5."""
    backend = get_backend(fixtures=responses_path(RECIPE))
    demo = next(e for e in load_inputs(RECIPE) if e.id == "d01-all-demo")
    answer = backend.decide(helpers.build_state(demo.fields), helpers.build_questions())
    above = [d for d in DOMAINS if answer[d].noul > 0.5]
    assert len(above) == 3
    _says(_notebook_prose(), "All three probabilities sit well above 0.5")


def test_the_validation_pool_is_eighteen_passages_times_three_domains():
    """The notebook says the pooled validation sample is 18 passages times three domains."""
    split, *_ = _replay()
    assert len(split["validation"]) == 18
    assert len(split["validation"]) * len(DOMAINS) == 54
    _says(_notebook_prose(), "18 passages times three domains, 54 pairs")


def test_tag_domains_has_three_outcomes():
    """The notebook says `tag_domains` can produce three outcomes."""
    thresholds = {d: 0.5 for d in DOMAINS}
    seen = set()
    for noul in [i / 100 for i in range(101)]:
        answers = {d: NoulAnswer(noul, Provenance.synthetic()) for d in DOMAINS}
        seen |= {t.outcome for t in helpers.tag_domains(answers, thresholds, 0.5).values()}
    assert len(seen) == 3
    _says(
        _notebook_prose(),
        "shows all three outcomes `tag_domains` can produce",
        "counted from `tag_domains`'s three outcomes",
    )


def test_the_test_split_has_five_per_domain_mistakes_three_false_positives_two_false_negatives():
    """The notebook says the test split's per-domain mistakes are five stored probabilities:
    three false positives (one each for t19, t20 and t04, the first two being the two wrong
    look-alikes) and two economics false negatives, one and two hundredths below 0.80."""
    split, labels, answers, thresholds, _ = _replay()
    false_positives, false_negatives = [], []
    for example in split["test"]:
        for domain in DOMAINS:
            tagged = answers[example.id][domain].noul >= thresholds[domain]
            gold = domain in labels[example.id]
            if tagged and not gold:
                false_positives.append((example.id, domain))
            if gold and not tagged:
                false_negatives.append((example.id, domain))
    assert len(false_positives) + len(false_negatives) == 5
    assert len(false_positives) == 3
    economics_misses = [k for k in false_negatives if k[1] == "economics"]
    assert len(economics_misses) == 2
    below = sorted(
        round((thresholds["economics"] - answers[eid]["economics"].noul) * 100)
        for eid, _ in economics_misses
    )
    assert below == [1, 2]
    wrong_lookalikes = [e.id for e in split["test"] if e.id.endswith("-wrong")]
    assert len(wrong_lookalikes) == 2
    assert {eid for eid, _ in false_positives} >= set(wrong_lookalikes)
    _says(
        _notebook_prose(),
        "the two deliberately wrong look-alikes",
        "and two false negatives, each one or two hundredths below",
        "None of these five numbers",
        "any one of these five specific stored probabilities",
        "for three of the five",
    )


def test_two_of_the_pairs_the_gate_answers_on_test_are_wrong():
    """The notebook says the test risk is two of the 42 pairs the frozen gate answers."""
    split, labels, answers, thresholds, gate = _replay()
    answered = wrong = 0
    for example in split["test"]:
        for tag in helpers.tag_domains(answers[example.id], thresholds, gate).values():
            if tag.outcome == helpers.REVIEW:
                continue
            answered += 1
            wrong += tag.tag != (tag.domain in labels[example.id])
    assert answered == 42
    assert wrong == 2
    _says(_notebook_prose(), "is two of the 42 (passage, domain) pairs")


def test_the_readme_names_six_benign_look_alikes_all_decided():
    """The README says six benign look-alikes are among the decided passages, and names them."""
    named = [
        "v04-biomedical-lookalike",
        "t04-biomedical-lookalike",
        "v19-economics-biomedical-wrong",
        "v20-economics-computational-wrong",
        "t19-economics-biomedical-wrong",
        "t20-economics-computational-wrong",
    ]
    decided = {e.id for e in helpers.accessible_examples(load_inputs(RECIPE)) if e.replay_keys}
    assert len([eid for eid in named if eid in decided]) == 6
    readme = _readme()
    _says(readme, "six benign look-alikes")
    for eid in named:
        _says(readme, f"`{eid}`")
