"""Quantities the notebook and README state in words about this recipe's committed fixtures and
structure. Each test re-derives the quantity from the fixtures or helpers and checks the prose
still states that number, so editing either side alone fails here."""

import json
from collections import Counter
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _normalised(text):
    return " ".join(text.split())


def _notebook_prose():
    nb = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    return _normalised(
        "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    )


NOTEBOOK = _notebook_prose()
README = _normalised((RECIPE / "README.md").read_text("utf-8"))


def _states(text, *phrases):
    missing = [phrase for phrase in phrases if phrase not in text]
    assert not missing, f"the prose no longer states: {missing}"


def _pipeline():
    """Every scored example's passage answers, its passage decisions and composed outcome under
    the gate the notebook freezes on validation, plus the examples and labels."""
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    answers = {
        e.id: {
            pid: backend.decide(state, questions)["relation"]
            for pid, state in helpers.passage_states(e.fields)
        }
        for e in examples
    }
    val_rows = [
        (answer, helpers.passage_gold(labels[e.id], pid))
        for e in examples
        if e.split == "validation"
        for pid, answer in answers[e.id].items()
    ]
    gate = select_confidence_threshold(
        [answer.choice == gold for answer, gold in val_rows],
        [answer.confidence for answer, _gold in val_rows],
        min_coverage=helpers.MIN_COVERAGE,
    )
    outcomes = {}
    for e in examples:
        if e.id not in labels:
            continue
        decisions = tuple(
            helpers.classify_passage(pid, answer, gate) for pid, answer in answers[e.id].items()
        )
        outcomes[e.id] = helpers.compose_relation(e.id, decisions)
    return examples, labels, answers, gate, outcomes


def test_four_relationship_types_and_five_options():
    """The prose says Jev picks one of four relationship types or the fallback, five options."""
    assert len(helpers.RELATIONS) == 4
    assert len(helpers.OPTIONS) == 5
    assert len(helpers.build_questions()["relation"].criteria) == 5
    _states(
        NOTEBOOK,
        "exactly one of four fixed relationship types",
        "four fixed relationship types plus",
        "an even share of the five",
        "for the other four options",
        "than the other four",
        "any of the four relationships names",
    )
    _states(README, "which of four fixed relationship types")


def test_every_task_names_two_entities():
    """The prose says each task carries the two entity names entity_a and entity_b."""
    for e in load_inputs(RECIPE):
        entities = [name for name in e.fields if name.startswith("entity_")]
        assert entities == ["entity_a", "entity_b"]
        assert len(entities) == 2
    _states(NOTEBOOK, "the two entity names `entity_a` and `entity_b`")


def test_the_disagreement_task_has_two_passages():
    """The prose says v11-disagree has two evidence passages about the same pair."""
    task = next(e for e in load_inputs(RECIPE) if e.id == "v11-disagree")
    assert len(task.fields["passages"]) == 2
    _states(
        NOTEBOOK,
        "and last two passages about another pair that disagree",
        "`v11-disagree` has two evidence passages",
        "Composing the two passage-level answers",
    )


def test_two_tasks_per_split_bundle_two_passages():
    """The prose says two tasks per split bundle two evidence passages; the rest have one."""
    examples = load_inputs(RECIPE)
    for split in ("validation", "test"):
        sizes = Counter(len(e.fields["passages"]) for e in examples if e.split == split)
        assert sizes == {1: 10, 2: 2}
    _states(NOTEBOOK, "because two tasks per split bundle two evidence passages")
    _states(README, "some bundling two evidence passages")


def test_three_single_passage_mistakes_in_three_classes():
    """The prose says the other three relations form a cycle of three single-passage mistakes on
    test, three separate passages in three separate gold classes."""
    examples, labels, answers, _gate, _outcomes = _pipeline()
    mistakes = [
        (gold, answer.choice)
        for e in examples
        if e.split == "test"
        for pid, answer in answers[e.id].items()
        if answer.choice != (gold := helpers.passage_gold(labels[e.id], pid))
    ]
    assert len(mistakes) == 3
    gold_classes = {gold for gold, _named in mistakes}
    assert gold_classes == {"works_for", "supplier_of", "no_supported_relation"}
    assert len(gold_classes) == 3
    assert gold_classes == {named for _gold, named in mistakes}
    assert len(set(helpers.OPTIONS) - gold_classes) == 2
    _states(
        NOTEBOOK,
        "The other three relations",
        "a cycle of three single-passage mistakes",
        "Three separate passages, three separate classes",
    )


def test_test_task_level_tables():
    """The prose says the ten accepted test tasks split five ways, founder_of has zero false
    positives and negatives, works_for zero false positives, no_supported_relation's precision
    rests on two tasks, and the review-sent t11-disagree removes errors of two classes."""
    _examples, labels, answers, _gate, outcomes = _pipeline()
    accepted = [
        (helpers.task_gold(labels[eid]), o.label)
        for eid, o in outcomes.items()
        if eid.startswith("t") and o.outcome == helpers.ACCEPTED
    ]
    assert len({gold for gold, _label in accepted}) == 5

    def false_positives(cls):
        return sum(1 for gold, label in accepted if label == cls and gold != cls)

    def false_negatives(cls):
        return sum(1 for gold, label in accepted if gold == cls and label != cls)

    assert false_positives("founder_of") == 0
    assert false_negatives("founder_of") == 0
    assert false_positives("works_for") == 0
    assert sum(1 for _gold, label in accepted if label == "no_supported_relation") == 2
    wrong_in_t11 = {
        (helpers.passage_gold(labels["t11-disagree"], pid), answer.choice)
        for pid, answer in answers["t11-disagree"].items()
        if answer.choice != helpers.passage_gold(labels["t11-disagree"], pid)
    }
    assert wrong_in_t11 == {("no_supported_relation", "works_for")}
    assert len({cls for pair in wrong_in_t11 for cls in pair}) == 2
    _states(
        NOTEBOOK,
        "split five ways",
        "has zero committed false positives and false negatives",
        "has zero false positives committed against it",
        "a real, two-task measurement",
        "error-contributing for the two classes",
    )


def test_two_review_branches():
    """The prose says compose_relation has two review branches, the gate and the disagreement
    check, and both send real tasks to review."""
    _examples, _labels, _answers, _gate, outcomes = _pipeline()
    reasons = {o.reason for o in outcomes.values() if o.outcome == helpers.REVIEW}
    assert reasons == {helpers.REASON_GATE, helpers.REASON_DISAGREE}
    assert len(reasons) == 2
    _states(NOTEBOOK, "`compose_relation` has two review branches")


def test_test_review_and_confident_misses():
    """The prose says test sends two tasks to review, t11-disagree with two confident passages
    naming different relationships, and that two tasks stay confidently wrong above the gate."""
    _examples, labels, answers, gate, outcomes = _pipeline()
    reviewed = sorted(
        eid for eid, o in outcomes.items() if eid.startswith("t") and o.outcome == helpers.REVIEW
    )
    assert reviewed == ["t09-low", "t11-disagree"]
    t11 = list(answers["t11-disagree"].values())
    assert len(t11) == 2
    assert all(answer.confidence >= gate for answer in t11)
    assert len({answer.choice for answer in t11}) == 2
    wrong = sorted(
        eid
        for eid, o in outcomes.items()
        if eid.startswith("t")
        and o.outcome == helpers.ACCEPTED
        and o.label != helpers.task_gold(labels[eid])
    )
    assert wrong == ["t07-wrong", "t12-fallback-wrong"]
    _states(
        NOTEBOOK,
        "The two tasks `test` sends to review instead",
        "(two confident passages naming different relationships)",
        "including two that stay confidently wrong above the frozen gate",
    )
