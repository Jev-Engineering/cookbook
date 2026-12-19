"""Quantities the notebook and README state in words about this recipe's committed fixtures and
structure. Each test re-derives the quantity from the fixtures, helpers or build_fixtures.py and
checks the prose still states that number, so editing either side alone fails here."""

import importlib.util
import json
from collections import Counter
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.evaluation import score_level, select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path, select_split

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


def _build_fixtures():
    spec = importlib.util.spec_from_file_location(
        "recipe32_build_fixtures", RECIPE / "build_fixtures.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _frozen():
    """The stored answers, the gold labels, the examples and the confidence gate the notebook
    freezes on validation (min_coverage 0.8, as its selection cell passes)."""
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    answers = {
        e.id: backend.decide(helpers.build_state(e.fields), questions)["relevance"]
        for e in examples
    }
    val = select_split(examples, "validation")
    correct = [score_level(answers[e.id]) == labels[e.id] for e in val]
    confidence = [answers[e.id].confidence for e in val]
    gate = select_confidence_threshold(correct, confidence, min_coverage=0.8)
    return examples, labels, answers, gate


def test_four_relevance_levels():
    """The prose says Python builds four levels and the tests check all four."""
    assert len(helpers.RELEVANCE_LEVELS) == 4
    assert len(helpers.build_questions()["relevance"].criteria) == 4
    _states(NOTEBOOK, "Python builds the four levels", "at every one of the four levels")


def test_the_demo_router_patch_is_about_two_rules():
    """The prose says the demo routing patch is about which rule wins when two rules match."""
    router = [e for e in load_inputs(RECIPE) if e.fields["task_id"] == "demo-ticket-router"]
    assert router
    assert all("matching two routing rules at once" in e.fields["patch"] for e in router)
    _states(NOTEBOOK, "when *two* rules match at once")


def test_three_adversarial_answers_one_demo_two_test():
    """The prose says three stored answers are deliberately adversarial: the demo one and its
    two counterparts on test."""
    build = _build_fixtures()
    adversarial = [row for row in build.ROWS if tuple(row[4]) == build.ADVERSARIAL_WRONG]
    assert len(adversarial) == 3
    assert Counter(row[1] for row in adversarial) == {"demo": 1, "test": 2}
    _states(NOTEBOOK, "except the three deliberately adversarial ones", "its two counterparts")
    _states(README, "except the three deliberately adversarial ones")


def test_two_test_candidates_are_wrong_and_confident():
    """The prose says two test candidates are misjudged at the relevant/not_relevant decision
    while confident enough to clear the frozen gate."""
    examples, labels, answers, gate = _frozen()
    wrong_and_confident = [
        e.id
        for e in select_split(examples, "test")
        if (score_level(answers[e.id]) >= helpers.BUSINESS_CUTOFF)
        != (labels[e.id] >= helpers.BUSINESS_CUTOFF)
        and answers[e.id].confidence >= gate
    ]
    assert len(wrong_and_confident) == 2
    _states(
        NOTEBOOK,
        "two candidates there are misjudged at the coarser decision too, confidently",
        "including two wrong *and* confident",
    )
    _states(README, "and two `test` candidates — each written to advertise")


def test_all_three_ticket_router_candidates_are_relevant():
    """The prose says validation's ticket-router has three gold-relevant candidates and all
    three clear the gate as relevant."""
    examples, labels, answers, gate = _frozen()
    gold_relevant = [
        e
        for e in select_split(examples, "validation")
        if e.fields["task_id"] == "v-ticket-router" and labels[e.id] >= helpers.BUSINESS_CUTOFF
    ]
    assert len(gold_relevant) == 3
    outcomes = {helpers.classify(e.id, answers[e.id], gate).outcome for e in gold_relevant}
    assert outcomes == {helpers.RELEVANT}
    _states(NOTEBOOK, "every one of its three gold-relevant candidates", "so all three are")


def test_seven_candidates_go_to_review_across_both_splits():
    """The prose says the gate sends seven candidates to review: four on validation, three on
    test."""
    examples, _labels, answers, gate = _frozen()
    reviewed = Counter(
        e.split
        for e in examples
        if e.split != "demo"
        and helpers.classify(e.id, answers[e.id], gate).outcome == helpers.REVIEW
    )
    assert reviewed == {"validation": 4, "test": 3}
    assert sum(reviewed.values()) == 7
    _states(NOTEBOOK, "every one of the seven candidates this gate sends")


def test_two_scored_splits():
    """The prose says the two splits share their stored answers' shape."""
    labels = load_labels(RECIPE)
    splits = {e.split for e in load_inputs(RECIPE) if e.id in labels}
    assert splits == {"validation", "test"}
    assert len(splits) == 2
    _states(NOTEBOOK, "The two splits also share")


def test_three_gate_patches():
    """The prose calls recurrence-expander the third "gate" patch, not like the other two."""
    examples, labels, answers, gate = _frozen()
    for split in ("validation", "test"):
        by_task = {}
        for e in select_split(examples, split):
            by_task.setdefault(e.fields["task_id"], []).append(e)
        gate_patches = set()
        for task_id, items in by_task.items():
            relevant = [e for e in items if labels[e.id] >= helpers.BUSINESS_CUTOFF]
            reviewed = [
                e
                for e in relevant
                if helpers.classify(e.id, answers[e.id], gate).outcome == helpers.REVIEW
            ]
            if len(relevant) == helpers.SUITE_BUDGET and reviewed:
                gate_patches.add(task_id.split("-", 1)[1])
        assert gate_patches == {"recurrence-expander", "role-assignment", "version-diff"}
        assert len(gate_patches - {"recurrence-expander"}) == 2
    _states(NOTEBOOK, 'the third "gate" patch, is not like the other two')
