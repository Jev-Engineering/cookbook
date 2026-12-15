"""Quantities the notebook and README state in words about this recipe's own data, each pinned
to the committed fixtures, helpers or constants it counts, and to the sentence that states it."""

import json
from pathlib import Path

from jev_cookbook import ChoiceAnswer, Provenance, get_backend, load_helpers
from jev_cookbook.evaluation import select_confidence_threshold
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


class _Run:
    """The notebook's pipeline on the committed fixtures: stored answers, the branch margin
    chosen on validation department answers, and resolved paths."""

    def __init__(self):
        self.backend = get_backend(fixtures=responses_path(RECIPE))
        self.labels = load_labels(RECIPE)
        self.examples = load_inputs(RECIPE)
        self.split = {
            name: [e for e in self.examples if e.split == name and e.id in self.labels]
            for name in ("validation", "test")
        }

    def ask(self, example, name, question):
        state = helpers.build_state(example.fields)
        return self.backend.decide(state, {name: question})[name]

    def department(self, example):
        return self.ask(example, "department", helpers.build_department_question())

    def margin(self, min_coverage):
        validation = self.split["validation"]
        correct = [
            self.department(e).choice == helpers.department_of(self.labels[e.id])
            for e in validation
        ]
        confidence = [self.department(e).confidence for e in validation]
        return select_confidence_threshold(correct, confidence, min_coverage=min_coverage)

    def resolve(self, example, branch_margin):
        answer = self.department(example)
        topics = {
            d: self.ask(example, "topic", helpers.build_topic_question(d))
            for d in helpers.rank_real_departments(answer)[:2]
        }
        return helpers.resolve_path(example.id, answer, topics, branch_margin)


def test_there_are_three_real_departments():
    """The notebook and README say the first stage routes to one of three real departments."""
    assert len(helpers.REAL_DEPARTMENTS) == 3
    assert len(helpers.LEAVES_BY_DEPARTMENT) == 3
    _says(
        _notebook_prose(),
        "first to one of three departments",
        "which of the three real departments should handle it",
        "gives the three real departments 3, 3 and 2 topics",
        "(the three real departments plus the fallback: 4)",
    )
    _says(_readme(), "first to one of three departments")


def test_branching_carries_two_real_departments_forward():
    """The notebook and README say an unconfident department answer carries the top two real
    departments forward, one topic request each."""
    answer = ChoiceAnswer.from_probabilities(
        {d: 0.25 for d in helpers.DEPARTMENTS}, Provenance.synthetic()
    )
    ranked = helpers.rank_real_departments(answer)
    topics = {
        d: ChoiceAnswer.from_probabilities(
            {t: 1 / len(helpers.LEAVES_BY_DEPARTMENT[d]) for t in helpers.LEAVES_BY_DEPARTMENT[d]},
            Provenance.synthetic(),
        )
        for d in ranked
    }
    resolved = helpers.resolve_path("d", answer, topics, 1.0)
    assert resolved.branched
    assert resolved.requests - 1 == 2
    _says(
        _notebook_prose(),
        "Python carries the two highest-ranked real departments forward",
        "the top two when it is not",
        "Otherwise it carries the top two real departments forward",
    )
    _says(
        _readme(),
        "otherwise it carries the top two real departments forward",
        "a topic question for each of the two real departments",
    )


def test_no_document_resolves_in_fewer_than_two_requests():
    """The notebook says no document resolves in fewer than two requests."""
    run = _Run()
    margin = run.margin(0.65)
    requests = [run.resolve(e, margin).requests for e in run.examples]
    assert min(requests) == 2
    _says(_notebook_prose(), "so no document resolves in fewer than two requests")


def test_five_documents_have_unclassified_as_the_department_top_choice():
    """The notebook says five documents have a department answer whose top choice is already
    `unclassified`."""
    run = _Run()
    top_unclassified = [
        e.id for e in run.examples if run.department(e).choice == helpers.UNCLASSIFIED
    ]
    assert len(top_unclassified) == 5
    _says(_notebook_prose(), "including the documents (five of them here)")


def test_the_recipe_asks_three_questions():
    """The notebook says three questions are used at different stages: the stored responses
    answer exactly three distinct question names."""
    responses = json.loads((RECIPE / "fixtures" / "responses.json").read_text("utf-8"))
    names = {name for response in responses.values() for name in response["answers"]}
    assert len(names) == 3
    _says(_notebook_prose(), "Three questions, used at different stages")


def test_the_taxonomy_has_two_stages():
    """The notebook says the router has two stages: every real full path is a department and a
    topic."""
    real = [leaf for leaf in helpers.FLAT_LEAVES if leaf != helpers.UNCLASSIFIED]
    assert {len(leaf.split(".")) for leaf in real} == {2}
    _says(
        _notebook_prose(),
        "no cost advantage left for two stages to recover",
        "this recipe extends into two stages",
    )


def test_the_demo_department_answer_is_torn_between_two_real_departments():
    """The notebook says the demo document's department answer is torn between two real
    departments, with no option near a majority."""
    run = _Run()
    example = next(e for e in run.examples if e.id == "d01-branch-rescue")
    probabilities = run.department(example).probabilities
    top = max(probabilities.values())
    close = [d for d in helpers.REAL_DEPARTMENTS if top - probabilities[d] <= 0.05]
    assert len(close) == 2
    assert top < 0.5
    _says(_notebook_prose(), "torn between two real departments")


def test_there_are_two_demo_documents():
    """The notebook and README say there are two demo documents."""
    assert len([e for e in load_inputs(RECIPE) if e.split == "demo"]) == 2
    _says(_notebook_prose(), "it excludes the two `demo` documents")
    _says(_readme(), "and the two demo documents")


def test_every_document_makes_four_requests():
    """The README says the notebook makes four requests for each of its documents."""
    assert {len(e.replay_keys) for e in load_inputs(RECIPE)} == {4}
    _says(_readme(), "This notebook makes four requests for each of its documents")


def test_branching_and_flat_both_miss_the_same_two_test_documents():
    """The notebook says the branching policy and the flat baseline both miss exactly the same
    two test documents."""
    run = _Run()
    margin = run.margin(0.65)
    test = run.split["test"]
    branching = {e.id for e in test if run.resolve(e, margin).leaf != run.labels[e.id]}
    flat = {
        e.id
        for e in test
        if run.ask(e, "flat_topic", helpers.build_flat_question()).choice != run.labels[e.id]
    }
    assert branching == flat
    assert len(branching) == 2
    _says(_notebook_prose(), "both miss exactly the same two documents")


def test_branching_and_greedy_disagree_on_two_test_documents_that_a_higher_floor_drops():
    """The notebook says branching and greedy disagree on two test documents at the committed
    floor, and that raising the floor to 0.90 stops branching on exactly those two."""
    run = _Run()
    test = run.split["test"]
    committed = run.margin(0.65)
    raised = run.margin(0.90)
    disagree = {e.id for e in test if run.resolve(e, committed).leaf != run.resolve(e, 0.0).leaf}
    stopped = {
        e.id
        for e in test
        if run.resolve(e, committed).branched and not run.resolve(e, raised).branched
    }
    assert len(disagree) == 2
    assert stopped == disagree
    _says(
        _notebook_prose(),
        "(the two documents where the two disagreed at the committed floor)",
        "on exactly the two documents it stops exploring",
    )


def test_two_documents_per_split_are_rescued_by_the_second_ranked_department():
    """The README says four documents, two in each split, have a wrong top department whose
    second-ranked real department is the correct one, so that carrying both forward recovers
    the right answer."""
    run = _Run()
    margin = run.margin(0.65)
    per_split = {}
    for name, examples in run.split.items():
        rescued = []
        for e in examples:
            answer = run.department(e)
            gold = run.labels[e.id]
            if (
                answer.choice != helpers.department_of(gold)
                and helpers.rank_real_departments(answer)[1] == helpers.department_of(gold)
                and run.resolve(e, margin).leaf == gold
                and run.resolve(e, 0.0).leaf != gold
            ):
                rescued.append(e.id)
        per_split[name] = len(rescued)
    assert per_split == {"validation": 2, "test": 2}
    assert sum(per_split.values()) == 4
    _says(_readme(), "four (two in each split) are cases where the department answer's own top")
