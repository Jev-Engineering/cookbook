"""Quantities the notebook and README state in words about this recipe's own data, each pinned
to the committed fixtures, helpers or constants it counts, and to the sentence that states it."""

import json
from pathlib import Path

from jev_cookbook import ChoiceAnswer, Provenance, get_backend, load_helpers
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


def test_the_question_has_four_queues():
    """The notebook says Jev names exactly one of four queues."""
    options = helpers.build_questions()["queue"].criteria
    assert len(options) == 4
    _says(_notebook_prose(), "names exactly one of four queues")


def test_three_of_the_queues_are_real_queues():
    """The notebook and README say three of the options are real queues Python may route to."""
    assert len(helpers.REAL_QUEUES) == 3
    assert set(helpers.REAL_QUEUES) < set(helpers.OPTIONS)
    _says(
        _notebook_prose(),
        "the three queues it is willing to route to automatically",
        "one of the three real queues (`helpers.REAL_QUEUES`)",
    )
    _says(_readme(), "one of three real queues")


def test_two_pairs_of_options_name_their_neighbour():
    """The notebook says two pairs of options each say, in their own description, what belongs
    to the neighbouring option instead."""
    criteria = helpers.build_questions()["queue"].criteria
    pairs = set()
    for name, description in criteria.items():
        for other in criteria:
            if other != name and f"belongs to {other} instead" in description:
                pairs.add(frozenset((name, other)))
    assert len(pairs) == 2
    _says(_notebook_prose(), "The two pairs of options that are easiest to confuse")


def test_route_ticket_has_two_review_branches():
    """The notebook says `route_ticket` has two branches that send a ticket to review."""
    reasons = set()
    for label in helpers.OPTIONS:
        for top in (0.26, 0.5, 0.97):
            others = [o for o in helpers.OPTIONS if o != label]
            rest = (1.0 - top) / len(others)
            answer = ChoiceAnswer.from_probabilities(
                {label: top, **{o: rest for o in others}}, Provenance.synthetic()
            )
            routing = helpers.route_ticket("T", answer, 0.7)
            if routing.outcome == helpers.REVIEW:
                reasons.add(routing.reason)
    assert len(reasons) == 2
    _says(_notebook_prose(), "It has two branches")


def test_the_raw_choice_gets_two_test_tickets_wrong():
    """The notebook says a per-question accuracy cannot tell the two test mistakes apart."""
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    labels = load_labels(RECIPE)
    test = [e for e in load_inputs(RECIPE) if e.split == "test" and e.id in labels]
    wrong = [
        e.id
        for e in test
        if backend.decide(helpers.build_state(e.fields), questions)["queue"].choice != labels[e.id]
    ]
    assert len(wrong) == 2
    _says(_notebook_prose(), "cannot tell these two mistakes apart")


def test_there_are_two_demo_tickets():
    """The notebook and README say there are two demo tickets."""
    demo = [e for e in load_inputs(RECIPE) if e.split == "demo"]
    assert len(demo) == 2
    _says(_notebook_prose(), "it excludes the two `demo` tickets")
    _says(_readme(), "the two demo tickets shown")
