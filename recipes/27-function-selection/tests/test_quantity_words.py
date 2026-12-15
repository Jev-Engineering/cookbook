"""Quantities the notebook and README state in words about this recipe's committed data and
structure, each re-derived from the fixtures, helpers or constants and checked against a
literal number, with the sentence that states it checked to still say so."""

import json
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _notebook_markdown():
    cells = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))["cells"]
    return "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")


def _readme():
    return (RECIPE / "README.md").read_text("utf-8")


def _assert_phrases(notebook=(), readme=()):
    markdown = _notebook_markdown()
    for phrase in notebook:
        assert phrase in markdown, f"the notebook no longer says {phrase!r}"
    text = _readme()
    for phrase in readme:
        assert phrase in text, f"the README no longer says {phrase!r}"


def test_the_catalog_has_six_functions():
    """The notebook and README say the preapproved catalog holds six functions."""
    assert len(helpers.FUNCTIONS) == 6
    assert helpers.NO_FUNCTION not in helpers.FUNCTIONS
    _assert_phrases(
        notebook=(
            "picks exactly one of six preapproved functions",
            "in `helpers.FUNCTIONS` — six fabricated functions",
        ),
        readme=("a preapproved catalog of six",),
    )


def test_every_request_is_offered_seven_options():
    """Six functions plus `no_function`: seven options, offered for every request in the
    fixtures (in a per-request order)."""
    assert len(helpers.OPTION_NAMES) == 7
    for example in load_inputs(RECIPE):
        order = helpers.option_order_for(example.id)
        assert len(order) == 7, example.id
        assert len(helpers.build_questions(order)["function"].criteria) == 7, example.id
    _assert_phrases(
        notebook=(
            "seven options for every request",
            "The order the seven options are listed in",
            "an even share of the seven",
        )
    )


def test_the_fixtures_hold_two_demo_examples():
    """The evaluation excludes the two `demo` examples shown earlier."""
    demo = [e for e in load_inputs(RECIPE) if e.split == "demo"]
    assert len(demo) == 2
    _assert_phrases(notebook=("it excludes the two `demo` examples shown earlier",))


def test_the_confidently_wrong_request_names_two_actions():
    """`t14` names two actions, a contact lookup and an email: its supplied arguments are
    accepted by exactly two catalog functions' own schemas, `lookup_contact` and
    `send_email`."""
    example = next(e for e in load_inputs(RECIPE) if e.id == "t14")
    arguments = helpers.extract_arguments(example.fields["request"])
    accepting = [
        name for name in helpers.FUNCTIONS if not helpers.validate_arguments(name, arguments)
    ]
    assert len(accepting) == 2
    assert sorted(accepting) == ["lookup_contact", "send_email"]
    _assert_phrases(notebook=("The request names two actions — look up a contact",))


def test_one_test_request_is_confidently_wrong():
    """On `test`, one request (`t14`) gets a wrong function at or above the confidence gate
    frozen on `validation`."""
    backend = get_backend(fixtures=responses_path(RECIPE))
    labels = load_labels(RECIPE)
    examples = load_inputs(RECIPE)

    def decide(example):
        questions = helpers.build_questions(helpers.option_order_for(example.id))
        return backend.decide(helpers.build_state(example.fields), questions)["function"]

    validation = [e for e in examples if e.split == "validation"]
    answers = {e.id: decide(e) for e in validation}
    gate = select_confidence_threshold(
        [answers[e.id].choice == labels[e.id] for e in validation],
        [answers[e.id].confidence for e in validation],
        target_accuracy=1.0,
    )
    wrong_and_confident = [
        e.id
        for e in examples
        if e.split == "test" and decide(e).choice != labels[e.id] and decide(e).confidence >= gate
    ]
    assert wrong_and_confident == ["t14"]
    _assert_phrases(
        notebook=(
            "one request Jev confidently answers with the wrong function",
            "the pipeline's one answered `test` mistake",
        )
    )
