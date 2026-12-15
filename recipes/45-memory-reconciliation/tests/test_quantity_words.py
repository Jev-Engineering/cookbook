"""Pins the quantities recipe 45's prose writes as words.

Each test re-derives one quantity from the committed fixtures or helpers, compares it with a
literal written by hand, and checks that the notebook or README prose still states it, so a
fixture or helper edit that changes the count fails here instead of leaving the prose wrong.
"""

import json
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _squash(text: str) -> str:
    return " ".join(text.split())


def notebook_prose() -> str:
    """Every markdown cell of the notebook, joined, with runs of whitespace collapsed."""
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "markdown"]
    return _squash("\n".join(cells))


def readme_prose() -> str:
    return _squash((RECIPE / "README.md").read_text(encoding="utf-8"))


def _assert_phrases(prose: str, phrases: list[str]) -> None:
    missing = [phrase for phrase in phrases if phrase not in prose]
    assert not missing, f"no longer stated: {missing}"


def _answers() -> dict:
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    return {
        e.id: backend.decide(helpers.build_state(e.fields), questions)["relationship"]
        for e in load_inputs(RECIPE)
    }


def test_the_relationship_catalog_has_four_options():
    """The prose says the fallback is gated like the other three options, and the README's
    confusion matrix is among the four outcomes."""
    assert len(helpers.RECONCILE_OPTIONS) == 4
    assert len(helpers.build_questions()["relationship"].criteria) == 4
    others = [o for o in helpers.RECONCILE_OPTIONS if o != helpers.UNRELATED]
    assert len(others) == 3
    assert "exactly like the other three" in notebook_prose()
    assert "a confusion matrix among the four outcomes" in readme_prose()


def test_the_demo_examples_walk_through_two_stateful_hard_cases():
    """The prose says the demo examples walk through two stateful hard cases."""
    cases = {e.id.split("-")[1] for e in load_inputs(RECIPE) if e.split == "demo"}
    assert len(cases) == 2
    _assert_phrases(
        notebook_prose(),
        [
            "walk through the two stateful hard cases",
            "the two hard-case walkthroughs above",
            "for the two hard-case walkthroughs",
        ],
    )
    _assert_phrases(
        readme_prose(),
        [
            "walks through two stateful hard cases",
            "the two stateful hard-case walkthroughs",
        ],
    )


def test_the_mutual_case_is_two_corrections_run_in_two_orders():
    """The prose says two statements each read as a correction of the other, run in each of the
    two possible orders, so each run applies two confident superseding answers."""
    examples = load_inputs(RECIPE)
    mutual = [e for e in examples if e.id.startswith("demo-mutual-")]
    statements = {e.fields["new_statement"] for e in mutual}
    assert len(statements) == 2
    orders = [e for e in mutual if e.id.endswith("-vs-base")]
    assert len(orders) == 2
    labels = load_labels(RECIPE)
    answers = _answers()
    validation = [e for e in examples if e.split == "validation"]
    threshold = select_confidence_threshold(
        [answers[e.id].choice == labels[e.id] for e in validation],
        [answers[e.id].confidence for e in validation],
        min_coverage=0.75,
    )
    for first in orders:
        letter = first.id.split("-")[2]  # "a" or "b": which statement arrives first
        other = "b" if letter == "a" else "a"
        run = [answers[first.id], answers[f"demo-mutual-{other}-vs-after-{letter}"]]
        confident_supersedes = [
            a for a in run if a.choice == helpers.SUPERSEDING and a.confidence >= threshold
        ]
        assert len(confident_supersedes) == 2
    _assert_phrases(
        notebook_prose(),
        [
            "and two statements that each look like a clean correction",
            "A harder case: two statements that each look like a correction",
            "The two statements below both read",
            "in each of the two possible orders",
            "Both runs apply two confident, acknowledged",
            "chaining two mutually-exclusive corrections",
            'notices two "superseding" writes',
        ],
    )
    assert "two statements that each read as a clean correction" in readme_prose()


def test_three_zero_request_baselines_two_of_them_constant():
    """The prose says there are three zero-request baselines, two of them constant
    predictions, so their two numbers are one floor rather than two comparisons."""
    names = sorted(name for name in dir(helpers) if name.endswith("_baseline"))
    assert len(names) == 3
    labels = load_labels(RECIPE)
    test = [e for e in load_inputs(RECIPE) if e.split == "test"]
    gold = [labels[e.id] for e in test]
    predictions = {
        "majority_class_baseline": [helpers.majority_class_baseline(gold)] * len(test),
        "always_unrelated_baseline": [helpers.always_unrelated_baseline(e.fields) for e in test],
        "keyword_overlap_baseline": [helpers.keyword_overlap_baseline(e.fields) for e in test],
    }
    assert sorted(predictions) == names
    constant = [name for name, predicted in predictions.items() if len(set(predicted)) == 1]
    assert len(constant) == 2
    _assert_phrases(
        notebook_prose(),
        [
            "so these two numbers are one structural floor",
            "reported twice, not two independent comparisons",
        ],
    )
    _assert_phrases(
        readme_prose(),
        [
            "and three zero-request baselines",
            "Two are constant predictions",
            "a structural floor, not two independent comparisons",
        ],
    )
