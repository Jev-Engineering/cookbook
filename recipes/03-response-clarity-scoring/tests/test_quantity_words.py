"""Pins the quantities recipe 03's notebook and README state in words.

Each test re-derives one quantity from the committed fixtures, helpers or stored answers, checks
it against a number written here by hand, and checks that the prose still states that number in
the same words, so neither side can drift without a failing test.
"""

import json
from pathlib import Path

from jev_cookbook import Provenance, ScoreAnswer, get_backend, load_helpers
from jev_cookbook.fixtures import load_inputs, responses_path

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)
EXAMPLES = {e.id: e for e in load_inputs(RECIPE)}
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


def stored_answer(example_id):
    example = EXAMPLES[example_id]
    return BACKEND.decide(helpers.build_state(example.fields), QUESTIONS)["clarity"]


def test_the_rubric_has_four_levels():
    """The notebook says Python builds the four levels and the tests cover every one of the
    four levels."""
    assert len(helpers.CLARITY_LEVELS) == 4
    assert len(QUESTIONS["clarity"].criteria) == 4
    assert "Python builds the four levels from CLARITY_LEVELS" in NOTEBOOK
    assert "a low-confidence answer at every one of the four levels" in NOTEBOOK


def test_classify_has_three_outcomes():
    """The notebook says the four shown answers show all three outcomes the rule can produce."""
    outcomes = set()
    for probabilities in (
        [0.97, 0.01, 0.01, 0.01],
        [0.01, 0.01, 0.01, 0.97],
        [0.25, 0.25, 0.25, 0.25],
    ):
        answer = ScoreAnswer.from_probabilities(
            probabilities, list(helpers.CLARITY_LEVELS), Provenance.synthetic()
        )
        outcomes.add(helpers.classify("x", answer, 0.5).outcome)
    assert outcomes == {helpers.NEEDS_EDIT, helpers.ACCEPTED, helpers.REVIEW}
    assert len(outcomes) == 3
    assert "shows all three outcomes the rule can produce" in NOTEBOOK


def test_the_contradiction_response_has_two_sentences():
    """The notebook says t14-contradiction's two sentences each point back to "the above"."""
    text = EXAMPLES["t14-contradiction"].fields["response"]
    sentences = [s for s in text.split(". ") if s]
    assert len(sentences) == 2
    assert all("the above" in s for s in sentences)
    assert "its two sentences each point back" in NOTEBOOK


def test_the_spread_answer_peaks_on_two_adjacent_levels():
    """The notebook says t11-needs-work's probability is spread across two adjacent levels: its
    two most likely levels sit next to each other and hold most of the probability."""
    probabilities = {int(k): v for k, v in stored_answer("t11-needs-work").probabilities.items()}
    top_two = sorted(probabilities, key=probabilities.get, reverse=True)[:2]
    assert sorted(top_two) == [1, 2]
    assert abs(top_two[0] - top_two[1]) == 1
    assert probabilities[1] + probabilities[2] > 0.5
    assert "spread across two adjacent levels" in NOTEBOOK
