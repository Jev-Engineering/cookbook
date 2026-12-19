"""Quantities the notebook and README state in words, each re-derived from the committed fixtures,
helpers and image manifest and pinned to the number the prose states, with the prose checked to
still state it. The Next steps exercise's counterfactual numbers are re-derived here too, through
the same helpers the notebook calls.

The expected numbers are literals typed from the prose, not computed by the code under test."""

import json
from pathlib import Path

import pytest

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.evaluation import evaluate_outcomes
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path
from jev_cookbook.vision import image_request_profile

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _prose(text: str) -> str:
    return " ".join(text.split())


def notebook_prose() -> str:
    """Every markdown cell of the notebook, joined, with whitespace collapsed."""
    cells = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))["cells"]
    return _prose(" ".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown"))


def readme_prose() -> str:
    return _prose((RECIPE / "README.md").read_text(encoding="utf-8"))


def test_the_legend_lists_five_states():
    assert len(helpers.STATES) == 5
    prose = notebook_prose()
    assert "options are the five states this use case names" in prose
    assert "the fixed list of the five states this use case names" in prose
    assert "the five listed states, then `unknown`" in prose
    assert "question over the five states this use case names" in readme_prose()


def test_two_listed_states_differ_only_in_fill_and_border():
    differing = [
        (a, b)
        for i, a in enumerate(helpers.STATES)
        for b in helpers.STATES[i + 1 :]
        if {k for k in helpers.STYLES[a] if helpers.STYLES[a][k] != helpers.STYLES[b][k]}
        <= {"fill", "border", "width"}
    ]
    assert differing == [("active", "hovered")]
    prose = notebook_prose()
    assert "Two of the states, `hovered` and `active`, differ only in their fill" in prose
    assert "**Two states that differ only in colour and border**" in prose


def test_the_legend_draws_three_states_it_does_not_list():
    assert len(helpers.UNLISTED) == 3
    assert "The legend also draws three states it does not list" in notebook_prose()


def test_each_request_carries_six_copies_of_six_images_five_of_them_examples():
    questions = helpers.build_questions()
    example = load_inputs(RECIPE)[0]
    state, assets = helpers.build_request(example.fields)
    profile = image_request_profile(state, questions, assets)
    assert (profile.copies, profile.distinct_assets) == (6, 6)
    assert len(helpers.example_assets()) == 5
    prose = notebook_prose()
    assert "the five examples that the question's criteria use" in prose
    assert "one copy of each of the five examples (in the criteria): six copies of six" in prose
    readme = readme_prose()
    assert "Each request carries six image copies of six distinct images" in readme
    assert "the five example images once each" in readme
    assert "five example images, one per listed state, and 31 cropped components" in readme
    assert "36 different image files, five examples and 31 components" in readme


def test_the_fixtures_hold_three_kinds_of_hard_case():
    labels = load_labels(RECIPE)
    kinds = set()
    for example in load_inputs(RECIPE):
        if example.split == "demo":
            continue
        if labels[example.id] == helpers.UNKNOWN:
            kinds.add("unlisted state")
        if labels[example.id] in ("hovered", "active"):
            kinds.add("hovered against active")
        if example.fields["condition"] == "tight":
            kinds.add("little context")
    assert len(kinds) == 3
    assert "The fixture labels illustrate three kinds of hard case" in notebook_prose()
    assert "The fixtures hold three hard cases" in readme_prose()


def test_the_next_steps_exercise_moves_the_numbers_it_quotes():
    """Changing target_accuracy from 1.0 to 0.8 lowers the threshold to 0.4133 and raises test
    coverage from 0.6250 to 0.8125 and risk from 0.1000 to 0.1538, delivering t03, t14 and t11."""
    backend = get_backend(fixtures=responses_path(RECIPE), images=True)
    questions = helpers.build_questions()
    labels = load_labels(RECIPE)

    def answers(split):
        found = []
        for example in load_inputs(RECIPE):
            if example.split == split:
                state, assets = helpers.build_request(example.fields)
                found.append((example, backend.decide(state, questions, assets=assets)["state"]))
        return found

    validation, test = answers("validation"), answers("test")
    results = {}
    for target in (1.0, 0.8):
        threshold, _ = helpers.choose_threshold(
            [a for _, a in validation],
            [labels[e.id] for e, _ in validation],
            target_accuracy=target,
        )
        outcomes = [(e, helpers.decide_state(e.id, a, threshold)) for e, a in test]
        report = evaluate_outcomes(
            [o.kind == helpers.ANSWERED for _, o in outcomes],
            [o.label == labels[e.id] for e, o in outcomes],
        )
        delivered = {e.id for e, o in outcomes if o.kind == helpers.ANSWERED}
        results[target] = (threshold, report, delivered)
    strict, loose = results[1.0], results[0.8]
    assert loose[0] == pytest.approx(0.4133, abs=5e-5)
    assert (round(strict[1].coverage, 4), round(loose[1].coverage, 4)) == (0.625, 0.8125)
    assert (round(strict[1].risk, 4), round(loose[1].risk, 4)) == (0.1, 0.1538)
    assert loose[2] - strict[2] == {"t03", "t14", "t11"}
    prose = notebook_prose()
    assert "The threshold drops to 0.4133" in prose
    assert "coverage rises from 0.6250 to 0.8125 and risk from 0.1000 to 0.1538" in prose
    assert "`t03`, `t14` and the `focused` button `t11` read as `active`" in prose
