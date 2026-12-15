"""Quantities the notebook and README state in words, each re-derived from the committed fixtures,
helpers and request builder and pinned to the number the prose states, with the prose checked to
still state it (CONTRIBUTING section 6).

The expected numbers are literals typed from the prose, not computed by the code under test."""

import dataclasses
import json
from collections import Counter
from pathlib import Path

from jev_cookbook import Noul, get_backend, load_helpers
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


def test_there_are_three_propositions_one_question_each():
    """The notebook and README say Python asks three independent propositions, three questions
    about every asset, all in one request, and that a finding names three bounded deviations."""
    assert len(helpers.PROPOSITIONS) == 3
    assert len(helpers.STATEMENTS) == 3
    assert len(helpers.build_questions()) == 3
    example = next(iter(load_inputs(RECIPE)))
    _state, questions, _assets = helpers.build_request(example.fields)
    assert len(questions) == 3
    notebook = notebook_prose()
    assert "Python asks three independent `Noul` propositions about every asset" in notebook
    assert "There are three questions about every asset" in notebook
    assert "none of the three bounded deviations was read with confidence" in notebook
    readme = readme_prose()
    assert "using three bounded `Noul` propositions" in readme
    assert "All three questions go in one request per asset" in readme
    assert "none of the three bounded deviations was read with confidence" in readme


def test_every_request_carries_four_copies_of_two_distinct_images():
    """The notebook and README say each request carries four image copies of two distinct images,
    that the reference in the state instead would give two copies a request, and that keeping it
    in the questions costs two more copies of the reference per request."""
    for example in load_inputs(RECIPE):
        state, questions, assets = helpers.build_request(example.fields)
        profile = image_request_profile(state, questions, assets=assets)
        assert (profile.copies, profile.distinct_assets) == (4, 2), example.id
        reference = next(ref for ref in assets if ref != state["displayed"])
        words_only = {
            name: Noul(instructions=q.instructions.replace(reference, "the `reference` image"))
            for name, q in questions.items()
        }
        moved = image_request_profile({**state, "reference": reference}, words_only, assets=assets)
        assert moved.copies == 2, example.id
        assert profile.copies - moved.copies == 2, example.id
    notebook = notebook_prose()
    assert "so each request carries four image copies of two distinct images" in notebook
    assert "would send it once, for two copies a request" in notebook
    assert "two more copies of the reference per request" in notebook
    readme = readme_prose()
    assert "Each request carries four image copies of two distinct images" in readme
    assert "would send it once, for two copies a request" in readme


def test_the_fixtures_cover_all_eight_truth_combinations():
    """The notebook says the fixtures cover every one of the eight truth combinations."""
    labels = load_labels(RECIPE)
    for split in ("validation", "test"):
        rows = [labels[e.id] for e in load_inputs(RECIPE) if e.split == split]
        assert len(Counter(helpers.truth_combination(r) for r in rows)) == 8, split
    assert "every one of the eight truth combinations" in notebook_prose()


def test_two_settings_are_frozen_on_validation():
    """The README says Python owns the two settings frozen on validation: a business threshold
    per proposition and one confidence gate."""
    assert [f.name for f in dataclasses.fields(helpers.Policy)] == ["thresholds", "gate"]
    assert "and the two settings frozen on" in readme_prose()


def test_the_gate_sends_two_right_findings_to_review_on_test():
    """The notebook says the price of the gate on test is two right findings sent to review."""
    backend = get_backend(fixtures=responses_path(RECIPE), images=True)
    labels = load_labels(RECIPE)

    def run(split):
        chosen = [e for e in load_inputs(RECIPE) if e.split == split]
        results = []
        for example in chosen:
            state, questions, assets = helpers.build_request(example.fields)
            results.append(backend.decide(state, questions, assets=assets))
        return chosen, results, [labels[e.id] for e in chosen]

    _v, v_results, v_golds = run("validation")
    thresholds = helpers.choose_thresholds(v_results, v_golds)
    gate, _n = helpers.choose_gate(v_results, v_golds, thresholds, target_accuracy=1.0)
    gated, ungated = helpers.Policy(thresholds, gate), helpers.Policy(thresholds, 0.0)
    chosen, results, golds = run("test")
    right_but_reviewed = [
        e.id
        for e, r, g in zip(chosen, results, golds, strict=True)
        if helpers.decide(e.fields["asset"], r, gated).kind == helpers.REVIEW
        and helpers.finding_is_right(helpers.decide(e.fields["asset"], r, ungated), g)
    ]
    assert right_but_reviewed == ["t05", "t12"]
    assert len(right_but_reviewed) == 2
    assert "the price of that is two right findings sent to review" in notebook_prose()
