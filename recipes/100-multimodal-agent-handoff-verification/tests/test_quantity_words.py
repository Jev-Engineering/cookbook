"""Quantities the notebook and README state in words, each re-derived from the committed fixtures,
helpers and generator and pinned to the number the prose states, with the prose checked to still
state it.

The expected numbers are literals typed from the prose, not computed by the code under test."""

import importlib.util
import json
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.fixtures import load_inputs, load_labels

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _prose(text):
    return " ".join(text.split())


def notebook_prose():
    cells = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))["cells"]
    return _prose(" ".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown"))


def readme_prose():
    return _prose((RECIPE / "README.md").read_text(encoding="utf-8"))


def builder():
    spec = importlib.util.spec_from_file_location("recipe100_words", RECIPE / "build_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_one_request_asks_one_choice_and_three_propositions_about_four_inputs():
    questions = helpers.build_questions()
    assert len(questions) == 4
    assert len(helpers.CLAIMS) == 3
    assert [q.type for q in questions.values()].count("choice") == 1
    state, _questions, _assets = helpers.build_request(load_inputs(RECIPE)[0].fields, RECIPE)
    assert len(state) == 4
    assert len(builder().STEPS) == 3
    prose = notebook_prose()
    for sentence in (
        "Three `Noul` propositions check",
        "one 480 × 360 image and four questions",
        "The model sees four things",
        "The three claim checks",
        "so all four share one request",
        "and all three claims true",
        "three claim labels",
        "three per report",
        "the three claims vary independently",
        "one three-step export",
        "The four judgments are dependent evidence",
    ):
        assert sentence in prose, sentence
    readme = readme_prose()
    for sentence in (
        "One request asks four independent questions",
        "and three `Noul` propositions check",
        "The three claims vary independently",
        "one `Choice`, three `Noul` propositions and one image copy",
    ):
        assert sentence in readme, sentence


def test_split_sizes_truth_combinations_and_demonstrations():
    examples, labels = load_inputs(RECIPE), load_labels(RECIPE)
    splits = [e.split for e in examples]
    assert (splits.count("validation"), splits.count("test"), splits.count("demo")) == (13, 16, 2)
    assert len(list((RECIPE / "assets").glob("*.png"))) == 31
    for split in ("validation", "test"):
        combinations = {
            tuple(labels[e.id]["claims"][name] for name in helpers.CLAIMS)
            for e in examples
            if e.split == split
        }
        assert len(combinations) == 8
    prose = notebook_prose()
    assert "runs the two demonstrations" in prose
    assert "The two demonstrations never enter aggregate metrics" in prose
    assert "all 8 combinations are admitted" in prose
    readme = readme_prose()
    assert "13 validation reports, 16 held-out test reports and two unscored demonstrations" in (
        readme
    )
    assert "both scored splits hold all 8 truth combinations" in readme
    assert "The 31 PNGs are 480 × 360 drawings" in readme
    assert "13 validation reports and 16 test reports are scored; the 2 demonstrations" in readme


def test_two_outcomes_two_thresholds_and_two_call_sites():
    examples, labels = load_inputs(RECIPE), load_labels(RECIPE)
    assert {labels[e.id]["outcome"] for e in examples if e.id in labels} == {
        helpers.HANDOFF,
        helpers.REVIEW,
    }
    backend = get_backend(fixtures=RECIPE / "fixtures" / "responses.json")
    validation = [e for e in examples if e.split == "validation"]
    results = {}
    for e in validation:
        state, questions, assets = helpers.build_request(e.fields, RECIPE)
        results[e.id] = backend.decide(state, questions, assets=assets)
    assert len(helpers.select_thresholds(validation, labels, results)) == 2
    sites = json.loads((RECIPE / "side_effects.json").read_text())["sites"]
    assert sites == {"helpers.dispatch": 2}
    prose = notebook_prose()
    assert "Python owns two outcomes" in prose
    assert "Two thresholds are chosen" in prose
    readme = readme_prose()
    assert "adds the two frozen confidence gates" in readme
    assert "declares the two notebook call sites" in readme
    assert "Two thresholds are chosen on validation" in readme
