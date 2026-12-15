"""Quantities the notebook and README state in words, each re-derived from the committed helpers
and fixtures and pinned to the number the prose states, with the prose checked to still state it.

The expected numbers are literals typed from the prose, not computed by the code under test."""

import json
from pathlib import Path

from jev_cookbook import ReplayBackend, load_helpers
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path, select_split

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _prose(text):
    return " ".join(text.split())


def notebook_prose():
    cells = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))["cells"]
    return _prose(" ".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown"))


def readme_prose():
    return _prose((RECIPE / "README.md").read_text(encoding="utf-8"))


def demo_state():
    demo = select_split(load_inputs(RECIPE), "demo")[0]
    return helpers.request_data(demo.fields, RECIPE)[0]


def test_each_request_asks_three_questions_two_of_them_nouls():
    """Notebook and README: two Noul questions and one Box, three questions in one request."""
    questions = helpers.build_questions(demo_state())
    assert len(questions) == 3
    assert len(helpers.NOUL_NAMES) == 2
    assert [name for name, q in questions.items() if q.to_dict()["type"] == "noul"] == list(
        helpers.NOUL_NAMES
    )
    prose = notebook_prose()
    assert "We ask two [Noul]" in prose
    assert "asks three independent questions together: two `Noul` statements" in prose
    assert "returns the two Noul answers and the Box together" in prose
    assert "carries the two Noul questions and the Box" in prose
    assert "Read the two Noul reports as separate binary judgments" in prose
    assert "One request asks those two questions and a `Box`" in readme_prose()


def test_two_regions_fit_the_description_on_each_duplicate_form():
    """Notebook and README: a duplicate form has two regions that fit, labelled as not unique."""
    labels = load_labels(RECIPE)
    duplicates = [e for e in load_inputs(RECIPE) if e.id in labels and not labels[e.id]["unique"]]
    present_duplicates = [e for e in duplicates if labels[e.id]["target"]["present"]]
    assert present_duplicates
    assert all(len(labels[e.id]["boxes"]) == 2 for e in present_duplicates)
    prose = notebook_prose()
    assert "When two regions fit the description (two Approver lines both signed" in prose
    assert "a review where two regions fit the description" in prose
    assert "two marks that both fit the description" in readme_prose()


def test_the_template_baseline_has_zero_reviews_and_zero_correct_absences():
    """Notebook: review and correct absence are zero for the form-template baseline."""
    labels = load_labels(RECIPE)
    test = select_split(load_inputs(RECIPE), "test")
    outcomes = {e.id: helpers.baseline(e.fields, (384, 512)) for e in test}
    report, summary = helpers.summarize(test, outcomes, labels)
    assert summary["reviewed"] == 0
    assert report.correct_absents == 0
    assert "Coverage is full, review and correct absence are zero" in notebook_prose()


def test_the_validation_ablation_zeros_the_notebook_explains():
    """Notebook: the uniqueness gate's no-side zero and its yes-side zero in this sample."""
    examples = load_inputs(RECIPE)
    validation = select_split(examples, "validation")
    backend = ReplayBackend.from_json(responses_path(RECIPE))
    observations = {e.id: helpers.observe(backend, e.fields, RECIPE) for e in validation}
    policy = helpers.select_policy(validation, observations, load_labels(RECIPE))
    ablation = helpers.measure_noul_gates(validation, observations, policy)
    assert ablation["unique"][0][0] == 0 and ablation["unique"][1][0] == 0
    assert ablation["present"][0][0] == 0
    assert "Its no-side zero depends on the sample" in notebook_prose()
