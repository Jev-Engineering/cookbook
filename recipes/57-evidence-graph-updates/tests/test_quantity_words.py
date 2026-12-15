"""Quantities the notebook and README state in words, each re-derived from the committed fixtures
and helpers and pinned to the number the prose states, with the prose checked to still state it.

The expected numbers are literals typed from the prose, not computed by the code under test."""

import json
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.evaluation import evaluate_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path, select_split
from jev_cookbook.simulation import Budget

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


def _frozen_run():
    """The notebook's sequence: freeze both stages on validation, then ask both requests on test."""
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    backend = get_backend(fixtures=responses_path(RECIPE))
    budget = Budget(requests=2 * len(examples))
    val = select_split(examples, "validation")
    val_first = helpers.ask_first(backend, budget, val)
    stage_one = helpers.freeze_stage_one(
        [val_first[e.id] for e in val], [labels[e.id] for e in val]
    )
    val_second = helpers.ask_second(backend, budget, val, val_first, stage_one)
    val_reached = helpers.reached_second(val, val_first, val_second, labels)
    settings = helpers.freeze_stage_two(
        stage_one, [val_second[e.id] for e in val_reached], [labels[e.id] for e in val_reached]
    )
    test = select_split(examples, "test")
    test_first = helpers.ask_first(backend, budget, test)
    test_second = helpers.ask_second(backend, budget, test, test_first, settings)
    return labels, settings, (val, val_first, val_second), (test, test_first, test_second)


def _point(labels, name, rows, answers, threshold):
    return evaluate_threshold(
        [labels[e.id][name] for e in rows], [answers[e.id][name].noul for e in rows], threshold
    )


def test_a_proposal_that_passes_request_one_takes_two_requests():
    """The notebook and README say Jev answers in two requests, with two states per proposal."""
    examples = load_inputs(RECIPE)
    d01 = next(e for e in examples if e.id == "d01")
    backend = get_backend(fixtures=responses_path(RECIPE))
    budget = Budget(requests=10)
    first = helpers.ask_first(backend, budget, [d01])
    settings = helpers.Settings(gate=0.0, conflict=1.0, supported=0.5, ended=0.5)
    second = helpers.ask_second(backend, budget, [d01], first, settings)
    assert second["d01"] is not None
    assert budget.used("requests") == 2
    states = [
        helpers.build_first_state(d01.fields),
        helpers.build_second_state(d01.fields, first["d01"]["entity"].choice),
    ]
    assert len(states) == 2 and states[0] != states[1]
    assert "in two requests" in notebook_prose()
    assert "Python builds two states for one proposal, one per request" in notebook_prose()
    assert "in two requests" in readme_prose()


def test_two_validation_scores_reach_one_without_being_forced():
    """The notebook says two more validation numbers (the conflict and supported F1) reach 1.0000
    without being forced, and that the ended threshold cannot separate its rows."""
    labels, settings, (val, first, second), _test = _frozen_run()
    checked = helpers.conflict_rows(val, first, settings.gate)
    reached = helpers.reached_second(val, first, second, labels)
    f1 = {
        "conflict": _point(labels, "conflict", checked, first, settings.conflict).f1,
        "supported": _point(labels, "supported", reached, second, settings.supported).f1,
        "ended": _point(labels, "ended", reached, second, settings.ended).f1,
    }
    assert sum(value == 1.0 for value in f1.values()) == 2
    assert f1["ended"] < 1.0
    assert "Two more `validation` numbers reach 1.0000 without being forced" in notebook_prose()


def test_four_test_scores_sit_at_one_all_three_ended_scores_among_them():
    """The notebook says four test numbers sit at 1.0000: the conflict precision and all three
    ended scores (precision, recall and F1)."""
    labels, settings, _val, (test, first, second) = _frozen_run()
    checked = helpers.conflict_rows(test, first, settings.gate)
    asked = helpers.reached_second(test, first, second, labels)
    points = {
        "conflict": _point(labels, "conflict", checked, first, settings.conflict),
        "supported": _point(labels, "supported", asked, second, settings.supported),
        "ended": _point(labels, "ended", asked, second, settings.ended),
    }
    scores = {
        (name, metric): getattr(point, metric)
        for name, point in points.items()
        for metric in ("precision", "recall", "f1")
    }
    at_one = sorted(key for key, value in scores.items() if value == 1.0)
    assert len(at_one) == 4
    assert [metric for name, metric in at_one if name == "ended"] == ["f1", "precision", "recall"]
    assert ("conflict", "precision") in at_one
    prose = notebook_prose()
    assert "Four `test` numbers below sit at 1.0000 without being forced" in prose
    assert "all three `ended` scores" in prose
