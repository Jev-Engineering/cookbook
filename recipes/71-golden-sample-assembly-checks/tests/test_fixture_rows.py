"""The fixture builder checks its own rows: bad answer weights, an unknown fault or condition, a
query that is a reference image and two rows that draw one picture all fail before any file is
written, and the stored answers carry the question's own criteria as their legend."""

import importlib.util
from pathlib import Path

import pytest

from jev_cookbook import Provenance
from jev_cookbook.fixtures import load_responses

RECIPE = Path(__file__).resolve().parent.parent
SCRIPT = RECIPE / "build_fixtures.py"


def load_module_at(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GOOD = ("x1", "test", "A-9", (), 0, "bench", 1, (1, 2, 7, 90))


@pytest.mark.parametrize(
    "weights",
    [
        (1, 2, 97),  # three weights for four levels
        (0, 2, 8, 90),  # a zero weight
        (1, 2, 7.5, 89.5),  # a fractional weight
        (1, 2, 7, 80),  # adds up to 90
    ],
)
def test_bad_answer_weights_raise_naming_the_row(weights):
    module = load_module_at(SCRIPT, "recipe71_build_fixtures_for_test_weights")
    assert module.probabilities_for(GOOD) == [0.01, 0.02, 0.07, 0.9]
    with pytest.raises(ValueError, match="x1"):
        module.probabilities_for(GOOD[:-1] + (weights,))


def test_the_stored_answers_use_the_question_criteria_as_their_legend():
    module = load_module_at(SCRIPT, "recipe71_build_fixtures_for_test_legend")
    criteria = list(module.helpers.build_questions()["conformity"].criteria)
    answers = module.answers_for(GOOD, Provenance.synthetic())
    assert [answers["conformity"].legend[i] for i in range(4)] == criteria
    for entry in load_responses(RECIPE).values():
        assert list(entry["answers"]["conformity"]["legend"].values()) == criteria


def test_an_unknown_fault_or_condition_raises():
    module = load_module_at(SCRIPT, "recipe71_build_fixtures_for_test_draw")
    with pytest.raises(ValueError, match="unknown faults"):
        module.draw_assembly(faults=("bolt_centre",))
    with pytest.raises(ValueError, match="unknown condition"):
        module.draw_assembly(condition="foggy")


def test_every_committed_query_differs_from_every_reference_image():
    module = load_module_at(SCRIPT, "recipe71_build_fixtures_for_test_queries")
    module.check_queries_differ_from_references(module.ROWS)
    original = module.draw
    module.draw = lambda row: module.draw_reference(module.helpers.REFERENCES[3])
    try:
        with pytest.raises(ValueError, match="bytes of the reference golden-sample"):
            module.check_queries_differ_from_references([GOOD])
    finally:
        module.draw = original


def _module(name, tmp_path, monkeypatch):
    module = load_module_at(SCRIPT, name)
    monkeypatch.setattr(module, "HERE", tmp_path)
    monkeypatch.setattr("sys.argv", ["build_fixtures.py"])
    return module


def test_bad_weights_abort_before_any_picture_is_drawn(tmp_path, monkeypatch):
    module = _module("recipe71_build_fixtures_for_test_abort", tmp_path, monkeypatch)
    first, *rest = module.ROWS
    monkeypatch.setattr(module, "ROWS", [(*first[:-1], (1, 2, 3)), *rest])
    monkeypatch.setattr(
        module,
        "render_images",
        lambda rows: pytest.fail("images drawn before the rows were checked"),
    )
    with pytest.raises(ValueError, match="one weight per level"):
        module.main()
    assert list(tmp_path.rglob("*")) == []


def test_a_query_that_is_a_reference_raises_before_any_file_is_written(tmp_path, monkeypatch):
    module = _module("recipe71_build_fixtures_for_test_collision", tmp_path, monkeypatch)
    monkeypatch.setattr(
        module, "draw", lambda row: module.draw_reference(module.helpers.REFERENCES[0])
    )
    with pytest.raises(ValueError, match="bytes of the reference"):
        module.main()
    assert list(tmp_path.rglob("*")) == []


def test_two_rows_that_draw_one_picture_raise_naming_both(tmp_path, monkeypatch):
    module = _module("recipe71_build_fixtures_for_test_twins", tmp_path, monkeypatch)
    first = module.ROWS[0]
    twin = (first[0] + "-twin", *first[1:])
    monkeypatch.setattr(module, "ROWS", [first, twin])
    with pytest.raises(ValueError, match="draw the same picture") as caught:
        module.main()
    assert first[0] in str(caught.value) and twin[0] in str(caught.value)
    assert list(tmp_path.rglob("*")) == []
