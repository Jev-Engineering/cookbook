"""Quantities the notebook and README state in words, each re-derived from the committed fixtures,
helpers and generator and pinned to the number the prose states, with the prose checked to still
state it.

The expected numbers are literals typed from the prose, not computed by the code under test."""

import ast
import importlib.util
import inspect
import json
from pathlib import Path

from jev_cookbook import load_helpers
from jev_cookbook.fixtures import load_inputs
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


def build_fixtures_module():
    spec = importlib.util.spec_from_file_location("recipe71_words", RECIPE / "build_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_rubric_has_four_levels_each_with_one_reference():
    """The notebook defines four levels and names one reference image per level."""
    assert len(helpers.LEVEL_NAMES) == 4
    assert len(helpers.LEVELS) == 4
    assert len(helpers.REFERENCES) == 4
    assert sorted(reference.level for reference in helpers.REFERENCES) == [0, 1, 2, 3]
    prose = notebook_prose()
    assert "defines each of the four levels in words" in prose
    assert "names one **reference image** per level" in prose


def test_the_assembly_has_four_corner_bolts_and_two_alignment_marks():
    """The notebook says the plate has four corner bolts and the rail two dark alignment marks."""
    module = build_fixtures_module()
    assert len(helpers.BOLTS) == 4
    assert len(module.BOLT_CENTRES) == 4
    # The marks are drawn by one loop over a tuple of their positions.
    tree = ast.parse(inspect.getsource(module.draw_assembly))
    loops = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "mark_x"
    ]
    assert len(loops) == 1
    assert isinstance(loops[0].iter, ast.Tuple)
    assert len(loops[0].iter.elts) == 2
    assert (
        "a plate with four corner bolts, a rail across it with two dark alignment marks"
        in notebook_prose()
    )


def _fault_kind(name):
    return "bolt_missing" if name in helpers.BOLTS else name


def test_three_faults_are_never_illustrated_by_a_reference():
    """The notebook names three faults that no reference image shows: a missing clip, a loose
    washer and a missing bracket. A missing bolt is one fault, whichever bolt is missing."""
    kinds = {_fault_kind(name) for name in helpers.FAULTS}
    illustrated = {_fault_kind(name) for ref in helpers.REFERENCES for name in ref.faults}
    unillustrated = kinds - illustrated
    assert unillustrated == {helpers.NO_CLIP, helpers.WASHER, helpers.NO_BRACKET}
    assert len(unillustrated) == 3
    assert (
        "Three faults are never illustrated by any reference: a missing clip, a loose washer "
        "and a missing bracket." in notebook_prose()
    )


def test_each_request_carries_five_copies_of_five_images_four_of_them_references():
    """The notebook and README say each request carries the query image and the four references:
    five copies of five distinct images."""
    assert len(helpers.reference_assets()) == 4
    for example in load_inputs(RECIPE):
        state, assets = helpers.build_request(example.fields)
        profile = image_request_profile(state, helpers.build_questions(), assets=assets)
        assert profile.copies == 5
        assert profile.distinct_assets == 5
    prose = notebook_prose()
    assert "the four references that the question's criteria use" in prose
    assert "plus one copy of each of the four references (in the criteria)" in prose
    assert "five copies of five distinct images" in prose
    readme = readme_prose()
    assert "Each request carries five image copies of five distinct images" in readme
    assert "the four reference images once each" in readme
    assert "the four references) and encoded bytes of each request" in readme


def test_the_run_uses_35_image_files_four_references_and_31_queries():
    """The README says the run uses 35 different image files, four references and 31 queries."""
    references = {Path(ref.path).name for ref in helpers.REFERENCES}
    queries = {Path(example.fields["image"]).name for example in load_inputs(RECIPE)}
    assert len(references) == 4
    assert len(queries) == 31
    assert not references & queries
    assert len(references | queries) == 35
    assert "35 different image files, four references and 31 queries" in readme_prose()


def test_an_even_spread_over_four_levels_is_one_level_from_its_peak():
    """The notebook says the even spread's expected distance is one level, for four levels."""
    n = len(helpers.LEVEL_NAMES)
    assert n == 4
    centre = (n - 1) / 2
    distances = [abs(level - centre) for level in range(n)]
    total = 0.0
    for distance in distances:
        total += distance
    assert total / n == 1.0
    assert "(one level, for four levels)" in notebook_prose()


def test_the_evaluated_fixtures_hold_three_kinds_of_hard_case():
    """The notebook names three kinds of hard case and the example ids of each."""
    rows = {row[0]: row for row in build_fixtures_module().ROWS}
    split = {example.id: example.split for example in load_inputs(RECIPE)}
    groups = {
        "clearly good": ["v01", "v02", "t01", "t02", "t03"],
        "on the boundary": ["v11", "t11", "v12", "t12"],
        "not illustrated": ["v08", "t08", "v13", "t13", "t10"],
    }
    assert len(groups) == 3
    for row_id in groups["clearly good"]:
        assert helpers.gold_level(rows[row_id][3], rows[row_id][4]) == helpers.GOLDEN
        assert abs(rows[row_id][4]) < helpers.TOLERANCE
    for row_id in groups["on the boundary"]:
        offset = abs(rows[row_id][4])
        assert rows[row_id][3] == ()
        assert helpers.TOLERANCE <= offset <= helpers.TOLERANCE + 3
    for row_id in groups["not illustrated"]:
        assert {_fault_kind(name) for name in rows[row_id][3]} <= {
            helpers.NO_CLIP,
            helpers.WASHER,
            helpers.NO_BRACKET,
        }
    for ids in groups.values():
        assert {split[row_id] for row_id in ids} <= {"validation", "test"}
    assert "The fixtures hold three kinds of hard case:" in notebook_prose()
