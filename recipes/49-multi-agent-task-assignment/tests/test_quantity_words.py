"""Quantities the notebook and README state in words, each re-derived from the committed
helpers, fixtures or cell source and held to the number the prose writes.

A number written as a word ("five levels") is read by no numeral check, so each test below
derives the quantity from what the recipe actually holds, asserts the literal value, and then
asserts the prose still states that value in the same words.
"""

import ast
import importlib.util
import inspect
import json
import re
from pathlib import Path

from jev_cookbook import load_helpers
from jev_cookbook.fixtures import load_inputs

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


def _flat(text):
    return re.sub(r"\s+", " ", text)


def _notebook():
    return json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))


def _markdown():
    """Every markdown cell of the notebook, joined, with whitespace collapsed."""
    cells = _notebook()["cells"]
    return _flat(" ".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown"))


def _readme():
    return _flat((RECIPE / "README.md").read_text("utf-8"))


def _code_cell(cell_id):
    cell = next(c for c in _notebook()["cells"] if c.get("id") == cell_id)
    assert cell["cell_type"] == "code"
    return "".join(cell["source"])


def _constraint_test_module():
    """tests/test_constraints.py, loaded by path for its dedicated dependency scenario."""
    spec = importlib.util.spec_from_file_location(
        "recipe49_qw_constraints", RECIPE / "tests" / "test_constraints.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_rubric_has_five_levels():
    assert len(helpers.SUITABILITY_LEVELS) == 5
    assert len(helpers.build_questions()["suitability"].criteria) == 5
    prose = _markdown()
    assert "over a rubric with five levels" in prose
    assert "each of the five levels below" in prose
    assert "each of the five rubric levels" in prose


def test_the_scheduler_enforces_three_constraints():
    """Capability, dependency and budget: the three switches ``assign`` has for its constraints."""
    flags = [
        name for name in inspect.signature(helpers.assign).parameters if name.startswith("enforce_")
    ]
    assert flags == ["enforce_capability", "enforce_dependency", "enforce_budget"]
    assert len(flags) == 3
    prose = _markdown()
    assert "combines every pair's score with three things" in prose
    assert "only when all three hold" in prose
    assert "those three constraints hold" in prose
    assert "none of the three numbers" in prose
    readme = _readme()
    assert "with those three constraints" in readme
    assert "proves the three constraints hold" in readme


def test_jev_sees_two_text_fields():
    example = next(e for e in load_inputs(RECIPE) if e.split == "validation")
    state = helpers.build_state(example.fields)
    assert sorted(state) == ["agent_profile", "subtask_description"]
    assert len(state) == 2
    prose = _markdown()
    assert "two pieces of plain text" in prose
    assert "only those two text fields" in prose


def test_novas_track_record_names_three_api_redesigns():
    nova = next(a for a in helpers.VALIDATION_AGENTS if a.id == "nova")
    assert "including three API redesigns" in nova.profile
    assert "including three API redesigns" in _markdown()


def test_the_baseline_cell_defines_two_baselines():
    tree = ast.parse(_code_cell("baseline-code"))
    baselines = [
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.endswith("_baseline")
    ]
    assert baselines == ["capacity_baseline", "cue_baseline"]
    assert len(baselines) == 2
    assert "Two zero-request baselines" in _markdown()


def test_the_scored_pairs_come_from_two_scheduling_scenarios():
    scored = [e for e in load_inputs(RECIPE) if e.split in ("validation", "test")]
    scenarios = {e.fields["scenario"] for e in scored}
    assert len(scenarios) == 2
    assert {s.id for s in helpers.VALIDATION_SUBTASKS}.isdisjoint(
        {s.id for s in helpers.TEST_SUBTASKS}
    )
    prose = _markdown()
    assert "the two scheduling scenarios are independently shaped" in prose
    assert "pays off on one of the two without" in prose
    assert "across two independently shaped scheduling scenarios" in prose


def test_the_leak_check_tests_two_features_and_two_composed_labels():
    tree = ast.parse(_code_cell("leak-code"))
    features = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "features"
    )
    composed = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.AugAssign) and getattr(node.target, "id", None) == "granularities"
    )
    assert len(features.elts) == 2
    assert len(composed.elts) == 2
    prose = _markdown()
    assert "tests two cheap text-derived features" in prose
    assert "two composed labels" in prose


def test_the_dependency_scenario_has_two_siblings_and_two_capable_agents():
    module = _constraint_test_module()
    parent = next(s for s in module.DEP_SUBTASKS if s.id == "parent")
    siblings = [
        s
        for s in module.DEP_SUBTASKS
        if s.id != "parent" and s.required_skill == parent.required_skill and not s.depends_on
    ]
    pool = [a for a in module.DEP_AGENTS if parent.required_skill in a.skills]
    assert len(siblings) == 2
    assert len(pool) == 2
    prose = _markdown()
    assert "competes with two siblings" in prose
    assert "which of two equally-capable agents" in prose
