"""Check the selection calls themselves, since different objectives can give the same cut."""

import ast
import json
from pathlib import Path

RECIPE = Path(__file__).resolve().parent.parent


def test_notebook_threshold_objectives():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))
    cells = [
        ast.parse("".join(cell["source"]))
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]
    confidence_keywords = [
        ast.unparse(keyword)
        for cell in cells
        for call in ast.walk(cell)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "select_confidence_threshold"
        for keyword in call.keywords
    ]
    assert len(confidence_keywords) == 1
    assert confidence_keywords[0] == "min_coverage=helpers.MIN_COVERAGE"


def test_helper_threshold_objectives():
    source = (RECIPE / "helpers.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    confidence_keywords = [
        ast.unparse(keyword)
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "select_confidence_threshold"
        for keyword in call.keywords
    ]
    assert len(confidence_keywords) == 1
    assert confidence_keywords[0] == "min_coverage=MIN_COVERAGE"
    coverage = [
        ast.literal_eval(stmt.value)
        for stmt in tree.body
        if isinstance(stmt, ast.Assign)
        for name in stmt.targets
        if isinstance(name, ast.Name) and name.id == "MIN_COVERAGE"
    ]
    assert coverage == [0.75]
