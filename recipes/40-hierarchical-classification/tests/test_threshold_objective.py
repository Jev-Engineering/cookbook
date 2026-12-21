"""The sensitivity example selects a new margin with its own coverage floor."""

import ast
import json
from pathlib import Path

RECIPE = Path(__file__).resolve().parent.parent


def test_example_margin_uses_the_higher_coverage_floor():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))
    cell = next(c for c in notebook["cells"] if c["id"] == "next-margin-demo")
    assert cell["cell_type"] == "code"
    tree = ast.parse("".join(cell["source"]))
    floors = [
        ast.literal_eval(stmt.value)
        for stmt in tree.body
        if isinstance(stmt, ast.Assign)
        for name in stmt.targets
        if isinstance(name, ast.Name) and name.id == "example_floor"
    ]
    assert floors == [0.85]
    keywords = [
        ast.unparse(keyword)
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "select_confidence_threshold"
        for keyword in call.keywords
    ]
    assert len(keywords) == 1
    assert keywords[0] == "min_coverage=example_floor"
