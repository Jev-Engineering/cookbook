"""The sweep must pass each printed coverage floor to the selector."""

import ast
import json
from pathlib import Path

RECIPE = Path(__file__).resolve().parent.parent


def test_sweep_selects_by_each_coverage_floor():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))
    cell = next(c for c in notebook["cells"] if c["id"] == "evaluation-consistency-validation")
    assert cell["cell_type"] == "code"
    tree = ast.parse("".join(cell["source"]))
    sweeps = [
        stmt
        for stmt in tree.body
        if isinstance(stmt, ast.For)
        and isinstance(stmt.target, ast.Name)
        and stmt.target.id == "mc"
    ]
    assert len(sweeps) == 1
    assert ast.literal_eval(sweeps[0].iter) == (0.0, 0.5, 0.8, 0.9, 0.95, 1.0)
    keywords = [
        ast.unparse(keyword)
        for call in ast.walk(sweeps[0])
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "select_confidence_threshold"
        for keyword in call.keywords
    ]
    assert len(keywords) == 1
    assert keywords[0] == "min_coverage=mc"
