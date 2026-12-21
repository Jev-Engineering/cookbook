"""The notebook's confidence gate is independent of the helper's margin selection."""

import ast
import json
from pathlib import Path

RECIPE = Path(__file__).resolve().parent.parent


def test_confidence_gate_uses_the_margin_coverage_floor():
    notebook = json.loads((RECIPE / "notebook.ipynb").read_text(encoding="utf-8"))
    cell = next(c for c in notebook["cells"] if c["id"] == "confidence-gate")
    assert cell["cell_type"] == "code"
    tree = ast.parse("".join(cell["source"]))
    keywords = [
        ast.unparse(keyword)
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "select_confidence_threshold"
        for keyword in call.keywords
    ]
    assert len(keywords) == 1
    assert keywords[0] == "min_coverage=helpers.MARGIN_MIN_COVERAGE"
