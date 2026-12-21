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
    calls = [
        call
        for cell in cells
        for call in ast.walk(cell)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
    ]
    business_keywords = [
        ast.unparse(keyword)
        for call in calls
        if call.func.id == "select_threshold"
        for keyword in call.keywords
    ]
    assert len(business_keywords) == 2
    assert business_keywords.count("objective='f1'") == 2
    confidence_keywords = [
        ast.unparse(keyword)
        for call in calls
        if call.func.id == "select_confidence_threshold"
        for keyword in call.keywords
    ]
    assert len(confidence_keywords) == 1
    assert confidence_keywords[0] == "target_accuracy=1.0"
