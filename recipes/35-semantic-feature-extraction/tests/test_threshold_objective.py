"""Check the selection calls themselves, since different objectives can give the same cut."""

import ast
from pathlib import Path

RECIPE = Path(__file__).resolve().parent.parent


def test_helper_threshold_objectives():
    source = (RECIPE / "helpers.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls = [
        call
        for call in ast.walk(tree)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
    ]
    business_objectives = [
        ast.literal_eval(call.args[2]) for call in calls if call.func.id == "select_threshold"
    ]
    assert len(business_objectives) == 1
    assert business_objectives[0] == "f1"
    confidence_keywords = [
        ast.unparse(keyword)
        for call in calls
        if call.func.id == "select_confidence_threshold"
        for keyword in call.keywords
    ]
    assert len(confidence_keywords) == 1
    assert confidence_keywords[0] == "min_coverage=0.5"
