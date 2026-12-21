"""Both selector docstrings name the objective, so check the actual calls."""

import ast
from pathlib import Path

RECIPE = Path(__file__).resolve().parent.parent


def test_noul_and_box_gates_each_target_full_accuracy():
    source = (RECIPE / "helpers.py").read_text(encoding="utf-8")
    keywords = {
        function.name: [
            ast.unparse(keyword)
            for call in ast.walk(function)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "select_confidence_threshold"
            for keyword in call.keywords
        ]
        for function in ast.parse(source).body
        if isinstance(function, ast.FunctionDef)
    }
    for name in ("select_noul_bound", "select_policy"):
        assert len(keywords[name]) == 1
        assert keywords[name][0] == "target_accuracy=1.0"
