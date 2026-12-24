"""Shared checks for decision-lab notebooks (#904). Used by tests/test_lab_ci.py and by each lab's
tests/test_lab_<slug>.py, which declares that lab's answer terms.

A lab declares two module-level literals in its own test file:

- ``ANSWER_TERMS``: the words a reveal shows (the decisive answers and the outcomes). They must
  not appear before the lab's prediction cell.
- ``PREDICTION_OPTIONS``: the choices the prediction question lists, such as ``"Blue"``. Only
  these may appear, in double quotes, in the question cell right before the prediction.

What ``leaks`` checks, before the prediction cell, ignoring case:

- every markdown and code cell, including code comments, and every output, including stream text
  and every ``text/*`` entry of rich output (``text/plain``, ``text/html``, ``text/markdown``);
- the question cell, after its quoted options are removed; any other use of a term is a leak;
- the prediction cell itself, which must have no output and must contain no term.

What it does not check: paraphrases, answers spelled another way, images, and wording that does
not use a declared term. A human reader must still read the notebook for those.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PREDICTION = re.compile(r'guesses\["\w+"\] = None')
TERM_CONSTANTS = ("ANSWER_TERMS", "PREDICTION_OPTIONS")


def cell_source(cell: dict) -> str:
    source = cell["source"]
    return "".join(source) if isinstance(source, list) else source


def cell_strings(cell: dict) -> str:
    """Source, stream text and every text/* rich output, joined for scanning."""
    parts = [cell_source(cell)]
    for output in cell.get("outputs", []):
        if "text" in output:
            parts.append("".join(output["text"]))
        for mime, value in output.get("data", {}).items():
            if mime.startswith("text/"):
                parts.append("".join(value) if isinstance(value, list) else str(value))
    return "\n".join(parts)


def prediction_index(nb: dict) -> int:
    """The first code cell that sets a prediction to None."""
    for index, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code" and PREDICTION.search(cell_source(cell)):
            return index
    raise AssertionError("no prediction cell sets guesses[...] = None")


def _term_pattern(term: str) -> re.Pattern:
    right = r"(?!\w)" if term[-1].isalnum() else ""
    return re.compile(rf"(?<!\w){re.escape(term)}{right}", re.IGNORECASE)


def _strip_options(text: str, options: tuple[str, ...]) -> str:
    if not options:
        return text
    quoted = "|".join(re.escape(option) for option in options)
    return re.sub(rf'"(?:{quoted})"', " ", text, flags=re.IGNORECASE)


def leaks(nb: dict, terms: tuple[str, ...], options: tuple[str, ...]) -> list[str]:
    """Each place a term appears before the prediction, as ``cell-id: term``. Empty when clean."""
    index = prediction_index(nb)
    cells = nb["cells"]
    problems = []
    prediction = cells[index]
    if prediction.get("outputs"):
        problems.append(f"{prediction['id']}: the prediction cell has output")
    question = index - 1 if index >= 1 else None
    for position, cell in enumerate(cells[:index]):
        text = cell_strings(cell)
        if position == question:
            text = _strip_options(text, options)
        for term in terms:
            if _term_pattern(term).search(text):
                problems.append(f"{cell['id']}: {term!r}")
    for term in terms:
        if _term_pattern(term).search(cell_source(prediction)):
            problems.append(f"{prediction['id']}: {term!r}")
    return problems


def declared(test_file: Path) -> dict[str, Any]:
    """The TERM_CONSTANTS literals a test module assigns at top level, read without importing it."""
    if not test_file.is_file():
        return {}
    found: dict[str, Any] = {}
    for node in ast.parse(test_file.read_text("utf-8")).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in TERM_CONSTANTS:
                    found[target.id] = ast.literal_eval(node.value)
    return found


def lab_test_file(slug: str) -> Path:
    return ROOT / "tests" / f"test_lab_{slug}.py"


def declaration_problems(slug: str) -> list[str]:
    """Why a published lab's declarations are missing or malformed; empty when they are present."""
    path = lab_test_file(slug).relative_to(ROOT).as_posix()
    if not lab_test_file(slug).is_file():
        return [f"{path} is missing: a published lab declares its answer terms there"]
    found = declared(lab_test_file(slug))
    problems = [
        f"{path} must assign {name} as a literal" for name in TERM_CONSTANTS if name not in found
    ]
    if "ANSWER_TERMS" in found and not (
        isinstance(found["ANSWER_TERMS"], tuple)
        and found["ANSWER_TERMS"]
        and all(isinstance(t, str) for t in found["ANSWER_TERMS"])
    ):
        problems.append(f"{path}: ANSWER_TERMS must be a non-empty tuple of strings")
    if "PREDICTION_OPTIONS" in found and not (
        isinstance(found["PREDICTION_OPTIONS"], tuple)
        and all(isinstance(o, str) for o in found["PREDICTION_OPTIONS"])
    ):
        problems.append(f"{path}: PREDICTION_OPTIONS must be a tuple of strings")
    return problems
