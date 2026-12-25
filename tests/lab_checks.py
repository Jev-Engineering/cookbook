"""Shared checks for decision-lab notebooks (#904). Used by tests/test_lab_ci.py and by each lab's
tests/test_lab_<slug>.py, which declares that lab's answer terms and runs its learner path.

A lab declares literals at the top of its own tests/test_lab_<slug>.py:

- ``ANSWER_TERMS``: the words the notebook must not show before its prediction cell. Put every
  revealed answer and outcome here, including prices and other numbers the reveal shows, such as
  "6.15". Terms are matched ignoring case, and never inside a longer word or number: a term is
  not preceded by a word character, and one that ends in a letter or digit is not followed by one.
- ``PREDICTION_OPTIONS``: the choices the prediction question lists, such as "Blue".

and calls ``run_learner_path`` at least once, so the lab's learner path runs in a fresh kernel.

What ``leaks`` checks, before the prediction cell, ignoring case:

- every markdown and code cell, including code comments, and every output, including stream text
  and every ``text/*`` entry of rich output (``text/plain``, ``text/html``, ``text/markdown``);
- the question cell right before the prediction. Its quoted options are removed first, so a quoted
  option is never flagged there; any other use of a term is a leak;
- every prediction cell itself, which must have no output and must contain no term. A notebook
  has exactly one prediction line; a second one is reported.

What it does not check: paraphrases, answers spelled another way, image content, and wording that
uses no declared term. A human reader must still read the notebook for those.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXECUTE = ROOT / "tools" / "execute_notebook.py"
PREDICTION = re.compile(r'guesses\["\w+"\] = None')
PREDICTION_LINE = re.compile(r'guesses\["(\w+)"\] = None')
TERM_CONSTANTS = ("ANSWER_TERMS", "PREDICTION_OPTIONS")
LEARNER_FUNCTION = "run_learner_path"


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


def prediction_cells(nb: dict) -> list[int]:
    """Every code cell that sets a prediction to None, in order."""
    return [
        index
        for index, cell in enumerate(nb["cells"])
        if cell["cell_type"] == "code" and PREDICTION.search(cell_source(cell))
    ]


def leaks(nb: dict, terms: tuple[str, ...], options: tuple[str, ...]) -> list[str]:
    """Each place a term appears before the prediction, as ``cell-id: term``. Empty when clean.

    Every prediction cell is held to the prediction rules, not only the first, and a notebook with
    more than one prediction line is itself a problem.
    """
    index = prediction_index(nb)
    cells = nb["cells"]
    problems = []
    predictions = prediction_cells(nb)
    if len(predictions) > 1:
        ids = ", ".join(cells[i]["id"] for i in predictions)
        problems.append(f"{ids}: {len(predictions)} prediction cells; exactly one is allowed")
    for at in predictions:
        prediction = cells[at]
        if prediction.get("outputs"):
            problems.append(f"{prediction['id']}: the prediction cell has output")
        for term in terms:
            if _term_pattern(term).search(cell_source(prediction)):
                problems.append(f"{prediction['id']}: {term!r}")
    question = index - 1 if index >= 1 else None
    for position, cell in enumerate(cells[:index]):
        text = cell_strings(cell)
        if position == question:
            text = _strip_options(text, options)
        for term in terms:
            if _term_pattern(term).search(text):
                problems.append(f"{cell['id']}: {term!r}")
    return problems


def run_learner_path(
    notebook: Path,
    folder: Path,
    *,
    guess: str,
    edits: Mapping[str, str] | None = None,
    timeout: int = 240,
) -> dict[str, Any]:
    """Run a scratch copy of a lab notebook in a fresh offline kernel, and return what it showed.

    ``guess`` is the Python source put in the prediction cell, such as ``"None"`` (blank),
    ``'"Gold"'`` (wrong) or ``'"neither"'`` (right). ``edits`` maps a line of code to its
    replacement, for an editable control; each must occur exactly once in the code cells.

    The copy is written to ``folder/notebook.ipynb`` (the executor runs a folder, not a file) with
    outputs cleared, and executed there with ``tools/execute_notebook.py``. The notebook itself is
    not touched. Figures work: their images are not returned, only how many output images each cell shows.

    Returns ``{"outputs": {cell id: text}, "figures": {cell id: count}, "notebook": executed JSON}``.
    Text is the stream output plus every ``text/*`` output, so a lab's own assertions can read it.
    Raises AssertionError when the prediction line or an edit does not match exactly once, or when
    the executor fails (a raising cell, or an error or stderr output). Freshness is a separate check,
    tools/check_notebook_fresh.py, which the labs workflow runs.
    """
    nb = json.loads(notebook.read_text("utf-8"))
    predictions = 0
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = cell_source(cell)
        source, count = PREDICTION_LINE.subn(lambda m: f'guesses["{m.group(1)}"] = {guess}', source)
        predictions += count
        cell["source"] = source
        cell["outputs"] = []
    if predictions != 1:
        raise AssertionError(f"expected exactly one prediction line, found {predictions}")
    for old, new in (edits or {}).items():
        occurrences = sum(
            cell_source(c).count(old) for c in nb["cells"] if c["cell_type"] == "code"
        )
        if occurrences != 1:
            raise AssertionError(f"edit {old!r} must occur exactly once, found {occurrences}")
        for cell in nb["cells"]:
            if cell["cell_type"] == "code" and old in cell_source(cell):
                cell["source"] = cell_source(cell).replace(old, new)
    folder.mkdir(parents=True, exist_ok=True)
    copy = folder / "notebook.ipynb"
    copy.write_text(json.dumps(nb), "utf-8")
    result = subprocess.run(
        [sys.executable, str(EXECUTE), str(folder)],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise AssertionError(
            f"executor failed ({result.returncode}): {result.stdout}{result.stderr}"
        )
    executed = json.loads(copy.read_text("utf-8"))
    outputs: dict[str, str] = {}
    figures: dict[str, int] = {}
    for cell in executed["cells"]:
        outputs[cell["id"]] = "".join(
            "".join(o.get("text", "")) for o in cell.get("outputs", [])
        ) + "".join(
            "".join(v) if isinstance(v, list) else str(v)
            for o in cell.get("outputs", [])
            for mime, v in o.get("data", {}).items()
            if mime.startswith("text/")
        )
        figures[cell["id"]] = sum(
            1
            for output in cell.get("outputs", [])
            if any(mime.startswith("image/") for mime in output.get("data", {}))
        )
    return {"outputs": outputs, "figures": figures, "notebook": executed}


def _read_declarations(test_file: Path) -> tuple[dict[str, Any], list[str], set[str]]:
    """The TERM_CONSTANTS literals, the problems in them, and every name the module uses."""
    found: dict[str, Any] = {}
    problems: list[str] = []
    tree = ast.parse(test_file.read_text("utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in TERM_CONSTANTS:
                    try:
                        found[target.id] = ast.literal_eval(node.value)
                    except ValueError:
                        problems.append(f"{target.id} must be a literal tuple of strings")
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {
        alias.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for alias in n.names
    }
    return found, problems, names


def declared(test_file: Path) -> dict[str, Any]:
    """The TERM_CONSTANTS literals a test module assigns at top level, read without importing it."""
    if not test_file.is_file():
        return {}
    return _read_declarations(test_file)[0]


def lab_test_file(slug: str) -> Path:
    return ROOT / "tests" / f"test_lab_{slug}.py"


def declaration_problems(slug: str, test_file: Path | None = None) -> list[str]:
    """Why a published lab's declarations are missing or malformed; empty when they are present.

    ``test_file`` defaults to the lab's own tests/test_lab_<slug>.py; tests pass a file to check it.
    """
    test_file = test_file or lab_test_file(slug)
    try:
        path = test_file.relative_to(ROOT).as_posix()
    except ValueError:
        path = str(test_file)
    if not test_file.is_file():
        return [f"{path} is missing: a published lab declares its answer terms there"]
    found, problems, names = _read_declarations(test_file)
    problems = [f"{path}: {problem}" for problem in problems]
    for name in TERM_CONSTANTS:
        if name not in found and not any(name in p for p in problems):
            problems.append(f"{path} must assign {name} as a literal")
    terms = found.get("ANSWER_TERMS")
    if terms is not None and not (
        isinstance(terms, tuple) and terms and all(isinstance(t, str) and t.strip() for t in terms)
    ):
        problems.append(f"{path}: ANSWER_TERMS must be a non-empty tuple of non-empty strings")
    options = found.get("PREDICTION_OPTIONS")
    if options is not None and not (
        isinstance(options, tuple) and all(isinstance(o, str) and o.strip() for o in options)
    ):
        problems.append(f"{path}: PREDICTION_OPTIONS must be a tuple of non-empty strings")
    if LEARNER_FUNCTION not in names:
        problems.append(f"{path} must run the learner path with {LEARNER_FUNCTION}")
    return problems
