"""No lab notebook depends on another one's state (#910, criterion 2).

Each lab notebook runs alone in a fresh offline kernel in CI (labs.yml: one job per lab and one for
the workbook, each from a scratch copy of the committed notebook). These tests check the source
that makes independence fail: reading or writing files or environment variables, importing or
naming another notebook, and running a shell command. The planted cases prove the scan catches
each one.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

from tests.lab_checks import cell_source

ROOT = Path(__file__).resolve().parents[1]
SHARED_TOOLS = re.compile(
    r"environ|getenv|putenv|(?<![\w.])open\(|read_text|write_text|read_bytes|write_bytes|"
    r"pickle|sqlite|tempfile|__import__|import_module|os\.system|subprocess|shutil|pathlib"
)


def notebooks() -> dict[str, dict]:
    found = {"workbook": ROOT / "labs" / "notebook.ipynb"}
    for path in sorted((ROOT / "labs").glob("*/notebook.ipynb")):
        found[path.parent.name] = path
    return {name: json.loads(path.read_text("utf-8")) for name, path in found.items()}


def independence_problems(nb: dict, own: str, others: set[str]) -> list[str]:
    """Each way a notebook depends on something outside its own cells, as ``cell-id: reason``."""
    problems = []
    for cell in nb["cells"]:
        text = cell_source(cell)
        if cell["cell_type"] == "code":
            for match in SHARED_TOOLS.finditer(text):
                problems.append(f"{cell['id']}: uses {match.group(0)!r} (state outside the cell)")
        if cell["cell_type"] != "code":
            continue  # a markdown link to another lab is navigation, not state
        for other in others:
            if other == own:
                continue
            if re.search(rf"(?<![\w-]){re.escape(other)}/notebook\.ipynb", text) or re.search(
                rf"labs/{re.escape(other)}/", text
            ):
                problems.append(f"{cell['id']}: names another lab's notebook or folder ({other})")
        if (
            cell["cell_type"] == "code"
            and re.search(r"labs/notebook\.ipynb", text)
            and own != "workbook"
        ):
            problems.append(f"{cell['id']}: names the workbook")
    return problems


ALL = notebooks()
OTHERS = set(ALL) - {"workbook"}


@pytest.mark.parametrize("name", sorted(ALL))
def test_a_notebook_reads_and_writes_no_state_outside_its_cells(name):
    assert independence_problems(ALL[name], name, OTHERS) == []


def test_the_scan_catches_each_kind_of_dependence_when_planted():
    base = copy.deepcopy(ALL["cafe_cart"])
    cases = {
        "environment": "import os\nos.environ['X'] = '1'",
        "file write": "open('shared.txt', 'w').write('x')",
        "file read": "from pathlib import Path\nPath('x').read_text()",
        "another notebook": "import json\njson.load(open('labs/outline_reflow/notebook.ipynb'))",
        "another folder": "x = 'labs/date_anchor/'",
        "shell": "import subprocess\nsubprocess.run(['ls'])",
        "importlib": "import importlib\nimportlib.import_module('x')",
        "the workbook": "print('labs/notebook.ipynb')",
    }
    for label, source in cases.items():
        planted = copy.deepcopy(base)
        planted["cells"].append(
            {"cell_type": "code", "id": "planted", "source": source, "outputs": [], "metadata": {}}
        )
        problems = independence_problems(planted, "cafe_cart", OTHERS)
        assert any(p.startswith("planted:") for p in problems), f"not caught: {label}"


def test_the_clean_notebooks_pass_when_the_scan_would_flag_nothing_else():
    assert independence_problems(ALL["cafe_cart"], "cafe_cart", OTHERS) == []
    assert len(OTHERS) == 25
