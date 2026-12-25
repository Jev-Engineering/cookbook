"""No lab notebook depends on another one's state (#910, criterion 2).

Each lab notebook runs alone in a fresh offline kernel in CI (labs.yml: one job per lab and one for
the workbook, each from a scratch copy of the committed notebook). That run is the proof of
independence. This module adds a source scan of each code cell for the ways a cell could reach
outside itself: environment variables; files, including ``open``, ``io.open``, ``Path`` reads and
writes (``savefig`` to a file, not to the in-memory ``buffer`` the workbook uses), ``.save(``, ``np.save``, ``json.dump``, ``mkdir``, ``listdir`` and ``glob``;
a shell (``subprocess``, ``os.system``, a line that starts with ``!`` or ``%``, ``get_ipython``);
dynamic import; a temporary file; and a name of another lab's notebook or folder.

It does NOT check changes a cell makes to a lab module's settings. ``temporary()`` makes such a
change on purpose and restores it when the cell ends, and the fresh-kernel run covers the rest.
The planted cases prove each listed kind is caught.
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
    r"environ|getenv|putenv|(?<![\w.])open\(|io\.open|builtins|read_text|write_text|read_bytes|write_bytes|"
    r"savefig\((?!buffer\b)|\.save\(|savez|np\.load|json\.dump|to_csv|to_json|\.write\(|mkdir|unlink|"
    r"listdir|scandir|iterdir|glob\(|os\.walk|touch\(|"
    r"pickle|sqlite|tempfile|__import__|import_module|os\.system|subprocess|shutil|pathlib|"
    r"get_ipython|\bpopen\b"
)
# A line that starts with ! or % is a shell command or a magic in a notebook, not Python.
SHELL_OR_MAGIC = re.compile(r"^\s*[!%]|=\s*!", re.MULTILINE)
# savefig into a name called buffer is allowed only when that cell makes it an in-memory BytesIO.
SAVEFIG_BUFFER = re.compile(r"savefig\(\s*buffer\b")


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
            if SAVEFIG_BUFFER.search(text) and "BytesIO(" not in text:
                problems.append(f"{cell['id']}: savefig to 'buffer' without an in-memory BytesIO")
            for match in SHELL_OR_MAGIC.finditer(text):
                problems.append(f"{cell['id']}: a shell or magic line ({match.group(0).strip()!r})")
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
        "bang shell": "!ls",
        "magic": "%store x",
        "savefig": "import matplotlib.pyplot as plt\nplt.savefig('x.png')",
        "savefig to a string named buffer": "import matplotlib.pyplot as plt\nbuffer = 'x.png'\nplt.savefig(buffer)",
        "shell assignment": "x = !ls",
        "builtins.open": "import builtins\nbuiltins.open('x', 'w')",
        "io.open": "import io\nio.open('x', 'w')",
        "np.save": "import numpy as np\nnp.save('x', [1])",
        "listdir": "import os\nos.listdir('.')",
        "get_ipython": "get_ipython().system('ls')",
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
