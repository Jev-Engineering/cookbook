"""Each count is taken once and agrees everywhere it appears (#918, criterion 1).

25 labs (five per level) are counted in the registry, the guides, the standalone notebooks, the CLI
and the lab index. The guided workbook is one more notebook, not a lab. The 100 recipe notebooks
are counted apart, and the recipe template is not one of them.
"""

from __future__ import annotations

import io
import json
import re
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import lab_ci  # noqa: E402

from jev_cookbook.labs.__main__ import main  # noqa: E402
from jev_cookbook.labs.catalog import LABS  # noqa: E402

LEVELS = ["Beginner", "Easy", "Intermediate", "Advanced", "Expert"]


def test_the_registry_has_25_distinct_labs_five_per_level():
    slugs = [lab.slug for lab in LABS]
    assert len(slugs) == len(set(slugs)) == 25
    assert Counter(lab.level for lab in LABS) == dict.fromkeys(LEVELS, 5)


def test_each_lab_has_exactly_one_guide_and_one_standalone_notebook():
    slugs = {lab.slug for lab in LABS}
    guides = {p.stem for p in (ROOT / "labs").glob("*.md")} - {"README"}
    notebooks = {p.parent.name for p in (ROOT / "labs").glob("*/notebook.ipynb")}
    assert guides == slugs
    assert notebooks == slugs
    assert len(list((ROOT / "labs").glob("*/notebook.ipynb"))) == 25


def test_the_workbook_is_one_more_notebook_and_not_a_lab():
    assert (ROOT / "labs" / "notebook.ipynb").is_file()
    assert "notebook" not in {lab.slug for lab in LABS}
    assert len(lab_ci.matrix(ROOT, complete=True)) == 26  # 25 labs, then the workbook


def test_the_hundred_recipes_are_counted_apart_and_the_template_is_not_one():
    assert lab_ci.recipe_count(ROOT) == 100
    recipe_dirs = [p for p in (ROOT / "recipes").iterdir() if p.is_dir()]
    numbered = [p for p in recipe_dirs if re.match(r"^\d+-", p.name)]
    assert len(numbered) == 100
    assert all((p / "notebook.ipynb").is_file() for p in numbered)
    assert (ROOT / "recipes" / "_template").is_dir() and "_template" not in {
        p.name for p in numbered
    }


def test_the_cli_lists_each_lab_once_with_two_scenarios():
    out = io.StringIO()
    with redirect_stdout(out):
        main(["--all", "--compare", "--json"])
    rows = json.loads(out.getvalue())
    assert len(rows) == 50
    assert Counter(row["slug"] for row in rows) == dict.fromkeys((lab.slug for lab in LABS), 2)
    assert Counter(row["level"] for row in rows) == {level: 10 for level in LEVELS}


def test_the_lab_index_and_the_readme_state_the_same_counts():
    index = (ROOT / "labs" / "README.md").read_text("utf-8")
    readme = (ROOT / "README.md").read_text("utf-8")
    assert "**25 labs · 50 scripted scenarios · 5 levels**" in index
    assert "[25 labs](labs/README.md)" in readme
    assert "[100 recipes](#the-recipes)" in readme


def test_every_lab_notebook_and_the_workbook_has_exactly_one_live_section_switched_off():
    # 25 lab notebooks and the workbook: one cell calls live_section, and that cell (only) sets the
    # two switches to False in the committed file.
    notebooks = sorted((ROOT / "labs").glob("*/notebook.ipynb")) + [
        ROOT / "labs" / "notebook.ipynb"
    ]
    assert len(notebooks) == 26
    for path in notebooks:
        cells = json.loads(path.read_text("utf-8"))["cells"]
        calls = [
            c for c in cells if c["cell_type"] == "code" and "live_section(" in "".join(c["source"])
        ]
        assert len(calls) == 1, (path.relative_to(ROOT).as_posix(), len(calls))
        source = "".join(calls[0]["source"])
        assert re.search(r"^LIVE = False\b", source, re.M), path
        assert re.search(r"^SEND = False\b", source, re.M), path
        others = [
            c["id"]
            for c in cells
            if c is not calls[0]
            and c["cell_type"] == "code"
            and re.search(r"^(LIVE|SEND) = ", "".join(c["source"]), re.M)
        ]
        assert others == [], (path.relative_to(ROOT).as_posix(), others)
