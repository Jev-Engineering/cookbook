"""tools/lab_ci.py discovery, the execution path for labs, and the café pilot's learner path (#904).

Discovery is tested on a small fake repository, one failure at a time. The execution path runs the
real executor and freshness check on tiny notebooks, so a stale output and a raising cell are
rejected by the same commands the labs workflow runs.
"""

from __future__ import annotations

import ast
import copy
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import nbformat
import pytest
from nbformat.v4 import new_code_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import lab_ci  # noqa: E402

from tests.lab_checks import (  # noqa: E402
    cell_source,
    declaration_problems,
    declared,
    lab_test_file,
    leaks,
    run_learner_path,
)

PY = sys.executable
EXECUTE = ROOT / "tools" / "execute_notebook.py"
FRESH = ROOT / "tools" / "check_notebook_fresh.py"


def make_repo(
    root: Path, *, registry=("alpha", "beta"), notebooks=("alpha",), index=None, guides=None
):
    """A fake repository with a registry, a workbook, one guide per registry slug and a README."""
    catalog = root / "src" / "jev_cookbook" / "labs" / "catalog.py"
    catalog.parent.mkdir(parents=True)
    entries = "".join(f'    Lab("{slug}", "Title {slug}", "Beginner"),\n' for slug in registry)
    catalog.write_text(f"LABS = (\n{entries})\n", "utf-8")
    labs = root / "labs"
    labs.mkdir()
    (labs / "notebook.ipynb").write_text("{}", "utf-8")
    for slug in notebooks:
        folder = labs / slug
        folder.mkdir()
        (folder / "notebook.ipynb").write_text("{}", "utf-8")
    links = {slug: f"[Title {slug}]({slug}/notebook.ipynb)" for slug in notebooks}
    (labs / "README.md").write_text(
        index if index is not None else "\n".join(links.values()), "utf-8"
    )
    for slug in registry:
        guide_links = (guides or {}).get(
            slug, f"[nb]({slug}/notebook.ipynb)" if slug in notebooks else ""
        )
        (labs / f"{slug}.md").write_text(f"# {slug}\n\n{guide_links}\n", "utf-8")
    return root


def test_a_valid_partial_rollout_passes(tmp_path):
    problems, published = lab_ci.check(make_repo(tmp_path))
    assert problems == []
    assert published == ["alpha"]


def test_a_duplicate_registry_entry_is_rejected(tmp_path):
    problems, _ = lab_ci.check(make_repo(tmp_path, registry=("alpha", "alpha")))
    assert any("duplicate entry 'alpha'" in p for p in problems)


def test_a_notebook_for_an_unknown_slug_is_rejected(tmp_path):
    problems, _ = lab_ci.check(make_repo(tmp_path, notebooks=("alpha", "gamma")))
    assert any("unknown slug 'gamma'" in p for p in problems)


def test_an_advertised_notebook_that_is_missing_is_rejected(tmp_path):
    root = make_repo(tmp_path, notebooks=("alpha",), index="[Beta](beta/notebook.ipynb)")
    problems, _ = lab_ci.check(root)
    assert any("links to labs/beta/notebook.ipynb, which does not exist" in p for p in problems)


def test_a_broken_link_in_a_guide_is_rejected(tmp_path):
    root = make_repo(tmp_path, guides={"beta": "[nb](missing/notebook.ipynb)"})
    problems, _ = lab_ci.check(root)
    assert any("labs/beta.md: links to labs/missing/notebook.ipynb" in p for p in problems)


def test_a_published_notebook_must_be_advertised_by_its_guide_and_the_index(tmp_path):
    root = make_repo(tmp_path, index="", guides={"alpha": "no link here"})
    problems, _ = lab_ci.check(root)
    assert any("not linked from its guide labs/alpha.md" in p for p in problems)
    assert any("alpha/notebook.ipynb: not linked from labs/README.md" in p for p in problems)


def test_a_missing_workbook_is_rejected(tmp_path):
    root = make_repo(tmp_path)
    (root / "labs" / "notebook.ipynb").unlink()
    problems, _ = lab_ci.check(root)
    assert any("guided workbook is missing" in p for p in problems)


def test_the_matrix_lists_published_labs_then_the_workbook(tmp_path):
    items = lab_ci.matrix(make_repo(tmp_path, notebooks=("alpha", "beta")))
    assert items == [
        {"name": "alpha", "notebook": "labs/alpha/notebook.ipynb"},
        {"name": "beta", "notebook": "labs/beta/notebook.ipynb"},
        {"name": "workbook", "notebook": "labs/notebook.ipynb"},
    ]


def test_the_github_matrix_is_an_include_object_with_a_count(tmp_path):
    root = make_repo(tmp_path, notebooks=("alpha",))
    out = tmp_path / "github_output"
    assert lab_ci.main(["matrix", "--root", str(root), "--github-output", str(out)]) == 0
    values = dict(line.split("=", 1) for line in out.read_text("utf-8").splitlines())
    assert json.loads(values["matrix"]) == {
        "include": [
            {"name": "alpha", "notebook": "labs/alpha/notebook.ipynb"},
            {"name": "workbook", "notebook": "labs/notebook.ipynb"},
        ]
    }
    assert values["count"] == "2"


def test_the_real_repository_is_consistent_and_publishes_the_pilot():
    problems, published = lab_ci.check(ROOT)
    assert problems == []
    assert "cafe_cart" in published


LEVEL_NAMES = ("Beginner", "Easy", "Intermediate", "Advanced", "Expert")


def full_entries() -> list[tuple[str, str]]:
    """Twenty-five made-up labs, five per level, with slugs that have no digits (the index regex)."""
    return [(f"{level.lower()}_{chr(97 + i)}", level) for level in LEVEL_NAMES for i in range(5)]


def make_collection(
    root: Path,
    entries=None,
    *,
    skip_notebooks=(),
    skip_guides=(),
    skip_index=(),
    index_override=None,
    guide_level=None,
    extra_guides=(),
):
    """A fake repository holding the whole collection, with one fault per keyword argument."""
    entries = full_entries() if entries is None else list(entries)
    index_override = index_override or {}
    guide_level = guide_level or {}
    catalog = root / "src" / "jev_cookbook" / "labs" / "catalog.py"
    catalog.parent.mkdir(parents=True)
    rows = "".join(f'    Lab("{s}", "Title {s}", "{lv}"),\n' for s, lv in entries)
    catalog.write_text(f"LABS = (\n{rows})\n", "utf-8")
    labs = root / "labs"
    labs.mkdir()
    (labs / "notebook.ipynb").write_text("{}", "utf-8")
    index = ["# Decision labs\n"]
    for heading in LEVEL_NAMES:
        index.append(f"## {heading}\n\n| Lab | Questions |\n| --- | --- |")
        for slug, level in entries:
            if index_override.get(slug, level) != heading or slug in skip_index:
                continue
            link = f" · [notebook]({slug}/notebook.ipynb)" if slug not in skip_notebooks else ""
            index.append(f"| [Title {slug}]({slug}.md){link} | Choice |")
        index.append("")
    (labs / "README.md").write_text("\n".join(index), "utf-8")
    for slug, level in entries:
        if slug not in skip_notebooks:
            (labs / slug).mkdir(exist_ok=True)
            back = {"cells": [{"cell_type": "markdown", "source": [f"[Guide]({slug}.md)"]}]}
            (labs / slug / "notebook.ipynb").write_text(json.dumps(back), "utf-8")
        if slug not in skip_guides:
            link = "" if slug in skip_notebooks else f" · [Notebook]({slug}/notebook.ipynb)"
            line = f"{guide_level.get(slug, level)} · [All labs](README.md){link}"
            (labs / f"{slug}.md").write_text(f"# Title {slug}\n\n{line}\n", "utf-8")
    for slug in extra_guides:
        (labs / f"{slug}.md").write_text(f"# {slug}\n\nBeginner · [All labs](README.md)\n", "utf-8")
    return root


def collection_problems_for(tmp_path, **kwargs):
    problems, _ = lab_ci.check(make_collection(tmp_path, **kwargs), complete=True)
    return problems


def test_the_whole_collection_passes_in_complete_mode(tmp_path):
    problems, published = lab_ci.check(make_collection(tmp_path), complete=True)
    assert problems == []
    assert len(published) == 25


def test_partial_mode_ignores_the_collection_counts(tmp_path):
    # The default check keeps its rollout meaning: a short registry is fine until --complete.
    problems, _ = lab_ci.check(make_collection(tmp_path, entries=full_entries()[:3]))
    assert problems == []


def test_fewer_than_25_labs_is_rejected(tmp_path):
    problems = collection_problems_for(tmp_path, entries=full_entries()[:-1])
    assert any("expected 25 distinct labs, found 24" in p for p in problems)
    assert any("Expert has 4 lab(s); expected 5" in p for p in problems)


def test_six_labs_in_one_level_is_rejected(tmp_path):
    problems = collection_problems_for(
        tmp_path, entries=[*full_entries(), ("beginner_f", "Beginner")]
    )
    assert any("Beginner has 6 lab(s); expected 5" in p for p in problems)
    assert any("expected 25 distinct labs, found 26" in p for p in problems)


def test_a_duplicated_lab_is_rejected_and_counted_once(tmp_path):
    problems = collection_problems_for(
        tmp_path, entries=[*full_entries(), ("beginner_a", "Beginner")]
    )
    assert any("duplicate entry 'beginner_a'" in p for p in problems)
    assert any("Beginner has 6 lab(s)" in p for p in problems)


def test_a_lab_with_an_unknown_level_is_misclassified(tmp_path):
    entries = full_entries()
    entries[0] = ("beginner_a", "Basic")
    problems = collection_problems_for(tmp_path, entries=entries)
    assert any("'beginner_a' has unknown level 'Basic' (misclassified)" in p for p in problems)


def test_a_lab_without_a_published_notebook_is_rejected(tmp_path):
    problems = collection_problems_for(tmp_path, skip_notebooks=("easy_b",))
    assert any("lab 'easy_b' has no published notebook" in p for p in problems)


def test_a_lab_without_a_guide_is_rejected(tmp_path):
    problems = collection_problems_for(tmp_path, skip_guides=("easy_b",))
    assert any("lab 'easy_b' has no guide labs/easy_b.md" in p for p in problems)


def test_a_notebook_that_does_not_link_back_to_its_guide_is_rejected(tmp_path):
    root = make_collection(tmp_path)
    (root / "labs" / "easy_b" / "notebook.ipynb").write_text(
        json.dumps({"cells": [{"cell_type": "markdown", "source": ["No link."]}]}), "utf-8"
    )
    problems, _ = lab_ci.check(root, complete=True)
    assert problems == ["labs/easy_b/notebook.ipynb: has no link back to its guide labs/easy_b.md"]


def _swap_text(path: Path, first: str, second: str) -> None:
    text = path.read_text("utf-8")
    path.write_text(
        text.replace(first, "@@SWAP@@").replace(second, first).replace("@@SWAP@@", second), "utf-8"
    )


def test_a_lab_listed_in_two_rows_of_the_index_is_rejected(tmp_path):
    root = make_collection(tmp_path)
    index = root / "labs" / "README.md"
    index.write_text(
        index.read_text("utf-8")
        + "| [Again](easy_b.md) · [notebook](easy_b/notebook.ipynb) | Choice |\n",
        "utf-8",
    )
    problems, _ = lab_ci.check(root, complete=True)
    assert any("lists 'easy_b' in 2 rows; one row per lab" in p for p in problems)


def test_swapped_notebook_links_between_two_rows_are_rejected(tmp_path):
    root = make_collection(tmp_path)
    _swap_text(
        root / "labs" / "README.md",
        "[notebook](easy_a/notebook.ipynb)",
        "[notebook](easy_b/notebook.ipynb)",
    )
    problems, _ = lab_ci.check(root, complete=True)
    assert any("the row for 'easy_a' links the notebook of easy_b" in p for p in problems)
    assert any("the row for 'easy_b' links the notebook of easy_a" in p for p in problems)


def test_a_link_inside_an_html_comment_does_not_count(tmp_path):
    root = make_collection(tmp_path)
    guide = root / "labs" / "easy_b.md"
    guide.write_text(
        "# Title easy_b\n\nEasy · [All labs](README.md) <!-- [Notebook](easy_b/notebook.ipynb) -->\n",
        "utf-8",
    )
    problems, _ = lab_ci.check(root, complete=True)
    assert any("not linked from its guide labs/easy_b.md" in p for p in problems)


def test_a_notebook_that_names_its_guide_only_in_plain_text_is_rejected(tmp_path):
    root = make_collection(tmp_path)
    notebook = root / "labs" / "easy_b" / "notebook.ipynb"
    notebook.write_text(
        json.dumps(
            {"cells": [{"cell_type": "markdown", "source": ["See easy_b.md for the guide."]}]}
        ),
        "utf-8",
    )
    problems, _ = lab_ci.check(root, complete=True)
    assert problems == ["labs/easy_b/notebook.ipynb: has no link back to its guide labs/easy_b.md"]


def test_a_guide_in_a_subfolder_is_rejected(tmp_path):
    root = make_collection(tmp_path)
    (root / "labs" / "easy_b").mkdir(exist_ok=True)
    (root / "labs" / "easy_b" / "guide.md").write_text("# Moved\n", "utf-8")
    problems, _ = lab_ci.check(root, complete=True)
    assert any("labs/easy_b/guide.md: a guide must sit directly in labs/" in p for p in problems)


def test_a_leftover_folder_without_a_notebook_is_rejected(tmp_path):
    root = make_collection(tmp_path)
    (root / "labs" / "ghost").mkdir()
    problems, _ = lab_ci.check(root, complete=True)
    assert "labs/ghost/: unknown folder (not a registry slug)" in problems


def test_an_orphaned_guide_is_rejected(tmp_path):
    problems = collection_problems_for(tmp_path, extra_guides=("ghost",))
    assert any("labs/ghost.md: orphaned guide" in p for p in problems)


def test_a_lab_missing_from_the_index_is_rejected(tmp_path):
    problems = collection_problems_for(tmp_path, skip_index=("easy_b",))
    assert any("does not list lab 'easy_b'" in p for p in problems)


def test_a_lab_listed_under_the_wrong_level_is_misclassified(tmp_path):
    problems = collection_problems_for(tmp_path, index_override={"easy_b": "Expert"})
    assert any(
        "lists 'easy_b' under Expert, registry says Easy (misclassified)" in p for p in problems
    )


def test_a_guide_whose_level_line_disagrees_is_misclassified(tmp_path):
    problems = collection_problems_for(tmp_path, guide_level={"easy_b": "Advanced"})
    assert any(
        "labs/easy_b.md: level line says 'Advanced', registry says 'Easy'" in p for p in problems
    )


def test_the_real_collection_is_25_labs_and_100_recipes_counted_apart():
    problems, published = lab_ci.check(ROOT, complete=True)
    assert problems == []
    assert len(published) == 25
    assert len(lab_ci.matrix(ROOT, complete=True)) == 26
    assert lab_ci.recipe_count(ROOT) == 100


def test_the_labs_workflow_checks_the_complete_collection():
    labs = (ROOT / ".github" / "workflows" / "labs.yml").read_text("utf-8")
    assert "tools/lab_ci.py matrix --complete" in labs


def write_notebook(folder: Path, source: str, text: str | None = None) -> Path:
    """A one-cell notebook. With text, the cell's committed output is that text."""
    folder.mkdir(parents=True, exist_ok=True)
    cell = new_code_cell(source, id="only")
    nb = new_notebook(cells=[cell])
    nb.nbformat, nb.nbformat_minor = 4, 5
    path = folder / "notebook.ipynb"
    nbformat.write(nb, path)
    if text is not None:
        data = json.loads(path.read_text("utf-8"))
        data["cells"][0]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": text}]
        path.write_text(json.dumps(data, indent=1), "utf-8")
    return path


def run(*args):
    return subprocess.run([PY, *map(str, args)], capture_output=True, text=True, timeout=240)


def test_a_fresh_run_matches_its_own_committed_output(tmp_path):
    # The committed file is itself an executor output, as a lab is committed in practice.
    write_notebook(tmp_path / "src", "print('hello')")
    first = tmp_path / "first"
    first.mkdir()
    shutil.copy(tmp_path / "src" / "notebook.ipynb", first / "notebook.ipynb")
    assert run(EXECUTE, first).returncode == 0
    committed = tmp_path / "committed.ipynb"
    shutil.copy(first / "notebook.ipynb", committed)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    shutil.copy(committed, scratch / "notebook.ipynb")
    assert run(EXECUTE, scratch).returncode == 0
    result = run(FRESH, committed, scratch / "notebook.ipynb")
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_stale_committed_output_is_rejected(tmp_path):
    committed = write_notebook(tmp_path / "src", "print('hello')", text="goodbye\n")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    shutil.copy(committed, scratch / "notebook.ipynb")
    assert run(EXECUTE, scratch).returncode == 0
    result = run(FRESH, committed, scratch / "notebook.ipynb")
    assert result.returncode == 1
    assert "STALE" in result.stdout


def test_a_raising_cell_fails_the_executor_and_leaves_the_file_unchanged(tmp_path):
    write_notebook(tmp_path / "broken", "raise ValueError('boom')")
    path = tmp_path / "broken" / "notebook.ipynb"
    before = path.read_bytes()
    result = run(EXECUTE, tmp_path / "broken")
    assert result.returncode == 1
    assert path.read_bytes() == before


def test_the_labs_workflow_keeps_the_recipe_pins_and_runs_offline():
    labs = (ROOT / ".github" / "workflows" / "labs.yml").read_text("utf-8")
    recipes = (ROOT / ".github" / "workflows" / "notebooks.yml").read_text("utf-8")

    def pins(text):
        return sorted(set(re.findall(r"uses: (\S+@[0-9a-f]{40} # v[\d.]+)", text)))

    assert pins(labs) == pins(recipes) and pins(labs)
    assert "name: Labs (execute)" in labs
    assert "permissions:\n  contents: read" in labs
    assert 'python-version: "3.14"' in labs
    assert "-c .github/constraints-notebooks.txt" in labs
    assert "pull_request_target" not in labs and "secrets." not in labs
    assert "tools/execute_notebook.py" in labs and "tools/check_notebook_fresh.py" in labs
    assert "tools/lab_ci.py matrix" in labs


def test_a_misplaced_notebook_under_labs_is_rejected_not_skipped(tmp_path):
    root = make_repo(tmp_path, index="[Coat](coat_check/coat_check.ipynb)")
    (root / "labs" / "coat_check").mkdir()
    (root / "labs" / "coat_check" / "coat_check.ipynb").write_text("{}", "utf-8")
    problems, published = lab_ci.check(root)
    assert any("coat_check/coat_check.ipynb: misplaced notebook" in p for p in problems)
    assert published == ["alpha"]


def test_a_titled_or_reference_style_link_to_a_missing_notebook_is_rejected(tmp_path):
    root = make_repo(tmp_path, index='[Beta](beta/notebook.ipynb "Open")')
    problems, _ = lab_ci.check(root)
    assert any("links to labs/beta/notebook.ipynb, which does not exist" in p for p in problems)
    root = make_repo(tmp_path / "ref", index="[Beta][b]\n\n[b]: beta/notebook.ipynb")
    problems, _ = lab_ci.check(root)
    assert any("links to labs/beta/notebook.ipynb, which does not exist" in p for p in problems)


def test_an_angle_bracketed_link_to_a_missing_notebook_is_rejected(tmp_path):
    root = make_repo(tmp_path, index="[Beta](<beta/notebook.ipynb>)")
    problems, _ = lab_ci.check(root)
    assert any("links to labs/beta/notebook.ipynb, which does not exist" in p for p in problems)


def test_a_link_that_leaves_the_repository_is_a_problem_line_not_a_traceback(tmp_path):
    root = make_repo(tmp_path, index="[Out](../../../outside/notebook.ipynb)")
    problems, _ = lab_ci.check(root)
    assert any("leaves the repository" in p for p in problems)
    assert lab_ci.main(["check", "--root", str(root)]) == 1


def documented_blocks(heading: str) -> list[str]:
    """The python blocks under one heading of docs/lab-notebooks.md, up to the next level-2 heading."""
    text = (ROOT / "docs" / "lab-notebooks.md").read_text("utf-8")
    section = text.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]
    return re.findall(r"```python\n(.*?)```", section, flags=re.S)


@pytest.mark.parametrize(
    "heading", ["Three routes for the editable control", "Authoring example", "The learner path"]
)
def test_the_documented_examples_run_as_written(heading, monkeypatch):
    monkeypatch.chdir(ROOT)
    blocks = documented_blocks(heading)
    assert blocks, f"no python examples under {heading}"
    for block in blocks:
        exec(compile(block, heading, "exec"), {})  # noqa: S102


def test_a_checkpoint_under_a_checkout_named_like_one_is_still_discovered(tmp_path):
    # The absolute path is not what is matched: a checkout that lives under a folder named
    # .ipynb_checkpoints must still have its notebooks found.
    root = make_repo(tmp_path / ".ipynb_checkpoints" / "repo", notebooks=("alpha",))
    problems, published = lab_ci.check(root)
    assert problems == []
    assert published == ["alpha"]


def test_a_checkpoint_copy_from_jupyter_is_ignored_by_discovery(tmp_path):
    root = make_repo(tmp_path, notebooks=("alpha",))
    for folder in (root / "labs" / "alpha", root / "labs"):
        checkpoints = folder / ".ipynb_checkpoints"
        checkpoints.mkdir()
        (checkpoints / "notebook-checkpoint.ipynb").write_text("{}", "utf-8")
    problems, published = lab_ci.check(root)
    assert problems == []
    assert published == ["alpha"]
    assert [item["name"] for item in lab_ci.matrix(root)] == ["alpha", "workbook"]


def published_slugs() -> list[str]:
    """The published labs, listed without asserting, so a discovery problem fails one test."""
    return lab_ci.check(ROOT)[1]


@pytest.mark.parametrize("slug", lab_ci.registry_slugs(ROOT)[0])
def test_each_published_lab_declares_its_answer_terms(slug):
    problems = declaration_problems(slug)
    assert problems == [], "\n".join(problems)


@pytest.mark.parametrize("slug", lab_ci.registry_slugs(ROOT)[0])
def test_no_published_notebook_shows_its_answer_before_the_prediction(slug):
    # One case per registry lab, so a lab with no notebook fails here instead of being skipped.
    path = ROOT / "labs" / slug / "notebook.ipynb"
    if not path.is_file():
        pytest.fail(f"{slug} has no published notebook labs/{slug}/notebook.ipynb")
    if declaration_problems(slug):
        pytest.fail(
            f"{slug} has no complete declaration; see test_each_published_lab_declares_its_answer_terms"
        )
    terms = declared(lab_test_file(slug))
    notebook = json.loads(path.read_text("utf-8"))
    assert leaks(notebook, terms["ANSWER_TERMS"], terms["PREDICTION_OPTIONS"]) == []
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            assert output.get("name") != "stderr" and output.get("output_type") != "error"
    assert not re.search(r"/home/|/tmp/|/srv/|/Users/|[A-Za-z]:\\\\", json.dumps(notebook))


# The checks above run on real notebooks. These run the same helper on planted leaks, so a change
# that weakens the helper fails here before it reaches a lab.
PLANTED_TERMS = ("neither", "ask", "Clarify", "Quote $")
PLANTED_OPTIONS = ("Blue", "Gold", "neither")


def cafe_notebook() -> dict:
    return json.loads((ROOT / "labs" / "cafe_cart" / "notebook.ipynb").read_text("utf-8"))


def cell_by_id(nb: dict, cell_id: str) -> dict:
    return next(c for c in nb["cells"] if c["id"] == cell_id)


def test_the_planted_leaks_are_caught_and_the_real_notebook_is_clean():
    nb = cafe_notebook()
    assert leaks(nb, PLANTED_TERMS, PLANTED_OPTIONS) == []
    cases = {
        "answer in the first cell": lambda n: n["cells"][0].update(
            source="The answer is neither cup.\n"
        ),
        "answer in the first output": lambda n: cell_by_id(n, "cafe-input")["outputs"][0].update(
            text=["Answer: ask, neither cup changes\n"]
        ),
        "capital letters in the first cell": lambda n: n["cells"][0].update(
            source="Neither cup changes.\n"
        ),
        "rich output in the input cell": lambda n: cell_by_id(n, "cafe-input")["outputs"].append(
            {
                "output_type": "display_data",
                "data": {"text/html": "<b>Clarify the correction</b>"},
                "metadata": {},
            }
        ),
        "rich plain text in the input cell": lambda n: cell_by_id(n, "cafe-input")[
            "outputs"
        ].append(
            {
                "output_type": "execute_result",
                "data": {"text/plain": "Quote $6.90"},
                "metadata": {},
                "execution_count": 1,
            }
        ),
        "answer in a code comment in the input cell": lambda n: cell_by_id(n, "cafe-input").update(
            source="# the answer is neither cup\n" + cell_source(cell_by_id(n, "cafe-input"))
        ),
        "answer added to the question cell": lambda n: cell_by_id(n, "cafe-prediction-text").update(
            source='**Prediction** · Enter `"Blue"`. The answer is neither cup.\n'
        ),
        "printed output in the prediction cell": lambda n: cell_by_id(n, "cafe-prediction").update(
            outputs=[{"output_type": "stream", "name": "stdout", "text": ["Quote $6.90\n"]}]
        ),
        "answer in a comment in the prediction cell": lambda n: cell_by_id(
            n, "cafe-prediction"
        ).update(source='guesses = {}\nguesses["cup"] = None  # the answer is ask\n'),
    }
    for label, plant in cases.items():
        planted = copy.deepcopy(nb)
        plant(planted)
        assert leaks(planted, PLANTED_TERMS, PLANTED_OPTIONS), f"not caught: {label}"


def test_the_options_the_question_lists_are_allowed_and_nothing_else():
    nb = cafe_notebook()
    question = cell_by_id(nb, "cafe-prediction-text")
    assert "neither" in cell_source(question)
    assert leaks(nb, ("neither",), PLANTED_OPTIONS) == []
    question["source"] = cell_source(question) + " Neither is right."
    assert leaks(nb, ("neither",), PLANTED_OPTIONS)


def test_a_second_prediction_cell_is_held_to_the_same_rules():
    nb = cafe_notebook()
    assert leaks(nb, PLANTED_TERMS, PLANTED_OPTIONS) == []
    planted = copy.deepcopy(nb)
    extra = copy.deepcopy(cell_by_id(nb, "cafe-prediction"))
    extra["id"] = "cafe-prediction-2"
    extra["outputs"] = [{"output_type": "stream", "name": "stdout", "text": ["Quote $6.90\n"]}]
    planted["cells"].append(extra)
    problems = leaks(planted, PLANTED_TERMS, PLANTED_OPTIONS)
    assert any("2 prediction cells; exactly one is allowed" in p for p in problems)
    assert any(p.startswith("cafe-prediction-2: the prediction cell has output") for p in problems)


def test_a_declaration_problem_names_the_file(tmp_path):
    body = GOOD.replace('("Gold",)', "tuple(['Gold'])")
    path = declaring_file(tmp_path, body)
    problems = declaration_problems("demo", path)
    assert any(
        p.startswith(f"{path}: ANSWER_TERMS must be a literal tuple of strings") for p in problems
    )


def declaring_file(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "test_lab_demo.py"
    path.write_text(body, "utf-8")
    return path


GOOD = """ANSWER_TERMS = ("Gold",)
PREDICTION_OPTIONS = ("Blue", "Gold")


def test_it():
    run_learner_path(None)
"""


def test_a_complete_declaration_has_no_problems(tmp_path):
    assert declaration_problems("demo", declaring_file(tmp_path, GOOD)) == []


def test_an_empty_string_term_is_a_declaration_problem_not_an_error(tmp_path):
    body = GOOD.replace('("Gold",)', '("Gold", "  ")')
    problems = declaration_problems("demo", declaring_file(tmp_path, body))
    assert any("ANSWER_TERMS must be a non-empty tuple of non-empty strings" in p for p in problems)


def test_a_non_literal_declaration_is_a_declaration_problem_not_an_error(tmp_path):
    body = GOOD.replace('("Gold",)', "tuple(['Gold'])")
    problems = declaration_problems("demo", declaring_file(tmp_path, body))
    assert any("ANSWER_TERMS must be a literal tuple of strings" in p for p in problems)


def test_a_test_file_that_does_not_run_the_learner_path_is_reported(tmp_path):
    body = GOOD.replace("    run_learner_path(None)\n", "    pass\n")
    problems = declaration_problems("demo", declaring_file(tmp_path, body))
    assert any("must run the learner path with run_learner_path" in p for p in problems)


def test_a_missing_declaration_names_the_file_and_the_constant(tmp_path):
    problems = declaration_problems("demo", declaring_file(tmp_path, "def test_it():\n    pass\n"))
    assert any("must assign ANSWER_TERMS as a literal" in p for p in problems)
    assert any("must assign PREDICTION_OPTIONS as a literal" in p for p in problems)


def test_the_learner_path_reports_the_figures_a_cell_shows(tmp_path):

    source = tmp_path / "source.ipynb"
    cells = [
        new_code_cell('guesses = {}\nguesses["cup"] = None', id="predict"),
        new_code_cell(
            "from IPython.display import display\n"
            "from PIL import Image\n"
            "display(Image.new('RGB', (4, 4)))\n"
            "print('figure shown')",
            id="figure",
        ),
    ]
    nb = new_notebook(cells=cells)
    nb.nbformat, nb.nbformat_minor = 4, 5
    nbformat.write(nb, source)
    result = run_learner_path(source, tmp_path / "copy", guess='"Gold"')
    assert result["figures"] == {"predict": 0, "figure": 1}
    assert "figure shown" in result["outputs"]["figure"]
    with pytest.raises(AssertionError, match="exactly once"):
        run_learner_path(source, tmp_path / "bad", guess="None", edits={"nowhere": "x"})


# check_prediction prints "Not yet." before every wrong answer's hint, so a hint must not repeat it.
REPEATED_PREFIX = "Not yet"


def prediction_hints(nb: dict) -> list[str]:
    """The hint (third argument or ``hint=``) of each check_prediction call in the code cells."""
    hints = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.walk(ast.parse("".join(cell["source"]))):
            if not (
                isinstance(node, ast.Call) and getattr(node.func, "id", None) == "check_prediction"
            ):
                continue
            args = [kw.value for kw in node.keywords if kw.arg == "hint"]
            if len(node.args) >= 3:
                args.append(node.args[2])
            for arg in args:
                if isinstance(arg, ast.JoinedStr):  # an f-string: only its leading literal counts
                    arg = arg.values[0] if arg.values else ast.Constant("")
                # None marks a hint that is not a literal, which the test below refuses.
                hints.append(arg.value if isinstance(arg, ast.Constant) else None)
    return hints


def test_no_published_hint_repeats_the_not_yet_prefix():
    hints_by_notebook = {
        path.relative_to(ROOT).as_posix(): prediction_hints(
            json.loads(path.read_text(encoding="utf-8"))
        )
        for path in sorted(ROOT.glob("labs/**/notebook.ipynb"))
    }
    assert sum(map(len, hints_by_notebook.values())) > 0, "no check_prediction hint was found"
    not_literal = {name: hints.count(None) for name, hints in hints_by_notebook.items()}
    assert {name: n for name, n in not_literal.items() if n} == {}, "a hint must be a literal"
    repeated = {
        name: [h for h in hints if h is not None and h.startswith(REPEATED_PREFIX)]
        for name, hints in hints_by_notebook.items()
    }
    assert {name: hints for name, hints in repeated.items() if hints} == {}


def test_check_applies_the_live_rules_to_every_lab_notebook(tmp_path):
    # Planted: a lab notebook committed with its live switch on. check() must refuse it, through
    # the same call that discovery makes for every lab (not only for the workbook).
    root = make_repo(tmp_path, notebooks=("alpha",))
    planted = {"cells": [{"cell_type": "code", "id": "switch", "source": "LIVE = True\n"}]}
    (root / "labs" / "alpha" / "notebook.ipynb").write_text(json.dumps(planted), "utf-8")
    problems, _ = lab_ci.check(root)
    assert any("labs/alpha/notebook.ipynb: LIVE must be False" in p for p in problems), problems


@pytest.mark.parametrize(
    "row",
    [
        "|[Again](easy_b.md)|[notebook](easy_b/notebook.ipynb)|",
        "| **[Again](easy_b.md)** · [notebook](easy_b/notebook.ipynb) | Choice |",
        "| [Again](./easy_b.md) · [notebook](easy_b/notebook.ipynb) | Choice |",
        "| [Title easy_a](easy_a.md) · [notebook](easy_a/notebook.ipynb) and [again](easy_b.md) | Choice |",
    ],
    ids=["no-space", "bold-title", "dot-slash", "second-guide-in-another-row"],
)
def test_a_second_index_row_for_a_lab_is_rejected_however_it_is_written(tmp_path, row):
    root = make_collection(tmp_path)
    index = root / "labs" / "README.md"
    index.write_text(index.read_text("utf-8") + row + "\n", "utf-8")
    problems, _ = lab_ci.check(root, complete=True)
    assert any("lists 'easy_b' in 2 rows; one row per lab" in p for p in problems), row


def test_a_row_titled_with_another_labs_title_is_rejected(tmp_path):
    root = make_collection(tmp_path)
    _swap_text(
        root / "labs" / "README.md", "[Title easy_b](easy_b.md)", "[Title easy_a](easy_b.md)"
    )
    problems, _ = lab_ci.check(root, complete=True)
    assert any("the row for 'easy_b' is titled 'Title easy_a'" in p for p in problems)


def test_check_applies_the_live_rules_to_the_workbook_too(tmp_path):
    # The guided workbook has live sections too; a workbook committed with LIVE = True is refused.
    root = make_repo(tmp_path)
    planted = {"cells": [{"cell_type": "code", "id": "switch", "source": "LIVE = True\n"}]}
    (root / "labs" / "notebook.ipynb").write_text(json.dumps(planted), "utf-8")
    problems, _ = lab_ci.check(root)
    assert any("labs/notebook.ipynb: LIVE must be False" in p for p in problems), problems


@pytest.mark.parametrize(
    "source",
    [
        "go = exercise.live_section\n",
        "go = partial(exercise.live_section, 'x')\n",
        "import os\nos.system('ls')\n",
        "import runpy\nrunpy.run_path('x.py')\n",
        "from os import *\n",
        "main = 1\n",
        "x = y.eval()\n",
        "d = {'send': True}\n",
    ],
    ids=[
        "alias",
        "partial",
        "os-system",
        "runpy",
        "star-import",
        "main-name",
        "eval-method",
        "send-key",
    ],
)
def test_the_known_bypasses_of_the_live_rules_are_refused(tmp_path, source):
    # Each of these was a gap in the final #931 review; the rules now refuse them.
    nb = {
        "cells": [{"cell_type": "code", "id": "c", "source": source, "outputs": [], "metadata": {}}]
    }
    path = tmp_path / "nb.ipynb"
    path.write_text(json.dumps(nb), "utf-8")
    assert lab_ci.live_switch_problems(path, "nb"), source
