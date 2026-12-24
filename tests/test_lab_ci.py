"""tools/lab_ci.py discovery, the execution path for labs, and the café pilot's learner path (#904).

Discovery is tested on a small fake repository, one failure at a time. The execution path runs the
real executor and freshness check on tiny notebooks, so a stale output and a raising cell are
rejected by the same commands the labs workflow runs.
"""

from __future__ import annotations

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


LEARNER_CASES = [
    ("blank", "None", "No prediction yet"),
    ("wrong", '"Gold"', "Not yet"),
    ("right", '"neither"', "Right. The code gives this answer."),
]


@pytest.mark.parametrize("name,guess,message", LEARNER_CASES, ids=[c[0] for c in LEARNER_CASES])
def test_the_cafe_learner_path_runs_offline_for_each_prediction(tmp_path, name, guess, message):
    source = json.loads((ROOT / "labs" / "cafe_cart" / "notebook.ipynb").read_text("utf-8"))
    for cell in source["cells"]:
        if cell["id"] == "cafe-prediction":
            text = "".join(cell["source"])
            assert 'guesses["cup"] = None' in text
            cell["source"] = text.replace('guesses["cup"] = None', f'guesses["cup"] = {guess}')
            cell["outputs"] = []
    folder = tmp_path / name
    folder.mkdir()
    (folder / "notebook.ipynb").write_text(json.dumps(source), "utf-8")
    result = run(EXECUTE, folder)
    assert result.returncode == 0, result.stderr
    cells = json.loads((folder / "notebook.ipynb").read_text("utf-8"))["cells"]
    outputs = {c["id"]: "".join(o.get("text", "")) for c in cells for o in c.get("outputs", [])}
    assert message in outputs["cafe-reveal"]
    assert "Derived from the code: 325 + 100 + 290 = 715 cents" in outputs["cafe-feedback"]
    assert "Default quote: Quote $7.15" in outputs["cafe-feedback"]
    assert "Challenge: Clarify the correction $6.15" in outputs["cafe-feedback"]
    assert "large surcharge: 75 cents" in outputs["cafe-reset"]
    assert "The reset matches the first reveal." in outputs["cafe-reset"]


def test_the_cafe_notebook_is_blank_before_the_reveal_and_leaks_nothing_early():
    cells = json.loads((ROOT / "labs" / "cafe_cart" / "notebook.ipynb").read_text("utf-8"))["cells"]
    ids = [c["id"] for c in cells]
    prediction = ids.index("cafe-prediction")
    assert 'guesses["cup"] = None' in "".join(cells[prediction]["source"])
    # Text before the prediction may show the input, never the decision or the price.
    for cell in cells[:prediction]:
        shown = "".join("".join(o.get("text", [])) for o in cell.get("outputs", []))
        for spoiler in ("Quote", "Clarify", "cup answer", "Blue (", "Gold (", "$"):
            assert spoiler not in shown, (cell["id"], spoiler)
    text = json.dumps(cells)
    assert not re.search(r"/home/|/tmp/|/srv/", text)
    for cell in cells:
        for out in cell.get("outputs", []):
            assert out.get("name") != "stderr" and out.get("output_type") != "error"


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


def test_a_link_that_leaves_the_repository_is_a_problem_line_not_a_traceback(tmp_path):
    root = make_repo(tmp_path, index="[Out](../../../outside/notebook.ipynb)")
    problems, _ = lab_ci.check(root)
    assert any("leaves the repository" in p for p in problems)
    assert lab_ci.main(["check", "--root", str(root)]) == 1


def cell_source(cell):
    return "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]


def cell_text(cell):
    return "".join("".join(o.get("text", "")) for o in cell.get("outputs", []))


def test_a_blank_prediction_message_works_when_the_cells_are_rerun_in_one_session():
    """The learner fills in the prediction cell, then re-runs only the reveal: the verdict changes."""
    cells = json.loads((ROOT / "labs" / "cafe_cart" / "notebook.ipynb").read_text("utf-8"))["cells"]
    namespace: dict = {}
    code = {c["id"]: cell_source(c) for c in cells if c["cell_type"] == "code"}
    import contextlib
    import io

    def run_cell(cell_id):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exec(compile(code[cell_id], cell_id, "exec"), namespace)  # noqa: S102
        return buffer.getvalue()

    for cell_id in ("cafe-input", "cafe-prediction"):
        run_cell(cell_id)
    assert (
        "No prediction yet. Fill in the prediction cell, run it, then run this cell again."
        in run_cell("cafe-reveal")
    )
    namespace["guesses"]["cup"] = "neither"
    assert "Right. The code gives this answer." in run_cell("cafe-reveal")
    namespace["guesses"]["cup"] = "Gold"
    assert "Not yet." in run_cell("cafe-reveal")
    assert "An answer of ask is always refused" in namespace["verdict"].message


# The answers each published lab reveals. A lab's guide names them; the notebook must not show them
# before its prediction cell. Every new published lab must add its entry here, or the check fails.
REVEALED_TERMS = {
    "cafe_cart": ("neither", "ask", "Clarify", "Quote $"),
}


def pre_prediction_leaks(nb: dict, terms: tuple[str, ...]) -> list[str]:
    """Words from the reveal that appear in markdown or outputs before the prediction cell."""
    cells = nb["cells"]
    prediction = [
        i
        for i, c in enumerate(cells)
        if c["cell_type"] == "code" and re.search(r'guesses\["\w+"\] = None', cell_source(c))
    ]
    assert prediction, "no prediction cell with guesses[...] = None"
    # The question cell right before the prediction lists the choices the reader picks from; that is
    # the question, not the reveal, so it is not scanned. Every other cell before the prediction is.
    scanned = cells[: prediction[0] - 1]
    leaks = []
    for cell in scanned:
        text = cell_source(cell) if cell["cell_type"] == "markdown" else cell_text(cell)
        for term in terms:
            if re.search(rf"(?<!\w){re.escape(term)}", text):
                leaks.append(f"{cell['id']}: {term!r}")
    return leaks


def published_notebooks():
    problems, published = lab_ci.check(ROOT)
    assert problems == []
    return [(slug, ROOT / "labs" / slug / "notebook.ipynb") for slug in published]


@pytest.mark.parametrize("slug,path", published_notebooks(), ids=lambda v: str(v))
def test_every_published_notebook_keeps_its_answers_until_the_prediction(slug, path):
    assert slug in REVEALED_TERMS, f"declare the revealed answer terms for {slug} in REVEALED_TERMS"
    nb = json.loads(path.read_text("utf-8"))
    assert pre_prediction_leaks(nb, REVEALED_TERMS[slug]) == []
    for cell in nb["cells"]:
        assert all(
            o.get("name") != "stderr" and o.get("output_type") != "error"
            for o in cell.get("outputs", [])
        )
    assert not re.search(r"/home/|/tmp/|/srv/|/Users/|[A-Za-z]:\\\\", json.dumps(nb))


def test_the_leak_check_catches_the_two_planted_leaks(tmp_path):
    source = json.loads((ROOT / "labs" / "cafe_cart" / "notebook.ipynb").read_text("utf-8"))
    terms = REVEALED_TERMS["cafe_cart"]
    assert pre_prediction_leaks(source, terms) == []
    planted = copy.deepcopy(source)
    planted["cells"][0]["source"] = "The answer is neither cup.\n"
    assert any(
        "cafe-" in leak and "'neither'" in leak for leak in pre_prediction_leaks(planted, terms)
    )
    planted = copy.deepcopy(source)
    input_cell = next(c for c in planted["cells"] if c["id"] == "cafe-input")
    input_cell["outputs"][0]["text"] = ["Answer: ask, neither cup changes\n"]
    assert pre_prediction_leaks(planted, terms)


def documented_blocks(heading: str) -> list[str]:
    """The python blocks under one heading of docs/lab-notebooks.md, up to the next level-2 heading."""
    text = (ROOT / "docs" / "lab-notebooks.md").read_text("utf-8")
    section = text.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]
    return re.findall(r"```python\n(.*?)```", section, flags=re.S)


@pytest.mark.parametrize("heading", ["Three routes for the editable control", "Authoring example"])
def test_the_documented_examples_run_as_written(heading):
    blocks = documented_blocks(heading)
    assert blocks, f"no python examples under {heading}"
    for block in blocks:
        exec(compile(block, heading, "exec"), {})  # noqa: S102


def test_the_reset_prints_each_price_once_and_the_wrong_hint_names_the_ask_rule(tmp_path):
    source = json.loads((ROOT / "labs" / "cafe_cart" / "notebook.ipynb").read_text("utf-8"))
    for cell in source["cells"]:
        if cell["id"] == "cafe-prediction":
            cell["source"] = cell_source(cell).replace(
                'guesses["cup"] = None', 'guesses["cup"] = "Gold"'
            )
    folder = tmp_path / "wrong"
    folder.mkdir()
    (folder / "notebook.ipynb").write_text(json.dumps(source), "utf-8")
    assert run(EXECUTE, folder).returncode == 0
    cells = json.loads((folder / "notebook.ipynb").read_text("utf-8"))["cells"]
    outputs = {c["id"]: cell_text(c) for c in cells}
    assert (
        "Not yet. Check the rule below. An answer of ask is always refused"
        in outputs["cafe-reveal"]
    )
    assert "default: Quote $6.90\n" in outputs["cafe-reset"]
    assert "$6.90 $6.90" not in outputs["cafe-reset"]
